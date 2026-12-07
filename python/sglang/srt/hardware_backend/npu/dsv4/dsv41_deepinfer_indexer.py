"""Runtime orchestration for DSV4.1 Ascend MQA index layers."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from sglang.kernels.ops.attention.dsv4.ascend_deepinfer import load_deep_gemm
from sglang.kernels.ops.attention.dsv4.ascend_mqa import (
    candidate_lengths,
    load_topk,
    mqa_topk,
    prepare_dense_mqa_schedule,
    prepare_mqa_rows,
)

# Bound eager-prefill logits to 128 MiB; decode/verify keeps its graph shape.
_PREFILL_LOGITS_BYTES = 128 * 1024 * 1024
_MAX_QUERY_CHUNK = 8192
_PREFILL_PLAN_BYTES = 16 * 1024 * 1024


@dataclass
class _RowPlan:
    visible: torch.Tensor
    owners: torch.Tensor
    pages: torch.Tensor
    dense_schedules: dict = field(default_factory=dict)
    sparse_lengths: dict = field(default_factory=dict)


def validate_deepinfer_indexer():
    """Resolve the external ABI before loading a model or capturing graphs."""
    dg = load_deep_gemm()
    for name in (
        "get_paged_mqa_logits_metadata",
        "fp8_fp4_paged_mqa_logits",
        "get_paged_sparse_mqa_logits_metadata",
        "fp8_fp4_paged_sparse_mqa_logits",
    ):
        if not callable(getattr(dg, name, None)):
            raise RuntimeError(
                f"DeepGEMM-Ascend v0.1.6 or newer is required: missing {name}"
            )
    load_topk()


def index_topk(backend, layer, x, q_lora, pos, forward_batch, *, index_q_b=None):
    """Produce logical C1/C2 top-k and candidate blocks in packed query order."""
    indexer, ratio = layer.indexer, layer.compress_ratio
    pool, fm = backend.token_to_kv_pool, backend.forward_metadata
    q, q_scale, weights = backend._dsv41_index_q(
        layer, x, q_lora, pos, index_q_b=index_q_b, forward_batch=forward_batch
    )
    rows = q.shape[0]
    if pos.numel() != rows:
        raise ValueError(
            "DeepInfer index Q and positions must have the same token count"
        )
    native_page_size = pool.get_index_k_page_size(ratio)
    blocked = ratio == 2 and not indexer.uses_candidates
    cache = (
        pool.get_index_k_blocked(layer.layer_id)
        if blocked
        else pool.get_index_k_combined(layer.layer_id)
    )
    page_size = cache.shape[1]
    pages = getattr(fm, f"c{ratio}_index_page_table")
    # Use live device final lengths. CPU mirrors are not replay inputs to an
    # already captured graph and would freeze a verify window at capture time.
    kv_lens = fm.actual_seq_lengths_kv
    slots = forward_batch.out_cache_loc[:rows]
    cache_update = None
    if (
        ratio == 2
        and getattr(indexer, "owns_k", False)
        and layer.layer_id != getattr(backend, "tail_source_kv_layer_id", None)
    ):
        cache_update = (
            pool.get_index_k_combined(layer.layer_id),
            pool.get_index_k_blocked(layer.layer_id),
            fm.c2_loc,
        )
    state = getattr(fm, "dsv41_deepinfer_plans", None)
    candidates = None
    if indexer.uses_candidates:
        published = getattr(fm, "dsv41_candidate_blocks", None)
        if published is None or published[0].shape[0] != rows:
            raise RuntimeError(
                "DeepInfer candidate source must run before its consumers in this forward"
            )
        candidates = published[0]
    max_context = pages.shape[1] * native_page_size
    prefill = (
        forward_batch.forward_mode.is_extend()
        and not forward_batch.forward_mode.is_target_verify()
    )
    if prefill:
        # The perf branch deliberately disables V4.1 CPU sequence mirrors.
        # Page-table capacity bounds logits without synchronizing device lengths.
        cpu_lengths = getattr(forward_batch, "seq_lens_cpu", None)
        if cpu_lengths is not None and (
            not isinstance(cpu_lengths, torch.Tensor)
            or cpu_lengths.device.type == "cpu"
        ):
            max_context = max(1, max((int(v) // ratio for v in cpu_lengths), default=0))
        # Reuse small prefill plans, but do not retain every expanded page row
        # of a 128K prompt across layers. Such prompts stream one chunk at a time.
        plan_bytes = rows * (8 + 4 * pages.shape[1] * native_page_size // page_size)
        if plan_bytes > _PREFILL_PLAN_BYTES:
            state = None
    width = max(backend._dsv4_index_topk, (max_context + 63) // 64 * 64)
    chunk_rows = (
        min(_MAX_QUERY_CHUNK, max(1, _PREFILL_LOGITS_BYTES // (2 * width)))
        if prefill
        else _MAX_QUERY_CHUNK
    )
    outputs, published_ids, published_lens = [], [], []
    plans_used = []
    for start in range(0, rows, chunk_rows):
        sl = slice(start, min(rows, start + chunk_rows))
        # Build only this chunk's row table. A 128K prefill otherwise expands
        # the full model-context page table for every query before chunking.
        key = (ratio, native_page_size, page_size, rows, start, sl.stop)
        plan = None if state is None else state.get(key)
        if plan is None:
            plan = _RowPlan(
                *prepare_mqa_rows(
                    kv_lens,
                    fm.actual_seq_lengths_q_pa,
                    pos[sl],
                    slots[sl],
                    pages,
                    ratio=ratio,
                    page_size=page_size,
                    min_slot=backend.page_size,
                    native_page_size=native_page_size,
                    query_start=start,
                )
            )
            if state is not None:
                state[key] = plan
        if state is not None:
            plans_used.append(plan)
        dense_schedule = compact_lengths = None
        if state is not None:
            if candidates is None:
                heads = q.shape[1]
                if heads not in plan.dense_schedules:
                    plan.dense_schedules[heads] = prepare_dense_mqa_schedule(
                        plan.visible, plan.owners, heads
                    )
                dense_schedule = plan.dense_schedules[heads]
            else:
                candidate_key = (candidates, indexer.candidate_block_size)
                if candidate_key not in plan.sparse_lengths:
                    plan.sparse_lengths[candidate_key] = candidate_lengths(
                        candidates[sl], plan.visible, indexer.candidate_block_size
                    )
                compact_lengths = plan.sparse_lengths[candidate_key]
        result, published = mqa_topk(
            q[sl],
            q_scale[sl],
            weights[sl],
            cache,
            plan.visible,
            plan.owners,
            plan.pages,
            max_context=max_context,
            topk=backend._dsv4_index_topk,
            blocked=blocked,
            candidates=None if candidates is None else candidates[sl],
            candidate_block_size=indexer.candidate_block_size,
            candidate_topk=indexer.candidate_topk_blocks
            if indexer.is_candidate_source
            else 0,
            weight_scale=getattr(indexer, "head_weight_scale", 1.0),
            cache_update=cache_update if start == 0 else None,
            dense_schedule=dense_schedule,
            compact_lengths=compact_lengths,
        )
        outputs.append(result)
        if published is not None:
            published_ids.append(published[0])
            published_lens.append(published[1])
    if not outputs:
        empty = torch.empty(
            (0, backend._dsv4_index_topk), dtype=torch.int32, device=q.device
        )
        blocks = None
        if indexer.is_candidate_source:
            blocks = (
                empty.new_empty((0, indexer.candidate_topk_blocks)),
                empty.new_empty((0,)),
            )
        return empty, blocks
    topk = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    blocks = None
    if published_ids:
        blocks = (
            (published_ids[0], published_lens[0])
            if len(published_ids) == 1
            else (torch.cat(published_ids), torch.cat(published_lens))
        )
        if state is not None:
            for plan, lengths in zip(plans_used, published_lens):
                plan.sparse_lengths[(blocks[0], indexer.candidate_block_size)] = lengths
    return topk, blocks
