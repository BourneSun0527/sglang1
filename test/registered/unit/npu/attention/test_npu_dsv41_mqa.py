"""CPU contracts for Ascend DSV4.1 MQA metadata and selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.ascend_mqa import (
    candidate_lengths,
    mqa_topk,
    prepare_mqa_rows,
    restore_candidate_indices,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MODULE = "sglang.kernels.ops.attention.dsv4.ascend_mqa"


class TestMQARows(CustomTestCase):
    def test_chunk_offset_page_conversion_and_short_slots_are_one_contract(self):
        visible, owners, pages = prepare_mqa_rows(
            torch.tensor([256, 130], dtype=torch.int32),
            torch.tensor([0, 3, 6], dtype=torch.int32),
            torch.tensor([255, 127, 128, 129]),
            torch.tensor([256, 257, 258]),
            torch.tensor([[5], [9]], dtype=torch.int32),
            ratio=2,
            page_size=64,
            min_slot=128,
            native_page_size=128,
            query_start=2,
        )
        self.assertEqual(visible.tolist(), [128, 64, 64, 0])
        self.assertEqual(owners.tolist(), [0, 1, 1, 5])
        self.assertEqual(pages.tolist(), [[10, 11], [18, 19], [18, 19], [0, 0]])

    def test_ragged_verify_is_causal_and_skips_empty_and_padded_rows(self):
        visible, owners, pages = prepare_mqa_rows(
            torch.tensor([0, 9, 130], dtype=torch.int32),
            torch.tensor([0, 0, 3, 5], dtype=torch.int32),
            torch.tensor([6, 7, 8, 128, 129, 0]),
            torch.tensor([128, 129, 130, 256, 257, -1]),
            torch.tensor([[0, 0], [7, 8], [11, 12]], dtype=torch.int32),
            ratio=2,
            page_size=64,
            min_slot=128,
        )
        self.assertEqual(visible.tolist(), [3, 4, 4, 64, 65, 0])
        self.assertEqual(owners.tolist(), [1, 1, 1, 2, 2, 8])
        self.assertEqual(pages.tolist(), [[7, 0]] * 3 + [[11, 12]] * 2 + [[0, 0]])

    def test_graph_inputs_can_change_without_stale_page_rows(self):
        kv = torch.tensor([128], dtype=torch.int32)
        cu = torch.tensor([0, 2], dtype=torch.int32)
        positions = torch.tensor([126, 127])
        slots = torch.tensor([128, 129])
        pages = torch.tensor([[3, 8]], dtype=torch.int32)
        a = prepare_mqa_rows(
            kv, cu, positions, slots, pages, ratio=1, page_size=64, min_slot=64
        )
        kv.fill_(2)
        positions.copy_(torch.tensor([0, 1]))
        pages.copy_(torch.tensor([[10, 9]]))
        b = prepare_mqa_rows(
            kv, cu, positions, slots, pages, ratio=1, page_size=64, min_slot=64
        )
        self.assertEqual(a[0].tolist(), [127, 128])
        self.assertEqual(b[0].tolist(), [1, 2])
        self.assertEqual(b[2].tolist(), [[10, 0], [10, 0]])

    def test_reserved_page_and_idle_requests_have_no_visible_keys(self):
        visible, owners, _ = prepare_mqa_rows(
            torch.tensor([50, 0]),
            torch.tensor([0, 1, 2]),
            torch.tensor([49, 0]),
            torch.tensor([0, 128]),
            torch.tensor([[3], [4]]),
            ratio=1,
            page_size=64,
            min_slot=128,
        )
        self.assertEqual(visible.tolist(), [0, 0])
        self.assertEqual(owners.tolist(), [2, 3])

    def test_candidate_lengths_handle_partial_blocks_and_holes(self):
        blocks = torch.tensor([[0, 2, -1], [1, -1, 2], [-1, -1, -1]])
        lengths = candidate_lengths(blocks, torch.tensor([19, 21, 0]), 8)
        self.assertEqual(lengths.tolist(), [11, 13, 0])
        indices = torch.tensor([[0, 7, 8, 10, -1], [0, 7, 16, 20, -1]])
        restored = restore_candidate_indices(
            indices, blocks[:2], torch.tensor([19, 21]), 8
        )
        self.assertEqual(restored.tolist(), [[0, 7, 16, 18, -1], [8, 15, 16, 20, -1]])


class FakeDeepGEMM:
    def __init__(self):
        self.schedules = []
        self.calls = []

    def get_paged_mqa_logits_metadata(self, *args):
        result = object()
        self.schedules.append(result)
        return result

    def fp8_fp4_paged_mqa_logits(
        self, q, cache, w, lengths, pages, schedule, context, **kwargs
    ):
        self.calls.append((q, cache, w, lengths, pages, schedule, kwargs))
        return (
            torch.arange(context, dtype=torch.bfloat16)
            .expand(q[0].shape[0], -1)
            .clone()
        )


def torch_topk(scores, k, *, end, output_idx=None, **kwargs):
    cols = torch.arange(scores.shape[1]).unsqueeze(0)
    scores = scores.masked_fill(cols >= end[:, None], -torch.inf)
    take = min(k, scores.shape[1])
    vals, ids = torch.topk(scores.float(), take, dim=1)
    ids = ids.to(torch.int32).masked_fill(~vals.isfinite(), -1)
    ids = torch.cat((ids, ids.new_full((ids.shape[0], k - take), -1)), dim=1)
    ids = ids.sort(dim=1).values if kwargs.get("sorted_index") else ids
    if output_idx is not None:
        output_idx.copy_(ids)
    return None, ids


class TestMQASelection(CustomTestCase):
    def test_sparse_abi_rebuilds_schedule_and_restores_logical_positions(self):
        dg = FakeDeepGEMM()

        def metadata(*args):
            result = object()
            dg.schedules.append((result, args))
            return result

        def logits(q, cache, weights, schedule, blocks, block_size):
            self.assertTrue(q[1].is_contiguous())
            self.assertEqual(q[1].shape, (4, 2))
            return torch.arange(blocks * block_size, dtype=torch.bfloat16)[None, :]

        dg.get_paged_sparse_mqa_logits_metadata = metadata
        dg.fp8_fp4_paged_sparse_mqa_logits = logits
        with (
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            for _ in range(2):
                result, published = mqa_topk(
                    torch.zeros((1, 4, 64), dtype=torch.uint8),
                    torch.zeros((1, 4, 2, 2), dtype=torch.uint8),
                    torch.ones((1, 4)),
                    torch.zeros((4, 64, 1, 68), dtype=torch.uint8),
                    torch.tensor([19], dtype=torch.int32),
                    torch.tensor([0], dtype=torch.int32),
                    torch.tensor([[1]], dtype=torch.int32),
                    max_context=64,
                    topk=4,
                    candidates=torch.tensor(
                        [[0, 2, -1, -1, -1, -1, -1, -1]], dtype=torch.int32
                    ),
                    candidate_block_size=8,
                )
                self.assertEqual(sorted(result[0].tolist()), [7, 16, 17, 18])
                self.assertIsNone(published)
        self.assertIsNot(dg.schedules[0][0], dg.schedules[1][0])

    def test_dense_abi_uses_transposed_scales_bf16_weights_and_new_schedule(self):
        dg = FakeDeepGEMM()
        q = torch.zeros((2, 4, 64), dtype=torch.uint8)
        scales = torch.arange(32, dtype=torch.uint8).reshape(2, 4, 2, 2)
        cache = torch.zeros((4, 64, 1, 68), dtype=torch.uint8)
        args = (
            q,
            scales,
            torch.ones((2, 4)),
            cache,
            torch.tensor([3, 0], dtype=torch.int32),
            torch.tensor([0, 2], dtype=torch.int32),
            torch.tensor([[1], [0]], dtype=torch.int32),
        )
        with (
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            result, _ = mqa_topk(*args, max_context=64, topk=4, blocked=True)
            mqa_topk(
                q,
                scales.reshape(2, 4, 4),
                *args[2:],
                max_context=64,
                topk=4,
                blocked=True,
            )
        self.assertEqual(sorted(result[0].tolist()), [-1, 0, 1, 2])
        self.assertEqual(result[1].tolist(), [-1] * 4)
        query, actual_cache, weights, _, _, _, kwargs = dg.calls[0]
        self.assertEqual(query[0].shape, (2, 1, 4, 64))
        self.assertEqual(query[1].shape, (8, 2))
        self.assertEqual(query[1].stride(), (1, 8))
        torch.testing.assert_close(query[1], scales.view(torch.int16).reshape(8, 2))
        self.assertEqual(weights.dtype, torch.bfloat16)
        self.assertIs(actual_cache, cache)
        self.assertTrue(kwargs["use_ascend_kv_layout"])
        self.assertIsNot(dg.schedules[0], dg.schedules[1])

    def test_candidate_publication_ignores_uninitialized_future_logits(self):
        dg = FakeDeepGEMM()
        with (
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            _, published = mqa_topk(
                torch.zeros((2, 4, 64), dtype=torch.uint8),
                torch.zeros((2, 4, 2, 2), dtype=torch.uint8),
                torch.ones((2, 4)),
                torch.zeros((4, 64, 1, 68), dtype=torch.uint8),
                torch.tensor([19, 0], dtype=torch.int32),
                torch.tensor([0, 2], dtype=torch.int32),
                torch.tensor([[1], [0]], dtype=torch.int32),
                max_context=64,
                topk=8,
                candidate_topk=2,
                candidate_block_size=8,
            )
        self.assertEqual(published[0].tolist(), [[1, 2], [-1, -1]])
        self.assertEqual(published[1].tolist(), [11, 0])


class TestRuntimeRouting(CustomTestCase):
    def test_plan_reset_preserves_perf_window_and_verify_graph_refresh(self):
        import ast
        from pathlib import Path

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        path = Path(runtime.__file__).parent.parent / "attention/ascend_dsv4_backend.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4AscendAttnBackend"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "init_forward_metadata_in_graph"
        )
        scope = {"envs": envs, "torch": torch, "is_npu_arch35": lambda: True}
        exec("from __future__ import annotations\n" + ast.unparse(method), scope)
        events = []
        old_plans = {"warmup": object()}
        fm = SimpleNamespace(
            dsv41_deepinfer_plans=old_plans,
            request_window_layout=object(),
            dsv41_verify_metadata_in_graph=True,
            seqused=torch.tensor([1, 0]),
            actual_seq_lengths_kv=torch.tensor([5, 8]),
        )
        backend = SimpleNamespace(
            forward_metadata=fm,
            _dsv4_graph_tokens_per_req=4,
            request_window_controller=SimpleNamespace(
                refresh_graph_in_graph=lambda *a: events.append("window")
            ),
            _write_dsv41_verify_rows=lambda *a: events.append("rows"),
            _refresh_graph_dsv41_index_page_tables=lambda *a: events.append("pages"),
            _dsv41_attention_kernel_metadata=lambda *a: events.append("attention"),
            _dsv41_index_kernel_metadata=lambda *a, **kw: events.append(
                kw["kv_lens"].tolist()
            ),
        )
        batch = SimpleNamespace(
            positions=torch.arange(8),
            out_cache_loc=torch.arange(128, 136),
            forward_mode=SimpleNamespace(
                is_decode=lambda: False, is_target_verify=lambda: True
            ),
        )
        with (
            envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(is_current_stream_capturing=lambda: True),
                create=True,
            ),
        ):
            scope[method.name](backend, batch)
        self.assertIsNot(fm.dsv41_deepinfer_plans, old_plans)
        self.assertEqual(fm.dsv41_deepinfer_plans, {})
        self.assertEqual(events, ["window", "rows", "pages", "attention", [5, 0]])
        self.assertTrue(backend._window_in_graph)

    def test_perf_parallelism_guard_only_rejects_enabled_cp_or_dcp(self):
        import ast
        from pathlib import Path

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        path = Path(runtime.__file__).parent.parent / "attention/ascend_dsv4_backend.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4AscendAttnBackend"
        )
        init = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "__init__"
        )
        gate = next(
            n
            for n in init.body
            if isinstance(n, ast.If)
            and "SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER" in ast.unparse(n.test)
        )
        for cp, dcp in ((2, 1), (1, 2)):
            scope = {
                "self": SimpleNamespace(_dsv4_has_low_ratio=True),
                "envs": envs,
                "get_parallel": lambda: SimpleNamespace(
                    attn_cp_size=cp, attn_dcp_size=dcp
                ),
            }
            with envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True):
                with self.assertRaisesRegex(ValueError, "CP=1 and DCP=1"):
                    exec(ast.unparse(gate), scope)
            with envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(False):
                exec(ast.unparse(gate), scope)

    def test_full_tail_source_publishes_prefix_once_before_tail_query(self):
        import ast
        from pathlib import Path

        from sglang.kernels.ops.kvcache.dsv41_npu_index_cache import (
            copy_dsv41_index_to_blocked,
        )
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        source = torch.arange(4 * 64 * 68).to(torch.uint8).view(4, 64, 1, 68)
        blocked = torch.zeros_like(source)
        full_slots = torch.arange(64, 69)
        copies = []

        def publish(layer, slots):
            copies.append(slots.clone())
            copy_dsv41_index_to_blocked(source, blocked, slots)

        pool = SimpleNamespace(
            get_index_k_page_size=lambda _: 64,
            get_index_k_combined=lambda _: source,
            get_index_k_blocked=lambda _: blocked,
            update_index_k_blocked=publish,
        )
        fm = SimpleNamespace(c2_loc=full_slots)
        backend = SimpleNamespace(
            token_to_kv_pool=pool,
            forward_metadata=fm,
            _dsv41_query_row_count=lambda _: None,
            _low_ratio_compress=lambda *a: torch.zeros(5, 512),
            _dsv41_index_k_store=lambda *a: None,
            page_size=128,
            _dsv4_index_topk=1,
            _dsv41_index_q=lambda *a, **kw: (
                torch.zeros((2, 4, 64), dtype=torch.uint8),
                torch.zeros((2, 4, 4), dtype=torch.uint8),
                torch.ones((2, 4)),
            ),
        )
        layer = SimpleNamespace(
            layer_id=3,
            compress_ratio=2,
            compressor=object(),
            indexer=SimpleNamespace(
                owns_k=True,
                uses_candidates=False,
                is_candidate_source=False,
                candidate_block_size=0,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.tensor([136, 137]),
            seq_lens_cpu=None,
            forward_mode=SimpleNamespace(
                is_extend=lambda: True, is_target_verify=lambda: False
            ),
        )
        path = Path(runtime.__file__).parent.parent / "attention/ascend_dsv4_backend.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef)
            and n.name == "LowRatioCompressAscendBackendMixin"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "write_tail_source_kv"
        )
        scope = {"envs": envs, "is_npu_arch35": lambda: True}
        exec("from __future__ import annotations\n" + ast.unparse(method), scope)
        with envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True):
            scope[method.name](
                backend,
                layer=layer,
                x=torch.zeros(10, 512),
                positions=torch.arange(10),
                forward_batch=batch,
            )
        expected = blocked.clone()
        self.assertEqual(len(copies), 1)
        torch.testing.assert_close(copies[0], full_slots)
        self.assertTrue(blocked[1].count_nonzero() > 0)
        # Tail metadata exposes only the final source row. A duplicate update
        # would overwrite it from the changed source bytes below.
        source.zero_()
        backend.forward_metadata = SimpleNamespace(
            c2_loc=full_slots[-1:],
            actual_seq_lengths_kv=torch.tensor([10]),
            actual_seq_lengths_q_pa=torch.tensor([0, 2]),
            c2_index_page_table=torch.tensor([[1]]),
        )
        with (
            patch(MODULE + ".load_deep_gemm", return_value=FakeDeepGEMM()),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            runtime.index_topk(backend, layer, None, None, torch.tensor([8, 9]), batch)
        torch.testing.assert_close(blocked, expected)

    def test_perf_flashmla_and_staged_topk_epilogue_follow_deepinfer(self):
        import ast
        from pathlib import Path

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        path = Path(runtime.__file__).parent.parent / "attention/ascend_dsv4_backend.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef)
            and n.name == "LowRatioCompressAscendBackendMixin"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "_low_ratio_index_topk"
        )
        scope = {"envs": envs, "is_npu_arch35": lambda: True}
        exec("from __future__ import annotations\n" + ast.unparse(method), scope)
        logical = torch.tensor([[1, -1]], dtype=torch.int32)
        projection = torch.zeros(1, 512)
        staged = []
        fm = SimpleNamespace(
            dsv4_prefill_graph_state=SimpleNamespace(
                stage_topk=lambda layer, value: staged.append(value.clone()) or value
            )
        )
        backend = SimpleNamespace(
            forward_metadata=fm,
            use_dsv41_flashmla=True,
            _dsv41_physicalize_cmp_indices=lambda value, *args: value.copy_(
                torch.where(value >= 0, value + 64, -1)
            ),
        )
        layer = SimpleNamespace(
            layer_id=3, compress_ratio=1, indexer=SimpleNamespace(owns_k=False)
        )
        with (
            envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
            patch.object(runtime, "index_topk", return_value=(logical, None)) as run,
        ):
            scope[method.name](
                backend, layer, None, None, None, None, object(), index_q_b=projection
            )
        self.assertEqual(fm.c1_topk_indices.tolist(), [[65, -1]])
        self.assertEqual(staged[0].tolist(), [[65, -1]])
        self.assertIs(run.call_args.kwargs["index_q_b"], projection)

    def test_device_only_prefill_uses_page_capacity_and_forwarded_projection(self):
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        projection = torch.zeros(1, 512)
        seen = {}

        def query(*args, **kwargs):
            seen.update(kwargs)
            return (
                torch.zeros((1, 4, 64), dtype=torch.uint8),
                torch.zeros((1, 4, 4), dtype=torch.uint8),
                torch.ones((1, 4)),
            )

        backend = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(
                get_index_k_page_size=lambda _: 64,
                get_index_k_combined=lambda _: torch.zeros(
                    (4, 64, 1, 68), dtype=torch.uint8
                ),
            ),
            forward_metadata=SimpleNamespace(
                actual_seq_lengths_kv=torch.tensor([3]),
                actual_seq_lengths_q_pa=torch.tensor([0, 1]),
                c1_index_page_table=torch.tensor([[1, 2]]),
            ),
            page_size=128,
            _dsv4_index_topk=1,
            _dsv41_index_q=query,
        )
        layer = SimpleNamespace(
            layer_id=0,
            compress_ratio=1,
            indexer=SimpleNamespace(
                uses_candidates=False,
                owns_k=False,
                is_candidate_source=False,
                candidate_block_size=0,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.tensor([128]),
            seq_lens_cpu=None,
            forward_mode=SimpleNamespace(
                is_extend=lambda: True, is_target_verify=lambda: False
            ),
        )
        with (
            patch(MODULE + ".load_deep_gemm", return_value=FakeDeepGEMM()),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            result, _ = runtime.index_topk(
                backend,
                layer,
                None,
                None,
                torch.tensor([2]),
                batch,
                index_q_b=projection,
            )
        self.assertEqual(result.item(), 2)
        self.assertIs(seen["index_q_b"], projection)
        self.assertIs(seen["forward_batch"], batch)

    def test_first_prefill_chunk_publishes_all_c2_slots_once(self):
        from sglang.kernels.ops.kvcache.dsv41_npu_index_cache import (
            copy_dsv41_index_to_blocked,
        )
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        source = (
            torch.arange(4 * 64 * 68, dtype=torch.int64)
            .to(torch.uint8)
            .reshape(4, 64, 1, 68)
        )
        blocked = torch.full_like(source, 211)
        new_slots = torch.arange(64, 69)
        expected = blocked.clone()
        copy_dsv41_index_to_blocked(source, expected, new_slots)
        fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([10], dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.tensor([0, 9], dtype=torch.int32),
            c2_index_page_table=torch.tensor([[1]], dtype=torch.int32),
            c2_loc=new_slots,
        )
        raw_weights = torch.full((9, 4), 1.375, dtype=torch.bfloat16)
        backend = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(
                get_index_k_page_size=lambda ratio: 64,
                get_index_k_combined=lambda layer: source,
                get_index_k_blocked=lambda layer: blocked,
            ),
            forward_metadata=fm,
            page_size=128,
            _dsv4_index_topk=1,
            _dsv41_index_q=lambda *args, **kwargs: (
                torch.zeros((9, 4, 64), dtype=torch.uint8),
                torch.zeros((9, 4, 2, 2), dtype=torch.uint8),
                raw_weights,
            ),
        )
        layer = SimpleNamespace(
            layer_id=3,
            compress_ratio=2,
            indexer=SimpleNamespace(
                owns_k=True,
                uses_candidates=False,
                is_candidate_source=False,
                candidate_block_size=0,
                head_weight_scale=0.37,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.arange(128, 137),
            seq_lens_cpu=torch.tensor([10]),
            forward_mode=SimpleNamespace(
                is_extend=lambda: True, is_target_verify=lambda: False
            ),
        )
        dg = FakeDeepGEMM()
        original_logits = dg.fp8_fp4_paged_mqa_logits

        def logits(*args, **kwargs):
            # Every new K is available even when the first chunk has only two Q rows.
            torch.testing.assert_close(blocked, expected)
            torch.testing.assert_close(
                args[2], (raw_weights[: args[2].shape[0]].float() * 0.37).bfloat16()
            )
            return original_logits(*args, **kwargs)

        dg.fp8_fp4_paged_mqa_logits = logits
        with (
            patch.object(runtime, "_MAX_QUERY_CHUNK", 2),
            patch.object(runtime, "mqa_topk", wraps=mqa_topk) as select,
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            result, _ = runtime.index_topk(
                backend, layer, None, None, torch.arange(1, 10), batch
            )
        self.assertEqual(result.flatten().tolist(), [0, 0, 1, 1, 2, 2, 3, 3, 4])
        self.assertIs(select.call_args_list[0].kwargs["cache_update"][2], new_slots)
        self.assertTrue(
            all(
                call.kwargs["cache_update"] is None
                for call in select.call_args_list[1:]
            )
        )

    def test_metadata_is_shared_within_forward_and_rebuilt_for_capture(self):
        import ast
        from pathlib import Path

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        source = (
            Path(runtime.__file__).parent.parent / "attention/ascend_dsv4_backend.py"
        )
        cls = next(
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.ClassDef)
            and node.name == "DeepseekV4AscendAttnBackend"
        )
        method = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "init_forward_metadata_in_graph"
        )
        scope = {"envs": envs}
        exec("from __future__ import annotations\n" + ast.unparse(method), scope)
        reset = scope["init_forward_metadata_in_graph"]
        fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([3], dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.tensor([0, 1], dtype=torch.int32),
            c1_index_page_table=torch.tensor([[1]], dtype=torch.int32),
        )
        pool = SimpleNamespace(
            get_index_k_page_size=lambda ratio: 64,
            get_index_k_combined=lambda layer: torch.zeros(
                (4, 64, 1, 68), dtype=torch.uint8
            ),
        )
        backend = SimpleNamespace(
            token_to_kv_pool=pool,
            request_window_controller=None,
            forward_metadata=fm,
            page_size=128,
            _dsv4_index_topk=1,
            _dsv41_index_q=lambda *args, **kwargs: (
                torch.zeros((1, 4, 64), dtype=torch.uint8),
                torch.zeros((1, 4, 2, 2), dtype=torch.uint8),
                torch.ones((1, 4)),
            ),
        )
        layer = SimpleNamespace(
            layer_id=3,
            compress_ratio=1,
            indexer=SimpleNamespace(
                owns_k=False,
                uses_candidates=False,
                is_candidate_source=False,
                candidate_block_size=0,
                head_weight_scale=1.0,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.tensor([128]),
            forward_mode=SimpleNamespace(
                is_extend=lambda: False, is_target_verify=lambda: False
            ),
        )
        pos = torch.tensor([2])
        dg = FakeDeepGEMM()
        with (
            envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            reset(backend, batch)
            first = runtime.index_topk(backend, layer, None, None, pos, batch)[0]
            layer.layer_id += 1
            second = runtime.index_topk(backend, layer, None, None, pos, batch)[0]
            self.assertEqual(first.item(), 2)
            self.assertEqual(second.item(), 2)
            self.assertIs(dg.calls[0][5], dg.calls[1][5])
            self.assertEqual(dg.calls[0][3].data_ptr(), dg.calls[1][3].data_ptr())
            # Warmup and capture reuse the same fm/input addresses. The actual
            # in-graph prologue must discard the host plan from warmup.
            fm.actual_seq_lengths_kv.fill_(7)
            pos.fill_(6)
            reset(backend, batch)
            third = runtime.index_topk(backend, layer, None, None, pos, batch)[0]
            self.assertEqual(third.item(), 6)
            self.assertIsNot(dg.calls[1][5], dg.calls[2][5])

    def test_c2_uses_blocked_page_units_and_live_device_verify_lengths(self):
        from sglang.srt.hardware_backend.npu.dsv4.dsv41_deepinfer_indexer import (
            index_topk,
        )

        cache = torch.zeros((16, 64, 1, 68), dtype=torch.uint8)
        pool = SimpleNamespace(
            get_index_k_page_size=lambda ratio: 128,
            get_index_k_blocked=lambda layer: cache,
        )
        fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([257], dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.tensor([0, 2], dtype=torch.int32),
            seq_lens_cpu_int=torch.tensor([1], dtype=torch.int32),
            c2_index_page_table=torch.tensor([[5]], dtype=torch.int32),
        )
        backend = SimpleNamespace(
            token_to_kv_pool=pool,
            request_window_controller=None,
            forward_metadata=fm,
            page_size=128,
            _dsv4_index_topk=4,
            _dsv41_index_q=lambda *args, **kwargs: (
                torch.zeros((2, 4, 64), dtype=torch.uint8),
                torch.zeros((2, 4, 2, 2), dtype=torch.uint8),
                torch.ones((2, 4)),
            ),
        )
        layer = SimpleNamespace(
            layer_id=3,
            compress_ratio=2,
            indexer=SimpleNamespace(
                uses_candidates=False,
                is_candidate_source=False,
                candidate_block_size=0,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.tensor([256, 257]),
            forward_mode=SimpleNamespace(
                is_extend=lambda: True, is_target_verify=lambda: True
            ),
        )
        logical = torch.tensor([[0, 7, 12, 23], [1, 6, 9, 17]], dtype=torch.int32)
        with patch(
            "sglang.srt.hardware_backend.npu.dsv4.dsv41_deepinfer_indexer.mqa_topk",
            return_value=(logical, None),
        ) as call:
            result, _ = index_topk(
                backend, layer, None, None, torch.tensor([255, 256]), batch
            )
        self.assertIs(result, logical)
        self.assertTrue(call.call_args.kwargs["blocked"])
        self.assertIs(call.call_args.args[3], cache)
        self.assertEqual(call.call_args.args[4].tolist(), [128, 128])
        self.assertEqual(call.call_args.args[6].tolist(), [[10, 11], [10, 11]])

    def test_prefill_chunks_split_requests_without_expanding_full_query_table(self):
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        cache = torch.zeros((4, 64, 1, 68), dtype=torch.uint8)
        pool = SimpleNamespace(
            get_index_k_page_size=lambda ratio: 64,
            get_index_k_combined=lambda layer: cache,
        )
        fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([10, 20], dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.tensor([0, 3, 5], dtype=torch.int32),
            c1_index_page_table=torch.tensor([[1], [2]], dtype=torch.int32),
            dsv41_deepinfer_plans={},
        )
        backend = SimpleNamespace(
            token_to_kv_pool=pool,
            request_window_controller=None,
            forward_metadata=fm,
            page_size=128,
            _dsv4_index_topk=1,
            _dsv41_index_q=lambda *args, **kwargs: (
                torch.zeros((5, 4, 64), dtype=torch.uint8),
                torch.zeros((5, 4, 2, 2), dtype=torch.uint8),
                torch.ones((5, 4)),
            ),
        )
        layer = SimpleNamespace(
            layer_id=3,
            compress_ratio=1,
            indexer=SimpleNamespace(
                uses_candidates=False,
                is_candidate_source=False,
                candidate_block_size=0,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.arange(128, 133),
            seq_lens_cpu=torch.tensor([10, 20]),
            forward_mode=SimpleNamespace(
                is_extend=lambda: True, is_target_verify=lambda: False
            ),
        )
        calls = []

        def select(q, scales, weights, cache, visible, owners, pages, **kwargs):
            calls.append((owners.tolist(), pages.tolist(), kwargs["max_context"]))
            return (visible[:, None] - 1), None

        with (
            patch.object(runtime, "_MAX_QUERY_CHUNK", 2),
            patch.object(runtime, "_PREFILL_PLAN_BYTES", 1),
            patch.object(runtime, "mqa_topk", side_effect=select),
        ):
            result, _ = runtime.index_topk(
                backend, layer, None, None, torch.tensor([7, 8, 9, 18, 19]), batch
            )
        self.assertEqual(result.flatten().tolist(), [7, 8, 9, 18, 19])
        self.assertEqual(fm.dsv41_deepinfer_plans, {})
        self.assertEqual(
            calls,
            [([0, 0], [[1], [1]], 20), ([0, 1], [[1], [2]], 20), ([1], [[2]], 20)],
        )


if __name__ == "__main__":
    unittest.main()
