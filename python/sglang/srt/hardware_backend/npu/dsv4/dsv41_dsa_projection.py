"""Split Q and SWA projections for the 950DT DSA decode path."""

from functools import lru_cache
from typing import NamedTuple

import torch


class PreparedIndexQ(NamedTuple):
    packed: torch.Tensor
    scales: torch.Tensor
    weights: torch.Tensor

    def first_rows(self, rows):
        return PreparedIndexQ(*(t[:rows] for t in self))


@lru_cache(maxsize=None)
def _kv_stream(device):
    return torch.npu.Stream(device=device)


@lru_cache(maxsize=None)
def _transform(heads, width, rotary_dim, eps, store, block_size, positions_dtype):
    from .flashmla_kv_ops.asc.fused_transform import (
        fused_norm_rope_cast_store_kvcache_tl,
    )
    from .flashmla_kv_ops.cache_common import V41_FORMAT

    return fused_norm_rope_cast_store_kvcache_tl(
        heads,
        width,
        do_norm=store,
        norm_eps=eps,
        do_rope=True,
        rotary_dim=rotary_dim,
        rope_offset=width - rotary_dim,
        positions_dtype=positions_dtype,
        is_neox=False,
        conjugate=False,
        cast_fmt="e4m3" if store else "e2m1",
        num_per_channels=32,
        round_sf=True,
        sf_format="ue8m0",
        return_bf16=False,
        bf16_stage="transform",
        return_quant=not store,
        cache_layout=V41_FORMAT if store else None,
        block_size=block_size,
    )


def split_dsa_projection(layer, x, x_mx, positions, slots, cache):
    import deep_gemm
    from tile_kernels.quant import norm_forward_and_per_token_cast

    indexer = layer.indexer
    rows, heads, width = x.size(0), indexer.n_heads, indexer.index_head_dim
    weights = x.new_empty((rows, heads))
    deep_gemm.bf16_gemm_nt(x, layer._dsa_head_weight, weights)
    qkv = x.new_empty((rows, layer.q_lora_rank + layer.head_dim))
    deep_gemm.fp8_gemm_nt(x_mx, layer._v41f_qkv_w, qkv, recipe=(1, 1, 32))
    qa, kv = qkv.split((layer.q_lora_rank, layer.head_dim), dim=-1)
    table = layer._v41f_cos_sin
    rotary_dim = table.shape[1]
    pos_type = "int32" if positions.dtype == torch.int32 else "int64"

    # SWA consumes only the KV slice. Q normalization and Wq-b read the other
    # slice on the capture stream. Join before attention can read the KV slot.
    current = torch.npu.current_stream()
    side = _kv_stream(x.device)
    side.wait_stream(current)
    with torch.npu.stream(side):
        store = _transform(
            1,
            layer.head_dim,
            rotary_dim,
            layer.kv_norm.variance_epsilon,
            True,
            cache.shape[1],
            pos_type,
        )
        store(
            kv,
            layer.kv_norm.weight,
            positions,
            table,
            None,
            None,
            None,
            None,
            cache[:, :, 0, :],
            slots,
        )

    # The deployed fused QKV operator uses a factor of two before its MXFP8
    # cast. Keep that convention when feeding its prepacked Wq-b weights.
    activation, _, _, _ = norm_forward_and_per_token_cast(
        qa,
        layer.q_norm.weight,
        layer.q_norm.variance_epsilon,
        out_scale=2.0,
        with_out_bf16=False,
        with_rstd=False,
        fmt="e4m3",
        num_per_channels=32,
        round_sf=True,
        use_packed_ue8m0=True,
        use_tma_aligned_col_major_sf=True,
    )
    q_width = layer.n_local_heads * layer.head_dim
    qb = x.new_empty((rows, q_width + heads * width))
    deep_gemm.fp8_gemm_nt(activation, layer._v41f_qb_w, qb, recipe=(1, 1, 32))
    current.wait_stream(side)

    attn_q, index_q = qb.split((q_width, heads * width), dim=-1)
    packed = x.new_empty((rows, heads, width // 2), dtype=torch.uint8)
    scales = x.new_empty((rows, heads, width // 32), dtype=torch.uint8)
    pack = _transform(heads, width, indexer.rope_head_dim, 0.0, False, 1, pos_type)
    pack(
        index_q.view(rows, heads, width),
        None,
        positions,
        table,
        None,
        None,
        packed.view(torch.int8),
        scales,
        None,
        None,
    )
    q = attn_q.contiguous().view(rows, layer.n_local_heads, layer.head_dim)
    return q, PreparedIndexQ(packed, scales.view(rows, heads, 2, 2), weights)
