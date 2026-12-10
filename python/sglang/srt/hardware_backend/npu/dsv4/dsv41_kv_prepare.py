"""Runtime adapters for the existing Ascend fused KV transform kernels.

The caller gates these helpers to arch35 decode/verify. They cover the V4.1
512-wide FP4 compressed pool and the 128-wide packed Index-K pool; other
layouts retain the ordinary compressor/indexer path.
"""

import logging
from functools import lru_cache
from typing import NamedTuple

import torch

from .dsv4_kv_layout import NPUDSV4KVLayout

logger = logging.getLogger(__name__)


def _nd_weight(weight):
    if not weight.is_contiguous():
        return False
    if weight.device.type == "npu":
        import torch_npu

        return torch_npu.get_npu_format(weight) == 2
    return True


@lru_cache(maxsize=None)
def _report_selected(layer_id, ratio):
    logger.info(
        "DSV41 layer %s ratio %s: fused compressed KV and BF16 Index-K preparation selected",
        layer_id,
        ratio,
    )


@lru_cache(maxsize=None)
def _report_fallback(layer_id, reason):
    logger.warning("DSV41 layer %s: fused KV preparation fallback: %s", layer_id, reason)


class FusedIndexKInputs(NamedTuple):
    positions: torch.Tensor
    slots: torch.Tensor
    cossin: torch.Tensor
    cache: torch.Tensor
    page_size: int


@lru_cache(maxsize=None)
def _compressed_transform(eps, page_size, position_dtype):
    from .flashmla_kv_ops.asc.fused_transform import (
        fused_norm_rope_cast_store_kvcache_tl,
    )
    from .flashmla_kv_ops.cache_common import V41_FP4_FORMAT

    return fused_norm_rope_cast_store_kvcache_tl(
        1,
        512,
        do_norm=True,
        norm_eps=eps,
        do_rope=True,
        rotary_dim=64,
        rope_offset=448,
        positions_dtype=position_dtype,
        is_neox=False,
        conjugate=False,
        cast_fmt="e2m1",
        num_per_channels=16,
        round_sf=False,
        sf_format="e4m3",
        return_bf16=True,
        bf16_stage="norm",
        return_quant=False,
        cache_layout=V41_FP4_FORMAT,
        block_size=page_size,
        # Match the existing compressed-KV RoPE's BF16 coefficients. Index-K
        # below uses the original FP32 coefficients.
        round_rope_coefficients=True,
    )


@lru_cache(maxsize=None)
def _index_transform(eps, page_size, position_dtype):
    from .flashmla_kv_ops.asc.fused_transform import (
        fused_norm_rope_cast_store_kvcache_tl,
    )
    from .flashmla_kv_ops.cache_common import FP4_INDEX_KV_FORMAT

    return fused_norm_rope_cast_store_kvcache_tl(
        1,
        128,
        do_norm=True,
        norm_eps=eps,
        do_rope=True,
        rotary_dim=64,
        rope_offset=64,
        positions_dtype=position_dtype,
        is_neox=False,
        conjugate=False,
        cast_fmt="e2m1",
        num_per_channels=32,
        round_sf=True,
        sf_format="ue8m0",
        return_bf16=False,
        bf16_stage="",
        return_quant=False,
        cache_layout=FP4_INDEX_KV_FORMAT,
        block_size=page_size,
    )


def try_prepare_compressed_kv(layer, values, positions, slots, pool):
    """Normalize once, return the unroped latent, and write compressed KV.

    Returns None before any device write for an unsupported geometry/layout.
    The returned Index-K inputs refer to replay-updated metadata tensors,
    never to cached copies of their values.
    """
    indexer = layer.indexer
    table = getattr(layer, "_v41f_cos_sin", None)
    item = pool.layer_mapping[layer.layer_id]
    compress_pool = item.compress_kv_pool
    if (
        indexer is None
        or not indexer.owns_k
        or compress_pool is None
        or compress_pool.layout is not NPUDSV4KVLayout.V41_CMP_FP4
        or not pool.has_mqa_index_cache(layer.compress_ratio)
        or values.dtype != torch.bfloat16
        or values.ndim != 2
        or values.shape[1] != 512
        or not values.is_contiguous()
        or table is None
        or table.dtype != torch.float32
        or table.ndim != 2
        or table.shape[1] != 64
        or table.stride(1) != 1
        or positions is None
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.shape != (values.shape[0],)
        or not positions.is_contiguous()
        or slots is None
        or slots.dtype != torch.int32
        or slots.shape != (values.shape[0],)
        or not slots.is_contiguous()
        or layer.compressor.norm.weight.shape != (512,)
        or layer.compressor.norm.weight.dtype != torch.bfloat16
        or not layer.compressor.norm.weight.is_contiguous()
        or indexer.wk.weight.shape != (128, 512)
        or indexer.wk.weight.dtype != torch.bfloat16
        or not _nd_weight(indexer.wk.weight)
        or indexer.k_norm.weight.shape != (128,)
        or indexer.k_norm.weight.dtype != torch.bfloat16
        or not indexer.k_norm.weight.is_contiguous()
    ):
        _report_fallback(
            layer.layer_id,
            "requires V41 FP4 compressed/packed Index-K caches, BF16 ND weights, "
            "512-wide contiguous latents, FP32 RoPE table, and int32 slots",
        )
        return None
    cache = pool.get_compress_buffer(layer.layer_id, False)
    index_cache = pool.get_mqa_index_cache(layer.layer_id)
    page_size = pool.get_index_k_page_size(layer.compress_ratio)
    if (
        cache.dtype != torch.uint8
        or cache.ndim != 4
        or cache.shape[2:] != (1, 288)
        or not cache.is_contiguous()
        or index_cache is None
        or index_cache.dtype != torch.uint8
        or index_cache.ndim != 2
        or index_cache.shape[1] != page_size * 68
        or not index_cache.is_contiguous()
        or any(
            t.device != values.device
            for t in (
                positions,
                slots,
                table,
                cache,
                index_cache,
                layer.compressor.norm.weight,
                indexer.wk.weight,
                indexer.k_norm.weight,
            )
        )
    ):
        _report_fallback(layer.layer_id, "cache shape, contiguity or device mismatch")
        return None
    latent = torch.empty_like(values)
    _report_selected(layer.layer_id, layer.compress_ratio)
    if values.shape[0]:
        transform = _compressed_transform(
            layer.compressor.norm.eps,
            cache.shape[1],
            str(positions.dtype).split(".")[-1],
        )
        transform(
            x=values,
            weight=layer.compressor.norm.weight,
            positions=positions,
            cossin=table,
            sin=None,
            out_bf16=latent,
            out_quant=None,
            out_sf=None,
            kv_cache=cache[:, :, 0, :],
            slot_mapping=slots,
        )
    return latent, FusedIndexKInputs(positions, slots, table, index_cache, page_size)


def store_prepared_index_k(indexer, latent, inputs):
    """BF16 GEMM followed by fused norm/RoPE/FP4 packed-page store."""
    if not latent.shape[0]:
        return
    import deep_gemm

    keys = latent.new_empty((latent.shape[0], 128))
    deep_gemm.bf16_gemm_nt(latent, indexer.wk.weight, keys)
    transform = _index_transform(
        indexer.k_norm.eps,
        inputs.page_size,
        str(inputs.positions.dtype).split(".")[-1],
    )
    transform(
        x=keys,
        weight=indexer.k_norm.weight,
        positions=inputs.positions,
        cossin=inputs.cossin,
        sin=None,
        out_bf16=None,
        out_quant=None,
        out_sf=None,
        kv_cache=inputs.cache.view(-1, inputs.page_size, 68),
        slot_mapping=inputs.slots,
    )


def try_project_c1(compressor, x):
    """Use the BF16 DeepGEMM contract for the unquantized C1 projection."""
    weight = compressor.wkv.weight
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.ndim != 2
        or weight.shape != (512, x.shape[-1])
        or x.stride(-1) != 1
        or not _nd_weight(weight)
        or getattr(compressor.wkv, "bias", None) is not None
    ):
        return None
    output = x.new_empty((x.shape[0], 512))
    if x.shape[0]:
        import deep_gemm

        deep_gemm.bf16_gemm_nt(x, weight, output)
    return output
