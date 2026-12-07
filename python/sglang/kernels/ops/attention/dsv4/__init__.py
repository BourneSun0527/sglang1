"""DeepSeek-V4 attention kernels, loaded independently for CUDA and Ascend."""

from importlib import import_module

# NPU adapters must not import the CUDA JIT/Triton implementations eagerly.
_EXPORTS = {
    "fused_store_cache": "attn",
    "get_paged_mqa_logits_metadata": "attn",
    "CompressorDecodePlan": "compress",
    "CompressorPrefillPlan": "compress",
    "compress_forward": "compress",
    "compress_norm_rope_store": "compress",
    "fused_k_norm_rope_flashmla": "norm_rope",
    "fused_norm_rope_inplace": "norm_rope",
    "fused_q_indexer_rope_hadamard_fp4_quant": "norm_rope",
    "fused_q_indexer_rope_hadamard_quant": "norm_rope",
    "fused_q_norm_rope": "norm_rope",
    "fused_rope_inplace": "norm_rope",
    "plan_topk_v2": "topk",
    "topk_transform_kpool_ragged_v2": "topk",
    "topk_transform_kpool_v2": "topk",
    "topk_transform_paged": "topk",
    "topk_transform_paged_v2": "topk",
    "topk_transform_ragged_v2": "topk",
    "make_name": "utils",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value
