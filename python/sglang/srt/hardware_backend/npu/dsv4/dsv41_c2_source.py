"""Load-time C2 weight packing and per-forward source projection ownership."""

import logging
from functools import lru_cache
from typing import NamedTuple

import torch

from sglang.kernels.ops.gemm.npu_deep_gemm import npu_bf16_gemm
from sglang.srt.hardware_backend.npu.dsv4.dsv41_kv_prepare import _nd_weight

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def report_source_dispatch(layer_id: int, selected: bool, reason: str = "") -> None:
    """Report each dispatch outcome once per layer and host-side reason."""
    if selected:
        logger.info("DSV41 layer %s: packed C2 source selected", layer_id)
    else:
        logger.warning(
            "DSV41 layer %s: packed C2 source fallback: %s", layer_id, reason
        )


class PackedSource(NamedTuple):
    """One FP32 GEMM result. Keep the leading dimension when slicing TH rows."""

    packed: torch.Tensor

    @property
    def head_weights(self):
        return self.packed[:, 1024:]

    def first_rows(self, rows: int) -> "PackedSource":
        return PackedSource(self.packed[:rows])


def invalidate_packed_source_weights(layer) -> None:
    """Disable new dispatches but retain storage referenced by captured graphs."""
    layer._dsv41_c2_ready = False


def prepare_packed_source_weights(layer) -> bool:
    """Pack Gate, KV and the split-DSA pre-scaled head weights once per load."""
    invalidate_packed_source_weights(layer)
    compressor = layer.compressor
    heads = getattr(layer, "_dsa_head_weight", None)
    if (
        layer.compress_ratio != 2
        or compressor is None
        or compressor.use_fused_gate
        or layer.indexer is None
        or not layer.indexer.owns_k
        or heads is None
        or heads.shape != (32, 5120)
        or getattr(compressor.wgate, "bias", None) is not None
        or getattr(compressor.wkv, "bias", None) is not None
    ):
        return False
    gate, kv = compressor.wgate.weight, compressor.wkv.weight
    if gate.shape != (512, 5120) or kv.shape != gate.shape:
        return False
    weights = (gate, kv, heads)
    if any(
        w.dtype != torch.bfloat16 or w.device != heads.device or not _nd_weight(w)
        for w in weights
    ):
        return False
    packed = getattr(layer, "_dsv41_c2_weight", None)
    if packed is None or packed.device != heads.device:
        packed = heads.new_empty((1056, 5120))
        layer._dsv41_c2_weight = packed
    # Captured GEMMs hold the original pointer across same-layout reloads.
    # Fill all three planes before making the projection eligible again.
    for dst, src in zip(packed.split([512, 512, 32]), weights):
        dst.copy_(src.detach())
    layer._dsv41_c2_ready = True
    return True


def project_packed_source(layer, x) -> PackedSource | None:
    weight = getattr(layer, "_dsv41_c2_weight", None)
    if (
        not getattr(layer, "_dsv41_c2_ready", False)
        or weight is None
        or x.ndim != 2
        or not x.shape[0]
        or x.shape[1] != 5120
        or x.dtype != torch.bfloat16
        or x.device != weight.device
        or not x.is_contiguous()
    ):
        return None
    return PackedSource(npu_bf16_gemm(x, weight))


def supports_source_state(x, fm, state_pool) -> bool:
    """Check row geometry using only host-known sizes, before any state writes.

    x can be the input or the projection. Both have the same TH token axis.
    Live bank IDs, starts and used lengths share CompressorV2's device contract.
    """
    if (
        getattr(state_pool, "online", False)
        or getattr(state_pool, "page_size", 2) <= 1
        or getattr(state_pool, "ratio", 2) != 2
    ):
        return False
    state = getattr(state_pool, "state_cache_3d", None)
    used = getattr(fm, "seqused", None)
    width = getattr(fm, "dsv4_max_input_capacity", None)
    if (
        state is None
        or state.ndim != 3
        or state.shape[2] != 1024
        or state.dtype != torch.float32
        or state.device != x.device
        or state.stride(1) != 1024
        or state.stride(2) != 1
        or state.stride(0) < state.shape[1] * 1024
        or not isinstance(width, int)
        or not 1 <= width < state.shape[1] <= 1024
        or used is None
        or used.ndim != 1
        or not 1 <= used.numel() <= state.shape[0]
        or x.ndim != 2
        or not x.shape[0]
    ):
        return False
    batch, tokens = used.numel(), x.shape[0]
    capacity = min(tokens, tokens // 2 + batch)
    for name, rows, dtype in (
        ("seqused", batch, torch.int32),
        ("start_pos", batch, torch.int32),
        ("actual_seq_lengths_q_pa", batch + 1, torch.int32),
        ("dsv4_cycle_state_block_table", batch, torch.int32),
        ("positions_cmp_padding_c2", capacity, torch.int64),
        ("c2_loc", capacity, torch.int32),
    ):
        tensor = getattr(fm, name, None)
        if (
            tensor is None
            or tensor.shape != (rows,)
            or tensor.dtype != dtype
            or tensor.device != x.device
            or not tensor.is_contiguous()
        ):
            return False
    return True


def compress_packed_source(projection, fm, state_pool) -> torch.Tensor | None:
    """Return compact BF16 pre-norm latents, or None before touching state."""
    packed = projection.packed
    if (
        packed.dtype != torch.float32
        or packed.ndim != 2
        or packed.shape[1] != 1056
        or not packed.is_contiguous()
        or not supports_source_state(packed, fm, state_pool)
    ):
        return None
    from sglang.kernels.ops.attention.npu_c2_compress import npu_c2_compress

    return npu_c2_compress(
        packed,
        state_pool.state_cache_3d,
        fm.dsv4_cycle_state_block_table,
        fm.actual_seq_lengths_q_pa,
        fm.seqused,
        fm.start_pos,
        fm.dsv4_max_input_capacity,
        fm.positions_cmp_padding_c2.numel(),
    )
