"""Prepare Ascend MQA query scales/weights and publish new blocked index rows."""

from typing import Optional

import torch


def prepare_mqa_inputs(
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    weight_scale: float,
    *,
    dense: bool,
    combined: Optional[torch.Tensor] = None,
    blocked: Optional[torch.Tensor] = None,
    slots: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare query operands and optional cache updates in one NPU launch.

    Q scales are E8M0 bytes ``[T,H,2,2]``. The returned paired int16 scales
    have shape ``[T*H,2]``: column-major for dense MQA, row-major for sparse
    MQA. Head weights are scaled in FP32 then rounded once to BF16. Query
    scales, weights and the compressed-slot vector may have arbitrary strides.

    Supply all three cache arguments on the first query chunk to publish every
    new compressed row before MQA reads it. Cache updates need not have the
    same row count as the query chunk. Subsequent chunks omit them. Cache byte
    formats match ``copy_dsv41_index_to_blocked``; padding slots are skipped.
    """
    return _prepare_mqa_inputs_op(
        q_scale, weights, weight_scale, dense, combined, blocked, slots
    )


@torch.library.custom_op("sglang::prepare_ascend_mqa_inputs", mutates_args=("blocked",))
def _prepare_mqa_inputs_op(
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    weight_scale: float,
    dense: bool,
    combined: Optional[torch.Tensor],
    blocked: Optional[torch.Tensor],
    slots: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        q_scale.dtype != torch.uint8
        or q_scale.ndim != 4
        or q_scale.shape[2:] != (2, 2)
        or q_scale.shape[1] <= 0
    ):
        raise ValueError("MQA Q scales require uint8 [T,H,2,2] with H>0")
    rows, heads = q_scale.shape[:2]
    if weights.shape != (rows, heads) or weights.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("MQA head weights require BF16/FP32 [T,H]")
    if weights.device != q_scale.device:
        raise ValueError("MQA scales and weights must share a device")
    cache_update = combined is not None or blocked is not None or slots is not None
    if cache_update:
        if combined is None or blocked is None or slots is None:
            raise ValueError("combined, blocked and slots must be supplied together")
        for name, tensor in (("combined", combined), ("blocked", blocked)):
            if (
                tensor.dtype != torch.uint8
                or tensor.ndim != 4
                or tensor.shape[2:] != (1, 68)
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"{name} requires contiguous uint8 [pages,rows,1,68]")
        if combined.shape[1] not in (64, 128) or blocked.shape[1] != 64:
            raise ValueError("native cache pages require 64/128 rows; blocked pages 64")
        if combined.numel() > blocked.numel():
            raise ValueError("blocked cache cannot hold all native slots")
        if slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64):
            raise ValueError("compressed-token slots require an int32/int64 vector")
        if any(t.device != q_scale.device for t in (combined, blocked, slots)):
            raise ValueError("MQA query and cache operands must share a device")

    size = rows * heads
    scale = torch.empty_strided(
        (size, 2),
        (1, size) if dense else (2, 1),
        dtype=torch.int16,
        device=q_scale.device,
    )
    scaled_weights = torch.empty(
        (rows, heads), dtype=torch.bfloat16, device=weights.device
    )
    if q_scale.device.type == "cpu":
        if size:
            scale.copy_(q_scale.contiguous().view(torch.int16).reshape(size, 2))
        scaled_weights.copy_((weights.float() * weight_scale).to(torch.bfloat16))
        if cache_update:
            from sglang.kernels.ops.kvcache.dsv41_npu_index_cache import (
                copy_dsv41_index_to_blocked,
            )

            copy_dsv41_index_to_blocked(combined, blocked, slots)
        return scale, scaled_weights
    if q_scale.device.type not in ("npu", "privateuseone"):
        raise ValueError("MQA preparation supports Ascend NPU and CPU")
    from .ascend_mqa_prepare_triton import prepare_mqa_inputs_npu

    prepare_mqa_inputs_npu(
        q_scale, weights, weight_scale, scale, scaled_weights, combined, blocked, slots
    )
    return scale, scaled_weights


@_prepare_mqa_inputs_op.register_fake
def _prepare_mqa_inputs_fake(
    q_scale, weights, weight_scale, dense, combined, blocked, slots
):
    rows, heads = weights.shape
    size = rows * heads
    return (
        torch.empty_strided(
            (size, 2),
            (1, size) if dense else (2, 1),
            dtype=torch.int16,
            device=q_scale.device,
        ),
        weights.new_empty((rows, heads), dtype=torch.bfloat16),
    )
