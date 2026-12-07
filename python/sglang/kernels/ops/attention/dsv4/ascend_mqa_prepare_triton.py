"""Single-launch scale/weight preparation and optional blocked index publication."""

import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.dsv41_npu_index_cache_triton import (
    _copy_index_rows_to_blocked,
)


@triton.jit
def _prepare_mqa_inputs(
    q_scale,
    weights,
    paired_scale,
    scaled_weights,
    combined,
    blocked,
    slots,
    HEADS: tl.constexpr,
    QUERY_SIZE: tl.constexpr,
    Q_STRIDE_0: tl.constexpr,
    Q_STRIDE_1: tl.constexpr,
    Q_STRIDE_2: tl.constexpr,
    Q_STRIDE_3: tl.constexpr,
    W_STRIDE_0: tl.constexpr,
    W_STRIDE_1: tl.constexpr,
    OUT_STRIDE_0: tl.constexpr,
    OUT_STRIDE_1: tl.constexpr,
    WEIGHT_SCALE: tl.constexpr,
    CACHE_UPDATE: tl.constexpr,
    CACHE_SLOTS: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    NATIVE_ROWS: tl.constexpr,
    CACHE_ROWS: tl.constexpr,
    PREP_BLOCK: tl.constexpr,
    COPY_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid * PREP_BLOCK < QUERY_SIZE:
        index = pid * PREP_BLOCK + tl.arange(0, PREP_BLOCK)
        valid = index < QUERY_SIZE
        row, head = index // HEADS, index % HEADS
        base = q_scale + row * Q_STRIDE_0 + head * Q_STRIDE_1
        s0 = tl.load(base, valid, other=0).to(tl.int32)
        s1 = tl.load(base + Q_STRIDE_3, valid, other=0).to(tl.int32)
        s2 = tl.load(base + Q_STRIDE_2, valid, other=0).to(tl.int32)
        s3 = tl.load(base + Q_STRIDE_2 + Q_STRIDE_3, valid, other=0).to(tl.int32)
        tl.store(paired_scale + index * OUT_STRIDE_0, s0 | (s1 << 8), valid)
        tl.store(
            paired_scale + index * OUT_STRIDE_0 + OUT_STRIDE_1,
            s2 | (s3 << 8),
            valid,
        )
        weight = tl.load(
            weights + row * W_STRIDE_0 + head * W_STRIDE_1, valid, other=0.0
        ).to(tl.float32)
        tl.store(scaled_weights + index, weight * WEIGHT_SCALE, valid)
    if CACHE_UPDATE:
        if pid * COPY_BLOCK < CACHE_SLOTS:
            index = pid * COPY_BLOCK + tl.arange(0, COPY_BLOCK)
            valid = index < CACHE_SLOTS
            slot = tl.load(slots + index * SLOT_STRIDE, valid, other=-1).to(tl.int64)
            columns = tl.arange(0, 128)
            _copy_index_rows_to_blocked(
                combined,
                blocked,
                slot[:, None],
                columns[None, :],
                valid[:, None],
                NATIVE_ROWS,
                CACHE_ROWS,
            )


def prepare_mqa_inputs_npu(
    q_scale, weights, weight_scale, scale, scaled_weights, combined, blocked, slots
):
    prep_block, copy_block = 128, 4
    size = weights.numel()
    cache_update = combined is not None
    slot_count = slots.numel() if cache_update else 0
    programs = max(triton.cdiv(size, prep_block), triton.cdiv(slot_count, copy_block))
    if not programs:
        return
    _prepare_mqa_inputs[(programs,)](
        q_scale,
        weights,
        scale,
        scaled_weights,
        combined if cache_update else q_scale,
        blocked if cache_update else q_scale,
        slots if cache_update else q_scale,
        HEADS=weights.shape[1],
        QUERY_SIZE=size,
        Q_STRIDE_0=q_scale.stride(0),
        Q_STRIDE_1=q_scale.stride(1),
        Q_STRIDE_2=q_scale.stride(2),
        Q_STRIDE_3=q_scale.stride(3),
        W_STRIDE_0=weights.stride(0),
        W_STRIDE_1=weights.stride(1),
        OUT_STRIDE_0=scale.stride(0),
        OUT_STRIDE_1=scale.stride(1),
        WEIGHT_SCALE=weight_scale,
        CACHE_UPDATE=cache_update,
        CACHE_SLOTS=slot_count,
        SLOT_STRIDE=slots.stride(0) if cache_update else 1,
        NATIVE_ROWS=combined.shape[1] if cache_update else 64,
        CACHE_ROWS=combined.numel() // 68 if cache_update else 0,
        PREP_BLOCK=prep_block,
        COPY_BLOCK=copy_block,
        num_warps=4,
    )
