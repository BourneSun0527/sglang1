"""Ratio-2 pooling of FP32 projections into a cycle-addressed state cache."""

import torch


def _compress_cpu(kv, score, state, blocks, cu, used, starts, out):
    """CPU implementation of the same cycle-bank contract as the NPU kernels."""
    capacity, dim = state.shape[1], kv.shape[1]
    output_offset = 0
    for req, block in enumerate(blocks.tolist()):
        if block == 0:
            continue
        start, count, offset = starts[req].item(), used[req].item(), cu[req].item()
        history = start % 2
        values, scores = kv[offset : offset + count], score[offset : offset + count]
        if history:
            previous = state[block, (start - 1) % capacity]
            values = torch.cat((previous[:dim].unsqueeze(0), values))
            scores = torch.cat((previous[dim:].unsqueeze(0), scores))
        complete = (history + count) // 2
        if complete:
            values = values[: 2 * complete].reshape(complete, 2, dim)
            scores = scores[: 2 * complete].reshape(complete, 2, dim)
            out[output_offset : output_offset + complete] = (
                scores.softmax(1) * values
            ).sum(1)
            output_offset += complete
        # Pool before writing so a query longer than the ring retains its
        # predecessor. Only the final capacity rows have unique ring slots.
        begin = max(0, count - capacity)
        positions = torch.arange(start + begin, start + count) % capacity
        state[block, positions, :dim] = kv[offset + begin : offset + count]
        state[block, positions, dim:] = score[offset + begin : offset + count]
    return out


@torch.library.custom_op("sglang::compress_c2_projected", mutates_args=("state_cache",))
def compress_c2_projected(
    kv: torch.Tensor,
    score: torch.Tensor,
    state_cache: torch.Tensor,
    state_block_table: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seqused: torch.Tensor,
    start_pos: torch.Tensor,
) -> torch.Tensor:
    """Pool complete pairs and update FP32 ``[banks,ring,KV|score]`` history.

    Supports D=512, strided FP32 projection rows and BF16 output. Only bank
    axis 0 may be strided in the state. The caller supplies unique nonzero
    live bank IDs; bank 0 is reserved for graph padding and remains untouched.
    Metadata uses int32 tensors on the projection device. Completed outputs
    are packed in request order; all unused output rows are zero.
    """
    if kv.ndim != 2 or kv.shape[1] != 512 or score.shape != kv.shape:
        raise ValueError("C2 projections require matching [T,512] shapes")
    if kv.dtype != torch.float32 or score.dtype != torch.float32:
        raise TypeError("C2 projections must retain FP32 accumulation")
    if any(t.stride(-1) != 1 or t.stride(0) < 512 for t in (kv, score)):
        raise ValueError("C2 projections require unit feature stride")
    if (
        state_cache.ndim != 3
        or state_cache.shape[0] < 1
        or state_cache.shape[1] < 2
        or state_cache.shape[2] != 1024
        or state_cache.dtype != torch.float32
        or state_cache.stride(2) != 1
        or state_cache.stride(1) != 1024
        or state_cache.stride(0) < state_cache.shape[1] * 1024
    ):
        raise ValueError("C2 state requires FP32 [banks,ring>=2,1024]")
    batch = state_block_table.numel()
    for tensor, size in (
        (state_block_table, batch),
        (cu_seqlens, batch + 1),
        (seqused, batch),
        (start_pos, batch),
    ):
        if (
            tensor.shape != (size,)
            or tensor.dtype != torch.int32
            or not tensor.is_contiguous()
        ):
            raise ValueError("C2 metadata requires contiguous int32 vectors")
    tensors = (score, state_cache, state_block_table, cu_seqlens, seqused, start_pos)
    if any(t.device != kv.device for t in tensors):
        raise ValueError("C2 projections, state and metadata must share a device")
    shape = (min(kv.shape[0], kv.shape[0] // 2 + batch), 512)
    if kv.device.type == "cpu":
        out = kv.new_zeros(shape, dtype=torch.bfloat16)
        if not kv.shape[0] or not batch:
            return out
        return _compress_cpu(
            kv,
            score,
            state_cache,
            state_block_table,
            cu_seqlens,
            seqused,
            start_pos,
            out,
        )
    if kv.device.type not in ("npu", "privateuseone"):
        raise ValueError("C2 projected compression supports Ascend NPU and CPU")
    if not kv.shape[0] or not batch:
        return kv.new_zeros(shape, dtype=torch.bfloat16)
    # _pool_c2 writes every row, including zero-valued graph padding.
    out = kv.new_empty(shape, dtype=torch.bfloat16)
    from sglang.kernels.ops.attention.dsv4.ascend_c2_compressor_triton import (
        compress_c2_projected_npu,
    )

    compress_c2_projected_npu(
        kv, score, state_cache, state_block_table, cu_seqlens, seqused, start_pos, out
    )
    return out


@compress_c2_projected.register_fake
def _compress_c2_projected_fake(
    kv, score, state_cache, state_block_table, cu_seqlens, seqused, start_pos
):
    return kv.new_empty(
        (min(kv.shape[0], kv.shape[0] // 2 + state_block_table.numel()), 512),
        dtype=torch.bfloat16,
    )
