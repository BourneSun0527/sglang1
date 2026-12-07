"""Single-launch candidate reductions and logical index restoration for Ascend."""

import torch
import triton
import triton.language as tl


@triton.jit
def _lengths(
    BLOCKS,
    VISIBLE,
    OUT,
    COUNT: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    VISIBLE_STRIDE: tl.constexpr,
    SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, TILE)
    block = tl.load(BLOCKS + row * ROW_STRIDE + col * COL_STRIDE, col < COUNT, -1)
    end = tl.load(VISIBLE + row * VISIBLE_STRIDE)
    length = tl.minimum(tl.maximum(end - block * SIZE, 0), SIZE)
    length = tl.where((col < COUNT) & (block >= 0), length, 0)
    tl.store(OUT + row, tl.sum(length.to(tl.int32), axis=0))


def candidate_lengths(blocks, visible, block_size):
    rows, count = blocks.shape
    output = torch.empty(rows, dtype=torch.int32, device=blocks.device)
    if rows:
        _lengths[(rows,)](
            blocks,
            visible,
            output,
            count,
            blocks.stride(0),
            blocks.stride(1),
            visible.stride(0),
            block_size,
            triton.next_power_of_2(max(count, 1)),
            num_warps=1,
        )
    return output


@triton.jit
def _restore(
    INDICES,
    BLOCKS,
    VISIBLE,
    OUT,
    TOPK: tl.constexpr,
    CANDIDATES: tl.constexpr,
    INDEX_ROW_STRIDE: tl.constexpr,
    INDEX_COL_STRIDE: tl.constexpr,
    BLOCK_ROW_STRIDE: tl.constexpr,
    BLOCK_COL_STRIDE: tl.constexpr,
    VISIBLE_STRIDE: tl.constexpr,
    SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    index = tl.load(
        INDICES + row * INDEX_ROW_STRIDE + col * INDEX_COL_STRIDE, col < TOPK, -1
    )
    candidate = tl.maximum(index, 0) // SIZE
    valid = (col < TOPK) & (index >= 0) & (candidate < CANDIDATES)
    block = tl.load(
        BLOCKS + row * BLOCK_ROW_STRIDE + candidate * BLOCK_COL_STRIDE, valid, -1
    )
    logical = block * SIZE + tl.maximum(index, 0) % SIZE
    end = tl.load(VISIBLE + row * VISIBLE_STRIDE)
    valid = valid & (block >= 0) & (logical < end)
    tl.store(OUT + row * TOPK + col, tl.where(valid, logical, -1), col < TOPK)


def restore_candidate_indices(indices, blocks, visible, block_size):
    rows, topk = indices.shape
    output = torch.empty((rows, topk), dtype=torch.int32, device=indices.device)
    if rows and topk:
        _restore[(rows, triton.cdiv(topk, 256))](
            indices,
            blocks,
            visible,
            output,
            topk,
            blocks.shape[1],
            indices.stride(0),
            indices.stride(1),
            blocks.stride(0),
            blocks.stride(1),
            visible.stride(0),
            block_size,
            256,
            num_warps=1,
        )
    return output


@triton.jit
def _scores_and_bounds(
    SCORES,
    VISIBLE,
    OUT,
    VALID_BLOCKS,
    COLS: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    VISIBLE_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    BLOCKS: tl.constexpr,
    SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    blocks = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = blocks[:, None] * SIZE + tl.arange(0, SIZE)[None, :]
    end = tl.load(VISIBLE + row * VISIBLE_STRIDE)
    x = tl.load(
        SCORES + row * ROW_STRIDE + col * COL_STRIDE,
        (col < COLS) & (col < end),
        -float("inf"),
    )
    maximum = tl.max(x.to(tl.float32), axis=1)
    tl.store(OUT + row * OUT_STRIDE + blocks, maximum, blocks < BLOCKS)
    if tl.program_id(1) == 0:
        tl.store(VALID_BLOCKS + row, tl.cdiv(end, SIZE))


def candidate_scores(scores, visible, block_size):
    from deep_select.interface import get_stride_requirement

    rows, cols = scores.shape
    blocks = triton.cdiv(cols, block_size)
    alignment = get_stride_requirement()[0] // scores.element_size()
    stride = triton.cdiv(blocks, alignment) * alignment
    output = torch.empty_strided(
        (rows, blocks), (stride, 1), dtype=scores.dtype, device=scores.device
    )
    valid_blocks = torch.empty(rows, dtype=torch.int32, device=scores.device)
    if rows:
        _scores_and_bounds[(rows, max(1, triton.cdiv(blocks, 64)))](
            scores,
            visible,
            output,
            valid_blocks,
            cols,
            scores.stride(0),
            scores.stride(1),
            visible.stride(0),
            stride,
            blocks,
            block_size,
            64,
            num_warps=1,
        )
    return output, valid_blocks
