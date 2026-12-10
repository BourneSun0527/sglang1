# SPDX-License-Identifier: Apache-2.0
"""Block maximum for C1 dense scores.

The BF16 group reduction follows DeepInfer's Ascend candidate_blocks.py.
"""

import tilelang
import torch
from tile_kernels import get_num_vec_cores
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


@tilelang.jit(
    target="ascend",
    pass_configs={tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True},
)
def _candidate_block_max(block_size: int, candidate_topk: int):
    rows = T.dynamic("rows")
    width = T.dynamic("width")
    logit_stride = T.dynamic("logit_stride")
    block_cols = T.dynamic("block_cols")
    score_stride = T.dynamic("score_stride")
    cores = get_num_vec_cores()
    block_bits = block_size.bit_length() - 1
    tokens_per_tile = 16384
    blocks_per_tile = tokens_per_tile // block_size
    tiles_per_row = T.ceildiv(width, tokens_per_tile)
    stages = 4

    @T.prim_func
    def reduce(
        logits: T.StridedTensor((rows, width), (logit_stride, 1), T.bfloat16),
        lengths: T.Tensor((rows,), T.int32),
        scores: T.StridedTensor((rows, block_cols), (score_stride, 1), T.bfloat16),
        counts: T.Tensor((rows,), T.int32),
        selected_counts: T.Tensor((rows,), T.int32),
    ) -> None:
        with T.Kernel(cores) as core:
            logits_ub = T.alloc_shared((tokens_per_tile,), T.bfloat16)
            maxima_ub = T.alloc_shared((blocks_per_tile,), T.float32)
            scores_ub = T.alloc_shared((blocks_per_tile,), T.bfloat16)
            lengths_ub = T.alloc_shared((64,), T.int32)
            counts_ub = T.alloc_shared((64,), T.int32)
            selected_counts_ub = T.alloc_shared((64,), T.int32)
            T.annotate_buffer_versions(
                {
                    logits_ub: stages,
                    maxima_ub: 1,
                    scores_ub: stages,
                    lengths_ub: 1,
                    counts_ub: 1,
                    selected_counts_ub: 1,
                }
            )
            # Publish both counts in this launch. DeepSelect must search ALL
            # live blocks; only the consumer's count is clipped to candidate_topk.
            # Contiguous 64-row tiles avoid competing sub-word GM stores.
            for batch in T.serial(T.ceildiv(rows, cores * 64)):
                row_base = (batch * cores + core) * 64
                if row_base < rows:
                    live_rows = T.min(64, rows - row_base)
                    T.copy(
                        lengths[row_base : row_base + live_rows], lengths_ub[:live_rows]
                    )
                    with T.SimdVF():
                        full = S.pset(32)
                        values = T.reinterpret("uint32x64", S.vld(lengths_ub[0]))
                        blocks = S.vshrs(
                            S.vadds(values, T.uint32(block_size - 1), full),
                            block_bits,
                            full,
                        )
                        block_counts = T.reinterpret("int32x64", blocks)
                        S.vsts(counts_ub[0], block_counts, full)
                        S.vsts(
                            selected_counts_ub[0],
                            S.vmins(block_counts, candidate_topk, full),
                            full,
                        )
                    T.copy(
                        counts_ub[:live_rows], counts[row_base : row_base + live_rows]
                    )
                    T.copy(
                        selected_counts_ub[:live_rows],
                        selected_counts[row_base : row_base + live_rows],
                    )
            for task in T.Persistent(
                [rows * tiles_per_row], cores, core, group_size=1, num_stages=stages
            ):
                row = task // tiles_per_row
                token_start = task % tiles_per_row * tokens_per_tile
                length = T.alloc_var(T.int32, lengths[row])
                if token_start < length:
                    block_start = token_start // block_size
                    token_count = T.min(tokens_per_tile, length - token_start)
                    blocks = T.ceildiv(token_count, block_size)
                    last = T.ceildiv(length, block_size) - block_start - 1
                    T.copy(
                        logits[row, token_start : token_start + token_count],
                        logits_ub[:token_count],
                    )
                    with T.SimdVF():
                        full = S.pset(32)
                        bf16_full = S.pset(16)
                        group_mask = S.pset(32, "PAT_VL8")
                        for group in T.serial(T.ceildiv(blocks, 8)):
                            if block_size == 16:
                                packed = S.vld(logits_ub[group * 128])
                                even = S.vcvt(packed, T.float32, bf16_full, part=0)
                                odd = S.vcvt(packed, T.float32, bf16_full, part=1)
                                values = S.vmax(even, odd, full)
                            else:
                                packed = S.vld(logits_ub[group * 64], dist="UNPK_B16")
                                values = S.vcvt(packed, T.float32, bf16_full)
                            maxima = S.vcgmax(values, full)
                            S.vsts(maxima_ub[group * 8], maxima, group_mask, extent=8)
                        S.mem_bar("VST_VLD")
                        for vector in T.serial(T.ceildiv(blocks, 64)):
                            first = vector * 64
                            maxima = S.vld(maxima_ub[first])
                            finite = S.vmins(maxima, T.max_value(T.bfloat16), full)
                            # The newest block is always selectable. Its invalid
                            # suffix is immaterial even when this tile ends mid-block.
                            newest = S.vcmps(S.vci(first, T.int32), last, full, "eq")
                            forced = S.vdup(T.infinity(T.float32), T.float32, full)
                            result = S.vsel(forced, finite, newest)
                            S.vsts(
                                scores_ub[first],
                                S.vcvt(result, T.bfloat16, bf16_full),
                                full,
                                dist="PK_B32",
                            )
                    T.copy(
                        scores_ub[:blocks],
                        scores[row, block_start : block_start + blocks],
                    )

    return reduce


def block_max(logits, lengths, block_size, candidate_topk):
    """Return BF16 block scores, full selection ends and capped output counts.

    Supports Ascend BF16 matrices with contiguous columns, contiguous nonnegative
    int32 lengths no greater than width, and 8/16-token blocks. Storage padding
    is outside each row's selection end; the newest live block scores +inf.
    """
    rows, width = logits.shape
    if block_size not in (8, 16) or candidate_topk <= 0:
        raise ValueError(
            "candidate block size must be 8 or 16 and topk must be positive"
        )
    if logits.dtype != torch.bfloat16 or logits.stride(1) != 1:
        raise ValueError("candidate scores require BF16 with contiguous columns")
    if (
        lengths.dtype != torch.int32
        or lengths.shape != (rows,)
        or not lengths.is_contiguous()
    ):
        raise ValueError("candidate lengths require a contiguous int32 vector")
    if logits.device != lengths.device:
        raise ValueError("candidate logits and lengths must be on the same device")
    blocks = (width + block_size - 1) // block_size
    alignment = 1024 // logits.element_size()
    stride = (blocks + alignment - 1) // alignment * alignment
    scores = logits.new_empty((rows, stride))
    counts = torch.empty_like(lengths)
    selected_counts = torch.empty_like(lengths)
    if rows and width:
        _candidate_block_max(block_size, candidate_topk)(
            logits, lengths, scores[:, :blocks], counts, selected_counts
        )
    elif rows:
        # No Persistent tasks exist for an empty score matrix.
        counts.zero_()
        selected_counts.zero_()
    return scores, counts, selected_counts
