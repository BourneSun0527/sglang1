"""Ascend projected C2 pooling followed by cycle-ring writeback."""

import triton
import triton.language as tl


@triton.jit
def _c2_output_request(
    row,
    blocks,
    used,
    starts,
    B: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    # Build the small request prefix in this pooling program. This avoids
    # materializing per-layer metadata through separate framework kernels.
    requests = tl.arange(0, BLOCK_B)
    banks = tl.load(blocks + requests, mask=requests < B, other=0)
    beginnings = tl.load(starts + requests, mask=requests < B, other=0)
    lengths = tl.load(used + requests, mask=requests < B, other=0)
    counts = tl.where(banks > 0, ((beginnings % 2) + lengths) // 2, 0)
    completed = tl.cumsum(counts, axis=0)
    req = tl.min(tl.where((requests < B) & (row < completed), requests, B), axis=0)
    valid = req < B
    before = tl.sum(tl.where(requests < req, counts, 0), axis=0)
    req = tl.minimum(req, B - 1)
    return req, before, valid


@triton.jit
def _pool_c2(
    kv,
    score,
    state,
    blocks,
    cu,
    used,
    starts,
    out,
    B: tl.constexpr,
    BLOCK_B: tl.constexpr,
    C: tl.constexpr,
    KV_STRIDE: tl.constexpr,
    SCORE_STRIDE: tl.constexpr,
    BANK_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    req, before, valid = _c2_output_request(row, blocks, used, starts, B, BLOCK_B)
    offset = tl.load(cu + req)
    start = tl.load(starts + req)
    bank = tl.load(blocks + req)
    t0 = (row - before) * 2 - start % 2
    t1 = t0 + 1
    cols = tl.arange(0, 512)
    prior = state + bank * BANK_STRIDE + ((start - 1) % C) * 1024
    vprev = tl.load(prior + cols, mask=valid & (t0 < 0), other=0.0)
    sprev = tl.load(prior + 512 + cols, mask=valid & (t0 < 0), other=0.0)
    v0 = tl.load(
        kv + (offset + t0) * KV_STRIDE + cols, mask=valid & (t0 >= 0), other=0.0
    )
    s0 = tl.load(
        score + (offset + t0) * SCORE_STRIDE + cols, mask=valid & (t0 >= 0), other=0.0
    )
    v1 = tl.load(kv + (offset + t1) * KV_STRIDE + cols, mask=valid, other=0.0)
    s1 = tl.load(score + (offset + t1) * SCORE_STRIDE + cols, mask=valid, other=0.0)
    v0, s0 = tl.where(t0 < 0, vprev, v0), tl.where(t0 < 0, sprev, s0)
    maximum = tl.maximum(s0, s1)
    e0, e1 = tl.exp(s0 - maximum), tl.exp(s1 - maximum)
    denominator = e0 + e1
    value = v0 * (e0 / denominator) + v1 * (e1 / denominator)
    tl.store(out + row * 512 + cols, tl.where(valid, value, 0.0))


@triton.jit
def _write_c2_tail(
    kv,
    score,
    state,
    blocks,
    cu,
    used,
    starts,
    B: tl.constexpr,
    C: tl.constexpr,
    KV_STRIDE: tl.constexpr,
    SCORE_STRIDE: tl.constexpr,
    BANK_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    lo, hi = 0, B
    while lo < hi:
        mid = (lo + hi) // 2
        end = tl.load(cu + mid + 1)
        take_right = row >= end
        lo = tl.where(take_right, mid + 1, lo)
        hi = tl.where(take_right, hi, mid)
    req = tl.minimum(lo, B - 1)
    offset = tl.load(cu + req)
    count = tl.load(used + req)
    start = tl.load(starts + req)
    bank = tl.load(blocks + req)
    local = row - offset
    # Each valid store has a unique (bank,ring_slot). Earlier tokens have
    # already been consumed by _pool_c2 and must not race with the tail.
    valid = (
        (lo < B) & (bank > 0) & (local < count) & (local >= tl.maximum(0, count - C))
    )
    cols = tl.arange(0, 512)
    values = tl.load(kv + row * KV_STRIDE + cols, mask=valid, other=0.0)
    scores = tl.load(score + row * SCORE_STRIDE + cols, mask=valid, other=0.0)
    target = state + bank * BANK_STRIDE + ((start + local) % C) * 1024
    tl.store(target + cols, values, mask=valid)
    tl.store(target + 512 + cols, scores, mask=valid)


def compress_c2_projected_npu(kv, score, state, blocks, cu, used, starts, out):
    kwargs = dict(
        B=blocks.numel(),
        C=state.shape[1],
        KV_STRIDE=kv.stride(0),
        SCORE_STRIDE=score.stride(0),
        BANK_STRIDE=state.stride(0),
        num_warps=4,
    )
    _pool_c2[(out.shape[0],)](
        kv,
        score,
        state,
        blocks,
        cu,
        used,
        starts,
        out,
        BLOCK_B=triton.next_power_of_2(blocks.numel()),
        **kwargs,
    )
    # A separate launch is the ordering boundary: every predecessor read
    # completes before any ring slot can be recycled, including long prefill.
    _write_c2_tail[(kv.shape[0],)](kv, score, state, blocks, cu, used, starts, **kwargs)
