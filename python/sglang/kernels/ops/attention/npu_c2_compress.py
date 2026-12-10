"""Ascend C2 pair pooling from packed Gate/KV/head projections."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compress_kernel(
    packed,
    state,
    banks,
    cu,
    used,
    starts,
    out,
    bank_stride,
    num_banks,
    tokens,
    capacity,
    RING: tl.constexpr,
    PAIRS: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # One program owns both members of a pair. The first even position
    # can precede this chunk, all remaining reads come straight from GEMM.
    pid = tl.program_id(0)
    req = pid // PAIRS
    pair = pid % PAIRS
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    start = tl.load(starts + req)
    begin = tl.load(cu + req)
    end = tl.load(cu + req + 1)
    count = tl.load(used + req)
    bank = tl.load(banks + req)
    left = pair * 2 - (start & 1)
    right = left + 1
    valid = (bank >= 0) & (bank < num_banks) & (start >= 0) & (begin >= 0)
    valid = valid & (begin + count <= end) & (begin + count <= tokens)
    has_left = valid & (left >= 0) & (left < count)
    has_right = valid & (right < count)
    history = has_right & (left < 0)
    base = state + bank.to(tl.int64) * bank_stride
    state_l = base + ((start + left) % RING) * 1024 + d
    state_r = base + ((start + right) % RING) * 1024 + d
    row_l = packed + (begin + left) * 1056 + d
    row_r = packed + (begin + right) * 1056 + d
    gate_l = tl.load(row_l, mask=has_left, other=0.0)
    kv_l = tl.load(row_l + 512, mask=has_left, other=0.0)
    gate_r = tl.load(row_r, mask=has_right, other=0.0)
    kv_r = tl.load(row_r + 512, mask=has_right, other=0.0)
    # State planes are [KV | gate], the reverse of the GEMM's first 1024 columns.
    gate_l = tl.where(history, tl.load(state_l + 512, mask=history, other=0.0), gate_l)
    kv_l = tl.where(history, tl.load(state_l, mask=history, other=0.0), kv_l)
    tl.store(state_l, kv_l, mask=has_left)
    tl.store(state_l + 512, gate_l, mask=has_left)
    tl.store(state_r, kv_r, mask=has_right)
    tl.store(state_r + 512, gate_r, mask=has_right)

    # TH output is compact in request order. Count complete pairs, not
    # allocated query rows. Replay can change every length and starting parity.
    before = tl.arange(0, BLOCK_B)
    prev_start = tl.load(starts + before, mask=before < req, other=0)
    prev_used = tl.load(used + before, mask=before < req, other=0)
    offset = tl.sum(((prev_start & 1) + prev_used) >> 1, axis=0) + pair
    maximum = tl.maximum(gate_l, gate_r)
    wl = tl.exp(gate_l - maximum)
    wr = tl.exp(gate_r - maximum)
    # CompressorV2 materializes normalized FP32 scores before multiplying
    # and reducing. Postponing division changes BF16 rounding near cancellation.
    denom = wl + wr
    result = kv_l * (wl / denom) + kv_r * (wr / denom)
    tl.store(out + offset * 512 + d, result, mask=has_right & (offset < capacity))


def npu_c2_compress(packed, state, banks, cu, used, starts, max_tokens, capacity):
    """Pool TH queries on arch35 and update FP32 [bank, ring, 1024] state.

    packed is contiguous FP32 [T, 1056]. Device int32 metadata uses unique live
    banks and nonnegative starts, with used <= min(diff(cu), max_tokens).
    A ring wider than the verify window preserves the prior token even when
    every draft is rejected. The BF16 output tail is unspecified, as in
    CompressorV2. Only complete pairs have non-padding destination slots.
    """
    batch = used.numel()
    assert packed.ndim == 2 and packed.shape[1] == 1056 and packed.is_contiguous()
    assert packed.dtype == state.dtype == torch.float32
    assert state.ndim == 3 and state.shape[2] == 1024
    assert state.stride()[1:] == (1024, 1) and state.stride(0) >= state.shape[1] * 1024
    assert 0 < max_tokens < state.shape[1] and state.device == packed.device
    assert 0 < batch <= state.shape[0] and capacity == min(
        packed.shape[0], packed.shape[0] // 2 + batch
    )
    for vector, size in (
        (banks, batch),
        (cu, batch + 1),
        (used, batch),
        (starts, batch),
    ):
        assert vector.shape == (size,) and vector.is_contiguous()
        assert vector.dtype == torch.int32 and vector.device == packed.device
    out = packed.new_empty((capacity, 512), dtype=torch.bfloat16)
    # An odd start can add one history member and an incomplete final pair.
    pairs = max_tokens // 2 + 1
    block_d = 128 if batch * pairs < 16 else 512
    _compress_kernel[(batch * pairs, 512 // block_d)](
        packed,
        state,
        banks,
        cu,
        used,
        starts,
        out,
        state.stride(0),
        state.shape[0],
        packed.shape[0],
        capacity,
        RING=state.shape[1],
        PAIRS=pairs,
        BLOCK_B=triton.next_power_of_2(batch),
        BLOCK_D=block_d,
        enable_fp_fusion=False,
        disable_fma=True,
    )
    return out
