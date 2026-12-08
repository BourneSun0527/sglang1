"""Fused encode + dequant for the NPU MemFabric Engram offload lookup.

The eager fallback runs a ~15-op torch chain per lookup: ``encode_ids``
(floor-div, owner gather, mul, mod) plus the ids ``copy_`` and count
``fill_``, then after the vendor ``entry_gather`` the staged-rows dequant
(two fp32 casts, the scale index, the e8m0 exponent decode, a broadcast
multiply and the bf16 cast) — measured ~80 us/step at T=32 across the two
DSV4.1 layers on the 850A5 profile, with ~200 MB fp32 intermediates per
8192-token prefill chunk. Two kernels replace the chains; ``entry_gather``
(vendor) and the mapped-pool path (arch22) are untouched.

The e8m0 decode math matches ``_dequant_rows`` in engram_gather.py
bit-exactly: scale bytes load as uint8 (zero-extended), so the Ascend
sign-extension trap that requires ``& 0xFF`` on signed byte loads does not
apply here. Hash ids always index inside the scale table (they are
``rem % prime + offset`` over primes summing to ``num_embeddings``); the
row-0 read plus zero-out keeps out-of-range reads defined anyway.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE

# e8m0 has no zero: the exponent byte 0 encodes 2**-127.
_E8M0_ZERO = 2.0**-127


@triton.jit
def _engram_offload_encode_kernel(
    ids_ptr,
    owners_ptr,
    out_ptr,
    count_ptr,
    num_ids,
    ids_c,
    ids_s0,
    ids_s1,
    table_rows,
    rows_per_slot,
    block_off,
    HAS_OWNERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``encode_ids`` + the ids copy_ + the count fill_ in one launch.

    ids [num_ids // ids_c, ids_c] int64 hash ids (the layer's possibly strided
    [T, C] slice); entry = owner * rows_per_slot + block_off + id % table_rows
    with owner = id // table_rows, mapped through ``owners`` when the pool
    ranks are not the chunk ranks."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < num_ids
    ids = tl.load(
        ids_ptr + (offs // ids_c) * ids_s0 + (offs % ids_c) * ids_s1,
        mask=m,
        other=0,
    ).to(tl.int64)
    q = ids // table_rows
    if HAS_OWNERS:
        q = tl.load(owners_ptr + q, mask=m, other=0)
    entry = q * rows_per_slot + block_off + ids % table_rows
    tl.store(out_ptr + offs, entry, mask=m)
    if tl.program_id(0) == 0:
        tl.store(count_ptr + tl.arange(0, 1), tl.full((1,), num_ids, tl.int32))


@triton.jit
def _engram_offload_dequant_kernel(
    staging_ptr,
    scale_ptr,
    ids_ptr,
    out_ptr,
    num_embed,
    ids_c,
    ids_s0,
    ids_s1,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
):
    """Dequantize one gathered row per program: e4m3 codes times the row's
    e8m0 block scales, written bf16. ``staging`` holds ``entry_bytes == DIM``
    packed codes at ``row * DIM`` (A5 gathers codes only; scales are
    device-resident)."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, DIM)
    vals = tl.load(
        staging_ptr.to(tl.pointer_type(tl.float8e4nv)) + row * DIM + offs
    ).to(tl.float32)
    idx = tl.load(
        ids_ptr + (row // ids_c) * ids_s0 + (row % ids_c) * ids_s1
    ).to(tl.int64)
    safe = idx < num_embed
    exps = tl.load(
        scale_ptr.to(tl.pointer_type(tl.uint8))
        + tl.where(safe, idx, 0) * (DIM // BLK)
        + offs // BLK
    ).to(tl.int32)
    scale = (exps << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exps == 0, E8M0_ZERO, scale)
    out = tl.where(safe, vals * scale, 0.0).to(tl.bfloat16)
    tl.store(out_ptr + row * DIM + offs, out)


def engram_offload_encode(
    ids: torch.Tensor,
    owners: Optional[torch.Tensor],
    out: torch.Tensor,
    count_ptr: torch.Tensor,
    *,
    table_rows: int,
    rows_per_slot: int,
    block_off: int,
) -> None:
    """Encode ``ids`` ([T, C] int64, possibly a strided layer slice) into the
    frozen ``out`` buffer (int64 [capacity]) and set ``count_ptr`` to
    ``ids.numel()``; ``entry_gather`` consumes both."""
    num_ids = ids.numel()
    if num_ids == 0:
        return
    if not ids.is_contiguous() and ids.stride(-1) != 1:
        raise ValueError("ids must have a contiguous last dim")
    _engram_offload_encode_kernel[(triton.cdiv(num_ids, 1024),)](
        ids,
        owners if owners is not None else out,
        out,
        count_ptr,
        num_ids,
        ids.shape[-1],
        ids.stride(0) if ids.dim() > 1 else ids.stride(0),
        ids.stride(-1),
        table_rows,
        rows_per_slot,
        block_off,
        HAS_OWNERS=owners is not None,
        BLOCK=1024,
        num_warps=4,
    )


def engram_offload_dequant(
    staging: torch.Tensor,
    scale: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    *,
    num_embed: int,
) -> None:
    """Dequantize ``staging`` (uint8 [num_ids * DIM], one gathered 256B code row
    per id) with ``scale`` (uint8 [num_embed, DIM // BLK] e8m0 rows) into ``out``
    (bf16 [T, C, DIM]). One program per row."""
    num_rows = ids.numel()
    if num_rows == 0:
        return
    dim = out.shape[-1]
    assert dim & (dim - 1) == 0 and out.stride(-1) == 1, (dim, out.stride(-1))
    assert scale.shape[-1] == dim // FP8_BLOCK_SIZE, scale.shape
    assert staging.dtype == torch.uint8 and scale.dtype == torch.uint8
    _engram_offload_dequant_kernel[(num_rows,)](
        staging,
        scale,
        ids,
        out,
        num_embed,
        ids.shape[-1],
        ids.stride(0) if ids.dim() > 1 else ids.stride(0),
        ids.stride(-1),
        DIM=dim,
        BLK=FP8_BLOCK_SIZE,
        E8M0_ZERO=_E8M0_ZERO,
        num_warps=4,
    )
