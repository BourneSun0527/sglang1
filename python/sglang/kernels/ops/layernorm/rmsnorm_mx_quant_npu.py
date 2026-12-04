"""Fused RMSNorm + Ascend ``DynamicMxQuant`` for MXFP8 activations.

The Ascend 950 decode path runs ``npu_rms_norm`` and then
``npu_dynamic_mx_quant`` on the normed row. Both kernels round-trip the bf16 row
through HBM, and the quant kernel re-derives the row statistics it does not
need. This module keeps the row in UB and emits the fp8 operand plus its E8M0
block scales in one launch.

Numerics match the two-kernel chain bit for bit:

* ``y = (x_f32 * rsqrt(mean(x^2) + eps) * w_f32)`` rounded to bf16;
* per 32-element block, ``amax = max(|y|)`` and
  ``scale_exp = floor(log2(amax)) - 8`` (``-127`` for an all-zero block), which
  is the rule ``npu_dynamic_mx_quant`` implements;
* ``q = clamp(y / 2**scale_exp, -448, 448)`` cast to E4M3.

The scale buffer is ``[M, K // 64, 2]`` uint8, the layout
``npu_dynamic_mx_quant`` returns and ``npu_quant_matmul`` consumes.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MXFP8_BLOCK_SIZE = 32
_FP8_MAX = 448.0


@triton.jit
def _rmsnorm_mx_quant_npu_kernel(
    X,
    W,
    O,
    Q,
    S,
    M,
    K: tl.constexpr,
    SX,
    SO,
    SQ,
    SS,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS: tl.constexpr,
    PAD_GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    if row < M:
        h = tl.arange(0, BLOCK)
        hmask = h < K
        x = tl.load(X + row * SX + h, mask=hmask, other=0.0).to(tl.float32)
        w = tl.load(W + h, mask=hmask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / K + EPS)
        # Round to bf16 first: the quant kernel reads the rounded row.
        y_bf16 = (x * rstd * w).to(tl.bfloat16)
        y = y_bf16.to(tl.float32)
        tl.store(O + row * SO + h, y_bf16, mask=hmask)

        yg = tl.reshape(y, (PAD_GROUPS, 32))
        amax = tl.max(tl.abs(yg), axis=1)
        # floor(log2(amax)) is the fp32 exponent, so the scale exponent is exact
        # and avoids a log2 approximation flipping a power-of-two boundary.
        bits = amax.to(tl.int32, bitcast=True)
        exp = (bits >> 23) & 0xFF
        scale_exp = exp - (127 + 8)
        scale_exp = tl.where(amax > 0.0, scale_exp, -127)
        scale_exp = tl.minimum(tl.maximum(scale_exp, -127), 127)
        scale = tl.where(amax > 0.0, tl.exp2(scale_exp.to(tl.float32)), 1.0)

        qg = tl.clamp(yg / scale[:, None], -448.0, 448.0)
        q = tl.reshape(qg, (BLOCK,)).to(Q.dtype.element_ty)
        tl.store(Q + row * SQ + h, q, mask=hmask)

        g = tl.arange(0, PAD_GROUPS)
        tl.store(
            S + row * SS + g,
            (scale_exp + 127).to(tl.uint8),
            mask=g < GROUPS,
        )


def rmsnorm_mx_quant_npu(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RMSNorm + MXFP8 quant in one launch.

    ``x`` is ``[M, K]`` bf16 (row-major), ``weight`` is ``[K]`` bf16. Returns
    ``(normed, q, scale)`` with ``normed`` ``[M, K]`` bf16, ``q`` ``[M, K]``
    float8_e4m3fn and ``scale`` ``[M, K // 64, 2]`` uint8 (E8M0 bytes).
    """
    if x.dim() != 2:
        raise ValueError(f"rmsnorm_mx_quant_npu expects 2D input, got {x.shape}")
    m, k = x.shape
    if k % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(
            f"rmsnorm_mx_quant_npu requires K divisible by {MXFP8_BLOCK_SIZE}, got {k}"
        )
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("rmsnorm_mx_quant_npu expects bf16 input and weight")
    if x.stride(1) != 1 or weight.stride(0) != 1:
        raise ValueError("rmsnorm_mx_quant_npu expects contiguous rows")

    normed = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    if out is None:
        q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
        s = torch.empty((m, k // 64, 2), dtype=torch.uint8, device=x.device)
    else:
        q, s = out

    block = triton.next_power_of_2(k)
    _rmsnorm_mx_quant_npu_kernel[(m,)](
        x,
        weight,
        normed,
        q,
        s,
        m,
        K=k,
        SX=x.stride(0),
        SO=normed.stride(0),
        SQ=q.stride(0),
        SS=s.stride(0),
        EPS=eps,
        BLOCK=block,
        GROUPS=k // MXFP8_BLOCK_SIZE,
        PAD_GROUPS=block // MXFP8_BLOCK_SIZE,
    )
    return normed, q, s
