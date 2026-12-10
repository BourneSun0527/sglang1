# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 BF16 -> E4M3FN with CANN scale_alg=0 and DeepGEMM scale order."""

import math

import tilelang
import torch
from tile_kernels import get_num_vec_cores
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


@tilelang.jit
def _quant_kernel(width: int, block_rows: int, cores: int):
    rows = T.dynamic("rows")
    tiles = width // 256

    @T.prim_func
    def mxfp8_quant_mn_major(
        x: T.Tensor((rows, width), T.bfloat16),
        q: T.Tensor((rows, width), T.float8_e4m3fn),
        sf: T.Tensor((width // 64, rows), T.int16),
    ):
        with T.Kernel(cores) as core:
            values = T.alloc_shared((block_rows, 256), T.bfloat16)
            result = T.alloc_shared((block_rows, 256), T.float8_e4m3fn)
            # Reserve a full scatter vector. A 32-byte UB pitch keeps every
            # short DMA row aligned, even for M=1.
            words = T.alloc_shared((8, 16), T.int16)
            for task in T.serial(core, rows // block_rows * tiles, cores):
                row0 = task // tiles * block_rows
                col0 = task % tiles * 256
                T.copy(x[row0, col0], values)
                with T.SimdVF():
                    lane = T.reinterpret(S.vci(0, T.int16), "uint16x128")
                    groups = S.vshrs(lane, 4)
                    columns = S.vshls(lane, 4)
                    first_four = S.pset(16, "PAT_VL4")
                    exp_mask = S.vdup(0x7F80, T.uint16)
                    emax = S.vdup(8 << 7, T.uint16)
                    for r in T.serial(T.uint16(block_rows)):
                        # Even/odd deinterleave followed by a 16-lane maximum
                        # gives eight independent maxima for 32 BF16 values each.
                        even, odd = S.vld2(values[r, 0], dist="DINTLV_B16")
                        a = S.vand(T.reinterpret(even, "uint16x128"), exp_mask)
                        b = S.vand(T.reinterpret(odd, "uint16x128"), exp_mask)
                        maximum = S.vcgmax(S.vmax(a, b))
                        shared = S.vsub(S.vmax(maximum, emax), emax)
                        invalid = S.vcmps(maximum, 0x7F80, op="eq")
                        exponent = S.vsel(
                            S.vdup(255, T.uint16), S.vshrs(shared, 7), invalid
                        )
                        # Adjacent UE8M0 bytes share a short. Scatter in UB,
                        # so the only scale write to GM is already MN-major.
                        pairs = T.reinterpret(S.vpack(exponent), "int16x128")
                        S.vscatter(pairs, words[0, 0], S.vadds(columns, r), first_four)

                        # CANN zeroes the multiplier for zero/subnormal-only
                        # groups and uses a BF16 NaN for any nonfinite group.
                        inv = S.vsub(S.vdup(254 << 7, T.uint16), shared)
                        inv = S.vsel(S.vdup(0x7F81, T.uint16), inv, invalid)
                        inv = S.vsel(
                            S.vdup(0, T.uint16), inv, S.vcmps(maximum, 0, op="eq")
                        )
                        factor = T.reinterpret(S.vselr(inv, groups), "bfloat16x128")
                        lo = S.vmul(even, factor)
                        hi = S.vmul(odd, factor)
                        # Saturating round-to-nearest-even. The four parts
                        # restore the original order of the deinterleaved lanes.
                        p0 = S.vcvt(
                            S.vcvt(lo, T.float32, part=0), T.float8_e4m3fn, part=0
                        )
                        p1 = S.vcvt(
                            S.vcvt(hi, T.float32, part=0), T.float8_e4m3fn, part=1
                        )
                        p2 = S.vcvt(
                            S.vcvt(lo, T.float32, part=1), T.float8_e4m3fn, part=2
                        )
                        p3 = S.vcvt(
                            S.vcvt(hi, T.float32, part=1), T.float8_e4m3fn, part=3
                        )
                        packed = S.vor(
                            S.vor(
                                T.reinterpret(p0, "uint8x256"),
                                T.reinterpret(p2, "uint8x256"),
                            ),
                            S.vor(
                                T.reinterpret(p1, "uint8x256"),
                                T.reinterpret(p3, "uint8x256"),
                            ),
                        )
                        S.vsts(
                            result[r, 0],
                            T.reinterpret(packed, "float8_e4m3fnx256"),
                            dist="NORM_B8",
                        )
                T.copy(result, q[row0, col0])
                T.copy(words[:4, :block_rows], sf[col0 // 64, row0])

    return mxfp8_quant_mn_major


def npu_mxfp8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Arch35 only. Nonempty contiguous BF16 [M,K], K divisible by 256.

    The caller selects arch35 and scale algorithm zero. TileKernels'
    per_token_cast uses ceil(log2(amax/448)), a different scale algorithm.
    """
    if (
        x.device.type != "npu"
        or x.ndim != 2
        or not x.numel()
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.shape[1] % 256
    ):
        raise ValueError(
            "Expected a contiguous BF16 NPU matrix with K divisible by 256"
        )
    rows, width = x.shape
    cores = get_num_vec_cores()
    block_rows = math.gcd(rows, 16)
    while block_rows > 1 and rows * width // (256 * block_rows) < cores:
        block_rows //= 2
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((width // 64, rows), dtype=torch.int16, device=x.device)
    _quant_kernel(width, block_rows, cores)(x, q, scales)
    return q, scales.T
