"""Ascend 950 MXFP8 byte oracle, DeepGEMM check and quantization graph timings."""

import argparse
import json
from contextlib import nullcontext

import torch
from test_npu_dsv41_gemm import capture, time_graph

from sglang.kernels.ops.gemm.npu_deep_gemm import npu_fp8_gemm
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.gemm import (
    can_fuse_mxfp8_quant,
    quantize_for_deepgemm,
)


def cann(x):
    qx, sf = torch.ops.npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    words = sf.contiguous().view(torch.int16).reshape(x.shape[0], -1)
    return qx, words.T.contiguous().T


def edge_rows(rows, width):
    num_groups = rows * width // 32
    groups = torch.randn(max(num_groups, 10), 32, dtype=torch.bfloat16)
    # The first groups distinguish a zero multiplier from 2**127 and exercise
    # the boundary between zero and nonzero UE8M0. Poison just one lane so
    # the remaining finite lanes also have to follow the NaN/Inf convention.
    groups[:5].zero_()
    groups[0, 0] = -0.0
    groups[1, :2] = torch.tensor([1, 127], dtype=torch.int16).view(torch.bfloat16)
    groups[2, 0] = torch.finfo(torch.bfloat16).tiny
    groups[3, 0] = 2.0**-119
    groups[4, 0] = 2.0**-118
    groups[5:8, -1] = torch.tensor(
        [float("inf"), -float("inf"), float("nan")], dtype=torch.bfloat16
    )
    groups[8].fill_(torch.finfo(torch.bfloat16).max)
    groups[9, :] = torch.tensor(
        [1, -1, 1.0625, 1.1875, 1.75, 1.8125, 1.875, -1.9921875],
        dtype=torch.bfloat16,
    ).repeat(4)
    return groups[:num_groups].view(rows, width)


def check_case(rows, width, iters):
    x = torch.randn(rows, width, device="npu", dtype=torch.bfloat16)
    if not can_fuse_mxfp8_quant(x):
        raise RuntimeError("Packed MXFP8 unavailable, refusing to time a CANN fallback")
    weight = cann(torch.randn(256, width, device="npu", dtype=x.dtype))

    def compare(expected, actual):
        q, sf = actual
        assert q.shape == x.shape and q.dtype == torch.float8_e4m3fn
        assert q.is_contiguous() and sf.dtype == torch.int16
        assert sf.shape == (rows, width // 64) and sf.stride() == (1, rows)
        torch.testing.assert_close(
            q.view(torch.uint8).cpu(),
            expected[0].view(torch.uint8).cpu(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(sf.cpu(), expected[1].cpu(), rtol=0, atol=0)
        out = npu_fp8_gemm(actual, weight)
        ref = npu_fp8_gemm(expected, weight)
        torch.testing.assert_close(
            out.view(torch.int16).cpu(), ref.view(torch.int16).cpu(), rtol=0, atol=0
        )

    compare(cann(x), quantize_for_deepgemm(x))
    old_graph, old_pair = capture(lambda: cann(x))
    new_graph, new_pair = capture(lambda: quantize_for_deepgemm(x))
    for data in (edge_rows(rows, width), torch.randn_like(x)):
        x.copy_(data)
        old_graph.replay()
        new_graph.replay()
        torch.npu.synchronize()
        compare(old_pair, new_pair)
        # An independent eager call catches a pair of stale graph outputs.
        compare(cann(x), new_pair)
    return {
        "rows": rows,
        "width": width,
        "cann_quant_and_transpose_us": time_graph(old_graph, iters),
        "packed_quant_us": time_graph(new_graph, iters),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument(
        "--widths", type=int, nargs="+", default=[6144, 5120, 1280, 15360]
    )
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--profile-dir")
    args = parser.parse_args()
    import torch_npu

    torch.npu.set_device(args.device)
    torch.manual_seed(20261211)
    profile = nullcontext()
    if args.profile_dir:
        profile = torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            record_shapes=True,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                args.profile_dir
            ),
        )
    with (
        envs.SGLANG_OPT_NPU_DSV41_FUSED_MXFP8_QUANT.override(True),
        torch.inference_mode(),
        profile,
    ):
        for rows in args.rows:
            for width in args.widths:
                print(json.dumps(check_case(rows, width, args.iters)), flush=True)


if __name__ == "__main__":
    main()
