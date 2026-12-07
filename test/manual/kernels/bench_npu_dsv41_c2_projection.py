"""Validate P03 C2 numerics, replay, and complete compressor latency.

Run on Ascend 950 with DeepGEMM-Ascend and Triton-Ascend installed::

    python test/manual/kernels/bench_npu_dsv41_c2_projection.py --output /tmp/c2.json

The CPU mode checks the harness and state contract locally::

    python test/manual/kernels/bench_npu_dsv41_c2_projection.py --device cpu

NPU timings compare projection + pair metadata + pooling + state writeback
against the original CANN compressor_v2. RMSNorm / RoPE are outside both paths.
"""

import argparse
import json
import math
from pathlib import Path

import torch


def reference(x, wkv, wgate, state, blocks, cu, used, starts):
    """Independent sequential-token reference; all inputs are CPU tensors."""
    kv, score = x.float() @ wkv.float().T, x.float() @ wgate.float().T
    state = state.clone()
    out = torch.zeros(
        min(x.shape[0], x.shape[0] // 2 + len(blocks)), 512, dtype=torch.bfloat16
    )
    written = 0
    for req, bank in enumerate(blocks.tolist()):
        if bank == 0:
            continue
        for local in range(used[req].item()):
            row = cu[req].item() + local
            position = starts[req].item() + local
            if position % 2:
                previous = state[bank, (position - 1) % state.shape[1]]
                values = torch.stack((previous[:512], kv[row]))
                scores = torch.stack((previous[512:], score[row]))
                out[written] = (scores.softmax(0) * values).sum(0)
                written += 1
            state[bank, position % state.shape[1], :512] = kv[row]
            state[bank, position % state.shape[1], 512:] = score[row]
    return out, state, kv, score


def run_case(name, lengths, starts_list, *, device, repeats):
    from sglang.kernels.ops.attention.dsv4.ascend_c2_compressor import (
        compress_c2_projected,
    )
    from sglang.kernels.ops.gemm.ascend_c2_projection import ascend_c2_projection
    from sglang.srt.hardware_backend.npu.dsv4.c2_projection import (
        pack_c2_projection_weight,
    )

    torch.manual_seed(20261208)
    batch, tokens = len(lengths), sum(lengths)
    x_cpu = torch.randn(tokens, 5120, dtype=torch.bfloat16)
    wkv_cpu = (torch.randn(512, 5120) / math.sqrt(5120)).bfloat16()
    wgate_cpu = (torch.randn(512, 5120) / math.sqrt(5120)).bfloat16()
    state_cpu = torch.randn(batch + 1, 8, 1024)
    blocks_cpu = torch.arange(1, batch + 1, dtype=torch.int32)
    used_cpu = torch.tensor(lengths, dtype=torch.int32)
    cu_cpu = torch.cat((torch.zeros(1, dtype=torch.int32), used_cpu.cumsum(0).int()))
    starts_cpu = torch.tensor(starts_list, dtype=torch.int32)
    x, wkv, wgate, state, blocks, cu, used, starts = (
        t.to(device, copy=True)
        for t in (
            x_cpu,
            wkv_cpu,
            wgate_cpu,
            state_cpu,
            blocks_cpu,
            cu_cpu,
            used_cpu,
            starts_cpu,
        )
    )
    packed = pack_c2_projection_weight(wkv, wgate)

    def run():
        score, kv = ascend_c2_projection(x, packed).split(512, dim=-1)
        out = compress_c2_projected(kv, score, state, blocks, cu, used, starts)
        return out, kv, score

    def check(actual, reference_starts):
        expected, expected_state, expected_kv, expected_score = reference(
            x_cpu,
            wkv_cpu,
            wgate_cpu,
            state_cpu,
            blocks_cpu,
            cu_cpu,
            used_cpu,
            reference_starts,
        )
        out, kv, score = (t.cpu() for t in actual)
        torch.testing.assert_close(kv, expected_kv, rtol=3e-4, atol=3e-4)
        torch.testing.assert_close(score, expected_score, rtol=3e-4, atol=3e-4)
        # BF16 rounding and the two exp implementations can differ by one ULP.
        torch.testing.assert_close(out, expected, rtol=0.01, atol=0.02)
        torch.testing.assert_close(state.cpu(), expected_state, rtol=3e-4, atol=3e-4)
        torch.testing.assert_close(state[0].cpu(), state_cpu[0], rtol=0, atol=0)
        return (
            float((out.float() - expected.float()).abs().max()) if out.numel() else 0.0
        )

    result = {
        "case": name,
        "tokens": tokens,
        "max_pooled_abs_error": check(run(), starts_cpu),
    }
    if device == "cpu":
        return result

    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = run()
    for delta in (1, 4):
        changed = starts_cpu + delta
        starts.copy_(changed.to(device))
        state.copy_(state_cpu.to(device))
        graph.replay()
        torch.npu.synchronize()
        check(captured, changed)
    result["graph_metadata_replays"] = 2

    from sgl_kernel_npu.operators.attention import compressor_v2

    starts.copy_(starts_cpu.to(device))
    state.copy_(state_cpu.to(device))
    baseline_state = state_cpu.to(device, copy=True)

    def baseline():
        return compressor_v2(
            x,
            wkv,
            wgate,
            baseline_state,
            2,
            state_block_table=blocks,
            cu_seqlens=cu,
            seqused=used,
            start_pos=starts,
        )

    expected, expected_state, _, _ = reference(
        x_cpu,
        wkv_cpu,
        wgate_cpu,
        state_cpu,
        blocks_cpu,
        cu_cpu,
        used_cpu,
        starts_cpu,
    )
    baseline_out = baseline()
    valid_rows = int(((starts_cpu.remainder(2) + used_cpu) // 2).sum())
    # CANN leaves unused output padding unspecified; compare only complete pairs.
    torch.testing.assert_close(
        baseline_out[:valid_rows].cpu(), expected[:valid_rows], rtol=0.01, atol=0.02
    )
    torch.testing.assert_close(
        baseline_state.cpu(), expected_state, rtol=3e-4, atol=3e-4
    )

    from sglang.kernels.ops.attention.dsv4.ascend_deepinfer import load_deep_gemm

    gemm = load_deep_gemm().bf16_gemm_nt
    kv_out = torch.empty(tokens, 512, device=device, dtype=torch.float32)
    score_out = torch.empty_like(kv_out)

    def separate():
        gemm(x, wkv, kv_out)
        gemm(x, wgate, score_out)

    def measure(fn):
        for _ in range(5):
            fn()
        torch.npu.synchronize()
        begin, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        begin.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        return begin.elapsed_time(end) * 1000 / repeats

    def measure_graph(fn):
        fn()
        torch.npu.synchronize()
        timed_graph = torch.npu.NPUGraph()
        with torch.npu.graph(timed_graph):
            outputs = fn()
        elapsed = measure(timed_graph.replay)
        # Keep captured output storage alive until all timed replays complete.
        del outputs
        return elapsed

    result["two_gemm_us"] = measure(separate)
    result["packed_gemm_us"] = measure(lambda: ascend_c2_projection(x, packed))
    result["cann_compressor_us"] = measure(baseline)
    result["fused_c2_pipeline_us"] = measure(run)
    result["cann_compressor_graph_us"] = measure_graph(baseline)
    result["fused_c2_pipeline_graph_us"] = measure_graph(run)
    result["pipeline_graph_speedup"] = (
        result["cann_compressor_graph_us"] / result["fused_c2_pipeline_graph_us"]
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="npu")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.device == "npu":
        import torch_npu  # noqa: F401

        from sglang.kernels.ops.attention.dsv4.ascend_deepinfer import load_deep_gemm

        load_deep_gemm()
    cases = (
        ("bs64_decode", [1] * 64, [10 + i % 2 for i in range(64)]),
        ("bs64_verify4", [4] * 64, [10 + i % 2 for i in range(64)]),
        ("mixed_prefill_ring_wrap", [19, 7, 0], [3, 2, 0]),
    )
    report = {
        "device": args.device,
        "cases": [
            run_case(name, lengths, starts, device=args.device, repeats=args.repeats)
            for name, lengths, starts in cases
        ],
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
