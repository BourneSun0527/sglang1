"""Validate and time fused MQA preparation without model weights or DeepGEMM.

Run on Ascend with matching torch_npu/CANN/Triton installed::

    python test/manual/kernels/validate_npu_dsv41_mqa_prepare.py \
        --output /tmp/mqa-prepare.json --profile-dir /tmp/mqa-prepare-traces

The separate baseline performs the original torch scale transpose, BF16 head
weight scaling/float round trip, and standalone blocked-cache copy. Both paths
are checked against independent CPU byte-layout construction, then replayed
with changed inputs and timed with NPU events in eager and graph modes.
``--cpu-check`` checks the fixture/reference locally and performs no NPU timing.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch


def blocked_bytes(combined):
    """Independent native-to-blocked construction through shape permutations."""
    native_rows = combined.shape[1]
    raw = combined.flatten(1)
    keys = raw[:, : native_rows * 64].reshape(-1, 64, 64)
    scales = raw[:, native_rows * 64 :].reshape(-1, 64, 4)
    pages = keys.shape[0]
    key_bytes = keys.reshape(pages, 64, 2, 32).permute(0, 2, 1, 3).reshape(pages, -1)
    scale_bytes = (
        scales.reshape(pages, 4, 16, 2, 2).permute(0, 1, 3, 2, 4).reshape(pages, -1)
    )
    return torch.cat((key_bytes, scale_bytes), dim=1).view(pages, 64, 1, 68)


def expected_cache(combined, initial, slots):
    native_rows = combined.shape[1]
    count = combined.shape[0] * native_rows
    valid = slots[(slots >= 0) & (slots < count)].long()
    rows = torch.zeros(count, dtype=torch.bool)
    rows[valid] = True
    keys = rows[:, None].expand(count, 64).reshape(combined.shape[0], -1)
    scales = rows[:, None].expand(count, 4).reshape(combined.shape[0], -1)
    native_mask = torch.cat((keys, scales), 1).view_as(combined)
    return torch.where(blocked_bytes(native_mask), blocked_bytes(combined), initial)


def upload(value, device, *, strides=None):
    if strides is None:
        return value.to(device)
    output = torch.empty_strided(value.shape, strides, device=device, dtype=value.dtype)
    output.copy_(value)
    return output


def measure_us(fn, repeats, rounds):
    samples = []
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    for _ in range(rounds):
        start, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repeats)
    return {"median_us": statistics.median(samples), "min_us": min(samples)}


def run_case(args, rows, native_rows, dense, with_cache=True, scale_override=None):
    from sglang.kernels.ops.attention.dsv4.ascend_mqa_prepare import prepare_mqa_inputs
    from sglang.kernels.ops.kvcache.dsv41_npu_index_cache import (
        copy_dsv41_index_to_blocked,
    )

    generator = torch.Generator().manual_seed(args.seed + rows + native_rows)
    heads = args.heads
    strided = rows <= 64
    dtype = torch.float32 if rows == 1 else torch.bfloat16
    # A one-query chunk must still publish all new compressed keys.
    valid_slots = 257 if rows == 1 else max(17, rows // 2)
    pages = math.ceil((valid_slots + 128) / native_rows)
    cpu = {
        "q_scale": torch.randint(
            0, 256, (rows, heads, 2, 2), dtype=torch.uint8, generator=generator
        ),
        "weights": torch.randn((rows, heads), generator=generator).to(dtype),
        "combined": torch.randint(
            0, 256, (pages, native_rows, 1, 68), dtype=torch.uint8, generator=generator
        ),
        "slots": torch.cat(
            (
                torch.randperm(pages * native_rows, generator=generator)[:valid_slots],
                torch.tensor([-1, pages * native_rows]),
            )
        ),
    }
    initial = torch.randint(
        0,
        256,
        (pages * native_rows // 64, 64, 1, 68),
        dtype=torch.uint8,
        generator=generator,
    )
    inputs = {
        "q_scale": upload(
            cpu["q_scale"],
            args.device,
            strides=(heads * 16, 16, 8, 2) if strided else None,
        ),
        "weights": upload(
            cpu["weights"], args.device, strides=(heads * 2, 2) if strided else None
        ),
        "slots": upload(cpu["slots"], args.device, strides=(2,) if strided else None),
        "combined": cpu["combined"].to(args.device),
    }
    fused_cache, separate_cache = (
        initial.to(args.device).clone(),
        initial.to(args.device).clone(),
    )
    weight_scale = (
        1 / math.sqrt(128 * heads) if scale_override is None else scale_override
    )

    def fused():
        update = (
            dict(
                combined=inputs["combined"], blocked=fused_cache, slots=inputs["slots"]
            )
            if with_cache
            else {}
        )
        return prepare_mqa_inputs(
            inputs["q_scale"], inputs["weights"], weight_scale, dense=dense, **update
        )

    def separate():
        scale = (
            inputs["q_scale"].contiguous().view(torch.int16).reshape(rows * heads, 2)
            if rows
            else torch.empty((0, 2), dtype=torch.int16, device=args.device)
        )
        if dense:
            scale = scale.t().contiguous().t()
        weights = (
            (inputs["weights"] * weight_scale).float().to(torch.bfloat16).contiguous()
        )
        if with_cache:
            copy_dsv41_index_to_blocked(
                inputs["combined"], separate_cache, inputs["slots"]
            )
        return scale, weights

    def check(outputs, cache, *, check_stride):
        scales, weights = outputs
        reference = (
            cpu["q_scale"].contiguous().view(torch.int16).reshape(rows * heads, 2)
        )
        torch.testing.assert_close(scales.cpu(), reference, rtol=0, atol=0)
        torch.testing.assert_close(
            weights.cpu(),
            (cpu["weights"] * weight_scale).float().to(torch.bfloat16),
            rtol=0,
            atol=0,
        )
        if check_stride:
            assert scales.stride() == ((1, rows * heads) if dense else (2, 1)), (
                scales.stride()
            )
        expected = (
            expected_cache(cpu["combined"], initial, cpu["slots"])
            if with_cache
            else initial
        )
        torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)

    check(fused(), fused_cache, check_stride=True)
    check(separate(), separate_cache, check_stride=False)
    graphs, captured = {}, {}
    if not args.cpu_check:
        for name, fn in (("fused", fused), ("separate", separate)):
            fn()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured[name] = fn()
            graphs[name] = graph
        for step in range(1, args.replays + 1):
            cpu["q_scale"].bitwise_xor_(17 + step)
            cpu["weights"].add_(0.125)
            cpu["combined"].bitwise_xor_(23 + step)
            cpu["slots"][:valid_slots].add_(step).remainder_(pages * native_rows)
            for name, tensor in inputs.items():
                tensor.copy_(cpu[name])
            fused_cache.copy_(initial)
            separate_cache.copy_(initial)
            for graph in graphs.values():
                graph.replay()
            torch.npu.synchronize()
            check(captured["fused"], fused_cache, check_stride=True)
            check(captured["separate"], separate_cache, check_stride=False)

    result = {
        "rows": rows,
        "heads": heads,
        "dense": dense,
        "native_rows": native_rows,
        "weights_dtype": str(dtype),
        "weight_scale": weight_scale,
        "strided_inputs": strided,
        "new_cache_slots": len(cpu["slots"]) if with_cache else 0,
        "graph_replays": args.replays if graphs else 0,
        "status": "passed",
    }
    if not args.cpu_check and not args.skip_benchmark:
        for name, fn in (("fused", fused), ("separate", separate)):
            result[f"{name}_eager"] = measure_us(fn, args.repeats, args.rounds)
            result[f"{name}_graph"] = measure_us(
                graphs[name].replay, args.repeats, args.rounds
            )
        result["graph_speedup"] = (
            result["separate_graph"]["median_us"] / result["fused_graph"]["median_us"]
        )
    if args.profile_dir and not args.cpu_check:
        import torch_npu

        path = (
            args.profile_dir
            / f"rows{rows}_native{native_rows}_{'dense' if dense else 'sparse'}_cache{int(with_cache)}"
        )
        with torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            record_shapes=True,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(path)),
        ) as profiler:
            for name, graph in graphs.items():
                with torch.autograd.profiler.record_function(f"{name}_mqa_prepare"):
                    graph.replay()
                    torch.npu.synchronize()
                profiler.step()
        result["profile"] = str(path)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 1, 64, 512, 8192])
    parser.add_argument(
        "--native-page-sizes", type=int, nargs="+", choices=(64, 128), default=[64, 128]
    )
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--replays", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        min(args.rows) < 0
        or min(args.heads, args.replays, args.repeats, args.rounds) <= 0
    ):
        parser.error(
            "rows must be nonnegative; heads/replays/repeats/rounds must be positive"
        )
    if args.cpu_check:
        args.device = "cpu"
        device_name = "CPU reference only"
    else:
        try:
            import torch_npu  # noqa: F401
        except ImportError as exc:
            raise SystemExit(
                "NOT RUN: install torch_npu and run on an Ascend device"
            ) from exc
        if not torch.npu.is_available():
            raise SystemExit("NOT RUN: an Ascend device is required")
        torch.npu.set_device(args.device)
        device_name = torch.npu.get_device_name(args.device)
    results = [
        run_case(args, rows, native_rows, dense)
        for native_rows in args.native_page_sizes
        for rows in args.rows
        for dense in (True, False)
    ]
    results.extend(
        run_case(
            args, 64, 64, dense, with_cache=False, scale_override=0.08838834764831845
        )
        for dense in (True, False)
    )
    report = {
        "device": device_name,
        "torch": torch.__version__,
        "mode": "cpu-reference" if args.cpu_check else "npu",
        "cases": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
