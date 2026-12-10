#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare DSV4.1 source layers on Ascend, excluding MegaMoE and simulator.

python test/manual/profiling/analyze_dsv41_source_layers.py \
    --input /path/to/sglang/trace_view.json \
    --reference /path/to/vllm.json --output /tmp/source-layers.json

Only the standard library is required. Main-stream compute, side-stream
compute, excluded simulator time and the enclosing wall window are separate.
The enclosing window still contains simulator time. Compare identical workloads;
the trace does not establish output correctness or equal accepted-token counts.
"""

import argparse
import gzip
import json
import statistics
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

COMPUTE_TYPES = {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"}


def load_events(path):
    path = Path(path)
    if path.is_dir():
        direct = path / "trace_view.json"
        path = (
            direct
            if direct.is_file()
            else path / "ASCEND_PROFILER_OUTPUT/trace_view.json"
        )
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        data = json.load(handle)
    return data["traceEvents"] if isinstance(data, dict) else data


def analyze_events(events, layers, *, include_simulator=False, model_id=None):
    hardware = {
        e["pid"]
        for e in events
        if e.get("name") == "process_name"
        and e.get("args", {}).get("name") == "Ascend Hardware"
    }
    if len(hardware) > 1:
        raise ValueError("Select a trace containing one Ascend Hardware device")
    compute = []
    for e in events:
        args = e.get("args", {})
        kind = args.get("Task Type", "")
        if e.get("ph") != "X" or not (
            kind in COMPUTE_TYPES or kind.startswith("KERNEL")
        ):
            continue
        if hardware and e["pid"] not in hardware:
            continue
        if "Model Id" not in args or "Task Id" not in args:
            continue
        compute.append(
            {
                "name": e["name"],
                "task_id": int(args["Task Id"]),
                "model_id": int(args["Model Id"]),
                "stream": int(args.get("Physic Stream Id", e["tid"])),
                "start": Decimal(str(e["ts"])),
                "duration_us": float(e["dur"]),
            }
        )
    graphs = defaultdict(set)
    for e in compute:
        if "mega_moe" in e["name"]:
            graphs[e["model_id"]].add((e["task_id"], e["stream"]))
    if model_id is None:
        if not graphs:
            raise ValueError("No MegaMoE boundaries found")
        largest = max(map(len, graphs.values()))
        choices = [g for g, tasks in graphs.items() if len(tasks) == largest]
        if len(choices) != 1:
            raise ValueError("Multiple target graph variants; select --model-id")
        model_id = choices[0]
    if model_id not in graphs:
        raise ValueError(f"No MegaMoE boundaries for model {model_id}")
    moe_keys = sorted(graphs[model_id])
    streams = {stream for _, stream in moe_keys}
    if len(streams) != 1:
        raise ValueError("MegaMoE boundaries span multiple streams")
    main_stream = streams.pop()
    if any(layer < 0 or layer >= len(moe_keys) for layer in layers):
        raise ValueError(f"Requested layer outside graph's {len(moe_keys)} layers")
    compute = sorted(
        (e for e in compute if e["model_id"] == model_id), key=lambda e: e["start"]
    )
    main = [e for e in compute if e["stream"] == main_stream]
    first_task = min(e["task_id"] for e in main)
    starts = [e["start"] for e in main if e["task_id"] == first_task]
    rounds = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else Decimal("Infinity")
        group = [e for e in compute if start <= e["start"] < end]
        moes = [
            e for e in group if e["stream"] == main_stream and "mega_moe" in e["name"]
        ]
        if [e["task_id"] for e in moes] != [task for task, _ in moe_keys]:
            continue
        rounds.append((group, moes))
    if not rounds:
        raise ValueError("No complete target rounds; include all layer boundaries")
    result = {
        "model_id": model_id,
        "main_stream": main_stream,
        "num_layers": len(moe_keys),
        "complete_rounds": len(rounds),
        "include_simulator": include_simulator,
        "layers": [],
    }
    for layer in layers:
        records = defaultdict(list)
        totals, sides, windows, excluded, counts = [], [], [], [], []
        for group, moes in rounds:
            lower = moe_keys[layer - 1][0] if layer else -1
            upper = moe_keys[layer][0]
            selected = [e for e in group if lower < e["task_id"] < upper]
            begin = (
                (
                    moes[layer - 1]["start"]
                    + Decimal(str(moes[layer - 1]["duration_us"]))
                )
                if layer
                else group[0]["start"]
            )
            windows.append(float(moes[layer]["start"] - begin))
            excluded.append(
                sum(
                    e["duration_us"]
                    for e in selected
                    if "simulate_balanced_routing" in e["name"]
                    and not include_simulator
                )
            )
            selected = [
                e
                for e in selected
                if include_simulator or "simulate_balanced_routing" not in e["name"]
            ]
            totals.append(
                sum(e["duration_us"] for e in selected if e["stream"] == main_stream)
            )
            sides.append(
                sum(e["duration_us"] for e in selected if e["stream"] != main_stream)
            )
            counts.append(sum(e["stream"] == main_stream for e in selected))
            for e in selected:
                records[(e["task_id"], e["stream"], e["name"])].append(e["duration_us"])
        if len(set(counts)) != 1 or any(
            len(v) != len(rounds) for v in records.values()
        ):
            raise ValueError(f"Layer {layer} has incomplete or changing graph tasks")
        result["layers"].append(
            {
                "layer_id": layer,
                "main_kernel_count": counts[0],
                "main_compute_us": statistics.mean(totals),
                "side_compute_us": statistics.mean(sides),
                "excluded_simulator_us": statistics.mean(excluded),
                "window_us": statistics.mean(windows),
                "main_compute_samples_us": totals,
                "kernels": [
                    {
                        "task_id": key[0],
                        "stream": key[1],
                        "name": key[2],
                        "mean_us": statistics.mean(values),
                        "count": len(values),
                        "min_us": min(values),
                        "max_us": max(values),
                    }
                    for key, values in sorted(records.items())
                ],
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--reference")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=[2, 8, 14, 20, 24])
    parser.add_argument("--model-id", type=int)
    parser.add_argument("--reference-model-id", type=int)
    parser.add_argument("--include-simulator", action="store_true")
    parser.add_argument(
        "--max-regression-us",
        type=float,
        help="Fail if any layer exceeds the reference by this many us",
    )
    args = parser.parse_args()
    if args.max_regression_us is not None and not args.reference:
        parser.error("--max-regression-us requires --reference")
    actual = analyze_events(
        load_events(args.input),
        args.layers,
        include_simulator=args.include_simulator,
        model_id=args.model_id,
    )
    report = {"input": args.input, "analysis": actual}
    reference = None
    if args.reference:
        reference = analyze_events(
            load_events(args.reference),
            args.layers,
            include_simulator=args.include_simulator,
            model_id=args.reference_model_id,
        )
        report.update(reference_input=args.reference, reference=reference)
    print(
        f"Complete rounds: {actual['complete_rounds']}; model {actual['model_id']}; main stream {actual['main_stream']}"
    )
    print(
        "MegaMoE excluded; simulator "
        + ("included" if args.include_simulator else "excluded")
    )
    print(
        "| layer | main kernels | main compute us | reference us | delta us | side compute us |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    deltas = []
    for index, row in enumerate(actual["layers"]):
        ref = reference["layers"][index]["main_compute_us"] if reference else None
        delta = row["main_compute_us"] - ref if ref is not None else None
        if delta is not None:
            deltas.append(delta)
        ref_text, delta_text = (
            (f"{ref:.3f}", f"{delta:+.3f}") if ref is not None else ("-", "-")
        )
        print(
            f"| {row['layer_id']} | {row['main_kernel_count']} | {row['main_compute_us']:.3f} | {ref_text} | {delta_text} | {row['side_compute_us']:.3f} |"
        )
    if deltas:
        print(f"Selected-layer compute delta: {sum(deltas):+.3f} us")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.max_regression_us is not None and any(
        d > args.max_regression_us for d in deltas
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
