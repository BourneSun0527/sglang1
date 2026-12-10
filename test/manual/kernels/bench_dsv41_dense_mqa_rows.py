"""A/B the DSV4.1 dense page-row preparation on Ascend 950.

PYTHONPATH=python python test/manual/kernels/bench_dsv41_dense_mqa_rows.py
"""

import argparse
import json
import statistics

import torch
import torch_npu  # noqa: F401

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.decode_diagnostics import (
    decode_fast_path_enabled,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv41_dense_mqa import prepare_dense_rows


def capture(lengths, cu, pages, rows, ratio, parallel):
    decode_fast_path_enabled.cache_clear()
    try:
        with envs.SGLANG_OPT_NPU_DSV41_DENSE_MQA_PARALLEL_ROWS.override(parallel):
            for _ in range(3):
                prepare_dense_rows(lengths, cu, pages, rows, ratio)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                output = prepare_dense_rows(lengths, cu, pages, rows, ratio)
    finally:
        decode_fast_path_enabled.cache_clear()
    return graph, output


def elapsed(graph, repeats):
    samples = []
    for _ in range(5):
        graph.replay()
    torch.npu.synchronize()
    for _ in range(7):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repeats)
    return {"median_us": statistics.median(samples), "samples_us": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--queries", type=int, default=4)
    parser.add_argument("--pages", type=int, nargs="+", default=[4096, 8192, 16384])
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if min(args.requests, args.queries, args.repeats, *args.pages) < 1:
        parser.error("all sizes must be positive")
    rows = args.requests * args.queries
    reports = []
    for page_cols in args.pages:
        lengths = torch.full((args.requests,), 32000, dtype=torch.int32, device="npu")
        cu = (
            torch.arange(args.requests + 1, device="npu", dtype=torch.int32)
            * args.queries
        )
        backing = torch.arange(
            args.requests * page_cols * 2, device="npu", dtype=torch.int32
        )
        pages = backing.view(args.requests, page_cols * 2)[:, ::2]
        for ratio in (1, 2):
            baseline, expected = capture(lengths, cu, pages, rows, ratio, False)
            parallel, observed = capture(lengths, cu, pages, rows, ratio, True)
            for _ in range(2):
                lengths.add_(1)
                pages.add_(1)
                baseline.replay()
                parallel.replay()
                torch.npu.synchronize()
                for want, got in zip(expected, observed):
                    torch.testing.assert_close(got, want, atol=0, rtol=0)
            old = elapsed(baseline, args.repeats)
            new = elapsed(parallel, args.repeats)
            reports.append(
                {
                    "rows": rows,
                    "page_cols": page_cols,
                    "ratio": ratio,
                    "baseline": old,
                    "parallel": new,
                    "speedup": old["median_us"] / new["median_us"],
                }
            )
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
