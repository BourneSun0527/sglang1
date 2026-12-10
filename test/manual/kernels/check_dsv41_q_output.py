"""Ascend 950DT split DSA Q byte parity, graph replay and device latency."""

import json
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from sglang.srt.hardware_backend.npu.dsv4.dsv41_dsa_projection import _pack_dsa_q


def capture(fn):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = fn()
    return graph, outputs


def latency_us(graph, iterations=100):
    for _ in range(10):
        graph.replay()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iterations


def check(rows, position_dtype):
    angles = torch.randn(256, 32, device="npu")
    layer = SimpleNamespace(
        n_local_heads=64,
        head_dim=512,
        indexer=SimpleNamespace(n_heads=32, index_head_dim=128, rope_head_dim=64),
        _v41f_cos_sin=torch.cat((angles.cos(), angles.sin()), dim=-1),
    )
    qb = torch.randn(rows, 36864, device="npu", dtype=torch.bfloat16)
    positions = torch.arange(rows, dtype=position_dtype, device="npu")

    def run(fuse):
        return _pack_dsa_q(layer, qb, positions, fuse_output=fuse)

    def compare(expected, actual):
        for ref, value, shape, dtype in zip(
            expected,
            actual,
            ((rows, 64, 512), (rows, 32, 64), (rows, 32, 2, 2)),
            (torch.bfloat16, torch.uint8, torch.uint8),
            strict=True,
        ):
            assert value.shape == shape and value.dtype == dtype
            assert value.is_contiguous()
            torch.testing.assert_close(
                value.cpu().view(torch.uint8),
                ref.cpu().view(torch.uint8),
                rtol=0,
                atol=0,
            )
        if rows:
            assert actual[0].data_ptr() != qb.data_ptr()
            assert actual[0].stride() == (32768, 512, 1)

    compare(run(False), run(True))
    result = {"rows": rows, "positions": str(position_dtype)}
    if not rows:
        return result

    baseline, expected = capture(lambda: run(False))
    fused, actual = capture(lambda: run(True))
    for iteration in range(4):
        # Change the payload and positions separately to detect stale replay inputs.
        if iteration % 2 == 0:
            qb.normal_()
            qb[:, :4] = torch.tensor(
                [float("nan"), -0.0, float("inf"), -float("inf")],
                dtype=qb.dtype,
                device=qb.device,
            )
        else:
            positions.copy_(
                torch.randint(256, (rows,), device="npu", dtype=position_dtype)
            )
        original = qb.clone()
        baseline.replay()
        fused.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(
            qb.cpu().view(torch.uint8),
            original.cpu().view(torch.uint8),
            rtol=0,
            atol=0,
        )
        compare(expected, actual)
    result.update(baseline_us=latency_us(baseline), fused_us=latency_us(fused))
    return result


if __name__ == "__main__":
    torch.manual_seed(42)
    print(
        json.dumps(
            [
                check(rows, dtype)
                for dtype in (torch.int32, torch.int64)
                for rows in (0, 1, 8, 32, 64)
            ],
            indent=2,
        )
    )
