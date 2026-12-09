"""Parity test for the fused DSpark ring commit-inject layout kernel."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")

try:  # pragma: no cover - import guard for CPU-only hosts
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except Exception:  # pragma: no cover
    _HAS_NPU = False


@unittest.skipUnless(_HAS_NPU, "NPU required")
class TestRingCommitInjectLayout(unittest.TestCase):
    def test_matches_torch_reference(self):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            build_ring_commit_inject_layout,
            build_ring_commit_inject_layout_triton,
        )

        device = "npu"
        bs, stride, ring_stride = 8, 4, 64
        req_pool = torch.arange(bs, dtype=torch.int64, device=device)
        prefix = torch.tensor(
            [0, 1, 5, 63, 64, 65, 127, 128], dtype=torch.int32, device=device
        )
        block_pos = torch.arange(stride, dtype=torch.int64, device=device)
        commit = torch.tensor(
            [0, 1, 2, 3, 4, 4, 1, 3], dtype=torch.int32, device=device
        )

        ref = build_ring_commit_inject_layout(
            req_pool_indices=req_pool,
            prefix_lens=prefix,
            block_pos_offsets=block_pos,
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
        )
        got = build_ring_commit_inject_layout_triton(
            req_pool_indices=req_pool,
            prefix_lens=prefix,
            block_pos_offsets=block_pos,
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
        )

        torch.testing.assert_close(got.positions, ref.positions)
        torch.testing.assert_close(got.swa_loc, ref.swa_loc)

    def test_captures_and_replays(self):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            BuildRingCommitInjectLayout,
            build_ring_commit_inject_layout,
        )

        device = "npu"
        bs, stride, ring_stride = 8, 4, 64
        req_pool = torch.arange(bs, dtype=torch.int64, device=device)
        prefix = torch.tensor(
            [0, 1, 5, 63, 64, 65, 127, 128], dtype=torch.int32, device=device
        )
        block_pos = torch.arange(stride, dtype=torch.int64, device=device)
        commit = torch.tensor(
            [0, 1, 2, 3, 4, 4, 1, 3], dtype=torch.int32, device=device
        )

        inputs = dict(
            req_pool_indices=req_pool,
            prefix_lens=prefix,
            block_pos_offsets=block_pos,
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
        )

        flag = envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT
        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        with flag.override(True), patch.object(
            BuildRingCommitInjectLayout,
            "triton",
            wraps=BuildRingCommitInjectLayout.triton,
        ) as fused:
            BuildRingCommitInjectLayout.execute(**inputs)
            fused.assert_called_once()
            torch.npu.synchronize()
            fused.reset_mock()
            with torch.npu.graph(graph, stream=stream):
                got = BuildRingCommitInjectLayout.execute(**inputs)
            fused.assert_called_once()
        torch.npu.synchronize()

        # Reuse the captured tensors with different wraparound and commit masks.
        prefix.add_(63)
        commit.copy_(commit.flip(0))
        ref = build_ring_commit_inject_layout(**inputs)
        graph.replay()
        torch.npu.synchronize()

        torch.testing.assert_close(got.positions, ref.positions)
        torch.testing.assert_close(got.swa_loc, ref.swa_loc)

    def test_static_verify_replays_with_staged_positions(self):
        from sglang.srt.speculative.dspark_components import dspark_kv_inject

        device = "npu"
        bs, stride = 8, 4
        offsets = torch.arange(stride, device=device)
        positions = (torch.arange(bs, device=device)[:, None] * 63 + offsets).flatten()
        slots = torch.arange(bs, device=device).repeat_interleave(stride)
        commit_lens = torch.tensor([0, 1, 2, 3, 4, 4, 1, 3], device=device)
        cache_loc = torch.zeros_like(positions)
        pool = SimpleNamespace(swa_req_ring_size=64, sliding_window=32)
        injector = dspark_kv_inject.TargetHiddenKvInjector(
            draft_model=None,
            draft_model_runner=None,
            model_runner=None,
            device=device,
            verify_num_draft_tokens=stride,
            block_pos_offsets=offsets,
        )

        def run():
            return injector.committed_swa_loc(
                pool=pool,
                cache_loc=cache_loc,
                cache_loc_2d=cache_loc.view(bs, stride),
                positions=positions,
                state_slot=slots,
                commit_lens=commit_lens,
            )

        flag = envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT
        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        with flag.override(True), patch.object(
            dspark_kv_inject,
            "committed_ring_swa_locations",
            wraps=dspark_kv_inject.committed_ring_swa_locations,
        ) as fused:
            run()
            fused.assert_called_once()
            torch.npu.synchronize()
            fused.reset_mock()
            with torch.npu.graph(graph, stream=stream):
                got = run()
            fused.assert_called_once()

        positions.sub_(1)
        commit_lens.copy_(commit_lens.flip(0))
        torch.npu.synchronize()
        graph.replay()
        with flag.override(False):
            ref = run()
        torch.testing.assert_close(got, ref, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
