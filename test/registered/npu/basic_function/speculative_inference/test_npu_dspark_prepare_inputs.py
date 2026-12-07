from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.speculative import cache_locs
from sglang.srt.hardware_backend.npu.utils import is_ascend_950
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


@pytest.mark.parametrize("width,row_padding", [(4, 0), (5, 16)])
def test_dspark_verify_window_assigns_slots_positions_and_anchor(width, row_padding):
    if not is_ascend_950():
        pytest.skip("requires Ascend 950")

    batch, pool_len = 8, 131_200
    row_stride = pool_len + row_padding
    table = torch.arange(2 * batch * row_stride, dtype=torch.int32, device="npu")
    table = table.view(2 * batch, row_stride)[:, :pool_len]
    requests = torch.arange(batch, device="npu", dtype=torch.int64) * 2 + 1
    starts = 130_992 + requests
    bonus = 100 + requests
    positions = torch.empty((batch, width), device="npu", dtype=torch.int64)
    anchors = torch.full((batch, width + 1), -7, device="npu", dtype=torch.int64)
    offsets = torch.arange(width, device="npu", dtype=torch.int64)

    def run():
        return cache_locs.assign_extend_cache_locs_uniform_func(
            requests,
            table,
            starts,
            batch,
            width,
            requests.device,
            positions_out=positions,
            anchor_src=bonus,
            anchor_out=anchors[:, :width],
        )

    def verify(out):
        expected_pos = starts[:, None] + offsets
        expected_slots = table[requests[:, None], expected_pos].reshape(-1)
        assert out.dtype == torch.int32
        torch.testing.assert_close(out, expected_slots, rtol=0, atol=0)
        torch.testing.assert_close(positions, expected_pos, rtol=0, atol=0)
        torch.testing.assert_close(anchors[:, 0], bonus, rtol=0, atol=0)
        assert torch.all(anchors[:, 1:] == -7)

    with patch.object(
        cache_locs,
        "assign_extend_cache_locs_func",
        side_effect=AssertionError("expected fused NPU dispatch"),
    ):
        verify(run())
        if width == 4:
            graph = torch.npu.NPUGraph()
            torch.npu.synchronize()
            with torch.npu.graph(graph):
                out = run()
            starts.add_(3)
            bonus.add_(29)
            graph.replay()
            verify(out)
