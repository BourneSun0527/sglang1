import pytest
import torch

from sglang.srt.hardware_backend.npu.dsv4.draft_swa_indices import build_draft_swa_slots
from sglang.srt.hardware_backend.npu.utils import is_ascend_950
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


def test_draft_swa_slots_refresh_on_graph_replay():
    if not is_ascend_950():
        pytest.skip("requires Ascend 950")

    # A three-request graph bucket carries two requests. The second request
    # starts idle and becomes live on replay, while the last stays padded.
    seq_lens = torch.tensor([130, 0], dtype=torch.int32, device="npu")
    requests = torch.tensor([2, 0], dtype=torch.int64, device="npu")
    valid_from = torch.tensor([255, 0, 127], dtype=torch.int64, device="npu")
    page_table = torch.tensor([[8, 3, 5], [0, 7, 12]], dtype=torch.int32, device="npu")
    slots = torch.empty((12, 1, 256), dtype=torch.int32, device="npu")
    lengths = torch.empty((12, 1), dtype=torch.int32, device="npu")

    def build():
        build_draft_swa_slots(
            seq_lens,
            requests,
            valid_from,
            page_table,
            slots,
            lengths,
            window=128,
            draft_width=4,
            page_size=128,
        )

    def check(active_rows):
        expected_slots = torch.full_like(slots, -1, device="cpu")
        expected_lengths = torch.zeros_like(lengths, device="cpu")
        for row, values in active_rows:
            expected_slots[row : row + 4, 0, : len(values)] = torch.tensor(values)
            expected_lengths[row : row + 4] = len(values)
        torch.testing.assert_close(slots.cpu(), expected_slots, rtol=0, atol=0)
        torch.testing.assert_close(lengths.cpu(), expected_lengths, rtol=0, atol=0)

    first = (0, [1151, 384, 385, 386, 387, 388, 389])
    build()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        build()
    graph.replay()
    check([first])

    seq_lens[1] = 258
    graph.replay()
    check([first, (4, [1023, 1536, 1537, 1538, 1539, 1540, 1541])])

    seq_lens[1] = 0
    graph.replay()
    check([first])
