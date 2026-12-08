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


def test_direct_draft_ring_matches_paged_slots_on_replay():
    if not is_ascend_950():
        pytest.skip("requires Ascend 950")

    page_size, ring_size, draft_width = 128, 256, 4
    seq_lens = torch.zeros(2, dtype=torch.int32, device="npu")
    requests = torch.tensor([2, 0], dtype=torch.int64, device="npu")
    valid_from = torch.zeros(3, dtype=torch.int64, device="npu")
    pages = torch.arange(1026, dtype=torch.int32, device="npu") % (
        ring_size // page_size
    )
    page_table = torch.empty((2, pages.numel()), dtype=torch.int32, device="npu")
    slots = torch.empty((12, 1, 256), dtype=torch.int32, device="npu")
    lengths = torch.empty((12, 1), dtype=torch.int32, device="npu")
    ref_slots, ref_lengths = torch.empty_like(slots), torch.empty_like(lengths)

    def build(indices, topk_lengths, *, ring=0):
        build_draft_swa_slots(
            seq_lens,
            requests,
            valid_from,
            page_table,
            indices,
            topk_lengths,
            window=128,
            draft_width=draft_width,
            page_size=page_size,
            ring_size=ring,
        )

    build(slots, lengths, ring=ring_size)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        build(slots, lengths, ring=ring_size)

    for prefixes, reqs, marks in (
        ([255, 0], [2, 0], [0, 0, 126]),
        ([131_072, 258], [0, 2], [131_010, 0, 255]),
        ([1, 17], [2, 0], [25, 0, 0]),
        ([0, 0], [2, 0], [0, 0, 0]),
    ):
        seq_lens.copy_(torch.tensor(prefixes))
        requests.copy_(torch.tensor(reqs))
        valid_from.copy_(torch.tensor(marks))
        page_table.copy_(
            requests.to(torch.int32)[:, None] * (ring_size // page_size) + pages
        )
        build(ref_slots, ref_lengths)
        # The new graph must derive physical slots without reading this table.
        page_table.fill_(-1)
        graph.replay()
        torch.testing.assert_close(slots.cpu(), ref_slots.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(lengths.cpu(), ref_lengths.cpu(), rtol=0, atol=0)
