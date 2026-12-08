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


def test_528b_commit_matches_per_layer_writer_on_replay(monkeypatch):
    """The complete packed ring, including the sink, must match the old writer."""
    if not is_ascend_950():
        pytest.skip("requires Ascend 950")

    from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
        DSV4NPUTokenToKVPool,
        DSV41NPUSingleKVPool,
    )

    def draft_pool():
        # Only the three SWA layers participate in context commit.
        pool = object.__new__(DSV4NPUTokenToKVPool)
        pool.request_window = None
        pool.swa_req_ring_size = 128
        pool._stage_start = 0
        pool._npu_window_generation = "v41"
        pool.qk_nope_head_dim, pool.qk_rope_head_dim = 448, 64
        ring = object.__new__(DSV41NPUSingleKVPool)
        ring.layout, ring.size = NPUDSV4KVLayout.V41_SWA_FP8, 256
        ring.kv_buffer = [
            torch.full((257, 528), 71, dtype=torch.uint8, device="npu")
            for _ in range(3)
        ]
        pool.swa_kv_pool = ring
        return pool

    ref, opt = draft_pool(), draft_pool()
    slots = torch.tensor([0, 127, 128, -1], device="npu", dtype=torch.int32)
    pos = torch.arange(4, device="npu", dtype=torch.int64)
    keys = [torch.randn(4, 512, device="npu", dtype=torch.bfloat16) for _ in range(3)]
    weights = [torch.randn(512, device="npu", dtype=torch.bfloat16) for _ in keys]
    freqs = torch.polar(torch.ones(64, 32), torch.randn(64, 32)).to("npu")
    tables = [freqs, freqs, freqs.clone()]
    arguments = {
        "layer_ids": [0, 1, 2],
        "swa_loc": slots,
        "kvs": keys,
        "kv_weights": weights,
        "eps_list": [1e-5] * 3,
        "freqs_cis_list": tables,
        "positions": pos,
    }
    monkeypatch.setenv("SGLANG_NPU_DSV41_FUSED_COMMIT_KV", "1")
    monkeypatch.delenv("SGLANG_NPU_DSV41_DRAFT_SHARE_COMMIT_ROPE", raising=False)
    assert not opt.set_swa_key_buffer_radix_fused_norm_rope_stacked(**arguments)
    monkeypatch.setenv("SGLANG_NPU_DSV41_DRAFT_SHARE_COMMIT_ROPE", "1")

    def write_both():
        for i in range(3):
            ref.set_swa_key_buffer_radix_fused_norm_rope(
                i, slots, keys[i], weights[i], 1e-5, tables[i], pos
            )
        assert opt.set_swa_key_buffer_radix_fused_norm_rope_stacked(**arguments)

    write_both()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        write_both()
    for new_slots in ([0, -1, 127, 255], [-1, -1, 128, 0]):
        slots.copy_(torch.tensor(new_slots, dtype=slots.dtype))
        pos.add_(7)
        for key in keys:
            key.normal_()
        graph.replay()
        for a, b in zip(ref.swa_kv_pool.kv_buffer, opt.swa_kv_pool.kv_buffer):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
