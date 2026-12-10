"""Ascend 950 C2 parity and graph replay benchmark against native CompressorV2.

Run python test/manual/kernels/check_dsv41_c2_source.py in the serving environment.
Times include the split-DSA BF16 head output on both paths. Weight preparation,
input updates, parity checks and state initialization are outside captured work.
"""

import json
from itertools import accumulate
from types import SimpleNamespace

import deep_gemm
import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.attention import compressor_v2

from sglang.srt.hardware_backend.npu.dsv4.dsv41_c2_source import (
    compress_packed_source,
    invalidate_packed_source_weights,
    prepare_packed_source_weights,
    project_packed_source,
)


def capture(fn):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = fn()
    return graph, outputs


def replay_us(graph):
    for _ in range(10):
        graph.replay()
    begin = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    begin.record()
    for _ in range(100):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 10


def check(batch, width):
    tokens = batch * width
    capacity = min(tokens, tokens // 2 + batch)
    ring = 2 if width == 1 else 8

    def bf16(rows):
        return torch.randn(rows, 5120, device="npu", dtype=torch.bfloat16)

    def ids(values):
        return torch.tensor(values, device="npu", dtype=torch.int32)

    x = bf16(tokens)
    gate, kv = bf16(512) / 5120**0.5, bf16(512) / 5120**0.5
    heads = bf16(32) / 5120**0.5
    layer = SimpleNamespace(
        compress_ratio=2,
        compressor=SimpleNamespace(
            wgate=SimpleNamespace(weight=gate),
            wkv=SimpleNamespace(weight=kv),
            use_fused_gate=False,
        ),
        indexer=SimpleNamespace(owns_k=True),
        _dsa_head_weight=heads,
    )
    assert prepare_packed_source_weights(layer)
    state = torch.randn(batch + 1, ring, 1024, device="npu", dtype=torch.float32)
    expected_state = state.clone()
    pool = SimpleNamespace(state_cache_3d=state)
    fm = SimpleNamespace(
        seqused=ids([width] * batch),
        start_pos=ids([7 + i for i in range(batch)]),
        actual_seq_lengths_q_pa=ids(list(range(0, tokens + 1, width))),
        dsv4_cycle_state_block_table=ids(list(range(batch, 0, -1))),
        dsv4_max_input_capacity=width,
        positions_cmp_padding_c2=torch.zeros(capacity, device="npu", dtype=torch.int64),
        c2_loc=ids(list(range(capacity))),
    )

    def baseline():
        weights = x.new_empty((tokens, 32))
        deep_gemm.bf16_gemm_nt(x, heads, weights)
        latent = compressor_v2(
            x=x,
            wkv=kv,
            wgate=gate,
            state_cache=expected_state,
            cmp_ratio=2,
            state_block_table=fm.dsv4_cycle_state_block_table,
            cu_seqlens=fm.actual_seq_lengths_q_pa,
            seqused=fm.seqused,
            start_pos=fm.start_pos,
        )
        return latent, weights

    def packed():
        projection = project_packed_source(layer, x)
        assert projection is not None
        weights = projection.head_weights.to(torch.bfloat16)
        latent = compress_packed_source(projection, fm, pool)
        assert latent is not None
        return latent, weights

    old, (expected, expected_heads) = capture(baseline)
    new, (actual, actual_heads) = capture(packed)
    assert actual.shape == expected.shape == (capacity, 512)
    assert actual.dtype == expected.dtype == torch.bfloat16
    state.normal_()
    expected_state.copy_(state)
    valid_rows = []
    for case in ("full", "rollback", "ragged", "idle", "reload"):
        # Keep state across replays. The rollback step replaces rejected draft
        # positions, including a pair whose even member was previously accepted.
        starts = [7 + i for i in range(batch)]
        used = [width] * batch
        lengths = used.copy()
        banks = list(range(batch, 0, -1))
        if case == "rollback":
            starts = [
                s + (width // 2 if i % 2 == 0 else 0) for i, s in enumerate(starts)
            ]
        if case == "ragged":
            banks.reverse()
            used = [(i % width) + 1 for i in range(batch)]
            used[-1] = 0
            lengths = used.copy()
            lengths[-1] = tokens - sum(used)
        if case == "idle":
            used = [0] * batch
        if case == "reload":
            invalidate_packed_source_weights(layer)
            gate.neg_()
            kv.neg_()
            heads.neg_()
            assert prepare_packed_source_weights(layer)
        x.normal_()
        fm.start_pos.copy_(ids(starts))
        fm.seqused.copy_(ids(used))
        fm.dsv4_cycle_state_block_table.copy_(ids(banks))
        fm.actual_seq_lengths_q_pa.copy_(ids([0, *accumulate(lengths)]))
        count = sum((s + n) // 2 - s // 2 for s, n in zip(starts, used))
        old.replay()
        new.replay()
        torch.npu.synchronize()
        # Native TH padding is unspecified. All banks, including inactive
        # banks and every rejected-token slot, are compared in full.
        torch.testing.assert_close(
            actual[:count], expected[:count], rtol=0.008, atol=1e-4
        )
        torch.testing.assert_close(actual_heads, expected_heads, rtol=0.008, atol=1e-4)
        torch.testing.assert_close(state, expected_state, rtol=1e-4, atol=1e-4)
        valid_rows.append(count)
    return dict(
        batch=batch,
        width=width,
        capacity=capacity,
        valid_rows=valid_rows,
        native_us=replay_us(old),
        packed_us=replay_us(new),
    )


if __name__ == "__main__":
    torch.manual_seed(41)
    print(json.dumps([check(*case) for case in ((8, 4), (32, 1), (1, 1))], indent=2))
