"""Ascend 950 parity/replay and latency check for fused V4.1 KV preparation.

Run with the serving environment: python test/manual/kernels/check_dsv41_kv_prepare.py
Checks complete cache bytes, pre-RoPE latents, changing graph inputs, and -1
padding slots against the existing native pipeline before reporting latency.
"""

import json
from types import SimpleNamespace

import torch
import torch_npu
from sgl_kernel_npu.operators.indexer import indexer_prologue_k_dsl
from sglang.srt.hardware_backend.npu.dsv4.compressed_index_rope import (
    compressed_index_rope,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.dsv4.dsv41_flashmla_kv import store_flashmla_kv
from sglang.srt.hardware_backend.npu.dsv4.dsv41_kv_prepare import (
    store_prepared_index_k,
    try_prepare_compressed_kv,
    try_project_c1,
)


def graph_of(fn):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = fn()
    return graph, output


def latency(graph):
    for _ in range(10):
        graph.replay()
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(
        enable_timing=True
    )
    start.record()
    for _ in range(100):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 100


def check(rows, ratio):
    device = "npu"
    page_size, pages = 8, 16
    values = torch.randn(rows, 512, device=device, dtype=torch.bfloat16)
    pos = torch.arange(rows, device=device, dtype=torch.int64)
    slots = torch.arange(rows, device=device, dtype=torch.int32)
    angles = torch.randn(256, 32, device=device)
    cossin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    cos = angles.cos().repeat_interleave(2, -1).contiguous()
    sin = angles.sin().repeat_interleave(2, -1).contiguous()
    norm = SimpleNamespace(
        weight=torch.randn(512, device=device, dtype=torch.bfloat16), eps=1e-6
    )
    indexer = SimpleNamespace(
        owns_k=True,
        wk=SimpleNamespace(
            weight=torch.randn(128, 512, device=device, dtype=torch.bfloat16) * 0.04
        ),
        k_norm=SimpleNamespace(
            weight=torch.randn(128, device=device, dtype=torch.bfloat16), eps=1e-6
        ),
    )
    layer = SimpleNamespace(
        layer_id=2,
        compress_ratio=ratio,
        compressor=SimpleNamespace(norm=norm),
        indexer=indexer,
        _v41f_cos_sin=cossin,
    )
    cache = torch.full((pages, page_size, 1, 288), 42, device=device, dtype=torch.uint8)
    index_cache = torch.full(
        (pages, page_size * 68), 42, device=device, dtype=torch.uint8
    )
    reference_cache, reference_index = cache.clone(), index_cache.clone()
    pool = SimpleNamespace(
        layer_mapping={
            2: SimpleNamespace(
                compress_kv_pool=SimpleNamespace(layout=NPUDSV4KVLayout.V41_CMP_FP4)
            )
        },
        has_mqa_index_cache=lambda _: True,
        get_compress_buffer=lambda *_: cache,
        get_mqa_index_cache=lambda _: index_cache,
        get_index_k_page_size=lambda _: page_size,
    )
    wk_nz = torch_npu.npu_format_cast(indexer.wk.weight, torch_npu.Format.FRACTAL_NZ)
    k_norm_fp32 = indexer.k_norm.weight.float()

    def original():
        latent = torch_npu.npu_rms_norm(values, norm.weight, norm.eps)[0]
        rotated, (c, s, index_slots) = compressed_index_rope(
            latent, pos, slots, cos, sin
        )
        store_flashmla_kv(rotated, reference_cache, slots)
        indexer_prologue_k_dsl(
            latent=latent,
            wk=wk_nz,
            norm_weight=k_norm_fp32,
            rope_sin=s,
            rope_cos=c,
            cache_index=index_slots,
            norm_eps=indexer.k_norm.eps,
            k_cache=reference_index[:, None, None, :],
            k_scale_cache=None,
            storage_mode=1,
            combined_block_size=page_size,
        )
        return latent

    def fused():
        result = try_prepare_compressed_kv(layer, values, pos, slots, pool)
        assert result is not None, "fused path did not match the fixture"
        latent, inputs = result
        store_prepared_index_k(indexer, latent, inputs)
        return latent

    reference_graph, expected = graph_of(original)
    fused_graph, actual = graph_of(fused)
    for iteration in range(4):
        values.normal_()
        # live -> padded -> live at the same row must retain graph correctness.
        slots.copy_(
            torch.randperm(pages * page_size, device=device)[:rows].to(torch.int32)
        )
        if iteration % 2 == 0:
            slots[::3] = -1
        pos.copy_(torch.randint(0, 256, (rows,), device=device))
        cache.fill_(42)
        index_cache.fill_(42)
        reference_cache.fill_(42)
        reference_index.fill_(42)
        reference_graph.replay()
        fused_graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(cache, reference_cache, atol=0, rtol=0)
        torch.testing.assert_close(index_cache, reference_index, atol=0, rtol=0)
    return {
        "rows": rows,
        "ratio": ratio,
        "original_us": latency(reference_graph),
        "fused_us": latency(fused_graph),
    }


def check_c1_projection():
    x = torch.randn(32, 5120, device="npu", dtype=torch.bfloat16)
    linear = torch.nn.Linear(5120, 512, bias=False, device="npu", dtype=torch.bfloat16)
    actual = try_project_c1(SimpleNamespace(wkv=linear), x)
    assert actual is not None
    torch.testing.assert_close(actual, linear(x), rtol=0.015625, atol=0.015625)


if __name__ == "__main__":
    check_c1_projection()
    print(
        json.dumps(
            [check(rows, ratio) for rows, ratio in ((24, 2), (32, 1), (1, 1), (64, 2))],
            indent=2,
        )
    )
