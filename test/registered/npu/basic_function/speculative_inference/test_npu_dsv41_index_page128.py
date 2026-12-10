"""C1 page allocation and eager/decode/prefill page mapping use one geometry."""

from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    LowRatioCompressAscendBackendMixin as Backend,
)
from sglang.srt.hardware_backend.npu.attention.dsv4_prefill_graph import (
    Dsv41PrefillGraphMetadata,
)
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_memory_pool as pool_module
from sglang.srt.hardware_backend.npu.dsv4 import dsv41_c1_mqa, dsv41_c2_mqa
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


@pytest.mark.parametrize(
    "ratio,enabled,arch35,cp,disagg,available,full_page,expected",
    [
        (1, True, True, 1, "null", True, 512, 128),
        (2, True, True, 1, "null", True, 512, 64),
        (1, False, True, 1, "null", True, 512, 64),
        (1, True, False, 1, "null", True, 512, 64),
        (1, True, True, 2, "null", True, 512, 64),
        (1, True, True, 1, "prefill", True, 512, 64),
        (1, True, True, 1, "null", False, 512, 64),
        (1, True, True, 1, "null", True, 64, 64),
    ],
)
def test_pool_selects_page128_only_for_supported_c1(
    monkeypatch, ratio, enabled, arch35, cp, disagg, available, full_page, expected
):
    monkeypatch.setattr(pool_module, "is_npu_arch35", lambda: arch35)
    monkeypatch.setattr(
        pool_module, "get_parallel", lambda: SimpleNamespace(attn_cp_size=cp)
    )
    monkeypatch.setattr(
        pool_module, "get_disagg", lambda: SimpleNamespace(disaggregation_mode=disagg)
    )
    monkeypatch.setattr(
        dsv41_c1_mqa, "c1_mqa_ops", lambda: object() if available else None
    )
    monkeypatch.setattr(
        dsv41_c2_mqa, "c2_mqa_ops", lambda: object() if available else None
    )
    factory = Mock(return_value=SimpleNamespace())
    monkeypatch.setattr(pool_module, "DSV41NPUIndexerPool", factory)
    owner = SimpleNamespace(_is_v41_model=lambda: True, page_size=full_page)
    with (
        envs.SGLANG_NPU_DSV41_C1_DEEPGEMM_INDEXER.override(True),
        envs.SGLANG_NPU_DSV41_C2_DEEPGEMM_INDEXER.override(True),
        envs.SGLANG_OPT_NPU_DSV41_C1_PAGE128.override(enabled),
    ):
        # The real low-ratio constructor omits global_page_size.
        pool_module.DSV4NPUTokenToKVPool._make_indexer_pool(
            owner,
            2048,
            64,
            torch.bfloat16,
            128,
            1,
            "cpu",
            False,
            force_fp4=True,
            compress_ratio=ratio,
        )
    assert factory.call_args.args[1] == expected
    assert factory.call_args.kwargs["kernel_page_size"] == expected


def test_eager_and_replay_use_pool_geometry_and_keep_addresses():
    backend = SimpleNamespace(
        page_size=512,
        token_to_kv_pool=SimpleNamespace(
            index_pools={
                1: SimpleNamespace(page_size=128),
                2: SimpleNamespace(page_size=64),
            }
        ),
        _pre_layer0_share_metadata=lambda: False,
        _dsv41_low_ratios=lambda: [1, 2],
    )
    backend._dsv41_index_page_size = MethodType(Backend._dsv41_index_page_size, backend)
    fm = SimpleNamespace(block_tables=torch.tensor([[2, 0], [5, 3]], dtype=torch.int32))
    for ratio in (1, 2):
        Backend._set_dsv41_ratio_tables(backend, fm, ratio)
        table = getattr(fm, f"c{ratio}_index_page_table")
        assert table.shape == (2, 8)
        assert table.tolist() == [
            [8, 9, 10, 11, 0, 1, 2, 3],
            [20, 21, 22, 23, 12, 13, 14, 15],
        ]
    addresses = [getattr(fm, f"c{r}_index_page_table").data_ptr() for r in (1, 2)]
    fm.block_tables.add_(1)
    Backend._refresh_graph_dsv41_index_page_tables(backend, fm)
    for r, address in zip((1, 2), addresses):
        table = getattr(fm, f"c{r}_index_page_table")
        assert table.data_ptr() == address
        assert table[0].tolist() == [12, 13, 14, 15, 4, 5, 6, 7]
    # Prefill graph uses the same persistent tables and source physical pages.
    prefill = SimpleNamespace(
        full_block_table=fm.block_tables,
        index_page_tables={
            r: torch.empty_like(getattr(fm, f"c{r}_index_page_table")) for r in (1, 2)
        },
    )
    Dsv41PrefillGraphMetadata._refresh_index_page_tables(prefill, backend)
    for r in (1, 2):
        torch.testing.assert_close(
            prefill.index_page_tables[r],
            getattr(fm, f"c{r}_index_page_table"),
            atol=0,
            rtol=0,
        )


def test_pp_stage_without_local_index_source_keeps_default_geometry():
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DSV41_INDEX_PAGE_SIZE

    backend = SimpleNamespace(token_to_kv_pool=SimpleNamespace(index_pools={}))
    assert Backend._dsv41_index_page_size(backend, 1) == DSV41_INDEX_PAGE_SIZE
    assert Backend._dsv41_index_page_size(backend, 2) == DSV41_INDEX_PAGE_SIZE
