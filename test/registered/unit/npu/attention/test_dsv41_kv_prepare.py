"""Runtime coverage and metadata lifetime for the fused V4.1 KV path."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.hardware_backend.npu.dsv4 import dsv41_kv_prepare as prep
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def fixture(rows=4):
    layer = SimpleNamespace(
        layer_id=2,
        compress_ratio=2,
        _v41f_cos_sin=torch.randn(32, 64),
        compressor=SimpleNamespace(
            norm=SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16), eps=1e-6)
        ),
        indexer=SimpleNamespace(
            owns_k=True,
            wk=SimpleNamespace(weight=torch.randn(128, 512, dtype=torch.bfloat16)),
            k_norm=SimpleNamespace(
                weight=torch.ones(128, dtype=torch.bfloat16), eps=1e-6
            ),
        ),
    )
    kv_cache = torch.full((4, 8, 1, 288), 19, dtype=torch.uint8)
    index_cache = torch.full((4, 8 * 68), 23, dtype=torch.uint8)
    pool = SimpleNamespace(
        layer_mapping={
            2: SimpleNamespace(
                compress_kv_pool=SimpleNamespace(layout=NPUDSV4KVLayout.V41_CMP_FP4)
            )
        },
        has_mqa_index_cache=lambda _: True,
        get_compress_buffer=lambda *_: kv_cache,
        get_mqa_index_cache=lambda _: index_cache,
        get_index_k_page_size=lambda _: 8,
    )
    return (
        layer,
        pool,
        torch.randn(rows, 512, dtype=torch.bfloat16),
        torch.arange(rows),
        torch.arange(rows, dtype=torch.int32),
    )


class TestDsv41KvPrepare(CustomTestCase):
    def test_live_metadata_and_normalized_latent(self):
        layer, pool, values, positions, slots = fixture()
        seen = []

        def transform(**kw):
            seen.append(kw)
            x = kw["x"].float()
            kw["out_bf16"].copy_(
                x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            )

        with patch.object(prep, "_compressed_transform", return_value=transform):
            latent, args = prep.try_prepare_compressed_kv(
                layer, values, positions, slots, pool
            )
        expected = values.float() * torch.rsqrt(
            values.float().square().mean(-1, keepdim=True) + 1e-6
        )
        torch.testing.assert_close(latent, expected.to(torch.bfloat16), atol=0, rtol=0)
        self.assertIs(args.positions, positions)
        self.assertIs(args.slots, slots)
        slots[0] = -1
        positions[0] = 7
        self.assertEqual(args.slots[0].item(), -1)
        self.assertEqual(args.positions[0].item(), 7)
        self.assertEqual(seen[0]["kv_cache"].shape, (4, 8, 288))

    def test_unsupported_contracts_do_not_write(self):
        for variant in ("layout", "slots", "positions", "weight", "packed"):
            with self.subTest(variant=variant):
                layer, pool, values, positions, slots = fixture()
                if variant == "layout":
                    pool.layer_mapping[2].compress_kv_pool.layout = (
                        NPUDSV4KVLayout.V41_MQSMLA_CMP_FP4
                    )
                elif variant == "slots":
                    slots = slots.long()
                elif variant == "positions":
                    positions = positions[:2]
                elif variant == "weight":
                    layer.indexer.wk.weight = layer.indexer.wk.weight.float()
                else:
                    pool.has_mqa_index_cache = lambda _: False
                cache = pool.get_compress_buffer(2, False).clone()
                with patch.object(
                    prep,
                    "_compressed_transform",
                    side_effect=AssertionError("unexpected launch"),
                ):
                    self.assertIsNone(
                        prep.try_prepare_compressed_kv(
                            layer, values, positions, slots, pool
                        )
                    )
                torch.testing.assert_close(
                    cache, pool.get_compress_buffer(2, False), atol=0, rtol=0
                )

    def test_empty_rows_launch_nothing(self):
        layer, pool, values, positions, slots = fixture(0)
        with patch.object(
            prep,
            "_compressed_transform",
            side_effect=AssertionError("unexpected launch"),
        ):
            latent, args = prep.try_prepare_compressed_kv(
                layer, values, positions, slots, pool
            )
        prep.store_prepared_index_k(layer.indexer, latent, args)
        self.assertEqual(latent.shape, (0, 512))

    def test_c1_bf16_projection_and_fallback(self):
        x = torch.randn(3, 32, dtype=torch.bfloat16)
        weight = torch.randn(512, 32, dtype=torch.bfloat16)
        compressor = SimpleNamespace(wkv=SimpleNamespace(weight=weight, bias=None))
        gemm = SimpleNamespace(bf16_gemm_nt=lambda a, b, out: out.copy_(a @ b.T))
        with patch.dict("sys.modules", {"deep_gemm": gemm}):
            actual = prep.try_project_c1(compressor, x)
        torch.testing.assert_close(actual, x @ weight.T, atol=0, rtol=0)
        compressor.wkv.bias = torch.ones(512)
        self.assertIsNone(prep.try_project_c1(compressor, x))
        compressor.wkv.bias = None
        compressor.wkv.weight = weight.float()
        self.assertIsNone(prep.try_project_c1(compressor, x))

    def test_index_projection_preserves_packed_page_view(self):
        layer, pool, values, positions, slots = fixture()
        args = prep.FusedIndexKInputs(
            positions, slots, layer._v41f_cos_sin, pool.get_mqa_index_cache(2), 8
        )
        seen = []
        gemm = SimpleNamespace(bf16_gemm_nt=lambda a, b, out: out.copy_(a @ b.T))
        with patch.dict("sys.modules", {"deep_gemm": gemm}), patch.object(
            prep, "_index_transform", return_value=lambda **kw: seen.append(kw)
        ):
            prep.store_prepared_index_k(layer.indexer, values, args)
        torch.testing.assert_close(
            seen[0]["x"], values @ layer.indexer.wk.weight.T, atol=0, rtol=0
        )
        self.assertEqual(seen[0]["kv_cache"].shape, (4, 8, 68))
        self.assertEqual(seen[0]["kv_cache"].data_ptr(), args.cache.data_ptr())
        self.assertIs(seen[0]["slot_mapping"], slots)


if __name__ == "__main__":
    unittest.main()
