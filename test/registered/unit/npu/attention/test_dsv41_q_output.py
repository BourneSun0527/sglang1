"""CPU contracts at the DSA projection / Ascend transform boundary."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.hardware_backend.npu.dsv4 import dsv41_dsa_projection as projection
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def layer_fixture(attention_heads=64):
    return SimpleNamespace(
        n_local_heads=attention_heads,
        head_dim=512,
        indexer=SimpleNamespace(n_heads=32, index_head_dim=128, rope_head_dim=64),
        _v41f_cos_sin=torch.randn(128, 64),
    )


class TestDsv41QOutput(CustomTestCase):
    def test_packed_source_heads_skip_the_standalone_gemm(self):
        layer = layer_fixture()
        layer.q_lora_rank = 1280
        layer._dsa_head_weight = object()
        layer._v41f_qkv_w = object()
        layer._v41f_qb_w = object()
        layer.kv_norm = layer.q_norm = SimpleNamespace(
            variance_epsilon=1e-6, weight=None
        )
        x = torch.zeros(2, 5120, dtype=torch.bfloat16)
        precomputed = torch.full((2, 32), 7, dtype=torch.bfloat16)
        head_calls = []

        def head_gemm(a, weight, out):
            head_calls.append(weight)
            out.fill_(9)

        modules = {
            "deep_gemm": SimpleNamespace(
                bf16_gemm_nt=head_gemm,
                fp8_gemm_nt=lambda a, w, out, **kw: out.zero_(),
            ),
            "tile_kernels.quant": SimpleNamespace(
                norm_forward_and_per_token_cast=lambda *a, **kw: (None,) * 4
            ),
        }
        npu = SimpleNamespace(
            current_stream=lambda: object(), stream=lambda _: nullcontext()
        )
        with (
            patch.dict("sys.modules", modules),
            patch.object(torch, "npu", npu, create=True),
            patch.object(projection, "decode_fast_path_enabled", return_value=False),
            patch.object(projection, "_transform", return_value=lambda **kw: None),
        ):
            for heads in (precomputed, None):
                _, result = projection.split_dsa_projection(
                    layer,
                    x,
                    None,
                    torch.arange(2, dtype=torch.int32),
                    torch.arange(2, dtype=torch.int32),
                    torch.empty(1, 8, 1, 528),
                    head_weights=heads,
                )
                if heads is not None:
                    self.assertIs(result.weights, precomputed)
                    self.assertEqual(head_calls, [])
                else:
                    self.assertTrue((result.weights == 9).all())
                    self.assertEqual(head_calls, [layer._dsa_head_weight])

    def test_invalid_precomputed_heads_fail_before_launch(self):
        with self.assertRaisesRegex(ValueError, "DSA head weights"):
            projection.split_dsa_projection(
                layer_fixture(),
                torch.zeros(2, 5120, dtype=torch.bfloat16),
                None,
                None,
                None,
                None,
                head_weights=torch.zeros(2, 32),
            )

    def test_strided_prefix_and_tail_cover_projection_once(self):
        layer = layer_fixture()
        for rows in (1, 8, 32, 64):
            with self.subTest(rows=rows):
                qb = torch.randn(rows, 36864, dtype=torch.bfloat16)
                positions = torch.arange(rows, dtype=torch.int32)
                launches = []
                with patch.object(
                    projection,
                    "_transform",
                    return_value=lambda **kw: launches.append(kw),
                ):
                    q, packed, scales = projection._pack_dsa_q(
                        layer, qb, positions, fuse_output=True
                    )
                (args,) = launches
                src, dst, index = args["attn_q"], args["out_attn_q"], args["x"]
                self.assertIs(args["positions"], positions)
                self.assertEqual(src.shape, (rows, 32, 1024))
                self.assertEqual(src.stride(), (36864 if rows > 1 else 32768, 1024, 1))
                self.assertEqual(index.shape, (rows, 32, 128))
                self.assertEqual(index.stride(), (36864 if rows > 1 else 4096, 128, 1))
                self.assertEqual(src.data_ptr(), qb.data_ptr())
                self.assertEqual(index.data_ptr(), qb.data_ptr() + 65536)
                self.assertEqual(q.shape, (rows, 64, 512))
                self.assertEqual(q.stride(), (32768, 512, 1))
                self.assertEqual(dst.data_ptr(), q.data_ptr())
                self.assertNotEqual(q.data_ptr(), src.data_ptr())
                self.assertEqual(dst.stride(), (32768, 1024, 1))
                self.assertEqual(packed.shape, (rows, 32, 64))
                self.assertEqual(scales.shape, (rows, 32, 2, 2))
                self.assertEqual(args["out_quant"].data_ptr(), packed.data_ptr())
                self.assertEqual(args["out_sf"].data_ptr(), scales.data_ptr())
                # Replay a write through each launch view and check the consumer layouts.
                for head in range(0, 32, 4):
                    dst[:, head : head + 4].copy_(src[:, head : head + 4])
                self.assertTrue(torch.equal(q.flatten(1), qb[:, :32768]))
                self.assertTrue(torch.equal(index.flatten(1), qb[:, 32768:]))

    def test_no_copy_extension_for_disabled_or_unsupported_geometry(self):
        for heads, enabled in ((64, False), (16, True)):
            with self.subTest(heads=heads, enabled=enabled):
                qb = torch.randn(3, heads * 512 + 4096, dtype=torch.bfloat16)
                launches = []
                with patch.object(
                    projection,
                    "_transform",
                    return_value=lambda **kw: launches.append(kw),
                ):
                    q, _, _ = projection._pack_dsa_q(
                        layer_fixture(heads), qb, torch.arange(3), fuse_output=enabled
                    )
                (args,) = launches
                self.assertIsNone(args.get("attn_q"))
                self.assertIsNone(args.get("out_attn_q"))
                self.assertTrue(q.is_contiguous())
                self.assertTrue(torch.equal(q.flatten(1), qb[:, :-4096]))

    def test_empty_rows_skip_transform(self):
        with patch.object(
            projection, "_transform", side_effect=AssertionError("empty launch")
        ):
            q, index = projection.split_dsa_projection(
                layer_fixture(),
                torch.empty(0, 5120, dtype=torch.bfloat16),
                None,
                torch.arange(0),
                None,
                None,
            )
        self.assertEqual(q.shape, (0, 64, 512))
        self.assertEqual(index.packed.shape, (0, 32, 64))
        self.assertEqual(index.scales.shape, (0, 32, 2, 2))
        self.assertEqual(index.weights.shape, (0, 32))

    def test_fallback_scale_buffer_fits_all_groups(self):
        layer = layer_fixture()
        layer.indexer.index_head_dim = 512
        qb = torch.empty(3, 32768 + 32 * 512, dtype=torch.bfloat16)
        launches = []
        with patch.object(
            projection, "_transform", return_value=lambda **kw: launches.append(kw)
        ):
            _, _, scales = projection._pack_dsa_q(
                layer, qb, torch.arange(3), fuse_output=True
            )
        (args,) = launches
        self.assertIsNone(args.get("attn_q"))
        self.assertEqual(args["out_sf"].shape, (3, 32, 16))
        self.assertEqual(scales.shape, (3, 32, 8, 2))


if __name__ == "__main__":
    unittest.main()
