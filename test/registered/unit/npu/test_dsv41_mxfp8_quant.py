"""Projection activation contracts independent of the Ascend runtime."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4 import gemm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class _NPUView(torch.Tensor):
    # Only the device metadata is needed for the runtime dispatch predicate.
    @property
    def device(self):
        return SimpleNamespace(type="npu")


class TestDSV41MXFP8Quant(CustomTestCase):
    def test_cann_scale_algorithm_and_pair_order(self):
        # Distinct exponent bytes in each group catch both a pair swap and an
        # accidental transpose across tokens. CANN versions return 2D or 3D.
        for rows in (1, 3, 8):
            x = torch.zeros(rows, 256, dtype=torch.bfloat16)
            raw = torch.arange(rows * 8, dtype=torch.uint8).reshape(rows, 8)
            raw[:, :4] = torch.tensor([0, 255, 254, 1], dtype=torch.uint8)
            for alg in (None, 0, 1):

                def cann(value, *, dst_type, scale_alg=None):
                    self.assertEqual(scale_alg, alg)
                    self.assertEqual(dst_type, torch.float8_e4m3fn)
                    sf = raw if alg is None else raw.view(rows, 4, 2)
                    return value.to(dst_type), sf

                with (
                    patch.object(
                        torch.ops, "npu", SimpleNamespace(npu_dynamic_mx_quant=cann)
                    ),
                    envs.SGLANG_OPT_NPU_DSV41_FUSED_MXFP8_QUANT.override(True),
                ):
                    q, sf = gemm.quantize_for_deepgemm(x, scale_alg=alg)
                self.assertEqual(q.dtype, torch.float8_e4m3fn)
                self.assertEqual(sf.dtype, torch.int16)
                self.assertEqual(sf.shape, (rows, 4))
                self.assertEqual(sf.stride(), (1, rows))
                expected = raw[:, ::2].int() + 256 * raw[:, 1::2].int()
                torch.testing.assert_close(sf, expected.short())

    def test_only_aligned_default_algorithm_uses_packed_kernel(self):
        host = torch.zeros(2, 512, dtype=torch.bfloat16)
        x = host.as_subclass(_NPUView)
        self.enterContext(
            patch.object(gemm, "_packed_quant_kernel", return_value=object())
        )
        with envs.SGLANG_OPT_NPU_DSV41_FUSED_MXFP8_QUANT.override(False):
            self.assertFalse(gemm.can_fuse_mxfp8_quant(x))
        self.enterContext(envs.SGLANG_OPT_NPU_DSV41_FUSED_MXFP8_QUANT.override(True))
        self.assertTrue(gemm.can_fuse_mxfp8_quant(x))
        self.assertTrue(gemm.can_fuse_mxfp8_quant(x, 0))
        for value, alg in (
            (x, 1),
            (x.float(), None),
            (x[:, ::2], None),
            (x[:, :192].contiguous(), None),
            (x[:0], 0),
            (host, None),
        ):
            self.assertFalse(gemm.can_fuse_mxfp8_quant(value, alg))

    def test_global_flag_requires_projection_opt_in(self):
        x = torch.ones(2, 256, dtype=torch.bfloat16)
        rows = x.as_subclass(_NPUView)
        raw = torch.full((2, 4, 2), 127, dtype=torch.uint8)
        q = x.to(torch.float8_e4m3fn)
        layer = SimpleNamespace(_npu_deepgemm_weight=(q, raw))

        def cann(value, *, dst_type):
            return q, raw

        def packed(value):
            return (x * 2).to(torch.float8_e4m3fn), raw.view(torch.int16).squeeze(
                -1
            ).T.contiguous().T

        def consume(activation, weight):
            return activation[0].bfloat16()

        with (
            patch.object(torch.ops, "npu", SimpleNamespace(npu_dynamic_mx_quant=cann)),
            patch.object(gemm, "_packed_quant_kernel", return_value=packed),
            patch("sglang.kernels.ops.gemm.npu_deep_gemm.npu_fp8_gemm", consume),
            envs.SGLANG_OPT_NPU_DSV41_FUSED_MXFP8_QUANT.override(True),
        ):
            # DSpark and indexer projections keep the shared helper's default.
            torch.testing.assert_close(gemm.apply_fp8_projection(layer, rows)[0], x)
            engram, _ = gemm.apply_fp8_projection(
                layer, rows, fuse_activation_quant=True
            )
            torch.testing.assert_close(engram, x * 2)
            # QKV calls the quantizer directly after checking the mHC handoff.
            torch.testing.assert_close(
                gemm.quantize_for_deepgemm(rows)[0].bfloat16(), x * 2
            )

    def test_single_token_prepacked_view_needs_no_copy(self):
        q = torch.zeros(1, 256, dtype=torch.float8_e4m3fn)
        raw = torch.arange(8, dtype=torch.uint8).view(1, 4, 2)
        layer = SimpleNamespace(_npu_deepgemm_weight=(q, raw))

        def consume(activation, weight):
            values, words = activation
            self.assertIs(values, q)
            self.assertEqual(words.data_ptr(), raw.data_ptr())
            self.assertEqual(words.stride(), (1, 1))
            return torch.zeros(1, 1, dtype=torch.bfloat16)

        with patch("sglang.kernels.ops.gemm.npu_deep_gemm.npu_fp8_gemm", consume):
            gemm.apply_fp8_projection(layer, (q, raw))


if __name__ == "__main__":
    unittest.main()
