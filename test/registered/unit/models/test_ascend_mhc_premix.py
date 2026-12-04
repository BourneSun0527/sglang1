# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.srt.hardware_backend.npu import mhc
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestAscendPremix(unittest.TestCase):
    def test_sdk_selects_backend_even_if_torch_reports_another_version(self):
        sdk = Mock()
        with patch.dict(sys.modules, {"sgl_kernel_npu.operators.utils.cann": sdk}):
            for runtime, build, expected in (
                ("9.3.0", None, "cann_recipes_infer_cann930"),
                ("9.3.0-beta.1", "9.2.0", "cann_recipes_infer_cann930"),
                ("9.2.1", "9.3.0", "cann_recipes_infer_cann920"),
                ("9.4.0", "9.3.0", "torch_native"),
            ):
                with (
                    self.subTest(runtime=runtime, build=build),
                    patch.object(torch.version, "cann", build, create=True),
                ):
                    sdk.detect_cann_version.return_value = runtime
                    self.assertEqual(mhc._default_mhc_pre_impl(), expected)

            sdk.detect_cann_version.side_effect = RuntimeError("missing SDK metadata")
            for build, expected in (
                (None, "auto"),
                ("9.3.0-beta.1", "cann_recipes_infer_cann930"),
            ):
                with (
                    self.subTest(build=build),
                    patch.object(torch.version, "cann", build, create=True),
                ):
                    self.assertEqual(mhc._default_mhc_pre_impl(), expected)

    def test_override_skips_detection_and_preserves_the_premix_contract(self):
        x = torch.ones(2, 4, 8, dtype=torch.bfloat16)
        previous_pre = torch.ones(2, 4)
        result = (x[:, 0].float(), object(), object(), object())
        recipes, registered = Mock(), Mock()
        recipes.npu_hc_pre_v2.return_value = result
        registered.mhc_pre_dpskv4.return_value = result
        hc = SimpleNamespace(
            cfg=SimpleNamespace(mult=4, sinkhorn_iters=20, eps=1e-6, rms_eps=1e-5),
            fn=object(),
            scale=object(),
            base=object(),
        )
        mhc.resolve_premix.cache_clear()
        self.addCleanup(mhc.resolve_premix.cache_clear)
        with (
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu._third_party.sgl_cann_recipes_infer": recipes,
                    "sgl_kernel_npu.operators.hyper_conn": registered,
                },
            ),
            patch.object(mhc, "_default_mhc_pre_impl", side_effect=AssertionError),
        ):
            fused = mhc.resolve_premix("cann_recipes_infer_cann930")
            self.assertIs(fused, mhc.resolve_premix("cann_recipes_infer_cann930"))
            y, *stats = fused(hc, x, previous_pre)
            recipes.npu_hc_pre_v2.assert_called_once_with(
                x,
                hc.fn,
                hc.scale,
                hc.base,
                previous_pre,
                hc_mult=4,
                hc_sinkhorn_iters=20,
                hc_eps=1e-6,
                norm_eps=1e-5,
            )
            torch.testing.assert_close(y, x[:, 0])
            self.assertEqual(tuple(stats), result[1:])
            self.assertIs(
                mhc.resolve_premix("torch_native")(hc, x, previous_pre), result
            )
            registered.mhc_pre_dpskv4.assert_called_once_with(
                x,
                hc.fn,
                hc.scale,
                hc.base,
                4,
                20,
                1e-6,
                1e-5,
                pre_mix=previous_pre,
                return_pre=True,
                impl="torch_native",
            )
