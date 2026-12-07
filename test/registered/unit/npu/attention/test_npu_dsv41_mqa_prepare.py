"""MQA query preparation preserves scale bytes, BF16 rounding and cache history."""

import importlib.util
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.ascend_mqa_prepare import prepare_mqa_inputs
from sglang.kernels.ops.kvcache.dsv41_npu_index_cache import copy_dsv41_index_to_blocked
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMQAPrepare(CustomTestCase):
    def test_dense_and_sparse_scale_bytes_with_strided_inputs(self):
        rows, heads = 5, 7
        q_scale = torch.arange(rows * 2 * heads * 2 * 2 * 4).to(torch.uint8)
        q_scale = q_scale.view(rows * 2, heads * 2, 2, 4)[::2, ::2, :, ::2]
        weights = torch.linspace(-7, 9, rows * heads * 4)
        weights = weights.view(rows * 2, heads * 2)[::2, ::2]
        expected_scale = q_scale.contiguous().view(torch.int16).reshape(-1, 2)
        for dense in (False, True):
            with self.subTest(dense=dense):
                scale, scaled_weights = prepare_mqa_inputs(
                    q_scale, weights, 0.011048543456, dense=dense
                )
                torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)
                self.assertEqual(scale.stride(), (1, rows * heads) if dense else (2, 1))
                torch.testing.assert_close(
                    scaled_weights,
                    (weights * 0.011048543456).to(torch.bfloat16),
                    rtol=0,
                    atol=0,
                )

    def test_weight_scale_retains_bf16_rounding(self):
        weights = torch.linspace(-3.0, 3.0, 256).to(torch.bfloat16).view(8, 32)
        scale = 0.08838834764831845
        _, actual = prepare_mqa_inputs(
            torch.zeros((8, 32, 2, 2), dtype=torch.uint8),
            weights,
            scale,
            dense=True,
        )
        torch.testing.assert_close(actual, weights * scale, rtol=0, atol=0)
        self.assertEqual(actual.dtype, torch.bfloat16)

    def test_first_query_chunk_copies_all_new_slots_and_preserves_other_pages(self):
        combined = torch.arange(3 * 128 * 68).remainder(251).to(torch.uint8)
        combined = combined.view(3, 128, 1, 68)
        blocked = torch.full((6, 64, 1, 68), 255, dtype=torch.uint8)
        slots = torch.tensor(
            [0, 200, 15, 200, 16, 200, 63, 200, 64, 200, 127, 200, -1, 200]
        )[::2]
        expected = blocked.clone()
        copy_dsv41_index_to_blocked(combined, expected, slots)
        q_scale = torch.zeros((1, 2, 2, 2), dtype=torch.uint8)
        weights = torch.ones((1, 2), dtype=torch.bfloat16)
        prepare_mqa_inputs(
            q_scale,
            weights,
            1.0,
            dense=True,
            combined=combined,
            blocked=blocked,
            slots=slots,
        )
        torch.testing.assert_close(blocked, expected, rtol=0, atol=0)
        combined.zero_()
        prepare_mqa_inputs(q_scale, weights, 1.0, dense=True)
        torch.testing.assert_close(blocked, expected, rtol=0, atol=0)

    def test_empty_query_can_still_publish_new_cache_rows(self):
        combined = torch.full((1, 64, 1, 68), 17, dtype=torch.uint8)
        blocked = torch.zeros_like(combined)
        scale, weights = prepare_mqa_inputs(
            torch.empty((0, 4, 2, 2), dtype=torch.uint8),
            torch.empty((0, 4), dtype=torch.bfloat16),
            1.0,
            dense=False,
            combined=combined,
            blocked=blocked,
            slots=torch.tensor([3]),
        )
        self.assertEqual(scale.shape, (0, 2))
        self.assertEqual(weights.shape, (0, 4))
        self.assertEqual(blocked.count_nonzero().item(), 68)

    def test_cache_arguments_must_be_complete(self):
        with self.assertRaisesRegex(ValueError, "together"):
            prepare_mqa_inputs(
                torch.zeros((1, 4, 2, 2), dtype=torch.uint8),
                torch.ones((1, 4), dtype=torch.bfloat16),
                1.0,
                dense=True,
                slots=torch.tensor([3]),
            )

    def test_fake_capture_preserves_dense_and_sparse_scale_strides(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            q_scale = torch.empty((32, 16, 2, 2), dtype=torch.uint8)
            weights = torch.empty((32, 16), dtype=torch.bfloat16)
            for dense in (False, True):
                scales, scaled_weights = prepare_mqa_inputs(
                    q_scale, weights, 0.011048543456, dense=dense
                )
                self.assertEqual(scales.shape, (512, 2))
                self.assertEqual(scales.stride(), (1, 512) if dense else (2, 1))
                self.assertEqual(scaled_weights.shape, weights.shape)
                self.assertEqual(scaled_weights.dtype, torch.bfloat16)

    def test_single_device_launch_covers_slots_beyond_the_query_chunk(self):
        # Exercise the real launcher's grid math with a kernel boundary that
        # writes only the slots/queries covered by that grid. Choosing query
        # rows alone would silently leave later cache pages unpublished.
        import sglang.kernels.ops.attention.dsv4.ascend_mqa_prepare as prepare_module

        fake_triton = ModuleType("triton")
        fake_triton.jit = lambda fn: fn
        fake_triton.cdiv = lambda n, d: (n + d - 1) // d
        fake_tl = ModuleType("triton.language")
        fake_tl.constexpr = object()
        helper_name = "sglang.kernels.ops.kvcache.dsv41_npu_index_cache_triton"
        fake_helper = ModuleType(helper_name)
        fake_helper._copy_index_rows_to_blocked = lambda *args: None
        path = Path(prepare_module.__file__).with_name("ascend_mqa_prepare_triton.py")
        spec = importlib.util.spec_from_file_location("mqa_prepare_launch_test", path)
        launcher = importlib.util.module_from_spec(spec)
        with patch.dict(
            "sys.modules",
            {
                "triton": fake_triton,
                "triton.language": fake_tl,
                helper_name: fake_helper,
            },
        ):
            spec.loader.exec_module(launcher)

        launches = []

        class DeviceKernel:
            def __getitem__(self, grid):
                def run(
                    q_scale,
                    weights,
                    scales,
                    scaled_weights,
                    combined,
                    blocked,
                    slots,
                    **kw,
                ):
                    launches.append(grid)
                    query_limit = min(grid[0] * kw["PREP_BLOCK"], weights.numel())
                    scales[:query_limit].copy_(
                        q_scale.view(torch.int16).reshape(-1, 2)[:query_limit]
                    )
                    scaled_weights.flatten()[:query_limit].copy_(
                        (
                            weights.float().flatten()[:query_limit] * kw["WEIGHT_SCALE"]
                        ).to(torch.bfloat16)
                    )
                    slot_limit = min(grid[0] * kw["COPY_BLOCK"], slots.numel())
                    copy_dsv41_index_to_blocked(combined, blocked, slots[:slot_limit])

                return run

        launcher._prepare_mqa_inputs = DeviceKernel()
        q_scale = torch.arange(8).to(torch.uint8).view(1, 2, 2, 2)
        weights = torch.ones((1, 2), dtype=torch.bfloat16)
        scales = torch.empty_strided((2, 2), (1, 2), dtype=torch.int16)
        scaled_weights = torch.empty_like(weights)
        combined = torch.full((5, 64, 1, 68), 17, dtype=torch.uint8)
        blocked = torch.zeros_like(combined)
        slots = torch.arange(257)
        launcher.prepare_mqa_inputs_npu(
            q_scale, weights, 0.125, scales, scaled_weights, combined, blocked, slots
        )
        torch.testing.assert_close(scales, q_scale.view(torch.int16).reshape(2, 2))
        torch.testing.assert_close(scaled_weights, weights * 0.125)
        self.assertEqual(blocked.count_nonzero().item(), 257 * 68)
        self.assertEqual(launches, [(65,)])


if __name__ == "__main__":
    unittest.main()
