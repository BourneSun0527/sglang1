"""Persistent C2 index bytes survive ring reuse and retain the Ascend MQA ABI."""

import unittest
from types import ModuleType
from unittest.mock import patch

import torch

from sglang.kernels.ops.kvcache.dsv41_npu_index_cache import copy_dsv41_index_to_blocked
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBlockedIndexCache(CustomTestCase):
    def test_strided_slots_are_materialized_for_the_device_pointer_contract(self):
        native = torch.full((3, 64, 1, 68), 7, dtype=torch.uint8)
        blocked = torch.zeros_like(native)
        slots = torch.tensor([0, 64, 1, 65])[::2]
        original_device = torch.Tensor.device

        class PointerKernel:
            def __getitem__(self, _grid):
                def launch(source, destination, slot_pointer, **_kwargs):
                    # Emulate the external device kernel's contiguous pointer
                    # reads, so a strided input would incorrectly copy slot 64.
                    physical_slots = slot_pointer.as_strided((2,), (1,))
                    with patch.object(torch.Tensor, "device", original_device):
                        copy_dsv41_index_to_blocked(source, destination, physical_slots)

                return launch

        module_name = "sglang.kernels.ops.kvcache.dsv41_npu_index_cache_triton"
        device_module = ModuleType(module_name)
        device_module.copy_index_to_blocked_kernel = PointerKernel()
        with (
            patch.dict("sys.modules", {module_name: device_module}),
            patch.object(
                torch.Tensor,
                "device",
                property(lambda _: torch.device("privateuseone")),
            ),
        ):
            copy_dsv41_index_to_blocked(native, blocked, slots)
        self.assertTrue(torch.all(blocked[1:] == 0))
        self.assertEqual(blocked[0].count_nonzero().item(), 2 * 68)

    def test_quantized_rows_keep_stripe_and_scale_lane_order(self):
        # Native pages hold all packed K bytes before all E8M0 scales.
        native = torch.arange(3 * 64 * 68).remainder(251).to(torch.uint8)
        native = native.view(3, 64, 1, 68)
        blocked = torch.full_like(native, 255)
        slots = torch.tensor([0, 15, 16, 31, 32, 63, 64, 127, -1])
        copy_dsv41_index_to_blocked(native, blocked, slots)

        expected = torch.full_like(blocked, 255).flatten()
        for slot in slots.tolist():
            if slot < 0:
                continue
            page, row = divmod(slot, 64)
            src = native[page].flatten()
            base = page * 4352
            for col in range(64):
                dst = base + (col // 32) * 2048 + row * 32 + col % 32
                expected[dst] = src[row * 64 + col]
            for group in range(4):
                dst = base + 4096 + (row // 16) * 64
                dst += (group // 2) * 32 + (row % 16) * 2 + group % 2
                expected[dst] = src[4096 + row * 4 + group]
        torch.testing.assert_close(blocked.flatten(), expected)

    def test_incremental_write_does_not_erase_earlier_pages(self):
        native = torch.full((3, 64, 1, 68), 7, dtype=torch.uint8)
        blocked = torch.zeros_like(native)
        copy_dsv41_index_to_blocked(native, blocked, torch.arange(64))
        saved = blocked[0].clone()
        # A compressor ring may be recycled; the companion owns its storage.
        native.fill_(23)
        copy_dsv41_index_to_blocked(native, blocked, torch.arange(64, 128))
        torch.testing.assert_close(blocked[0], saved)
        self.assertTrue(torch.all(blocked[1] == 23))
        self.assertTrue(torch.all(blocked[2] == 0))

    def test_native_128_row_pages_are_reblocked_into_64_rows(self):
        native = torch.zeros((2, 128, 1, 68), dtype=torch.uint8)
        raw = native.flatten(1)
        raw[0, 64 * 64 : 65 * 64] = 11
        raw[0, 128 * 64 + 64 * 4 : 128 * 64 + 65 * 4] = 19
        blocked = torch.zeros((4, 64, 1, 68), dtype=torch.uint8)
        copy_dsv41_index_to_blocked(native, blocked, torch.tensor([64]))
        self.assertTrue(torch.all(blocked[0] == 0))
        flat = blocked[1].flatten()
        self.assertTrue(torch.all(flat[:32] == 11))
        self.assertTrue(torch.all(flat[2048:2080] == 11))
        self.assertEqual(flat[4096:4098].tolist(), [19, 19])
        self.assertEqual(flat[4128:4130].tolist(), [19, 19])


if __name__ == "__main__":
    unittest.main()
