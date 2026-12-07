"""Causal candidate contracts shared by the fused Ascend path and CPU reference."""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.ascend_mqa import (
    _candidate_scores,
    candidate_lengths,
    restore_candidate_indices,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestCandidateContracts(CustomTestCase):
    def test_block_scores_return_matching_causal_bounds_and_mask_future_nan(self):
        scores = torch.arange(3 * 34, dtype=torch.bfloat16).reshape(3, 34)[:, ::2]
        visible = torch.tensor([0, -9, 9, -9, 17, -9], dtype=torch.int32)[::2]
        scores[0] = torch.nan
        scores[1, 9:] = torch.nan
        result = _candidate_scores(scores, visible, 8)
        self.assertIsInstance(result, tuple)
        blocks, valid = result
        self.assertEqual(valid.dtype, torch.int32)
        self.assertEqual(valid.tolist(), [0, 2, 3])
        expected = torch.tensor(
            [[-torch.inf] * 3, [48, 50, -torch.inf], [82, 98, 100]],
            dtype=torch.bfloat16,
        )
        torch.testing.assert_close(blocks, expected, rtol=0, atol=0)

    def test_empty_query_batch_retains_candidate_width_and_int32_bounds(self):
        scores, valid = _candidate_scores(
            torch.empty((0, 17), dtype=torch.bfloat16),
            torch.empty((0,), dtype=torch.int32),
            8,
        )
        self.assertEqual(scores.shape, (0, 3))
        self.assertEqual(valid.shape, (0,))
        self.assertEqual(valid.dtype, torch.int32)

    def test_lengths_count_partial_selected_blocks_and_ignore_holes(self):
        blocks = torch.tensor(
            [[0, 99, 2, 99, -1, 99], [3, 99, -1, 99, 0, 99]], dtype=torch.int32
        )[:, ::2]
        visible = torch.tensor([19, 99, 0, 99], dtype=torch.int32)[::2]
        torch.testing.assert_close(
            candidate_lengths(blocks, visible, 8),
            torch.tensor([11, 0], dtype=torch.int32),
        )
        empty = candidate_lengths(blocks[:, :0], visible, 8)
        torch.testing.assert_close(empty, torch.zeros(2, dtype=torch.int32))

    def test_restore_rejects_padding_missing_blocks_and_noncausal_tail(self):
        blocks = torch.tensor([[1, 99, -1, 99, 3, 99]], dtype=torch.int32)[:, ::2]
        source = torch.tensor(
            [[-1, 99, 0, 99, 7, 99, 8, 99, 16, 99, 18, 99, 24, 99]], dtype=torch.int32
        )[:, ::2]
        out = restore_candidate_indices(source, blocks, torch.tensor([26]), 8)
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(out.tolist(), [[-1, 8, 15, -1, 24, -1, -1]])
        self.assertEqual(
            source[0, 5].item(), 18, "restoration must not mutate selection"
        )


if __name__ == "__main__":
    unittest.main()
