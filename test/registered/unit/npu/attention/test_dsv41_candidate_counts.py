"""Keep the block selection domain separate from the published candidate count."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.dsv4 import dsv41_c1_candidates as candidates
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestCandidateCounts(CustomTestCase):
    def test_reference_preserves_selection_domain_and_newest_block(self):
        for block_size in (8, 16):
            with self.subTest(block_size=block_size):
                width = block_size * 7 + 3
                logits = torch.zeros((4, width), dtype=torch.bfloat16)
                lengths = torch.tensor([0, 1, block_size * 3, width], dtype=torch.int32)
                logits[3, block_size * 5] = torch.inf
                scores, full_counts, selected_counts = candidates._torch_block_max(
                    logits, lengths, block_size, 2
                )
                self.assertEqual(full_counts.tolist(), [0, 1, 3, 8])
                self.assertEqual(selected_counts.tolist(), [0, 1, 2, 2])
                self.assertEqual(scores.stride(0) % 512, 0)
                for row, count in enumerate(full_counts.tolist()):
                    if count:
                        self.assertEqual(scores[row, count - 1], torch.inf)
                self.assertEqual(scores[3, 5], torch.finfo(torch.bfloat16).max)

    def test_topk_can_select_blocks_beyond_the_published_count(self):
        # Three visible blocks, two selected blocks. Clipping DeepSelect's end
        # to two would silently discard the forced newest block (ID 2).
        logits = torch.tensor([[8.0] * 8 + [3.0] * 8 + [1.0] * 8])
        lengths = torch.tensor([24], dtype=torch.int32)
        plan = SimpleNamespace(rows=SimpleNamespace(lengths=lengths))

        def select(scores, k, *, end, **kwargs):
            valid = torch.arange(scores.shape[1]) < end[:, None]
            masked = scores.masked_fill(~valid, -torch.inf)
            ids = masked.topk(k, dim=-1).indices.to(torch.int32)
            return None, ids.sort(dim=-1).values

        q = torch.empty(1, 32, 64)
        metadata = SimpleNamespace(
            actual_seq_lengths_q_pa=None, c1_index_page_table=None
        )
        with (
            patch.object(candidates, "prepare_dense_plan", return_value=plan),
            patch.object(candidates, "score_index_pages", return_value=logits),
        ):
            _, (block_ids, counts), source_rows = candidates.c1_candidate_topk(
                (None, None, select, candidates._torch_block_max),
                metadata,
                q,
                None,
                None,
                None,
                128,
                lengths,
                token_topk=2,
                candidate_topk=2,
                block_size=8,
            )
        self.assertEqual(block_ids.tolist(), [[[0, 2]]])
        self.assertEqual(counts.tolist(), [[2]])
        self.assertIs(source_rows, plan.rows)

    def test_empty_rows(self):
        _, (ids, counts), source_rows = candidates.c1_candidate_topk(
            (None, None, None, None),
            None,
            torch.empty(0, 32, 64),
            None,
            None,
            None,
            128,
            torch.empty(0, dtype=torch.int32),
            token_topk=4,
            candidate_topk=2,
            block_size=8,
        )
        self.assertEqual(tuple(ids.shape), (0, 1, 2))
        self.assertEqual(tuple(counts.shape), (0, 1))
        self.assertIsNone(source_rows)


if __name__ == "__main__":
    unittest.main()
