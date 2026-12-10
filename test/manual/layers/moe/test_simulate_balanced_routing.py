"""Unit tests for the fused benchmark-only balanced-routing override in
``sglang.srt.layers.moe.topk`` (``_simulate_balanced_routing`` /
``_simulate_balanced_routing_kernel``).

Verifies the single fused Triton kernel reproduces the
``_make_round_robin_expert_ids`` reference exactly (incl. the per-layer offset),
writes uniform ``1/k`` weights, that the uniform path is structurally
balanced, and that grouping tokens per program (``tokens_per_block``) leaves
the result unchanged. Runs on CUDA or Ascend NPU and skips without either.

Run:
    python -m pytest test/manual/layers/moe/test_simulate_balanced_routing.py -v
"""

import unittest
from typing import Optional, Tuple

import torch
from parameterized import parameterized

from sglang.srt.layers.moe.topk import _simulate_balanced_routing
from sglang.srt.utils import is_npu
from sglang.test.test_utils import CustomTestCase

E = 256  # num_experts
K = 8  # top-k
DEVICE = "npu" if is_npu() else "cuda"


def _make_round_robin_expert_ids(
    num_tokens: int,
    topk: int,
    num_experts: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    layer_id: Optional[int] = None,
) -> torch.Tensor:
    # Deterministic, perfectly balanced expert assignment: the slots
    # ``t * topk + j`` are dealt over the experts in order (single EP rank).
    # Returns global expert ids of shape [num_tokens, topk].
    if topk == 0:
        return torch.empty((num_tokens, 0), device=device, dtype=dtype)

    layer_offset = 0 if layer_id is None else layer_id
    tokens = torch.arange(num_tokens, device=device, dtype=dtype).unsqueeze(1)
    slots = torch.arange(topk, device=device, dtype=dtype).unsqueeze(0)
    return (tokens * topk + slots + layer_offset) % num_experts


def _alloc(
    num_tokens: int, k: int, device: str = DEVICE
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Pre-filled with junk so the test fails if the kernel doesn't overwrite.
    ids = torch.full((num_tokens, k), -7, dtype=torch.int32, device=device)
    weights = torch.full((num_tokens, k), -7.0, dtype=torch.float32, device=device)
    return ids, weights


class TestSimulateBalancedRouting(CustomTestCase):
    def setUp(self) -> None:
        super().setUp()
        if not torch.get_device_module(DEVICE).is_available():
            self.skipTest("CUDA or Ascend NPU required")

    # round-robin output must equal the reference exactly, for several layer
    # offsets and both a power-of-2 and a non-power-of-2 top-k (BLOCK_K masking).
    @parameterized.expand(
        [
            ("layer0_k8", 0, 8),
            ("layer5_k8", 5, 8),
            ("noneLayer_k8", None, 8),
            ("layer3_k6", 3, 6),
        ]
    )
    def test_round_robin_matches_reference(
        self, _name: str, layer_id: Optional[int], k: int
    ) -> None:
        T = 512
        ids, weights = _alloc(T, k)
        _simulate_balanced_routing(ids, weights, E, random=False, layer_id=layer_id)
        ref = _make_round_robin_expert_ids(
            T, k, E, device=DEVICE, dtype=torch.int32, layer_id=layer_id
        )
        self.assertTrue(torch.equal(ids, ref))
        torch.testing.assert_close(weights, torch.full_like(weights, 1.0 / k))

    def test_round_robin_perfectly_balanced(self) -> None:
        T = 512  # multiple of E -> exactly uniform per-expert load
        ids, weights = _alloc(T, K)
        _simulate_balanced_routing(ids, weights, E, random=False, layer_id=0)
        counts = torch.bincount(ids.flatten().long(), minlength=E)
        self.assertTrue(torch.all(counts == (T * K // E)))
        for row in ids:
            self.assertEqual(row.unique().numel(), K)

    def test_uniform_structural(self) -> None:
        # uniform: random per-token base, so assert only seed-independent props.
        T = 4096
        ids, weights = _alloc(T, K)
        _simulate_balanced_routing(ids, weights, E, random=True, layer_id=0)
        torch.testing.assert_close(weights, torch.full_like(weights, 1.0 / K))
        self.assertGreaterEqual(int(ids.min()), 0)
        self.assertLess(int(ids.max()), E)
        # offset + j*step spreads the k experts out -> k distinct per row
        for row in ids[:64]:
            self.assertEqual(row.unique().numel(), K)

    @parameterized.expand([("b2", 2), ("b4", 4), ("b32", 32), ("b128", 128)])
    def test_tokens_per_block_matches_one_token_per_block(
        self, _name: str, tokens_per_block: int
    ) -> None:
        # Grouping tokens per program is a launch change only: the same ids and
        # weights for round-robin and uniform, on every shard, past a padded
        # tail. T is not a multiple of the larger groups.
        T = 100
        bound = torch.tensor([T - 5], device=DEVICE)
        for random in (False, True):
            for layer_id, num_ranks, shard, shards in (
                (0, 1, 0, 1),
                (3, 16, 0, 1),
                (None, 16, 1, 4),
            ):
                with self.subTest(
                    random=random,
                    layer=layer_id,
                    ranks=num_ranks,
                    shard=shard,
                    shards=shards,
                ):
                    outputs = []
                    for tokens_per_program in (1, tokens_per_block):
                        ids, weights = _alloc(T, K)
                        _simulate_balanced_routing(
                            ids,
                            weights,
                            E,
                            random=random,
                            num_ranks=num_ranks,
                            layer_id=layer_id,
                            token_shard_rank=shard,
                            num_token_shards=shards,
                            seed=17,
                            num_token_non_padded=bound,
                            weight_scale=2.5,
                            tokens_per_block=tokens_per_program,
                        )
                        outputs.append((ids, weights))
                    (ids, weights), (ref_ids, ref_weights) = outputs
                    self.assertTrue(torch.equal(ids, ref_ids))
                    torch.testing.assert_close(weights, ref_weights)

    @parameterized.expand([("b32", 32), ("b128", 128)])
    def test_tokens_per_block_matches_with_physical_map(
        self, _name: str, tokens_per_block: int
    ) -> None:
        # The EPLB replica pick (map, per-expert replica count, EP rank) gives
        # the same physical ids however the tokens are grouped.
        T, dup, ep_rank = 77, 2, 3
        to_physical_map = torch.arange(E * dup, dtype=torch.int32, device=DEVICE)
        to_physical_map = to_physical_map.reshape(E, dup)
        logical_count = torch.randint(
            1, dup + 1, (E,), dtype=torch.int32, device=DEVICE
        )
        bound = torch.tensor([T - 7], device=DEVICE)
        outputs = []
        for tokens_per_program in (1, tokens_per_block):
            ids, weights = _alloc(T, K)
            _simulate_balanced_routing(
                ids,
                weights,
                E,
                random=False,
                num_ranks=16,
                layer_id=5,
                num_token_non_padded=bound,
                to_physical_map=to_physical_map,
                logical_count=logical_count,
                ep_rank=ep_rank,
                tokens_per_block=tokens_per_program,
            )
            outputs.append((ids, weights))
        (ids, weights), (ref_ids, ref_weights) = outputs
        self.assertTrue(torch.equal(ids, ref_ids))
        torch.testing.assert_close(weights, ref_weights)
        self.assertTrue(torch.equal(ids[T - 7 :], torch.full_like(ids[T - 7 :], -1)))

    @parameterized.expand([("dp2", 2), ("dp4", 4)])
    def test_uniform_interleaved_dp_assignments_match_dp1(
        self, _name: str, dp_size: int
    ) -> None:
        random = True
        # Interleaving the DP-local uniform outputs must exactly reproduce the
        # expert assignments for the equivalent DP=1 input. The fixed seed
        # models independent processes entering the same uniform-routing call
        # with the same initial seed. (Round-robin deals each shard its own
        # rotated stream instead; its DP behaviour is covered by
        # test/registered/kernels/ops/moe/test_round_robin_ep_balance.py.)
        T = 16
        seed = 17
        layer_id = 3
        ids_by_rank = []
        weights_by_rank = []
        for dp_rank in range(dp_size):
            ids, weights = _alloc(T, K)
            _simulate_balanced_routing(
                ids,
                weights,
                E,
                random=random,
                layer_id=layer_id,
                token_shard_rank=dp_rank,
                num_token_shards=dp_size,
                seed=seed,
            )
            ids_by_rank.append(ids)
            weights_by_rank.append(weights)

        interleaved_ids = torch.stack(ids_by_rank, dim=1).reshape(T * dp_size, K)
        interleaved_weights = torch.stack(weights_by_rank, dim=1).reshape(
            T * dp_size, K
        )

        expected_ids, expected_weights = _alloc(T * dp_size, K)
        _simulate_balanced_routing(
            expected_ids,
            expected_weights,
            E,
            random=random,
            layer_id=layer_id,
            seed=seed,
        )

        self.assertTrue(torch.equal(interleaved_ids, expected_ids))
        torch.testing.assert_close(interleaved_weights, expected_weights)

    @parameterized.expand(
        [
            ("single", 1, 77, 6, 16, 256, torch.int32),
            ("two", 2, 77, 6, 16, 256, torch.int32),
            ("four", 4, 77, 6, 16, 256, torch.int32),
            ("target_ep8", 1, 32, 6, 8, 384, torch.int64),
            ("draft_ep8", 1, 24, 3, 8, 384, torch.int64),
        ]
    )
    def test_physical_mapping_matches_torch_reference(
        self, _name, dup, tokens, k, ranks, experts, ids_dtype
    ):
        """Constant-divisor routing preserves shard offsets and replica picks."""
        layer, shard, shards, ep_rank = 5, 1, 4, 3
        mapping = torch.arange(experts * dup, device=DEVICE, dtype=torch.int32)
        mapping = mapping.flip(0).reshape(experts, dup)
        counts = torch.arange(experts, device=DEVICE, dtype=torch.int32) % dup + 1
        bound = torch.tensor([tokens - 7], device=DEVICE)
        rows = torch.arange(tokens, device=DEVICE, dtype=torch.int64)[:, None]
        columns = torch.arange(k, device=DEVICE, dtype=torch.int64)[None, :]
        offset = layer + shard * max(ranks, shards) // shards + shard * ranks
        deals = rows * k + columns + offset
        per_rank = experts // ranks
        logical = (deals % ranks) * per_rank + (deals // ranks) % per_rank
        copies = (ep_rank + rows * 23333) % counts[logical]
        expected_ids = mapping[logical, copies]
        expected_ids[tokens - 7 :] = -1
        for block in (1, 32):
            with self.subTest(tokens_per_block=block):
                ids, weights = _alloc(tokens, k)
                ids = ids.to(ids_dtype)
                _simulate_balanced_routing(
                    ids,
                    weights,
                    experts,
                    random=False,
                    num_ranks=ranks,
                    layer_id=layer,
                    token_shard_rank=shard,
                    num_token_shards=shards,
                    num_token_non_padded=bound,
                    weight_scale=2.5,
                    to_physical_map=mapping,
                    logical_count=counts,
                    ep_rank=ep_rank,
                    tokens_per_block=block,
                )
                self.assertTrue(torch.equal(ids, expected_ids))
                expected_weights = torch.full_like(weights, 2.5 / k)
                expected_weights[tokens - 7 :] = 0
                self.assertTrue(torch.equal(weights, expected_weights))


if __name__ == "__main__":
    unittest.main()
