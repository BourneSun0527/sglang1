"""Stable source buffers for the draft replay's core input slots.

``decode_cuda_graph_runner`` stages a replay's inputs with
``buffer_registry.fill_from``, which copies the step's tensors into the static
graph buffers every step. Those sources are fresh tensors, so the copies cannot
be captured and replayed. ``ReplayPrepStage`` gives the five core slots
(input_ids, positions, out_cache_loc, req_pool_indices, seq_lens) a stable
source buffer: the step is copied into the sources eagerly (one grouped copy),
then the captured prep graph copies sources -> graph buffers together with the
attention-metadata prep.

Only the five slots the draft model graph reads are staged here; every other
slot keeps the eager ``fill_from`` path.
"""

from __future__ import annotations

from typing import Dict

import torch

# The slots this stage owns: (name, axis). ``bs`` slots are indexed by request,
# ``tokens`` slots by token.
_TOKEN_SLOTS = ("input_ids", "positions", "out_cache_loc")
_BS_SLOTS = ("req_pool_indices", "seq_lens")
SLOTS = frozenset(_TOKEN_SLOTS + _BS_SLOTS)


class ReplayPrepStage:
    SLOTS = SLOTS

    def __init__(
        self,
        *,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        out_cache_loc: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_len_fill_value: int,
    ) -> None:
        self.dests: Dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "positions": positions,
            "out_cache_loc": out_cache_loc,
            "req_pool_indices": req_pool_indices,
            "seq_lens": seq_lens,
        }
        self.sources: Dict[str, torch.Tensor] = {
            name: torch.empty_like(t) for name, t in self.dests.items()
        }
        self.seq_len_fill_value = int(seq_len_fill_value)

    def stage(
        self,
        forward_batch,
        *,
        raw_bs: int,
        raw_num_token: int,
        padded_bs: int,
        padded_num_tokens: int,
    ) -> None:
        """Copy this step's tensors into the stable sources, padding the tail."""
        src = self.sources
        for name in _TOKEN_SLOTS:
            value = getattr(forward_batch, name, None)
            if value is not None:
                src[name][:raw_num_token].copy_(value[:raw_num_token])
            if raw_num_token < padded_num_tokens:
                src[name][raw_num_token:padded_num_tokens].zero_()
        for name in _BS_SLOTS:
            value = getattr(forward_batch, name, None)
            if value is not None:
                src[name][:raw_bs].copy_(value[:raw_bs])
            if raw_bs < padded_bs:
                tail = src[name][raw_bs:padded_bs]
                if name == "seq_lens":
                    tail.fill_(self.seq_len_fill_value)
                else:
                    tail.zero_()

    def prep(self, *, padded_bs: int, padded_num_tokens: int):
        """The captured body: copy sources -> graph buffers for this key."""

        def body() -> None:
            src, dst = self.sources, self.dests
            for name in _TOKEN_SLOTS:
                dst[name][:padded_num_tokens].copy_(src[name][:padded_num_tokens])
            for name in _BS_SLOTS:
                dst[name][:padded_bs].copy_(src[name][:padded_bs])

        return body
