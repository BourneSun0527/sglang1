"""Draft replay prep: stable-source staging and the glue-graph prep hook."""

from types import SimpleNamespace

import torch

from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.srt.model_executor.runner.replay_prep_stage import ReplayPrepStage
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _stage():
    return ReplayPrepStage(
        input_ids=torch.zeros(8, dtype=torch.int64),
        positions=torch.zeros(8, dtype=torch.int64),
        out_cache_loc=torch.zeros(8, dtype=torch.int32),
        req_pool_indices=torch.zeros(4, dtype=torch.int64),
        seq_lens=torch.full((4,), 99, dtype=torch.int64),
        seq_len_fill_value=99,
    )


def _batch():
    return SimpleNamespace(
        input_ids=torch.arange(5, dtype=torch.int64),
        positions=torch.arange(100, 105, dtype=torch.int64),
        out_cache_loc=torch.arange(5, dtype=torch.int32),
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
        seq_lens=torch.tensor([10, 11], dtype=torch.int64),
    )


def test_stage_copies_and_pads_the_core_slots():
    stage = _stage()
    stage.stage(_batch(), raw_bs=2, raw_num_token=5, padded_bs=4, padded_num_tokens=8)
    stage.prep(padded_bs=4, padded_num_tokens=8)()

    assert stage.dests["input_ids"].tolist() == [0, 1, 2, 3, 4, 0, 0, 0]
    assert stage.dests["positions"].tolist() == [100, 101, 102, 103, 104, 0, 0, 0]
    assert stage.dests["out_cache_loc"].tolist() == [0, 1, 2, 3, 4, 0, 0, 0]
    assert stage.dests["req_pool_indices"].tolist() == [1, 2, 0, 0]
    assert stage.dests["seq_lens"].tolist() == [10, 11, 99, 99]


def test_prep_reads_the_sources_not_the_step_tensors():
    stage = _stage()
    stage.stage(_batch(), raw_bs=2, raw_num_token=5, padded_bs=4, padded_num_tokens=8)
    # A later step overwrites the stable sources; the captured body must see it.
    stage.sources["input_ids"][:5] = torch.tensor([7, 7, 7, 7, 7])
    stage.prep(padded_bs=4, padded_num_tokens=8)()
    assert stage.dests["input_ids"][:5].tolist() == [7, 7, 7, 7, 7]


class _Backend:
    attn_backend_list = None
    requires_eager_metadata = True

    def __init__(self):
        self.calls = 0
        self.forward_metadata = None

    def init_forward_metadata_out_graph(self, fb_view):
        self.calls += 1


def test_prep_runs_eagerly_when_the_glue_is_not_captured():
    backend = _Backend()
    graph = MetadataGlueGraph("cpu")
    prep_calls = []
    graph.run(backend, object(), ("k",), prep=lambda: prep_calls.append(1))
    assert backend.calls == 1
    assert len(prep_calls) == 1
    assert graph.disabled


class _WarmupBackend(_Backend):
    requires_eager_metadata = False


def test_prep_runs_on_every_warmup():
    backend = _WarmupBackend()
    graph = MetadataGlueGraph("cpu")
    prep_calls = []
    prep = lambda: prep_calls.append(1)
    graph.run(backend, object(), ("k",), prep=prep)
    graph.run(backend, object(), ("k",), prep=prep)
    assert backend.calls == 2
    assert len(prep_calls) == 2
    assert not graph.disabled
