"""Static epilogue under attention DP: the gate lift and the idle-rank buffers.

The static epilogue folds greedy accept + KV commit into the target-verify graph.
Upstream only enables it without attention DP; the NPU lift keeps every idle rank
gate-closed so it never accepts or commits.
"""

from types import SimpleNamespace

import torch

from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
)
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
    static_epilogue_dp_allowed,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def test_static_epilogue_dp_gate_lifts_on_npu_only():
    assert static_epilogue_dp_allowed(device_type="npu", attn_dp_enabled=True)
    assert static_epilogue_dp_allowed(device_type="npu", attn_dp_enabled=False)
    assert static_epilogue_dp_allowed(device_type="cuda", attn_dp_enabled=False)
    assert not static_epilogue_dp_allowed(device_type="cuda", attn_dp_enabled=True)
    assert not static_epilogue_dp_allowed(device_type="cpu", attn_dp_enabled=True)


def _epilogue(max_bs: int, stride: int) -> DsparkVerifyEpilogue:
    return DsparkVerifyEpilogue(
        max_bs=max_bs,
        verify_num_draft_tokens=stride,
        device="cpu",
        tp_sync=SimpleNamespace(enabled=lambda site: False),
    )


def test_active_step_arms_stride_rows_and_gate():
    epi = _epilogue(max_bs=4, stride=5)
    epi.begin_static_step(2, True)
    assert epi.verify_lens_buf.tolist() == [5, 5, 0, 0]
    assert int(epi.inject_gate_buf[0]) == 1
    # Same (bs, armed) is a no-op: the captured graph reads these buffers live.
    epi.verify_lens_buf[0] = 1
    epi.begin_static_step(2, True)
    assert epi.verify_lens_buf.tolist() == [1, 5, 0, 0]


def test_idle_step_closes_gate_and_kills_every_row():
    epi = _epilogue(max_bs=4, stride=5)
    epi.begin_static_step(3, True)
    epi.begin_step(None, armed=False)
    assert epi.verify_lens_buf.tolist() == [0, 0, 0, 0]
    assert int(epi.inject_gate_buf[0]) == 0
    # The next active step re-arms from scratch after an idle step.
    epi.begin_static_step(2, True)
    assert epi.verify_lens_buf.tolist() == [5, 5, 0, 0]
    assert int(epi.inject_gate_buf[0]) == 1


def test_idle_step_clears_previous_verify_lens_and_gate():
    epi = _epilogue(max_bs=3, stride=4)
    epi.begin_step(torch.full((2,), 4, dtype=torch.int64), armed=True)
    assert epi.verify_lens_buf.tolist() == [4, 4, 0]
    assert int(epi.inject_gate_buf[0]) == 1
    epi.begin_step(None, armed=False)
    assert epi.verify_lens_buf.tolist() == [0, 0, 0]
    assert int(epi.inject_gate_buf[0]) == 0
