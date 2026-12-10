"""The dual-stream balanced-routing override runs beside the router and is
joined before anything reads it.

Streams are modelled as command queues whose ``wait_stream`` is a dependency
edge, so ``main.tail.end`` is the critical path each test expects, and running
the queue in dependency order shows which writes reached which buffer.
Synthetic wait costs detect extra joins; they are not hardware timings.
"""

import importlib
import sys
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import mega_gate, topk
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GATE_US = 5
OVERRIDE_US = 5
WAIT_US = 1


class _Command:
    """A queued kernel: it runs after its dependencies, ``end`` is when."""

    def __init__(self, deps=(), action=lambda: None, duration=0):
        self.deps, self.action = deps, action
        self.end = max((dep.end for dep in deps), default=0) + duration
        self.done = False

    def run(self):
        if not self.done:
            for dep in self.deps:
                dep.run()
            self.action()
            self.done = True


class _Stream:
    def __init__(self):
        self.tail = _Command()

    def submit(self, action, duration=GATE_US):
        self.tail = _Command((self.tail,), action, duration)

    def wait_stream(self, other):
        # The other branch runs first: without the fork this reads inputs
        # before their producer, without the join its result is never seen.
        self.tail = _Command((other.tail, self.tail), duration=WAIT_US)


class _Device:
    """Device-module stand-in. A stream limit is host state, so it is read by
    the launch it was set for and is whatever the last call left."""

    def __init__(self):
        self.main, self.side = _Stream(), _Stream()
        self.current = self.main
        self.limit_calls = []
        self.default_limit = (24, 48)
        self.limit = self.default_limit

    def current_stream(self, device=None):
        return self.current

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous

    def get_stream_limit(self, stream):
        return dict(cube_num=self.limit[0], vector_num=self.limit[1])

    def set_stream_limit(self, stream, cube_num, vector_num):
        self.limit_calls.append((stream, cube_num, vector_num))
        # Match torch_npu: -1 leaves that dimension unchanged.
        self.limit = (
            cube_num if cube_num != -1 else self.limit[0],
            vector_num if vector_num != -1 else self.limit[1],
        )

    def reset_stream_limit(self, stream):
        self.limit = self.default_limit


class TestSimulateBalancedRoutingDualStream(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = device = _Device()
        self.gate_outputs = None
        self.recorded = []
        self.launches, self.launch_limits = [], []
        # num_token_non_padded is produced on the main stream before the fork.
        self.bound = torch.tensor(0, dtype=torch.int32)
        device.main.submit(lambda: self.bound.fill_(2), duration=1)
        self.enterContext(get_parallel().override(moe_ep_rank=0, moe_ep_size=1))
        recorder = SimpleNamespace(on_select_experts=self._record)
        for module in (mega_gate, topk):
            self.enterContext(
                patch.object(
                    module,
                    "get_global_expert_distribution_recorder",
                    return_value=recorder,
                )
            )
            self.enterContext(
                patch.object(module, "get_global_experts_capturer", return_value=None)
            )
        self.enterContext(patch.object(topk, "_is_npu", True))
        self.enterContext(
            patch.object(mega_gate, "_gate_row_masks", return_value=(None, None))
        )
        self.enterContext(
            patch.object(
                mega_gate,
                "_post_process_topk_ids",
                side_effect=lambda ids, weights, *args, **kwargs: (ids, weights, ids),
            )
        )
        self.enterContext(patch.object(mega_gate, "bf16_mega_gate", self._gate))
        self.enterContext(
            patch.object(topk, "_simulate_balanced_routing", self._simulate)
        )
        self.enterContext(
            patch.object(
                topk, "is_moe_input_scattered_across_dp_ranks", return_value=False
            )
        )
        self.enterContext(envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.override(False))
        self.enterContext(envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.override(True))
        self.enterContext(
            patch.object(
                torch, "get_device_module", lambda *args, **kwargs: device, create=True
            )
        )
        # The scoped core limit goes through torch.npu.
        self.enterContext(patch.object(torch, "npu", device, create=True))
        self.enterContext(
            patch.object(
                torch.Tensor, "record_stream", lambda tensor, stream: None, create=True
            )
        )
        self.moe = SimpleNamespace(
            is_hash=False,
            layer_id=0,
            routed_scaling_factor=2.0,
            routed_scaling_factor_fused_in_topk=False,
            gate=SimpleNamespace(
                weight=torch.ones(4, 2, dtype=torch.bfloat16),
                e_score_correction_bias=None,
                e_score_correction_bias_vl=None,
            ),
            config=SimpleNamespace(num_experts_per_tok=2),
            topk=SimpleNamespace(
                routing_inputs=lambda: (self.bound, None),
                topk_config=topk.TopKConfig(
                    top_k=2, allow_routed_experts_capture=False
                ),
                topk=2,
                routed_scaling_factor=2.0,
                apply_routed_scaling_factor_on_output=False,
                tid2eid=torch.tensor([[3, 2], [1, 0], [2, 1]]),
                balanced_routing_stream=device.side,
            ),
        )
        self.hidden = torch.ones(3, 2, dtype=torch.bfloat16)
        self.buf = SimpleNamespace(
            topk_idx=torch.full((3, 2), -99, dtype=torch.int64),
            topk_weights=torch.full((3, 2), -99.0),
        )

    def _record(self, *, topk_ids):
        self.device.main.tail.run()
        self.recorded.append(topk_ids.clone())

    def _gate(
        self,
        hidden,
        weight,
        k,
        *,
        out=None,
        hash_topk_ids=None,
        routed_scaling_factor=1.0,
        **_,
    ):
        if out is None:
            ids = torch.full((len(hidden), k), -99, dtype=torch.int64)
            weights = torch.full((len(hidden), k), -99.0)
        else:
            ids, weights = out
        self.gate_outputs = ids, weights

        def execute():
            ids.copy_(hash_topk_ids) if hash_topk_ids is not None else ids.fill_(3)
            weights.fill_(0.25 * routed_scaling_factor)

        self.device.current.submit(execute)
        return weights, ids

    def _simulate(self, ids, weights, num_experts, **kwargs):
        self.launches.append(kwargs)
        self.launch_limits.append(self.device.limit)

        def execute():
            slots = torch.arange(ids.numel()).reshape_as(ids) % num_experts
            mapping = kwargs["to_physical_map"]
            if mapping is not None:
                slots = mapping[:, 0][slots].to(ids.dtype)
            ids.copy_(slots)
            weights.fill_(kwargs["weight_scale"] / ids.shape[1])
            bound = kwargs["num_token_non_padded"]
            if bound is not None:
                ids[int(bound) :] = -1
                weights[int(bound) :] = 0

        self.device.current.submit(execute, OVERRIDE_US)

    def test_buffer_override_overlaps_gate_and_gate_writes_scratch(self):
        """Serializing the kernels doubles the critical path; aliasing races."""
        result = mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
        self.assertTrue(result.in_buffer)
        self.assertEqual(self.buf.topk_idx.tolist(), [[0, 1], [2, 3], [-1, -1]])
        self.assertEqual(self.buf.topk_weights.tolist(), [[1, 1], [1, 1], [0, 0]])
        # The recorder runs after the join, so it has seen the override.
        self.assertEqual(self.recorded[0].tolist(), self.buf.topk_idx.tolist())
        self.assertEqual(self.device.main.tail.end, 1 + GATE_US + 2 * WAIT_US)
        self.assertEqual(self.device.side.tail.end, 1 + GATE_US + WAIT_US)
        # Preserve per-token parallelism unless grouping is explicitly selected.
        self.assertEqual(self.launches[0]["tokens_per_block"], 1)
        # The gate's routing landed in scratch of its own.
        for scratch, output in zip(
            self.gate_outputs, (self.buf.topk_idx, self.buf.topk_weights)
        ):
            self.assertNotEqual(scratch.data_ptr(), output.data_ptr())
        self.assertEqual(self.gate_outputs[0].tolist(), [[3, 3]] * 3)

    def test_slow_override_also_overlaps_gate_row_masks(self):
        """Independent gate masks must not delay the simulation fork."""

        def row_masks(*args):
            self.device.main.submit(lambda: None, duration=GATE_US)
            return None, None

        with (
            patch.object(mega_gate, "_gate_row_masks", row_masks),
            patch(__name__ + ".OVERRIDE_US", 2 * GATE_US),
        ):
            mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
        self.assertEqual(self.buf.topk_idx.tolist(), [[0, 1], [2, 3], [-1, -1]])
        self.assertEqual(self.device.main.tail.end, 1 + 2 * GATE_US + 2 * WAIT_US)

    def test_failing_row_masks_still_join_the_override(self):
        """An earlier fork must still be joined when gate preparation fails."""
        with patch.object(
            mega_gate, "_gate_row_masks", side_effect=RuntimeError("row masks failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "row masks failed"):
                mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
        self.device.main.tail.run()
        self.assertEqual(self.buf.topk_idx.tolist(), [[0, 1], [2, 3], [-1, -1]])

    def test_standalone_outputs_feed_postprocessing(self):
        """Without the buffer the returned routing is the override's own tensors."""
        self.moe.topk.routing_inputs = lambda: (None, None)
        result = mega_gate.run_mega_gate(self.moe, self.hidden, None)
        self.assertFalse(result.in_buffer)
        self.assertEqual(result.topk_ids.tolist(), [[0, 1], [2, 3], [0, 1]])
        self.assertEqual(result.topk_weights.tolist(), [[0.5, 0.5]] * 3)
        self.assertEqual(result.topk_ids.dtype, torch.int64)
        self.assertEqual(result.topk_weights.dtype, torch.float32)
        self.assertEqual(result.routed_scaling_factor, 2.0)
        self.assertEqual(self.recorded[0].tolist(), result.topk_ids.tolist())
        self.assertEqual(self.device.main.tail.end, 1 + GATE_US + 2 * WAIT_US)
        for scratch, output in zip(
            self.gate_outputs, (result.topk_ids, result.topk_weights)
        ):
            self.assertNotEqual(scratch.data_ptr(), output.data_ptr())
        self.assertEqual(self.gate_outputs[0].tolist(), [[3, 3]] * 3)

    def test_buffer_override_keeps_remap_padding_and_scale(self):
        """The override gets the buffer path's EPLB map and routed scale."""
        info = SimpleNamespace(
            ep_dispatch_algorithm="static",
            mega_gate_maps=(
                torch.tensor([[2], [0], [3], [1]], dtype=torch.int32),
                torch.ones(4, dtype=torch.int32),
            ),
        )
        self.moe.topk.routing_inputs = lambda: (self.bound, info)
        for fused, weight in ((False, 1.0), (True, 0.5)):
            with self.subTest(fused=fused):
                self.moe.routed_scaling_factor_fused_in_topk = fused
                mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
                self.assertEqual(self.buf.topk_idx.tolist(), [[2, 0], [3, 1], [-1, -1]])
                self.assertEqual(
                    self.buf.topk_weights.tolist(), [[weight, weight]] * 2 + [[0, 0]]
                )

    def test_failing_gate_still_joins_the_override(self):
        """A gate that raises must not leave the override writing the buffer."""

        def submit_then_fail(*args, **kwargs):
            self._gate(*args, **kwargs)
            raise RuntimeError("gate launch failed")

        with patch.object(mega_gate, "bf16_mega_gate", submit_then_fail):
            with self.assertRaisesRegex(RuntimeError, "gate launch failed"):
                mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
        self.device.main.tail.run()
        self.assertIs(self.device.current, self.device.main)
        self.assertEqual(self.buf.topk_idx.tolist(), [[0, 1], [2, 3], [-1, -1]])
        self.assertEqual(self.buf.topk_weights.tolist(), [[1, 1], [1, 1], [0, 0]])

    def test_failing_override_launch_joins_and_leaves_the_caller_stream(self):
        def submit_then_fail(*args, **kwargs):
            self._simulate(*args, **kwargs)
            raise RuntimeError("override launch failed")

        with patch.object(topk, "_simulate_balanced_routing", submit_then_fail):
            with self.assertRaisesRegex(RuntimeError, "override launch failed"):
                mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
        self.assertIs(self.device.current, self.device.main)
        self.device.main.tail.run()
        self.assertEqual(self.buf.topk_idx.tolist(), [[0, 1], [2, 3], [-1, -1]])

    def test_no_stream_keeps_the_serial_in_place_override(self):
        self.moe.topk.balanced_routing_stream = None
        before = self.device.main.tail.end
        mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
        self.assertEqual(self.buf.topk_idx.tolist(), [[0, 1], [2, 3], [-1, -1]])
        self.assertEqual(self.buf.topk_weights.tolist(), [[1, 1], [1, 1], [0, 0]])
        self.assertEqual(self.device.main.tail.end - before, GATE_US + OVERRIDE_US)
        self.assertEqual(self.device.side.tail.end, 0)
        # The in-place kernel keeps one block per token.
        self.assertEqual(self.launches[-1]["tokens_per_block"], 1)

    def test_no_simulation_keeps_the_gate_results(self):
        self.moe.topk.balanced_routing_stream = self.device.side
        before = self.device.main.tail.end
        with envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.override(False):
            mega_gate.run_mega_gate(self.moe, self.hidden, None, self.buf)
        self.assertEqual(self.buf.topk_idx.tolist(), [[3, 3]] * 3)
        self.assertEqual(self.buf.topk_weights.tolist(), [[0.5, 0.5]] * 3)
        self.assertEqual(self.device.main.tail.end - before, GATE_US)
        self.assertEqual(self.device.side.tail.end, 0)
        self.assertEqual(self.launches, [])

    def test_hash_routing_keeps_gate_results(self):
        self.moe.is_hash = True
        mega_gate.run_mega_gate(self.moe, self.hidden, torch.arange(3), self.buf)
        self.assertEqual(self.buf.topk_idx.tolist(), [[3, 2], [1, 0], [2, 1]])
        self.assertEqual(self.buf.topk_weights.tolist(), [[0.5, 0.5]] * 3)
        self.assertEqual(self.device.side.tail.end, 0)
        self.assertEqual(self.launches, [])

    def test_npu_topk_runs_the_override_beside_the_gating(self):
        """The regular NPU TopK path honours the stream the same way."""
        vendor = ModuleType("sgl_kernel_npu.operators.moe")
        vendor.moe_gating_top_k = lambda **kwargs: None
        with patch.dict(sys.modules, {vendor.__name__: vendor}):
            npu_topk = importlib.import_module(
                "sglang.srt.hardware_backend.npu.moe.topk"
            )

        def gate(**kwargs):
            weights, ids = self._gate(
                kwargs["x"], None, kwargs["k"], routed_scaling_factor=1.0
            )
            return weights, ids, None

        config = topk.TopKConfig(
            top_k=2, scoring_func="sqrtsoftplus", allow_routed_experts_capture=False
        )
        for side in (self.device.side, None):
            dual = side is not None
            with (
                self.subTest(dual=dual),
                patch.object(npu_topk, "moe_gating_top_k", gate),
                patch.object(
                    npu_topk,
                    "get_global_expert_distribution_recorder",
                    return_value=SimpleNamespace(on_select_experts=self._record),
                ),
            ):
                before = self.device.main.tail.end
                result = npu_topk.fused_topk_npu(
                    self.hidden,
                    torch.ones(3, 4),
                    config,
                    layer_id=0,
                    simulation_stream=side,
                )
                self.assertEqual(result.topk_ids.tolist(), [[0, 1], [2, 3], [0, 1]])
                self.assertEqual(result.topk_weights.tolist(), [[0.5, 0.5]] * 3)
                self.assertEqual(self.recorded[-1].tolist(), result.topk_ids.tolist())
                self.assertEqual(
                    self.device.main.tail.end - before,
                    GATE_US + 2 * WAIT_US if dual else GATE_US + OVERRIDE_US,
                )
                if dual:
                    # int32 like the NPU gating emits, in storage of its own.
                    self.assertEqual(result.topk_ids.dtype, torch.int32)
                    self.assertNotEqual(
                        result.topk_ids.data_ptr(), self.gate_outputs[0].data_ptr()
                    )
                    self.assertEqual(self.gate_outputs[0].tolist(), [[3, 3]] * 3)
                else:
                    self.assertIs(result.topk_ids, self.gate_outputs[0])

    def test_lease_shares_one_named_stream(self):
        names = []

        def get_stream(name):
            names.append(name)
            return self.device.side

        with (
            envs.SGLANG_SIMULATE_ROUTING_DUAL_STREAM.override(True),
            patch.object(topk, "get_stream", get_stream),
        ):
            # Every layer that asks is handed the same stream.
            self.assertIs(topk.lease_routing_simulation_stream(), self.device.side)
            self.assertIs(topk.lease_routing_simulation_stream(), self.device.side)
            self.assertEqual(names, ["balanced_routing", "balanced_routing"])
            # Naming an already leased stream shares that one.
            with envs.SGLANG_SIMULATE_ROUTING_STREAM.override("alt"):
                self.assertIs(topk.lease_routing_simulation_stream(), self.device.side)
            self.assertEqual(names[-1], "alt")
            with patch.object(topk, "_is_npu", False):
                self.assertIsNone(topk.lease_routing_simulation_stream())
            with envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.override(False):
                self.assertIsNone(topk.lease_routing_simulation_stream())
        with (
            envs.SGLANG_SIMULATE_ROUTING_DUAL_STREAM.override(False),
            patch.object(topk, "get_stream", get_stream),
        ):
            self.assertIsNone(topk.lease_routing_simulation_stream())
        self.assertEqual(len(names), 3)

    def test_native_fallback_does_not_launch_an_unused_override(self):
        """Grouped softmax fallback must generate exactly one balanced result."""
        vendor = ModuleType("sgl_kernel_npu.operators.moe")
        vendor.moe_gating_top_k = lambda **kwargs: None
        with patch.dict(sys.modules, {vendor.__name__: vendor}):
            npu_topk = importlib.import_module(
                "sglang.srt.hardware_backend.npu.moe.topk"
            )
        config = topk.TopKConfig(
            top_k=2,
            scoring_func="softmax",
            use_grouped_topk=True,
            num_expert_group=2,
            topk_group=1,
            allow_routed_experts_capture=False,
        )
        before = self.device.main.tail.end
        # This case checks the fallback protocol using the real torch routing
        # math. Its fake device module is not a torch.compile device backend.
        with torch.compiler.set_stance("force_eager"):
            result = npu_topk.fused_topk_npu(
                self.hidden,
                torch.ones(3, 4),
                config,
                layer_id=0,
                simulation_stream=self.device.side,
            )
        self.device.main.tail.run()
        self.assertEqual(result.topk_ids.tolist(), [[0, 1], [2, 3], [0, 1]])
        self.assertEqual(result.topk_weights.tolist(), [[0.5, 0.5]] * 3)
        self.assertEqual(self.device.main.tail.end - before, OVERRIDE_US)
        self.assertEqual(self.device.side.tail.end, 0)

    def test_launch_runs_under_a_restored_core_limit(self):
        """A configured stream cap also applies to small launches and restores."""
        self.enterContext(envs.SGLANG_SIMULATE_ROUTING_TOKENS_PER_BLOCK.override(2))
        self.enterContext(envs.SGLANG_SIMULATE_ROUTING_CUBE_LIMIT.override(4))
        self.enterContext(envs.SGLANG_SIMULATE_ROUTING_VECTOR_LIMIT.override(8))
        stream = self.device.side

        def fork(tokens):
            return topk.fork_routing_simulation(
                torch.full((tokens, 2), -99, dtype=torch.int32),
                torch.full((tokens, 2), -99.0),
                4,
                stream=stream,
            )

        # Apply the cap even when the logical grid fits in its core budget.
        fork(8)
        self.assertEqual(self.device.limit_calls, [(stream, 4, 8), (stream, 24, 48)])
        self.assertEqual(self.launches[-1]["tokens_per_block"], 2)
        # 32 tokens are 16 blocks: capped for the launch, restored after it.
        handle = fork(32)
        self.assertIsNotNone(handle)
        self.assertEqual(
            self.device.limit_calls[-2:], [(stream, 4, 8), (stream, 24, 48)]
        )
        self.assertEqual(self.launch_limits[-1], (4, 8))
        self.assertEqual(self.device.limit, (24, 48))
        handle.wait()
        # A limit someone else left on the shared stream is what goes back.
        self.device.limit = (8, 16)
        fork(32)
        self.assertEqual(
            self.device.limit_calls[-2:], [(stream, 4, 8), (stream, 8, 16)]
        )

    def test_failed_capped_launch_restores_the_limit(self):
        self.enterContext(envs.SGLANG_SIMULATE_ROUTING_TOKENS_PER_BLOCK.override(2))
        self.enterContext(envs.SGLANG_SIMULATE_ROUTING_CUBE_LIMIT.override(4))
        self.enterContext(envs.SGLANG_SIMULATE_ROUTING_VECTOR_LIMIT.override(8))
        stream = self.device.side

        def submit_then_fail(*args, **kwargs):
            self._simulate(*args, **kwargs)
            raise RuntimeError("launch failed")

        with patch.object(topk, "_simulate_balanced_routing", submit_then_fail):
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                topk.fork_routing_simulation(
                    torch.full((32, 2), -99, dtype=torch.int32),
                    torch.full((32, 2), -99.0),
                    4,
                    stream=stream,
                )
        self.assertEqual(self.device.limit_calls, [(stream, 4, 8), (stream, 24, 48)])
        self.assertIs(self.device.current, self.device.main)
        self.device.main.tail.run()

    def test_vector_only_cap_preserves_the_cube_budget(self):
        """Pure vector simulation can be capped without setting a Cube limit."""
        with (
            envs.SGLANG_SIMULATE_ROUTING_CUBE_LIMIT.override(0),
            envs.SGLANG_SIMULATE_ROUTING_VECTOR_LIMIT.override(8),
        ):
            topk.fork_routing_simulation(
                torch.empty((3, 2), dtype=torch.int32),
                torch.empty((3, 2)),
                4,
                stream=self.device.side,
            )
        self.assertEqual(self.launch_limits, [(24, 8)])
        self.assertEqual(self.device.limit, (24, 48))

    def test_missing_stream_limit_getter_does_not_change_stream_state(self):
        """An unsupported getter must fail before mutating a shared stream."""
        from sglang.srt.hardware_backend.npu.utils import stream_core_limit

        with patch.object(self.device, "get_stream_limit", None):
            with self.assertRaisesRegex(RuntimeError, "get_stream_limit"):
                with stream_core_limit(self.device.side, 4, 8):
                    self.fail("Cannot safely save the stream's previous limits")
        self.assertEqual(self.device.limit, (24, 48))
        self.assertEqual(self.device.limit_calls, [])

    def test_failed_limit_set_restores_a_partially_changed_stream(self):
        """A failure after setting Cube must not leak that partial setting."""
        from sglang.srt.hardware_backend.npu.utils import stream_core_limit

        setter = self.device.set_stream_limit
        failed = False

        def partial_set(stream, cube_num, vector_num):
            nonlocal failed
            if not failed:
                failed = True
                setter(stream, cube_num, -1)
                raise RuntimeError("vector limit failed")
            setter(stream, cube_num, vector_num)

        with patch.object(self.device, "set_stream_limit", partial_set):
            with self.assertRaisesRegex(RuntimeError, "vector limit failed"):
                with stream_core_limit(self.device.side, 4, 8):
                    self.fail("The setter failed before entering the body")
        self.assertEqual(self.device.limit, (24, 48))

    def test_inherited_limit_uses_reset_instead_of_setting_minus_one(self):
        """The -1 sentinel must restore defaults rather than leave the new cap."""
        from sglang.srt.hardware_backend.npu.utils import stream_core_limit

        with patch.object(
            self.device,
            "get_stream_limit",
            return_value=dict(cube_core_num=-1, vector_core_num=-1),
        ):
            with stream_core_limit(self.device.side, 4, 8):
                self.assertEqual(self.device.limit, (4, 8))
        self.assertEqual(self.device.limit, self.device.default_limit)

    def test_mutually_exclusive_simulations_fail_before_leasing(self):
        with (
            envs.SGLANG_SIMULATE_ROUTING_DUAL_STREAM.override(True),
            envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.override(True),
            patch.object(topk, "get_stream", return_value=self.device.side),
        ):
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                topk.lease_routing_simulation_stream()

    def test_empty_override_launches_nothing(self):
        for shape in ((0, 2), (3, 0)):
            with self.subTest(shape=shape):
                self.assertIsNone(
                    topk.fork_routing_simulation(
                        torch.empty(shape, dtype=torch.int32),
                        torch.empty(shape),
                        4,
                        stream=self.device.side,
                    )
                )
        self.assertEqual(self.device.side.tail.end, 0)
        self.assertEqual(self.launches, [])


if __name__ == "__main__":
    unittest.main()
