# SPDX-License-Identifier: Apache-2.0
"""Layer accounting for Ascend traces with fused kernels and truncated rounds."""

import importlib.util
import unittest
from decimal import Decimal
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "manual/profiling/analyze_dsv41_source_layers.py"
)
spec = importlib.util.spec_from_file_location("source_layers", SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def event(name, task, ts, dur=1, stream=24, kind="MIX_AIC", model=63):
    return {
        "ph": "X",
        "pid": 999,
        "tid": stream,
        "name": name,
        "ts": str(Decimal("1796934322398000") + Decimal(str(ts))),
        "dur": dur,
        "args": {
            "Task Id": task,
            "Model Id": model,
            "Physic Stream Id": stream,
            "Task Type": kind,
        },
    }


def round_events(offset=0):
    return [
        event("embedding", 1, offset),
        event("mega_moe_impl", 2, offset + 1, 20),
        event("qkv", 3, offset + 21, 4),
        event("side_store", 4, offset + 22, 2, stream=22, kind="MIX_AIV"),
        event("EVENT WAIT", 5, offset + 23, 2, kind="EVENT WAIT"),
        event("_simulate_balanced_routing_kernel", 6, offset + 25, 3),
        event("mega_moe_impl", 7, offset + 28, 20),
    ]


class TestSourceLayerAnalysis(CustomTestCase):
    def analyze(self, events, **kwargs):
        return analysis.analyze_events(events, layers=[1], **kwargs)

    def test_excludes_simulator_and_moe_separates_side_stream(self):
        result = self.analyze(round_events() + round_events(100))
        self.assertEqual(result["complete_rounds"], 2)
        layer = result["layers"][0]
        self.assertEqual(layer["main_kernel_count"], 1)
        self.assertEqual(layer["main_compute_us"], 4)
        self.assertEqual(layer["side_compute_us"], 2)
        self.assertEqual(layer["excluded_simulator_us"], 3)
        self.assertEqual(layer["window_us"], 7)

    def test_partial_rounds_are_not_mixed_with_complete_rounds(self):
        events = round_events()[2:] + round_events(100) + round_events(200)[:3]
        result = self.analyze(events)
        self.assertEqual(result["complete_rounds"], 1)
        self.assertEqual(result["layers"][0]["main_compute_us"], 4)

    def test_simulator_can_be_included_explicitly(self):
        layer = self.analyze(round_events(), include_simulator=True)["layers"][0]
        self.assertEqual(layer["main_kernel_count"], 2)
        self.assertEqual(layer["main_compute_us"], 7)
        self.assertEqual(layer["excluded_simulator_us"], 0)

    def test_selects_target_graph_instead_of_draft(self):
        events = round_events() + [event("mega_moe_impl", 1, 50, model=61)]
        self.assertEqual(self.analyze(events)["model_id"], 63)

    def test_missing_layer_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "layer"):
            analysis.analyze_events(round_events(), layers=[2])

    def test_epoch_timestamps_keep_sub_microsecond_precision(self):
        events = round_events(0.125)
        layer = self.analyze(events)["layers"][0]
        self.assertEqual(layer["window_us"], 7)


if __name__ == "__main__":
    unittest.main()
