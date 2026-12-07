"""PD must not silently transfer byte-compatible but differently packed index K."""

import unittest

from sglang.srt.disaggregation.common.utils import kv_layout_mismatch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestPDKVLayout(CustomTestCase):
    def test_blocked_cache_requires_matching_layout_from_both_peers(self):
        blocked = "v41_fp8,c2:v41_fp4,index:deepinfer-combined-v1+c2-blocked64-v1"
        for other in (None, "v41_fp8,c2:v41_fp4", blocked.replace("v1", "v2")):
            with self.subTest(other=other):
                self.assertTrue(kv_layout_mismatch(blocked, other))
                self.assertTrue(kv_layout_mismatch(other, blocked))
        self.assertFalse(kv_layout_mismatch(blocked, blocked))

    def test_legacy_peers_keep_optional_layout_compatibility(self):
        self.assertFalse(kv_layout_mismatch(None, None))
        self.assertFalse(kv_layout_mismatch("v4", None))
        self.assertFalse(kv_layout_mismatch(None, "v4"))
        self.assertTrue(kv_layout_mismatch("v4", "v41_fp4"))


if __name__ == "__main__":
    unittest.main()
