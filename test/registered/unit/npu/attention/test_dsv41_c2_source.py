"""C2 source packing, compact TH rows, and request-scoped cycle state."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.dsv4 import dsv41_c2_source as source
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def metadata():
    def ids(values):
        return torch.tensor(values, dtype=torch.int32)

    # 8 rows with holes at 3, 4 and 7. Request 0 wraps, request 1 is idle.
    return SimpleNamespace(
        seqused=ids([3, 0, 2]),
        start_pos=ids([7, 0, 2]),
        actual_seq_lengths_q_pa=ids([0, 4, 5, 8]),
        dsv4_cycle_state_block_table=ids([2, 0, 1]),
        dsv4_max_input_capacity=4,
        positions_cmp_padding_c2=torch.zeros(7, dtype=torch.int64),
        c2_loc=ids([7, 8, 9, -1, -1, -1, -1]),
    )


def layer_fixture():
    def weight(rows, value):
        return torch.full((rows, 5120), value, dtype=torch.bfloat16)

    return SimpleNamespace(
        compress_ratio=2,
        compressor=SimpleNamespace(
            use_fused_gate=False,
            wgate=SimpleNamespace(weight=weight(512, 2)),
            wkv=SimpleNamespace(weight=weight(512, 3)),
        ),
        indexer=SimpleNamespace(owns_k=True),
        _dsa_head_weight=weight(32, 5),
    )


class TestC2Source(CustomTestCase):
    def test_dispatch_logs_once_per_outcome(self):
        source.report_source_dispatch.cache_clear()
        self.addCleanup(source.report_source_dispatch.cache_clear)
        with self.assertLogs(source.logger, level="INFO") as logs:
            for _ in range(2):
                source.report_source_dispatch(8, True)
                source.report_source_dispatch(8, False, "state width 128")
        self.assertEqual(len(logs.output), 2)
        self.assertIn("selected", logs.output[0])
        self.assertIn("state width 128", logs.output[1])

    def test_packed_order_scaled_heads_and_reload(self):
        layer = layer_fixture()
        x = torch.ones(3, 5120, dtype=torch.bfloat16)
        x[1].mul_(2)
        self.assertIsNone(source.project_packed_source(layer, x))
        self.assertTrue(source.prepare_packed_source_weights(layer))
        with patch.object(
            source, "npu_bf16_gemm", lambda a, w: a.float() @ w.float().T
        ):
            projection = source.project_packed_source(layer, x).first_rows(2)
            self.assertEqual(projection.packed.shape, (2, 1056))
            self.assertEqual(projection.head_weights.dtype, torch.float32)
            self.assertEqual(projection.head_weights.stride(), (1056, 1))
            self.assertTrue((projection.packed[0, :512] == 10240).all())
            self.assertTrue((projection.packed[0, 512:1024] == 15360).all())
            self.assertTrue((projection.head_weights[1] == 51200).all())
            captured = layer._dsv41_c2_weight
            source.invalidate_packed_source_weights(layer)
            self.assertIsNone(source.project_packed_source(layer, x))
            layer.compressor.wkv.weight.fill_(4)
            self.assertTrue(source.prepare_packed_source_weights(layer))
            self.assertEqual(layer._dsv41_c2_weight.data_ptr(), captured.data_ptr())
            self.assertTrue((captured[512:1024] == 4).all())
            updated = source.project_packed_source(layer, x)
            self.assertTrue(
                (updated.packed[:, 512] == torch.tensor([20480, 40960, 20480])).all()
            )
            layer._dsa_head_weight = layer._dsa_head_weight.float()
            self.assertFalse(source.prepare_packed_source_weights(layer))
            self.assertIsNone(source.project_packed_source(layer, x))

    def test_reject_before_writing_state(self):
        projection = source.PackedSource(torch.randn(8, 1056))

        # The real flat and online pool properties assert on a 3D bank view.
        class FlatPool:
            page_size = 1

            @property
            def state_cache_3d(self):
                raise AssertionError("flat pool has no bank view")

        self.assertIsNone(
            source.compress_packed_source(projection, metadata(), FlatPool())
        )
        for name, value in (
            ("seqused", torch.ones(3, dtype=torch.int64)),
            ("actual_seq_lengths_q_pa", torch.arange(3, dtype=torch.int32)),
            ("start_pos", torch.ones(6, dtype=torch.int32)[::2]),
            ("dsv4_cycle_state_block_table", None),
            ("dsv4_max_input_capacity", 8),
            ("c2_loc", torch.zeros(8, dtype=torch.int32)),
            ("positions_cmp_padding_c2", torch.zeros(8, dtype=torch.int64)),
        ):
            with self.subTest(name=name):
                fm = metadata()
                setattr(fm, name, value)
                state = torch.randn(3, 8, 1024)
                before = state.clone()
                pool = SimpleNamespace(state_cache_3d=state)
                self.assertIsNone(source.compress_packed_source(projection, fm, pool))
                self.assertTrue(torch.equal(state, before))

    @unittest.skipUnless(
        importlib.util.find_spec("triton"), "requires the Triton CPU interpreter"
    )
    def test_softmax_precedes_cancelling_kv_products(self):
        from triton.runtime.interpreter import InterpretedFunction

        from sglang.kernels.ops.attention import npu_c2_compress as op

        packed = torch.zeros(2, 1056)
        packed[:, 0] = torch.tensor([-1.0762404203, -0.2159166634])
        packed[:, 512] = torch.tensor([-1.2000931501, 0.4991795123])
        # Interpret the arithmetic in FP32. Some Triton CPU interpreters use
        # truncation for BF16 stores, so apply the final round-to-nearest here.
        out = torch.empty(2, 512)
        kernel = InterpretedFunction(op._compress_kernel.fn)
        kernel[(2, 1)](
            packed,
            torch.zeros(1, 4, 1024),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0, 2], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            out,
            4096,
            1,
            2,
            2,
            RING=4,
            PAIRS=2,
            BLOCK_B=1,
            BLOCK_D=512,
        )
        self.assertEqual(out[0, 0].bfloat16().item(), -0.0059814453125)

    @unittest.skipUnless(
        importlib.util.find_spec("triton"), "requires the Triton CPU interpreter"
    )
    def test_ragged_wrap_and_partial_accept(self):
        from triton.runtime.interpreter import InterpretedFunction

        from sglang.kernels.ops.attention import npu_c2_compress as op

        fm = metadata()
        # Leave a gap between banks. KV/score use opposite plane order to GEMM.
        state = torch.randn(3, 9, 1024)[:, :8, :]
        expected = state.clone()
        pool = SimpleNamespace(state_cache_3d=state)
        projection = source.PackedSource(torch.randn(8, 1056))
        interpreter = InterpretedFunction(op._compress_kernel.fn)

        def step(rows):
            want = []
            for bank, pos, token in rows:
                gate, kv, _ = projection.packed[token].split([512, 512, 32])
                expected[bank, pos % 8] = torch.cat((kv, gate))
                if pos % 2:
                    pair = expected[bank, [(pos - 1) % 8, pos % 8]]
                    weights = pair[:, 512:].softmax(dim=0)
                    want.append((weights * pair[:, :512]).sum(0))
            with patch.object(op, "_compress_kernel", interpreter):
                result = source.compress_packed_source(projection, fm, pool)
            self.assertEqual(result.shape, (7, 512))
            self.assertEqual(result.dtype, torch.bfloat16)
            torch.testing.assert_close(
                result[: len(want)].float(), torch.stack(want), rtol=0.008, atol=1e-5
            )
            torch.testing.assert_close(state, expected, atol=0, rtol=0)

        step([(2, 7, 0), (2, 8, 1), (2, 9, 2), (1, 2, 5), (1, 3, 6)])
        # Reject position 9. Its replacement must pair with the accepted 8.
        fm.seqused.copy_(torch.tensor([1, 1, 0]))
        fm.start_pos.copy_(torch.tensor([9, 1, 0]))
        fm.actual_seq_lengths_q_pa.copy_(torch.tensor([0, 1, 3, 8]))
        fm.dsv4_cycle_state_block_table.copy_(torch.tensor([2, 1, 0]))
        projection.packed.normal_()
        step([(2, 9, 0), (1, 1, 1)])


if __name__ == "__main__":
    unittest.main()
