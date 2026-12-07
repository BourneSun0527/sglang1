"""Packed C2 projection and cycle-bank state transitions, without an NPU."""

import ast
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.kernels.ops.attention.dsv4.ascend_c2_compressor import (
    compress_c2_projected,
)
from sglang.kernels.ops.attention.dsv4.ascend_deepinfer import load_deep_gemm
from sglang.kernels.ops.gemm.ascend_c2_projection import ascend_c2_projection
from sglang.srt.hardware_backend.npu.dsv4.c2_projection import (
    pack_c2_projection_weight,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _reference(kv, score, state, blocks, cu, used, starts):
    result = torch.zeros(
        (min(kv.shape[0], kv.shape[0] // 2 + len(blocks)), kv.shape[1]),
        dtype=torch.bfloat16,
    )
    out_row = 0
    # Sequential token execution is independent of the production bulk pool /
    # tail-write schedule. It also catches reading already overwritten history.
    state = state.clone()
    dim = kv.shape[1]
    for req, block in enumerate(blocks):
        if block == 0:
            continue
        for token in range(used[req]):
            position = starts[req] + token
            row = cu[req] + token
            if position % 2:
                previous = state[block, (position - 1) % state.shape[1]]
                values = torch.stack([previous[:dim], kv[row]])
                scores = torch.stack([previous[dim:], score[row]])
                result[out_row] = (scores.softmax(0) * values).sum(0)
                out_row += 1
            state[block, position % state.shape[1], :dim] = kv[row]
            state[block, position % state.shape[1], dim:] = score[row]
    return result, state


def _kernel_launcher():
    # Load the actual Python launch body without importing the unavailable NPU
    # Triton compiler. Only the two device-kernel boundaries are substituted.
    path = Path(__file__).resolve().parents[4] / (
        "python/sglang/kernels/ops/attention/dsv4/ascend_c2_compressor_triton.py"
    )
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "compress_c2_projected_npu"
    )

    class DeviceKernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None

    namespace = {
        "torch": torch,
        "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        "_pool_c2": DeviceKernel(),
        "_write_c2_tail": DeviceKernel(),
    }
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace
    )
    return namespace[node.name]


def _compress_dispatch():
    path = Path(__file__).resolve().parents[4] / (
        "python/sglang/kernels/ops/attention/dsv4/ascend_c2_compressor.py"
    )
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "compress_c2_projected"
    )
    node.decorator_list = []
    namespace = {"torch": torch}
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace
    )
    return namespace[node.name]


class _RecordTensorOps(TorchDispatchMode):
    def __init__(self):
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


class TestC2Projection(CustomTestCase):
    def test_in_kernel_request_prefix_handles_empty_and_padded_requests(self):
        """Execute the actual request-mapping arithmetic with CPU TL primitives."""
        path = Path(__file__).resolve().parents[4] / (
            "python/sglang/kernels/ops/attention/dsv4/ascend_c2_compressor_triton.py"
        )
        nodes = [
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "_c2_output_request"
        ]
        self.assertEqual(len(nodes), 1, "pooling must own its request prefix")
        node = nodes[0]
        node.decorator_list = []

        class Pointer:
            def __init__(self, values):
                self.values = values

            def __add__(self, indices):
                return self.values, indices

        def load(pointer, mask, other):
            values, indices = pointer
            return torch.where(mask, values[indices.clamp(0, len(values) - 1)], other)

        tl = SimpleNamespace(
            constexpr=int,
            arange=lambda begin, end: torch.arange(begin, end, dtype=torch.int32),
            load=load,
            where=torch.where,
            cumsum=torch.cumsum,
            min=lambda value, axis: torch.amin(value, dim=axis),
            sum=lambda value, axis: torch.sum(value, dim=axis),
            minimum=lambda a, b: torch.minimum(torch.as_tensor(a), torch.as_tensor(b)),
        )
        namespace = {"tl": tl}
        exec(
            compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"),
            namespace,
        )
        run = namespace[node.name]
        for blocks, starts, used in (
            ([2, 0, 4, 1, 0], [3, 1, 2, 1, 0], [3, 7, 0, 4, 1]),
            ([0, 0, 0], [1, 0, 1], [4, 4, 4]),
            (
                list(range(1, 66)),
                [i % 3 for i in range(65)],
                [i % 5 for i in range(65)],
            ),
        ):
            expected = []
            for req, bank in enumerate(blocks):
                if bank:
                    expected.extend(
                        req for t in range(used[req]) if (starts[req] + t) % 2
                    )
            batch = len(blocks)
            args = [
                Pointer(torch.tensor(v, dtype=torch.int32))
                for v in (blocks, used, starts)
            ]
            for row in range(len(expected) + 2):
                req, before, valid = run(
                    row, *args, batch, 1 << (batch - 1).bit_length()
                )
                self.assertEqual(bool(valid), row < len(expected))
                if row < len(expected):
                    self.assertEqual(int(req), expected[row])
                    self.assertEqual(int(before), expected.index(expected[row]))

    def test_npu_output_allocation_has_no_redundant_zero_fill(self):
        """The NPU pool overwrites all rows, including the zero padding tail."""

        class NpuCarrier:
            device = torch.device("privateuseone:0")

            def __init__(self, tensor):
                self.tensor = tensor

            def __getattr__(self, name):
                return getattr(self.tensor, name)

        kernel_module = ModuleType(
            "sglang.kernels.ops.attention.dsv4.ascend_c2_compressor_triton"
        )
        kernel_module.compress_c2_projected_npu = lambda *args: None
        kv = torch.empty(4, 512)
        tensors = [kv, kv, torch.empty(3, 4, 1024)]
        tensors += [
            torch.tensor(values, dtype=torch.int32)
            for values in ([1, 2], [0, 2, 4], [2, 2], [3, 2])
        ]
        run = _compress_dispatch()
        with patch.dict("sys.modules", {kernel_module.__name__: kernel_module}):
            with _RecordTensorOps() as record:
                out = run(*(NpuCarrier(t) for t in tensors))
        self.assertEqual(tuple(out.shape), (4, 512))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertNotIn("aten.new_zeros.default", record.ops)
        self.assertNotIn("aten.zero_.default", record.ops)

    def test_npu_launcher_does_not_materialize_torch_metadata(self):
        """Reintroducing the six-op metadata chain adds device launches per layer."""
        run = _kernel_launcher()
        kv = torch.empty(4, 512)
        state = torch.empty(3, 4, 1024)
        blocks = torch.tensor([1, 2], dtype=torch.int32)
        cu = torch.tensor([0, 2, 4], dtype=torch.int32)
        used = torch.tensor([2, 2], dtype=torch.int32)
        starts = torch.tensor([3, 2], dtype=torch.int32)
        out = torch.empty(4, 512, dtype=torch.bfloat16)
        with _RecordTensorOps() as record:
            run(kv, kv, state, blocks, cu, used, starts, out)
        self.assertEqual(record.ops, [])

    def test_loader_rejects_cuda_package_with_the_same_import_name(self):
        load_deep_gemm.cache_clear()
        try:
            with patch(
                "importlib.import_module",
                return_value=SimpleNamespace(bf16_gemm_nt=lambda *args: None),
            ):
                with self.assertRaisesRegex(RuntimeError, "DeepGEMM-Ascend"):
                    load_deep_gemm()
        finally:
            load_deep_gemm.cache_clear()

    def test_packed_projection_preserves_fp32_score_and_kv(self):
        torch.manual_seed(17)
        x = torch.randn(3, 5120, dtype=torch.bfloat16)
        wkv = torch.randn(512, 5120, dtype=torch.bfloat16)
        wgate = torch.randn_like(wkv)
        packed = pack_c2_projection_weight(wkv, wgate)
        score, kv = ascend_c2_projection(x, packed).split(512, dim=-1)
        self.assertEqual(kv.dtype, torch.float32)
        self.assertEqual(kv.stride(), (1024, 1))
        self.assertEqual(score.stride(), (1024, 1))
        torch.testing.assert_close(kv, x.float() @ wkv.float().T)
        torch.testing.assert_close(score, x.float() @ wgate.float().T)

        old_address = packed.data_ptr()
        wkv.fill_(2)
        refreshed = pack_c2_projection_weight(wkv, wgate, packed)
        self.assertEqual(refreshed.data_ptr(), old_address)
        torch.testing.assert_close(refreshed[512:], wkv)
        with self.assertRaises(TypeError):
            pack_c2_projection_weight(wkv.float(), wgate.float())

    def test_ring_wrap_and_verify_rewind_keep_predecessor(self):
        torch.manual_seed(19)
        dim = 512
        # Packed projections exercise row strides larger than their widths.
        packed = torch.randn(15, 2 * dim)
        score, kv = packed.split(dim, dim=-1)
        state = torch.randn(8, 4, 2 * dim)[::2]
        initial = state.clone()
        blocks, cu, used, starts = [2, 1, 0], [0, 9, 14, 15], [9, 5, 1], [3, 2, 0]
        expected, expected_state = _reference(
            kv, score, initial, blocks, cu, used, starts
        )
        out = compress_c2_projected(
            kv,
            score,
            state,
            torch.tensor(blocks, dtype=torch.int32),
            torch.tensor(cu, dtype=torch.int32),
            torch.tensor(used, dtype=torch.int32),
            torch.tensor(starts, dtype=torch.int32),
        )
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(state, expected_state)
        torch.testing.assert_close(state[0], initial[0])

        # A verify rejection restarts inside the retained ring. The immediately
        # preceding accepted row must survive and feed the next completed pair.
        second = torch.randn(2, 2 * dim)
        score2, kv2 = second.split(dim, dim=-1)
        args = ([2], [0, 2], [2], [9])
        expected, expected_state = _reference(kv2, score2, state, *args)
        out = compress_c2_projected(
            kv2,
            score2,
            state,
            *(torch.tensor(arg, dtype=torch.int32) for arg in args),
        )
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(state, expected_state)

    def test_empty_query_and_noncontiguous_bank_view(self):
        state = torch.randn(6, 4, 1024)[::2]
        saved = state.clone()
        out = compress_c2_projected(
            torch.empty(0, 512),
            torch.empty(0, 512),
            state,
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([0, 0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([7], dtype=torch.int32),
        )
        self.assertEqual(tuple(out.shape), (0, 512))
        torch.testing.assert_close(state, saved)

    def test_fake_capture_preserves_packed_output_and_padded_pool_shapes(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            x = torch.empty(256, 5120, dtype=torch.bfloat16)
            weight = torch.empty(1024, 5120, dtype=torch.bfloat16)
            score, kv = ascend_c2_projection(x, weight).split(512, -1)
            out = compress_c2_projected(
                kv,
                score,
                torch.empty(65, 8, 1024),
                torch.empty(64, dtype=torch.int32),
                torch.empty(65, dtype=torch.int32),
                torch.empty(64, dtype=torch.int32),
                torch.empty(64, dtype=torch.int32),
            )
            self.assertEqual(tuple(out.shape), (192, 512))
            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertEqual(kv.stride(), (1024, 1))


if __name__ == "__main__":
    unittest.main()
