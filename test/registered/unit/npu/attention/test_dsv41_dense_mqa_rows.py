"""CPU interpretation of the dense MQA metadata kernel's integer operations."""

import ast
from itertools import product
from pathlib import Path
import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Pointer:
    def __init__(self, data, offset=0, writes=None):
        self.data, self.offset, self.writes = data, offset, writes

    def __add__(self, offset):
        return _Pointer(self.data, self.offset + offset, self.writes)


class _IntegerLanguage:
    """Interpret loads/stores without importing a platform Triton compiler."""

    constexpr = int
    int32 = torch.int32
    arange = staticmethod(torch.arange)
    sum = staticmethod(torch.sum)

    def program_id(self, axis):
        return self.program[axis]

    @staticmethod
    def cdiv(a, b):
        return (a + b - 1) // b

    @staticmethod
    def where(condition, yes, no):
        return torch.where(
            torch.as_tensor(condition), torch.as_tensor(yes), torch.as_tensor(no)
        )

    @staticmethod
    def maximum(a, b):
        return torch.maximum(torch.as_tensor(a), torch.as_tensor(b))

    @staticmethod
    def load(pointer, mask=True, other=0):
        offsets = torch.as_tensor(pointer.offset, dtype=torch.int64)
        mask = torch.as_tensor(mask).expand_as(offsets)
        out = torch.full_like(offsets, other, dtype=pointer.data.dtype)
        if mask.any():
            out[mask] = pointer.data[offsets[mask]]
        return out

    @staticmethod
    def store(pointer, value, mask=True):
        offsets = torch.as_tensor(pointer.offset, dtype=torch.int64)
        mask = torch.as_tensor(mask).expand_as(offsets)
        values = torch.as_tensor(value).expand_as(offsets)
        pointer.data[offsets[mask]] = values[mask].to(pointer.data.dtype)
        if pointer.writes is not None:
            pointer.writes[offsets[mask]] += 1


def _load_kernel(language):
    root = Path(__file__).resolve().parents[5]
    base = root / "python/sglang/srt/hardware_backend/npu/dsv4"
    namespace = {"tl": language}
    for filename, name in (
        ("dsv41_paged_mqa_metadata.py", "query_owner_and_length"),
        ("dsv41_dense_mqa.py", "_prepare_dense_rows_parallel"),
    ):
        tree = ast.parse((base / filename).read_text())
        node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
        )
        node.decorator_list = []
        exec(
            compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"),
            namespace,
        )
    return namespace["_prepare_dense_rows_parallel"]


class TestDenseMqaRows(CustomTestCase):
    def test_ragged_rows_strides_and_every_column_written_once(self):
        language = _IntegerLanguage()
        kernel = _load_kernel(language)
        for page_cols, rows in product((0, 1, 255, 1025, 8193), (8, 32)):
            for ratio in (1, 2):
                with self.subTest(page_cols=page_cols, ratio=ratio, rows=rows):
                    final = torch.tensor([131, 0, 129], dtype=torch.int64)
                    cu = torch.tensor([0, 4, 4, 6], dtype=torch.int32)
                    stride = 2 * page_cols + 7
                    backing = torch.arange(3 * stride, dtype=torch.int32)
                    pages = backing.as_strided((3, page_cols), (stride, 2))
                    lengths = torch.full((rows,), -77, dtype=torch.int32)
                    owners = torch.full_like(lengths, -77)
                    tables = torch.full((rows * page_cols,), -77, dtype=torch.int32)
                    lw, ow, tw = (
                        torch.zeros_like(lengths),
                        torch.zeros_like(owners),
                        torch.zeros_like(tables),
                    )
                    shards = max(1, min((page_cols + 1023) // 1024, 64 // rows))
                    for row in range(rows):
                        for shard in range(shards):
                            language.program = (row, shard)
                            kernel(
                                _Pointer(final),
                                _Pointer(cu),
                                _Pointer(backing),
                                _Pointer(lengths, writes=lw),
                                _Pointer(owners, writes=ow),
                                _Pointer(tables, writes=tw),
                                3,
                                page_cols,
                                stride,
                                2,
                                ratio,
                                1024,
                                shards,
                            )
                    self.assertEqual(
                        lengths.tolist(),
                        [n // ratio for n in (128, 129, 130, 131, 128, 129)]
                        + [0] * (rows - 6),
                    )
                    self.assertEqual(
                        owners.tolist(), [0, 0, 0, 0, 2, 2] + [3] * (rows - 6)
                    )
                    expected = torch.cat(
                        (
                            pages[0:1].expand(4, -1),
                            pages[2:3].expand(2, -1),
                            torch.zeros((rows - 6, page_cols), dtype=torch.int32),
                        )
                    )
                    torch.testing.assert_close(tables.view(rows, page_cols), expected)
                    self.assertTrue(
                        (lw == 1).all() and (ow == 1).all() and (tw == 1).all()
                    )


if __name__ == "__main__":
    unittest.main()
