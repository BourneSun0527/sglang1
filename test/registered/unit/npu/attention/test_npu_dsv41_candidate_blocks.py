import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=90, suite="extra-a-test-npu")


@pytest.mark.parametrize("block_size", [8, 16])
def test_candidate_block_max_reuses_kernel_across_widths(block_size: int) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires Ascend")

    from deepinfer.model_executor.layers.tilelang_ops.candidate_blocks import (
        candidate_block_max_ref,
    )

    from sglang.srt.hardware_backend.npu.dsv4.dsv41_candidate_blocks import (
        candidate_block_max,
    )

    rng = torch.Generator().manual_seed(19)
    for rows, width in ((5, 63), (67, 4096), (65, 4160), (17, 32768), (5, 131072)):
        # Keep the row stride distinct from the width, as with padded MQA logits.
        storage = torch.randn((rows, width + 512), dtype=torch.bfloat16, generator=rng)
        logits = storage[:, :width]
        lengths = torch.randint(0, width + 1, (rows,), dtype=torch.int32, generator=rng)
        lengths[:4] = torch.tensor([0, 1, width - 1, width])

        ref_scores, ref_counts = candidate_block_max_ref(logits, lengths, block_size)
        scores, counts = candidate_block_max(
            storage.npu()[:, :width],
            lengths.npu(),
            block_size,
        )
        assert torch.equal(counts.cpu(), ref_counts)
        valid = torch.arange(ref_scores.shape[1])[None, :] < ref_counts[:, None]
        assert torch.equal(
            scores.cpu()[:, : ref_scores.shape[1]][valid], ref_scores[valid]
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
