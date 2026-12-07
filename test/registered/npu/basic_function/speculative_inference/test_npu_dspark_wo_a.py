from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4_dspark import DSparkAttention
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


@pytest.mark.parametrize("use_bmm", [False, True])
def test_dspark_wo_a_preserves_group_and_token_order(use_bmm):
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")

    import torch_npu

    tokens, groups, width, rank = 24, 8, 4096, 1024
    # Small integers make the comparison exact and expose permutations.
    attention = torch.arange(tokens * groups * width, device="npu")
    attention = (attention % 7 - 3).view(tokens, 64, 512).bfloat16()
    weight = torch.arange(groups * rank * width, device="npu")
    weight = (weight % 13 - 6).view(groups * rank, width).bfloat16()
    module = SimpleNamespace(
        n_local_groups=groups,
        o_lora_rank=rank,
        wo_a=SimpleNamespace(weight=weight),
        _use_npu_bf16_wo_a=use_bmm,
    )
    expected = torch.einsum(
        "tgd,grd->tgr",
        attention.view(tokens, groups, width).float(),
        weight.view(groups, rank, width).float(),
    ).bfloat16()

    with patch.object(
        torch_npu,
        "npu_transpose_batchmatmul",
        wraps=torch_npu.npu_transpose_batchmatmul,
    ) as bmm:
        actual = DSparkAttention._project_wo_a(
            module, attention, torch.bfloat16, ForwardMode.TARGET_VERIFY
        )
    assert bmm.call_count == int(use_bmm)
    assert actual.shape == (tokens, groups, rank)
    if use_bmm:
        assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
