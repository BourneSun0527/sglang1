from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4_dspark import DSparkAttention
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


@pytest.mark.parametrize("case", ["disabled", "contiguous", "strided"])
def test_dspark_wo_a_preserves_group_and_token_order(case):
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")

    import torch_npu

    tokens, heads, head_dim, groups, rank = 24, 64, 512, 8, 1024
    width = heads * head_dim // groups
    stride = 2 if case == "strided" else 1
    # Small integers make the comparison exact and expose permutations.
    attention = torch.arange(tokens * stride * heads * head_dim, device="npu")
    attention = (attention % 7 - 3).view(-1, heads, head_dim).bfloat16()[::stride]
    weight = torch.arange(groups * rank * width, device="npu")
    weight = (weight % 13 - 6).view(groups * rank, width).bfloat16()
    bmm = Mock(wraps=torch_npu.npu_transpose_batchmatmul)
    module = SimpleNamespace(
        n_local_groups=groups,
        o_lora_rank=rank,
        wo_a=SimpleNamespace(weight=weight),
        _npu_wo_a_bmm=bmm if case != "disabled" else None,
    )
    expected = torch.einsum(
        "tgd,grd->tgr",
        attention.view(tokens, groups, width).float(),
        weight.view(groups, rank, width).float(),
    ).bfloat16()

    actual = DSparkAttention._project_wo_a(
        module, attention, torch.bfloat16, ForwardMode.TARGET_VERIFY
    )
    use_bmm = case == "contiguous"
    assert bmm.call_count == int(use_bmm)
    assert actual.shape == (tokens, groups, rank)
    if use_bmm:
        assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
