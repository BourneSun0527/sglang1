"""DSV4.1 C2 score/KV projection: BF16 operands and FP32 output."""

import torch


@torch.library.custom_op("sglang::ascend_c2_projection", mutates_args=())
def ascend_c2_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``x @ weight.T`` for packed ``[score(512), KV(512)]`` weights.

    NPU dispatch requires Ascend 950 DeepGEMM, contiguous BF16 [T,5120] input
    and [1024,5120] weights. CPU dispatch provides the same FP32 contract.
    """
    if x.ndim != 2 or x.shape[1] != 5120 or weight.shape != (1024, 5120):
        raise ValueError("C2 projection requires [T,5120] and [1024,5120]")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("C2 projection requires BF16 input and weights")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("C2 projection requires contiguous operands")
    if x.device != weight.device:
        raise ValueError("C2 projection operands must share a device")
    if x.device.type == "cpu":
        return x.float() @ weight.float().T
    if x.device.type not in ("npu", "privateuseone"):
        raise ValueError("C2 projection supports Ascend NPU and CPU")
    from sglang.kernels.ops.attention.dsv4.ascend_deepinfer import load_deep_gemm

    result = x.new_empty((x.shape[0], 1024), dtype=torch.float32)
    if x.shape[0]:
        load_deep_gemm().bf16_gemm_nt(x, weight, result)
    return result


@ascend_c2_projection.register_fake
def _ascend_c2_projection_fake(x, weight):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)
