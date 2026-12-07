"""C2 packed weight preparation; called after loading, before graph capture."""

import torch


@torch.no_grad()
def pack_c2_projection_weight(
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    packed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Refresh [score, KV] without moving an existing graph-visible buffer."""
    if wkv.shape != (512, 5120) or wgate.shape != wkv.shape:
        raise ValueError("Packed C2 requires two [512,5120] projection weights")
    if wkv.dtype != torch.bfloat16 or wgate.dtype != torch.bfloat16:
        raise TypeError("Packed C2 requires BF16 weights; FP32 is not downcast")
    if wkv.device != wgate.device:
        raise ValueError("C2 weights must share a device")
    if packed is None:
        packed = wkv.new_empty((1024, 5120))
    elif (
        packed.shape != (1024, 5120)
        or packed.device != wkv.device
        or packed.dtype != torch.bfloat16
        or not packed.is_contiguous()
    ):
        raise ValueError("Existing packed C2 buffer has incompatible storage")
    packed[:512].copy_(wgate)
    packed[512:].copy_(wkv)
    return packed
