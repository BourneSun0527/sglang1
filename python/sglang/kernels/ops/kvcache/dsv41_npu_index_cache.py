"""Copy already-quantized DSV4.1 index rows into Ascend's blocked MQA layout."""

import torch


def copy_dsv41_index_to_blocked(
    combined: torch.Tensor, blocked: torch.Tensor, slots: torch.Tensor
) -> None:
    """Update persistent FP4/E8M0 rows selected by compressed-token slots.

    ``combined`` stores each page's packed K followed by its E8M0 scales.
    ``blocked`` is nominally uint8 ``[pages, 64, 1, 68]``; its bytes use two
    32-byte K stripes and 16-row scale tiles, as required by Ascend DeepGEMM's
    ``use_ascend_kv_layout=True``. Negative/padded slots are skipped. The CPU
    path exercises the byte-layout contract without requiring an NPU runtime.
    """
    for name, tensor in (("combined", combined), ("blocked", blocked)):
        if tensor.dtype != torch.uint8 or tensor.ndim != 4:
            raise ValueError(f"{name} must be a uint8 [pages, rows, 1, 68] tensor")
        if tensor.shape[2:] != (1, 68) or not tensor.is_contiguous():
            raise ValueError(
                f"{name} must have contiguous [pages, rows, 1, 68] storage"
            )
    if blocked.shape[1] != 64 or combined.shape[1] not in (64, 128):
        raise ValueError("native pages must have 64/128 rows and blocked pages 64 rows")
    if combined.device != blocked.device or slots.device != combined.device:
        raise ValueError("index buffers and slots must be on the same device")
    if slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("compressed-token slots must have int32/int64 dtype")
    if combined.numel() > blocked.numel():
        raise ValueError("blocked cache cannot hold all native compressed-token slots")
    if not slots.numel():
        return
    # The device kernel addresses this vector by pointer arithmetic.
    slots = slots.reshape(-1).contiguous()
    if combined.device.type != "cpu":
        from .dsv41_npu_index_cache_triton import copy_index_to_blocked_kernel

        copy_index_to_blocked_kernel[(slots.numel(),)](
            combined,
            blocked,
            slots,
            NATIVE_ROWS=combined.shape[1],
            NUM_ROWS=combined.shape[0] * combined.shape[1],
        )
        return

    slots = slots.flatten().long()
    slots = slots[(slots >= 0) & (slots < combined.shape[0] * combined.shape[1])]
    columns = torch.arange(68)
    native_page, native_row = slots // combined.shape[1], slots % combined.shape[1]
    src = native_page[:, None] * combined.shape[1] * 68 + torch.where(
        columns < 64,
        native_row[:, None] * 64 + columns,
        combined.shape[1] * 64 + native_row[:, None] * 4 + columns - 64,
    )
    row = slots[:, None] % 64
    group = columns - 64
    dst = (slots[:, None] // 64) * 4352 + torch.where(
        columns < 64,
        (columns // 32) * 2048 + row * 32 + columns % 32,
        4096 + (row // 16) * 64 + (group // 2) * 32 + (row % 16) * 2 + group % 2,
    )
    blocked.view(-1)[dst] = combined.view(-1)[src]
