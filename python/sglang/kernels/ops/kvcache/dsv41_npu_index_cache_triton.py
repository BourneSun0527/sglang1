import triton
import triton.language as tl


@triton.jit
def _copy_index_rows_to_blocked(
    source,
    destination,
    slot,
    col,
    row_valid,
    NATIVE_ROWS: tl.constexpr,
    NUM_ROWS: tl.constexpr,
):
    valid = row_valid & (slot >= 0) & (slot < NUM_ROWS) & (col < 68)
    source_offset = (slot // NATIVE_ROWS) * (NATIVE_ROWS * 68) + tl.where(
        col < 64,
        (slot % NATIVE_ROWS) * 64 + col,
        NATIVE_ROWS * 64 + (slot % NATIVE_ROWS) * 4 + col - 64,
    )
    row = slot % 64
    group = col - 64
    destination_offset = (slot // 64) * 4352 + tl.where(
        col < 64,
        (col // 32) * 2048 + row * 32 + col % 32,
        4096 + (row // 16) * 64 + (group // 2) * 32 + (row % 16) * 2 + group % 2,
    )
    value = tl.load(source + source_offset, mask=valid, other=0)
    tl.store(destination + destination_offset, value, mask=valid)


@triton.jit
def copy_index_to_blocked_kernel(
    source, destination, slots, NATIVE_ROWS: tl.constexpr, NUM_ROWS: tl.constexpr
):
    slot = tl.load(slots + tl.program_id(0)).to(tl.int64)
    col = tl.arange(0, 128)
    _copy_index_rows_to_blocked(
        source, destination, slot, col, True, NATIVE_ROWS, NUM_ROWS
    )
