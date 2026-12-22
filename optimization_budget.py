"""Hard limits for Flash-owned optimization workspace and source payloads.

The workspace limit applies only to buffers/chunks allocated or selected by this
node pack. It is not a cap on ComfyUI model weights, activations, VAE memory,
third-party kernels, CUDA allocator reservations, or operating-system RAM.
"""
from __future__ import annotations

import math


WORKSPACE_BUDGET_MIB = 40
WORKSPACE_BUDGET_BYTES = WORKSPACE_BUDGET_MIB * 1024 * 1024
PACKAGE_PAYLOAD_BUDGET_BYTES = WORKSPACE_BUDGET_BYTES
ACTIVATION_ROW_ALIGNMENT = 256
# Conservative planning assumptions for an H3 projection chunk. Four transient
# FP16/BF16 buffers at a 4096-wide hidden row are budgeted per selected row.
H3_ESTIMATED_HIDDEN_WIDTH = 4096
H3_ESTIMATED_ELEMENT_BYTES = 2
H3_TRANSIENT_BUFFER_COUNT = 4


def maximum_h3_chunk_rows(
    *,
    budget_bytes: int = WORKSPACE_BUDGET_BYTES,
    hidden_width: int = H3_ESTIMATED_HIDDEN_WIDTH,
    element_bytes: int = H3_ESTIMATED_ELEMENT_BYTES,
    transient_buffers: int = H3_TRANSIENT_BUFFER_COUNT,
) -> int:
    """Return a 256-row aligned chunk fitting the conservative 40 MiB estimate."""
    values = (budget_bytes, hidden_width, element_bytes, transient_buffers)
    if any(isinstance(value, bool) or int(value) <= 0 for value in values):
        raise ValueError("Workspace and activation estimate values must be positive integers.")
    bytes_per_row = int(hidden_width) * int(element_bytes) * int(transient_buffers)
    raw_rows = int(budget_bytes) // bytes_per_row
    aligned = (raw_rows // ACTIVATION_ROW_ALIGNMENT) * ACTIVATION_ROW_ALIGNMENT
    if aligned < ACTIVATION_ROW_ALIGNMENT:
        raise ValueError("The workspace budget cannot hold one aligned activation chunk.")
    return aligned


def clamp_h3_chunk_rows(requested_rows: int) -> tuple[int, int]:
    """Clamp a requested H3 chunk to the 40 MiB estimated workspace budget."""
    if isinstance(requested_rows, bool):
        raise ValueError("requested_rows must be an integer.")
    rows = int(requested_rows)
    if rows < ACTIVATION_ROW_ALIGNMENT or rows % ACTIVATION_ROW_ALIGNMENT:
        raise ValueError("requested_rows must be 256-row aligned and at least 256.")
    maximum = maximum_h3_chunk_rows()
    return min(rows, maximum), maximum


def attention_tile_shape(head_dim: int) -> tuple[int, int, int]:
    """Choose Triton attention tiles whose estimated staging stays under 40 MiB.

    The Triton kernel keeps these intermediates in per-program registers/on-chip
    staging and writes only the required attention output tensor to device memory.
    This estimate is not a process-wide or GPU-wide memory cap.
    """
    if isinstance(head_dim, bool) or int(head_dim) < 1 or int(head_dim) > 256:
        raise ValueError("head_dim must be between 1 and 256.")
    dimension = 1 << (int(head_dim) - 1).bit_length()
    candidates = (64, 32, 16, 8)
    for block_m in candidates:
        for block_n in candidates:
            # Conservative FP32 element estimate for Q/K/V, accumulation,
            # score and probability staging for one Triton program.
            estimated = 4 * (
                3 * block_m * dimension
                + 2 * block_n * dimension
                + 2 * block_m * block_n
            )
            if estimated <= WORKSPACE_BUDGET_BYTES:
                return block_m, block_n, estimated
    raise RuntimeError("No safe Triton attention tile fits the 40 MiB workspace budget.")
