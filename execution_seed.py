"""API-compatible random execution seeds for model-backed nodes."""

from __future__ import annotations

import secrets


def fresh_execution_seed(maximum: int = 0xFFFFFFFFFFFFFFFF) -> int:
    """Return a fresh seed in the inclusive range [0, maximum].

    This uses the OS-backed system RNG and never mutates Python's or PyTorch's
    global pseudo-random generator state.
    """
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 0:
        raise ValueError("maximum must be a non-negative integer.")
    return secrets.randbelow(maximum + 1)
