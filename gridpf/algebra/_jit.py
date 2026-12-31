"""Compilation of the plain Python kernels with numba."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any


logger = logging.getLogger(__name__)


def jit_kernels(plain: Mapping[str, Callable[..., Any]]) -> dict[str, Callable[..., Any]] | None:
    """The kernels compiled on first call; ``None`` (with a warning) without numba."""
    try:
        from numba import njit
    except Exception as exc:  # ImportError (no numba) or a numba-side failure
        logger.warning("linear_solver='lu' needs numba, the slower code is used: %s", exc)
        return None
    try:
        jit = njit(cache=True)
        return {name: jit(kernel) for name, kernel in plain.items()}
    except RuntimeError:  # no writable cache location: compile per process
        return {name: njit(kernel) for name, kernel in plain.items()}
