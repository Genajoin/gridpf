"""The linear system of Newton-Raphson on a fixed pattern (``linear_solver="lu"``).

The pattern of the Jacobian does not change between iterations, only its values
do. So the symbolic part — the pattern itself, the elimination order, the fill
of the factors — is computed once per network and set of PV / PQ buses, and an
iteration only fills in the values and runs a numeric LU.

The LU does not pivot, which is not safe for every matrix. So each solution is
checked by its backward error and refined, and a system with a vanishing pivot
or an unacceptable error is left to the caller, which solves it with scipy as
without this module. Such a system is typically singular (an island without a
slack bus).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.linalg import splu

from gridpf.algebra import _newton_kernels as _plain


logger = logging.getLogger(__name__)

#: A pivot not above this share of the largest entry of its row and column of the
#: Jacobian counts as vanishing.
PIVOT_TOL = 1e-12
#: Backward error at which refinement stops, and the largest one accepted.
REFINE_ABOVE = 1e-14
ACCEPT_BELOW = 1e-11
MAX_REFINEMENTS = 3
#: Analyses kept for further runs on the same network.
CACHED_ANALYSES = 4

_KERNEL_NAMES = (
    "jacobian_pattern",
    "jacobian_values",
    "split_entries",
    "etree_counts",
    "fill_pattern",
    "factorize",
    "solve",
    "residual",
)


@dataclass(frozen=True)
class NewtonKernels:
    """Kernels of :mod:`gridpf.algebra._newton_kernels`, plain or compiled."""

    jacobian_pattern: Callable[..., Any]
    jacobian_values: Callable[..., Any]
    split_entries: Callable[..., Any]
    etree_counts: Callable[..., Any]
    fill_pattern: Callable[..., Any]
    factorize: Callable[..., Any]
    solve: Callable[..., Any]
    residual: Callable[..., Any]


def python_kernels() -> NewtonKernels:
    """The kernels as plain Python (slow, for tests)."""
    return NewtonKernels(**{name: getattr(_plain, f"_{name}") for name in _KERNEL_NAMES})


_compiled: NewtonKernels | None = None
_compiled_ready = False
_compile_lock = threading.Lock()


def compiled_kernels() -> NewtonKernels | None:
    """The kernels compiled with numba, once per process; ``None`` without numba."""
    global _compiled, _compiled_ready
    with _compile_lock:
        if not _compiled_ready:
            _compiled = _compile()
            _compiled_ready = True
        return _compiled


def _compile() -> NewtonKernels | None:
    try:
        from numba import njit
    except Exception as exc:  # ImportError (no numba) or a numba-side failure
        logger.warning("linear_solver='lu' needs numba, scipy is used: %s", exc)
        return None
    plain = python_kernels()
    try:
        jit = njit(cache=True)
        return NewtonKernels(**{k: jit(getattr(plain, k)) for k in _KERNEL_NAMES})
    except RuntimeError:  # no writable cache location: compile per process
        return NewtonKernels(**{k: njit(getattr(plain, k)) for k in _KERNEL_NAMES})


@dataclass(frozen=True, eq=False)
class Analysis:
    """Everything that depends on the pattern of Ybus and the bus types only."""

    y_ptr: np.ndarray
    y_col: np.ndarray
    pv: np.ndarray
    pq: np.ndarray
    at_va: np.ndarray
    at_vm: np.ndarray
    ptr: np.ndarray
    col: np.ndarray
    perm_inv: np.ndarray
    a_ptr: np.ndarray
    a_row: np.ndarray
    a_src: np.ndarray
    b_ptr: np.ndarray
    b_col: np.ndarray
    b_src: np.ndarray
    l_ptr: np.ndarray
    l_row: np.ndarray

    def is_for(self, Ybus: csr_matrix, pv: np.ndarray, pq: np.ndarray) -> bool:
        return (
            np.array_equal(self.pv, pv)
            and np.array_equal(self.pq, pq)
            and np.array_equal(self.y_ptr, Ybus.indptr)
            and np.array_equal(self.y_col, Ybus.indices)
        )


def analyse(Ybus: csr_matrix, pv: np.ndarray, pq: np.ndarray, kernels: NewtonKernels) -> Analysis:
    """Symbolic part of the Newton system.

    Raises:
        RuntimeError: SuperLU could not order the network.
    """
    n_bus = Ybus.shape[0]
    y_ptr = Ybus.indptr.astype(np.int64)
    y_col = Ybus.indices.astype(np.int64)
    n_va = pv.size + pq.size
    n = n_va + pq.size
    # The order of unknowns of build_jacobian: δ of PV, δ of PQ, |V| of PQ.
    at_va = np.full(n_bus, -1, dtype=np.int64)
    at_vm = np.full(n_bus, -1, dtype=np.int64)
    at_va[pv] = np.arange(pv.size)
    at_va[pq] = np.arange(pv.size, n_va)
    at_vm[pq] = np.arange(n_va, n)

    ptr = np.zeros(n + 1, dtype=np.int64)
    kernels.jacobian_pattern(n_bus, y_ptr, y_col, at_va, at_vm, ptr, np.empty(0, dtype=np.int64))
    nnz = int(ptr[-1])
    col = np.empty(nnz, dtype=np.int64)
    ptr[:] = 0
    kernels.jacobian_pattern(n_bus, y_ptr, y_col, at_va, at_vm, ptr, col)

    # Both unknowns of a bus go next to each other, in the order of the buses.
    order = np.concatenate([pv, pq]).astype(np.int64)
    position = _minimum_degree(y_ptr, y_col, order)
    bus = np.empty(n_va, dtype=np.int64)
    bus[position] = order
    unknown = np.column_stack([at_va[bus], at_vm[bus]]).ravel()
    unknown = unknown[unknown >= 0]
    perm_inv = np.empty(n, dtype=np.int64)
    perm_inv[unknown] = np.arange(n)

    a_ptr, b_ptr, r_ptr, l_ptr = (np.empty(n + 1, dtype=np.int64) for _ in range(4))
    a_row, a_src, b_col, b_src, r_col = (np.empty(nnz, dtype=np.int64) for _ in range(5))
    kernels.split_entries(
        n, ptr, col, perm_inv, a_ptr, a_row, a_src, b_ptr, b_col, b_src, r_ptr, r_col
    )
    parent = np.empty(n, dtype=np.int64)
    kernels.etree_counts(n, r_ptr, r_col, parent, l_ptr)
    l_row = np.empty(int(l_ptr[-1]), dtype=np.int64)
    kernels.fill_pattern(n, r_ptr, r_col, parent, l_ptr, l_row)
    n_lower = int(a_ptr[-1])
    n_upper = int(b_ptr[-1])
    return Analysis(
        y_ptr=y_ptr,
        y_col=y_col,
        pv=pv.copy(),
        pq=pq.copy(),
        at_va=at_va,
        at_vm=at_vm,
        ptr=ptr,
        col=col,
        perm_inv=perm_inv,
        a_ptr=a_ptr,
        a_row=a_row[:n_lower].copy(),
        a_src=a_src[:n_lower].copy(),
        b_ptr=b_ptr,
        b_col=b_col[:n_upper].copy(),
        b_src=b_src[:n_upper].copy(),
        l_ptr=l_ptr,
        l_row=l_row,
    )


def _minimum_degree(y_ptr: np.ndarray, y_col: np.ndarray, buses: np.ndarray) -> np.ndarray:
    """Position of every bus of ``buses`` in a minimum-degree ordering of the network.

    SuperLU orders by the pattern alone, but only as part of a factorization: it
    gets a diagonally dominant matrix with this pattern.
    """
    n = buses.size
    at = np.full(y_ptr.size - 1, -1, dtype=np.int64)
    at[buses] = np.arange(n)
    row = at[np.repeat(np.arange(y_ptr.size - 1), np.diff(y_ptr))]
    col = at[y_col]
    keep = (row >= 0) & (col >= 0) & (row != col)
    r, c = row[keep], col[keep]
    degree = np.bincount(r, minlength=n) + np.bincount(c, minlength=n)
    diag = np.arange(n, dtype=np.int64)
    pattern = csc_matrix(
        (
            np.concatenate([np.full(2 * r.size, -1.0), 2.0 * degree + 1.0]),
            (np.concatenate([r, c, diag]), np.concatenate([c, r, diag])),
        ),
        shape=(n, n),
    )
    lu = splu(
        pattern,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    position: np.ndarray = lu.perm_c.astype(np.int64)
    return position


_recent: tuple[Analysis, ...] = ()


def _analysis_for(
    Ybus: csr_matrix, pv: np.ndarray, pq: np.ndarray, kernels: NewtonKernels
) -> Analysis:
    global _recent
    for known in _recent:
        if known.is_for(Ybus, pv, pq):
            return known
    analysis = analyse(Ybus, pv, pq, kernels)
    _recent = (analysis, *_recent[: CACHED_ANALYSES - 1])
    return analysis


class NewtonSystem:
    """Solves the Newton systems of one run; see the module description."""

    def __init__(self, Ybus: csr_matrix, kernels: NewtonKernels) -> None:
        self._ybus = Ybus
        self._y_val = np.asarray(Ybus.data, dtype=np.complex128)
        self._kernels = kernels
        self._pv: np.ndarray | None = None
        self._pq: np.ndarray | None = None
        self._analysis: Analysis | None = None
        self._no_load = np.zeros(Ybus.shape[0], dtype=np.complex128)

    def _prepare(self, pv: np.ndarray, pq: np.ndarray) -> Analysis | None:
        """Analysis for the bus types; ``None`` once they turned out unsuitable."""
        if self._pv is None or not (np.array_equal(self._pv, pv) and np.array_equal(self._pq, pq)):
            self._pv, self._pq = pv.copy(), pq.copy()
            try:
                self._analysis = _analysis_for(self._ybus, pv, pq, self._kernels)
            except RuntimeError as exc:
                logger.debug("newton system: no ordering: %s", exc)
                self._analysis = None
        return self._analysis

    def solve(
        self,
        V: np.ndarray,
        pv: np.ndarray,
        pq: np.ndarray,
        dS_load_dVm: np.ndarray | None,
        b: np.ndarray,
    ) -> np.ndarray | None:
        """``J(V) · x = b`` in the unknowns of :func:`gridpf.algebra.jacobian.build_jacobian`.

        ``None`` when the system needs a pivoting solver; the further systems with
        the same bus types then return ``None`` at once. Also ``None`` at a zero
        or non-finite voltage.
        """
        if b.size == 0:
            return None
        an = self._prepare(pv, pq)
        if an is None:
            return None
        if not np.all(np.abs(V) > 0.0):  # also False for NaN: no derivatives by |V|
            return None
        k = self._kernels
        n = b.size
        values = np.empty(an.col.size)
        load = self._no_load if dS_load_dVm is None else dS_load_dVm
        k.jacobian_values(
            an.at_va.size,
            an.y_ptr,
            an.y_col,
            self._y_val,
            V,
            load,
            an.at_va,
            an.at_vm,
            an.ptr,
            values,
        )
        low = np.empty(an.l_row.size)
        up = np.empty(an.l_row.size)
        failed = k.factorize(
            n,
            an.a_ptr,
            an.a_row,
            an.a_src,
            an.b_ptr,
            an.b_col,
            an.b_src,
            values,
            an.l_ptr,
            an.l_row,
            low,
            up,
            PIVOT_TOL,
        )
        if failed:
            logger.debug("newton system: vanishing pivot %d of %d, scipy is used", failed, n)
            self._analysis = None
            return None
        x = np.empty(n)
        k.solve(n, an.l_ptr, an.l_row, low, up, an.perm_inv, b, x)
        r = np.empty(n)
        error = k.residual(n, an.ptr, an.col, values, x, b, r)
        for _ in range(MAX_REFINEMENTS):
            if not REFINE_ABOVE < error < np.inf:
                break
            step = np.empty(n)
            k.solve(n, an.l_ptr, an.l_row, low, up, an.perm_inv, r, step)
            refined = x + step
            r_new = np.empty(n)
            error_new = k.residual(n, an.ptr, an.col, values, refined, b, r_new)
            if not error_new < error:
                break
            x, r, error = refined, r_new, error_new
        if not error <= ACCEPT_BELOW:
            logger.debug("newton system: backward error %.1e, scipy is used", error)
            self._analysis = None
            return None
        return x
