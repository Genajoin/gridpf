"""Kernels of the ordered Gauss-Seidel warm start.

Plain Python on numpy arrays: :mod:`gridpf.solvers.gauss_seidel_ordered` compiles
them with numba at run time. Kept apart from the rest of the package so that the
optional Cython build leaves the module as plain Python.
"""

from __future__ import annotations

import heapq

import numpy as np


def _traversal(
    n: int,
    from_idx: np.ndarray,
    to_idx: np.ndarray,
    z: np.ndarray,
    t: np.ndarray,
    xfmr: np.ndarray,
    ref: np.ndarray,
) -> np.ndarray:
    """Dijkstra from all slack buses, see ``traversal_order``."""
    # Incident branches of each bus in branch order: branch 2b leaves "from", 2b+1 "to".
    ptr = np.zeros(n + 1, dtype=np.int64)
    for b in range(from_idx.size):
        ptr[from_idx[b] + 1] += 1
        ptr[to_idx[b] + 1] += 1
    for k in range(n):
        ptr[k + 1] += ptr[k]
    fill = ptr[:-1].copy()
    ends = np.empty(2 * from_idx.size, dtype=np.int64)
    for b in range(from_idx.size):
        ends[fill[from_idx[b]]] = 2 * b
        fill[from_idx[b]] += 1
        ends[fill[to_idx[b]]] = 2 * b + 1
        fill[to_idx[b]] += 1

    dist = np.full(n, np.inf)
    scale = np.ones(n)
    done = np.zeros(n, dtype=np.bool_)
    is_ref = np.zeros(n, dtype=np.bool_)
    order = np.empty(n, dtype=np.int64)
    n_order = 0
    heap = [(0.0, int(k)) for k in ref]
    heapq.heapify(heap)
    for k in ref:
        dist[k] = 0.0
        is_ref[k] = True
    while heap:
        d, k = heapq.heappop(heap)
        if done[k]:
            continue
        done[k] = True
        if not is_ref[k]:
            order[n_order] = k
            n_order += 1
        s = scale[k]
        for p in range(ptr[k], ptr[k + 1]):
            b = ends[p] // 2
            from_side = ends[p] % 2 == 0
            nb = int(to_idx[b] if from_side else from_idx[b])
            if done[nb]:
                continue
            if not xfmr[b]:
                w, s_nb = s * s * z[b], s
            elif from_side:
                w, s_nb = s * s * z[b], s / t[b]
            else:
                w, s_nb = t[b] * t[b] * z[b], s * t[b]
            if d + w < dist[nb]:
                dist[nb] = d + w
                scale[nb] = s_nb
                heapq.heappush(heap, (float(d + w), nb))
    return order[:n_order]


def _gs_pass(
    order: np.ndarray,
    y_ptr: np.ndarray,
    y_col: np.ndarray,
    y_data: np.ndarray,
    diag_y: np.ndarray,
    s_inj: np.ndarray,
    y_load: np.ndarray,
    is_pv: np.ndarray,
    v_set: np.ndarray,
    V: np.ndarray,
) -> None:
    """One pass over the buses of ``order``, ``V`` is updated in place.

    ``s_inj`` holds the injections without the loads that enter the diagonal as
    ``y_load``.
    """
    for k in order:
        v_k = V[k]
        others = 0.0 + 0.0j
        for p in range(y_ptr[k], y_ptr[k + 1]):
            others += y_data[p] * V[y_col[p]]
        others -= diag_y[k] * v_k
        y_kk = diag_y[k] + y_load[k]
        v_new = 1.0 + 0.0j
        if v_k != 0.0 and y_kk != 0.0:
            s_k = s_inj[k]
            if is_pv[k]:
                s_k = complex(s_k.real, (v_k * np.conj(others + y_kk * v_k)).imag)
            v = (np.conj(s_k / v_k) - others) / y_kk
            if np.isfinite(v.real) and np.isfinite(v.imag):
                v_new = v
        if is_pv[k]:
            v_new = v_set[k] * v_new / abs(v_new) if v_new != 0.0 else complex(v_set[k])
        V[k] = v_new
