"""Kernels of the Newton linear system: Jacobian values and sparse LU.

Plain Python on numpy arrays: :mod:`gridpf.algebra.newton_system` compiles them
with numba at run time. Kept apart from the rest of the package so that the
optional Cython build leaves the module as plain Python. The kernels call no
helper functions.

The Jacobian is in CSR form on a fixed pattern. The factorization works on the
pattern made symmetric, so ``L`` and ``Uᵀ`` share one structure: that of the
Cholesky factor of a symmetric matrix with this pattern. Column ``j`` of the
factor arrays holds the column of ``L`` and the row of ``U``; the row indices
ascend, so the diagonal entry comes first.
"""

from __future__ import annotations

import numpy as np


def _jacobian_pattern(
    n_bus: int,
    y_ptr: np.ndarray,
    y_col: np.ndarray,
    at_va: np.ndarray,
    at_vm: np.ndarray,
    ptr: np.ndarray,
    col: np.ndarray,
) -> None:
    """CSR pattern of the Jacobian from the pattern of Ybus.

    ``at_va[i]`` / ``at_vm[i]`` is the index of the angle / modulus unknown of bus
    ``i`` (-1 — not an unknown), and at the same time the row of its P / Q
    equation. A row holds the pair of diagonal entries first, then the
    off-diagonal entries in the order of the row of Ybus.
    """
    for i in range(n_bus):
        if at_va[i] < 0:
            continue
        size = 1 + int(at_vm[i] >= 0)
        for q in range(y_ptr[i], y_ptr[i + 1]):
            k = y_col[q]
            if k != i:
                size += int(at_va[k] >= 0) + int(at_vm[k] >= 0)
        ptr[at_va[i] + 1] = size
        if at_vm[i] >= 0:
            ptr[at_vm[i] + 1] = size
    ptr[0] = 0
    for r in range(ptr.size - 1):
        ptr[r + 1] += ptr[r]
    if col.size == 0:  # counting pass
        return
    for i in range(n_bus):
        for r in (at_va[i], at_vm[i]):
            if r < 0:
                continue
            p = ptr[r]
            col[p] = at_va[i]
            p += 1
            if at_vm[i] >= 0:
                col[p] = at_vm[i]
                p += 1
            for q in range(y_ptr[i], y_ptr[i + 1]):
                k = y_col[q]
                if k == i:
                    continue
                if at_va[k] >= 0:
                    col[p] = at_va[k]
                    p += 1
                if at_vm[k] >= 0:
                    col[p] = at_vm[k]
                    p += 1


def _jacobian_values(
    n_bus: int,
    y_ptr: np.ndarray,
    y_col: np.ndarray,
    y_val: np.ndarray,
    v: np.ndarray,
    load: np.ndarray,
    at_va: np.ndarray,
    at_vm: np.ndarray,
    ptr: np.ndarray,
    out: np.ndarray,
) -> None:
    """Values on the pattern of :func:`_jacobian_pattern`.

    The derivatives of ``S = V · conj(Ybus · V)`` as in
    :mod:`gridpf.algebra.jacobian`; ``load`` is ``∂S_load/∂|V|`` per bus.
    """
    for i in range(n_bus):
        if at_va[i] < 0:
            continue
        p = ptr[at_va[i]]
        has_q = at_vm[i] >= 0
        shift = ptr[at_vm[i]] - p if has_q else 0
        at = p + 1 + int(has_q)
        current = 0.0 + 0.0j
        own = 0.0 + 0.0j
        for q in range(y_ptr[i], y_ptr[i + 1]):
            k = y_col[q]
            yv = y_val[q] * v[k]
            current += yv
            if k == i:
                own += yv
                continue
            s = v[i] * np.conj(yv)
            if at_va[k] >= 0:  # −j·s
                out[at] = s.imag
                if has_q:
                    out[at + shift] = -s.real
                at += 1
            if at_vm[k] >= 0:
                s = s / abs(v[k])
                out[at] = s.real
                if has_q:
                    out[at + shift] = s.imag
                at += 1
        d_va = 1j * v[i] * np.conj(current - own)
        out[p] = d_va.real
        if has_q:
            vm = abs(v[i])
            d_vm = v[i] * np.conj(own) / vm + np.conj(current) * v[i] / vm + load[i]
            out[p + 1] = d_vm.real
            out[p + shift] = d_va.imag
            out[p + 1 + shift] = d_vm.imag


def _split_entries(
    n: int,
    ptr: np.ndarray,
    col: np.ndarray,
    pinv: np.ndarray,
    a_ptr: np.ndarray,
    a_row: np.ndarray,
    a_src: np.ndarray,
    b_ptr: np.ndarray,
    b_col: np.ndarray,
    b_src: np.ndarray,
    r_ptr: np.ndarray,
    r_col: np.ndarray,
) -> None:
    """Entries of a CSR matrix in the order of elimination.

    ``pinv[i]`` is the position of row and column ``i``. Column ``j`` of the lower
    triangle with the diagonal is ``a_*``, row ``j`` of the strict upper triangle is
    ``b_*``; ``*_src`` is the slot of the value. ``r_*`` lists the columns ``k <= i`` of
    every row ``i`` of the pattern made symmetric (with repetitions).
    """
    for j in range(n + 1):
        a_ptr[j] = 0
        b_ptr[j] = 0
        r_ptr[j] = 0
    for i in range(n):
        r = pinv[i]
        for q in range(ptr[i], ptr[i + 1]):
            c = pinv[col[q]]
            if r >= c:
                a_ptr[c + 1] += 1
            else:
                b_ptr[r + 1] += 1
            r_ptr[max(r, c) + 1] += 1
    for j in range(n):
        a_ptr[j + 1] += a_ptr[j]
        b_ptr[j + 1] += b_ptr[j]
        r_ptr[j + 1] += r_ptr[j]
    a_at = a_ptr[:n].copy()
    b_at = b_ptr[:n].copy()
    r_at = r_ptr[:n].copy()
    for i in range(n):
        r = pinv[i]
        for q in range(ptr[i], ptr[i + 1]):
            c = pinv[col[q]]
            if r >= c:
                a_row[a_at[c]] = r
                a_src[a_at[c]] = q
                a_at[c] += 1
            else:
                b_col[b_at[r]] = c
                b_src[b_at[r]] = q
                b_at[r] += 1
            hi = max(r, c)
            r_col[r_at[hi]] = min(r, c)
            r_at[hi] += 1


def _etree_counts(
    n: int, r_ptr: np.ndarray, r_col: np.ndarray, parent: np.ndarray, l_ptr: np.ndarray
) -> None:
    """Elimination tree and column pointers of ``L``.

    ``r_ptr``/``r_col`` list the columns ``k <= i`` of every row ``i`` of the
    lower triangle. Row ``i`` of ``L`` is the union of the tree paths from those
    columns up to ``i`` (the row subtree).
    """
    ancestor = np.empty(n, dtype=np.int64)
    mark = np.empty(n, dtype=np.int64)
    count = np.ones(n, dtype=np.int64)
    for i in range(n):
        parent[i] = -1
        ancestor[i] = -1
        for q in range(r_ptr[i], r_ptr[i + 1]):
            k = r_col[q]
            while k != -1 and k < i:  # path compression
                up = ancestor[k]
                ancestor[k] = i
                if up == -1:
                    parent[k] = i
                k = up
        mark[i] = i
        for q in range(r_ptr[i], r_ptr[i + 1]):
            k = r_col[q]
            while mark[k] != i:
                count[k] += 1
                mark[k] = i
                k = parent[k]
    l_ptr[0] = 0
    for j in range(n):
        l_ptr[j + 1] = l_ptr[j] + count[j]


def _fill_pattern(
    n: int,
    r_ptr: np.ndarray,
    r_col: np.ndarray,
    parent: np.ndarray,
    l_ptr: np.ndarray,
    l_row: np.ndarray,
) -> None:
    """Row indices of ``L``; ascending in every column (rows are visited in order)."""
    mark = np.empty(n, dtype=np.int64)
    pos = np.empty(n, dtype=np.int64)
    for i in range(n):
        mark[i] = i
        pos[i] = l_ptr[i] + 1
        l_row[l_ptr[i]] = i
        for q in range(r_ptr[i], r_ptr[i + 1]):
            k = r_col[q]
            while mark[k] != i:
                l_row[pos[k]] = i
                pos[k] += 1
                mark[k] = i
                k = parent[k]


def _factorize(
    n: int,
    a_ptr: np.ndarray,
    a_row: np.ndarray,
    a_src: np.ndarray,
    b_ptr: np.ndarray,
    b_col: np.ndarray,
    b_src: np.ndarray,
    values: np.ndarray,
    l_ptr: np.ndarray,
    l_row: np.ndarray,
    low: np.ndarray,
    up: np.ndarray,
    pivot_tol: float,
) -> int:
    """``P A Pᵀ = L U`` without pivoting, left-looking by columns.

    ``a_*`` and ``b_*`` are the lists of :func:`_split_entries`. ``L`` has a unit
    diagonal, its place in ``low`` is not used.

    Returns:
        0, or ``j + 1`` when the pivot of column ``j`` is not finite or not above
        ``pivot_tol`` times the largest entry of its row and column in ``A``.
    """
    x = np.zeros(n)
    y = np.zeros(n)
    pos = np.empty(n, dtype=np.int64)
    head = np.full(n, -1, dtype=np.int64)
    link = np.empty(n, dtype=np.int64)
    for j in range(n):
        largest = 0.0
        for q in range(a_ptr[j], a_ptr[j + 1]):
            v = values[a_src[q]]
            x[a_row[q]] += v
            largest = max(largest, abs(v))
        for q in range(b_ptr[j], b_ptr[j + 1]):
            v = values[b_src[q]]
            y[b_col[q]] += v
            largest = max(largest, abs(v))
        # Columns whose next row is j: subtract their outer products.
        k = head[j]
        while k != -1:
            following = link[k]
            p0 = pos[k]
            p1 = l_ptr[k + 1]
            rows = l_row[p0:p1]
            lk = low[p0:p1]
            uk = up[p0:p1]
            l_jk = lk[0]
            u_kj = uk[0]
            for t in range(rows.size):
                i = rows[t]
                x[i] -= lk[t] * u_kj
                y[i] -= uk[t] * l_jk
            p0 += 1
            if p0 < p1:
                pos[k] = p0
                i = l_row[p0]
                link[k] = head[i]
                head[i] = k
            k = following
        d = x[j]
        if not np.isfinite(d) or not abs(d) > pivot_tol * largest:
            return j + 1
        x[j] = 0.0
        y[j] = 0.0
        p0 = l_ptr[j]
        p1 = l_ptr[j + 1]
        low[p0] = 1.0
        up[p0] = d
        for p in range(p0 + 1, p1):
            i = l_row[p]
            low[p] = x[i] / d
            up[p] = y[i]
            x[i] = 0.0
            y[i] = 0.0
        if p0 + 1 < p1:
            pos[j] = p0 + 1
            i = l_row[p0 + 1]
            link[j] = head[i]
            head[i] = j
    return 0


def _solve(
    n: int,
    l_ptr: np.ndarray,
    l_row: np.ndarray,
    low: np.ndarray,
    up: np.ndarray,
    pinv: np.ndarray,
    b: np.ndarray,
    out: np.ndarray,
) -> None:
    """``A · out = b`` with the factors of :func:`_factorize`."""
    y = np.empty(n)
    for i in range(n):
        y[pinv[i]] = b[i]
    for j in range(n):
        v = y[j]
        for p in range(l_ptr[j] + 1, l_ptr[j + 1]):
            y[l_row[p]] -= low[p] * v
    for j in range(n - 1, -1, -1):
        s = y[j]
        for p in range(l_ptr[j] + 1, l_ptr[j + 1]):
            s -= up[p] * y[l_row[p]]
        y[j] = s / up[l_ptr[j]]
    for i in range(n):
        out[i] = y[pinv[i]]


def _residual(
    n: int,
    ptr: np.ndarray,
    col: np.ndarray,
    values: np.ndarray,
    x: np.ndarray,
    b: np.ndarray,
    r: np.ndarray,
) -> float:
    """``r = b − A x`` (``A`` in CSR); returns the componentwise backward error.

    ``max_i |r_i| / (|A| |x| + |b|)_i``: the relative change of the entries of
    ``A`` and ``b`` that makes ``x`` exact. ``inf`` for a non-finite solution.
    """
    worst = 0.0
    for i in range(n):
        s = b[i]
        scale = abs(b[i])
        for q in range(ptr[i], ptr[i + 1]):
            t = values[q] * x[col[q]]
            s -= t
            scale += abs(t)
        r[i] = s
        if not np.isfinite(s):
            return np.inf
        if scale > 0.0:
            worst = max(worst, abs(s) / scale)
    return worst
