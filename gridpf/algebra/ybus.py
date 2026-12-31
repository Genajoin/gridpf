"""Построение матриц проводимостей в p.u.

``Ybus`` — комплексная разреженная матрица узловых проводимостей размерности
``n_bus × n_bus``; ``Yf`` / ``Yt`` — матрицы (n_branch × n_bus), такие что
``Ifrom = Yf · V`` и ``Ito = Yt · V`` (всё в p.u.).

Формулы каждой ветви (``from`` → ``to``) с приведением к стороне «от»:

.. code::

    Ysf = 1 / (r + j·x)                # последовательная проводимость, p.u.
    Yc_from = (g_from + j·b_from) + (g + j·b)/2     # суммарный шунт «от»
    Yc_to   = (g_to   + j·b_to  ) + (g + j·b)/2     # суммарный шунт «до»
    t       = tap_ratio · exp(j·phase_shift)        # комплексный коэф.
    Ys      = Ysf · |t|²               # см. ниже про сторону сопротивления

    Yff = Ys / (t · conj(t)) + Yc_from    = Ysf + Yc_from
    Yft = − Ys / conj(t)                  = − Ysf · t
    Ytf = − Ys / t                        = − Ysf · conj(t)
    Ytt = Ys + Yc_to                      = Ysf · |t|² + Yc_to

Branch layout. A branch is the series impedance at its "from" end followed by
the ideal transformer ``t : 1`` at its "to" end::

    from ──┬── r + j·x ──( t : 1 )──┬── to
         Yc_from                   Yc_to

Сторона сопротивления. Во входном формате ``resistance``/``reactance``
трансформатора — Омы на стороне «от»: сопротивление включено у начала ветви,
идеальный трансформатор — у конца. Формулы выше записаны для сопротивления,
стоящего за идеальным трансформатором (вид ``makeYbus``), поэтому в них
подставлена проводимость, приведённая к стороне «до» фактическим (а не
номинальным) коэффициентом: ``Ys = Ysf·|t|²``. Приведение номинальным
коэффициентом искажало бы эффективное сопротивление в ``1/|t|²`` раз
(``t`` — коэффициент в p.u.), причём ошибка менялась бы вместе с отпайкой
РПН. У линий и трансформаторов с номинальным коэффициентом ``|t| = 1``
приведения нет: ``Ys = Ysf``.

Shunt side. The whole "from" shunt ``Yc_from`` is connected at the "from"
node, in the "from"-side base, *before* the ideal transformer: it is neither
divided by ``|t|²`` nor otherwise dependent on the tap position. The "to"
shunt ``Yc_to`` is connected at the "to" node, behind the ideal transformer.
A source model that places a "from" shunt behind the ideal transformer (the
``makeYbus`` form ``(Ys + Yc)/|t|²``) must be converted on input by dividing
that shunt by ``|t|²``.

Шунты узлов добавляются на диагональ ``Ybus``; параллельные ветви
суммируются автоматически через ``coo_matrix``-сборку с одинаковыми
индексами.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


if TYPE_CHECKING:
    from gridpf.contract.types import PFInput


def series_admittance(net: PFInput) -> np.ndarray:
    """Последовательная проводимость ветвей за идеальным трансформатором, p.u.

    ``Ys = |t|² / (r + j·x)``: сопротивление задано на стороне «от» и
    приводится к стороне «до» фактическим коэффициентом ``|t| = tap_ratio``
    (p.u.). У ветвей с ``|t| = 1`` — просто ``1 / (r + j·x)``.
    """
    z = net.branch_r + 1j * net.branch_x
    return cast("np.ndarray", net.tap_ratio**2 / z)


def _branch_matrix(
    f: np.ndarray, t: np.ndarray, at_f: np.ndarray, at_t: np.ndarray, n_bus: int
) -> csr_matrix:
    """``(n_branch × n_bus)`` CSR with ``at_f[k]`` in column ``f[k]``, ``at_t[k]`` in ``t[k]``.

    Every row has exactly two entries, so the CSR arrays are written directly.
    """
    n_branch = len(f)
    shape = (n_branch, n_bus)
    if np.any(f == t):  # a self-loop has one entry: let scipy sum the two
        rows = np.arange(n_branch)
        return coo_matrix(
            (np.concatenate([at_f, at_t]), (np.tile(rows, 2), np.concatenate([f, t]))),
            shape=shape,
            dtype=np.complex128,
        ).tocsr()
    swap = f > t  # columns ascend within a row
    data = np.empty(2 * n_branch, dtype=np.complex128)
    data[0::2], data[1::2] = np.where(swap, at_t, at_f), np.where(swap, at_f, at_t)
    indices = np.empty(2 * n_branch, dtype=np.int32)
    indices[0::2], indices[1::2] = np.minimum(f, t), np.maximum(f, t)
    indptr = np.arange(0, 2 * n_branch + 1, 2, dtype=np.int32)
    return csr_matrix((data, indices, indptr), shape=shape)


def build_ybus(
    net: PFInput,
) -> tuple[csr_matrix, csr_matrix, csr_matrix]:
    """Построить ``(Ybus, Yf, Yt)`` в p.u.

    Args:
        net: p.u.-представление сети.

    Returns:
        (Ybus, Yf, Yt) — три CSR-матрицы с complex128:
            - ``Ybus``: ``(n_bus × n_bus)``;
            - ``Yf``:   ``(n_branch × n_bus)``;
            - ``Yt``:   ``(n_branch × n_bus)``.

    Raises:
        ValueError: если у ветви ``r = x = 0`` (сингулярность последовательной
            проводимости — несоединённая ветвь должна быть исключена ещё в
            адаптере через ``status=False``).
    """
    n_bus = net.n_bus
    n_branch = net.n_branch

    if n_branch == 0:
        # Только узловые шунты.
        ysh = net.bus_g_shunt + 1j * net.bus_b_shunt
        ybus = csr_matrix(
            (ysh.astype(np.complex128), (np.arange(n_bus), np.arange(n_bus))),
            shape=(n_bus, n_bus),
            dtype=np.complex128,
        )
        empty = csr_matrix((0, n_bus), dtype=np.complex128)
        return cast("csr_matrix", ybus), cast("csr_matrix", empty), cast("csr_matrix", empty)

    # ---- Параметры ветвей ----
    z = net.branch_r + 1j * net.branch_x
    if np.any(z == 0):
        bad = net.branch_ids[z == 0].tolist()
        raise ValueError(
            f"Ветви с нулевым импедансом (R=X=0) недопустимы: branch_ids={bad}. "
            "Исключите их через status=False или замените малым R/X."
        )

    yc_from = net.branch_g_from + 1j * net.branch_b_from + (net.branch_g + 1j * net.branch_b) * 0.5
    yc_to = net.branch_g_to + 1j * net.branch_b_to + (net.branch_g + 1j * net.branch_b) * 0.5

    tap = net.tap_ratio * np.exp(1j * net.phase_shift)
    # Сопротивление задано на стороне «от»: приводим его за идеальный
    # трансформатор фактическим коэффициентом, см. docstring модуля.
    ys = series_admittance(net)

    # The "from" shunt sits at the "from" node before the ideal transformer:
    # no division by |t|^2 (see the module docstring).
    yff = ys / (tap * np.conj(tap)) + yc_from
    yft = -ys / np.conj(tap)
    ytf = -ys / tap
    ytt = ys + yc_to

    f = net.from_idx
    t = net.to_idx

    # Yf: (n_branch × n_bus). Row k имеет Yff[k] в столбце from_idx[k] и
    # Yft[k] в столбце to_idx[k].
    yf = _branch_matrix(f, t, yff, yft, n_bus)
    yt = _branch_matrix(f, t, ytf, ytt, n_bus)

    # Ybus = Cf^T · Yf + Ct^T · Yt + diag(Y_shunt).
    # Здесь компактнее напрямую через COO: для каждой ветви добавляем 4 элемента,
    # параллельные ветви и встречные пары суммируются sum_duplicates'ом.
    ybus_rows = np.concatenate([f, f, t, t])
    ybus_cols = np.concatenate([f, t, f, t])
    ybus_vals = np.concatenate([yff, yft, ytf, ytt])

    # Узловые шунты — на диагональ.
    bus_idx = np.arange(n_bus, dtype=np.int64)
    bus_ysh = (net.bus_g_shunt + 1j * net.bus_b_shunt).astype(np.complex128)

    ybus_rows = np.concatenate([ybus_rows, bus_idx])
    ybus_cols = np.concatenate([ybus_cols, bus_idx])
    ybus_vals = np.concatenate([ybus_vals, bus_ysh])

    ybus = coo_matrix(
        (ybus_vals, (ybus_rows, ybus_cols)),
        shape=(n_bus, n_bus),
        dtype=np.complex128,
    ).tocsr()
    ybus.sum_duplicates()
    return cast("csr_matrix", ybus), cast("csr_matrix", yf), cast("csr_matrix", yt)
