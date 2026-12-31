"""Newton linear system on a fixed pattern (``linear_solver="lu"``)."""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from gridpf import PFInput, PFOptions, solve
from gridpf.algebra import newton_system as ns
from gridpf.algebra.jacobian import build_jacobian
from gridpf.algebra.ybus import build_ybus
from gridpf.solvers import newton_raphson as nr


compiled = ns.compiled_kernels()
needs_numba = pytest.mark.skipif(compiled is None, reason="numba is not installed")
kernel_sets = pytest.mark.parametrize(
    "kernels",
    [
        pytest.param(ns.python_kernels(), id="python"),
        pytest.param(compiled, id="numba", marks=needs_numba),
    ],
)


@pytest.fixture(autouse=True)
def _fresh_analyses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ns, "_recent", ())


def _meshed_net(build_net, n: int, seed: int = 0) -> PFInput:
    """Random tree plus chords; every 7th bus is PV."""
    rng = np.random.default_rng(seed)
    edges = [(int(rng.integers(max(0, i - 6), i)), i, 0.01, 0.05) for i in range(1, n)]
    edges += [(int(a), int(b), 0.02, 0.09) for a, b in rng.integers(0, n, (n // 3, 2)) if a != b]
    types = [2] + [1 if i % 7 == 0 else 0 for i in range(1, n)]
    p = [0.0, *(-rng.uniform(0.0, 0.6 / n, n - 1) * 5)]
    q = [0.0, *(-rng.uniform(0.0, 0.2 / n, n - 1) * 5)]
    v_set = [1.0 if t else np.nan for t in types]
    return build_net(types, edges, p, q, bus_v_set=v_set)


def _system(net: PFInput) -> tuple[csr_matrix, np.ndarray, np.ndarray]:
    Ybus = csr_matrix(build_ybus(net)[0])
    return Ybus, np.flatnonzero(net.bus_type == 1), np.flatnonzero(net.bus_type == 0)


def _voltage(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.9, 1.1, n) * np.exp(1j * rng.uniform(-0.4, 0.4, n))


@kernel_sets
@pytest.mark.parametrize("with_load", [False, True])
def test_jacobian_values_match_the_reference(build_net, kernels, with_load: bool) -> None:
    Ybus, pv, pq = _system(_meshed_net(build_net, 40))
    V = _voltage(40, 1)
    load = _voltage(40, 2) if with_load else None
    an = ns.analyse(Ybus, pv, pq, kernels)
    values = np.empty(an.col.size)
    kernels.jacobian_values(
        40,
        an.y_ptr,
        an.y_col,
        Ybus.data,
        V,
        np.zeros(40, dtype=complex) if load is None else load,
        an.at_va,
        an.at_vm,
        an.ptr,
        values,
    )
    n = an.ptr.size - 1
    J = csr_matrix((values, an.col, an.ptr), shape=(n, n))
    expected = build_jacobian(Ybus, V, pv, pq, dS_load_dVm=load)
    np.testing.assert_allclose(J.toarray(), expected.toarray(), rtol=1e-12, atol=1e-12)


@kernel_sets
@pytest.mark.parametrize("n", [2, 3, 15, 60])
def test_solution_matches_spsolve(build_net, kernels, n: int) -> None:
    Ybus, pv, pq = _system(_meshed_net(build_net, n))
    V = _voltage(n, 3)
    J = build_jacobian(Ybus, V, pv, pq)
    b = np.random.default_rng(4).standard_normal(J.shape[0])
    x = ns.NewtonSystem(Ybus, kernels).solve(V, pv, pq, None, b)
    assert x is not None
    np.testing.assert_allclose(x, spsolve(J.tocsc(), b), rtol=1e-9, atol=1e-11)


@kernel_sets
def test_structurally_asymmetric_ybus(kernels) -> None:
    """An entry without its mirror is a zero of the symmetric pattern."""
    Y = np.array([[10, -4, 0, -3], [-4, 9, -2, 0], [0, 0, 8, -5], [-3, 0, -5, 11]]) * -1j + np.eye(
        4
    )
    Ybus = csr_matrix(Y)
    assert Ybus.nnz < 12
    pv, pq = np.array([1]), np.array([2, 3])
    V = _voltage(4, 5)
    J = build_jacobian(Ybus, V, pv, pq)
    b = np.arange(1.0, 6.0)
    x = ns.NewtonSystem(Ybus, kernels).solve(V, pv, pq, None, b)
    assert x is not None
    np.testing.assert_allclose(J @ x, b, atol=1e-10)


@kernel_sets
def test_analysis_is_reused_until_the_bus_types_change(
    build_net, kernels, monkeypatch: pytest.MonkeyPatch
) -> None:
    Ybus, pv, pq = _system(_meshed_net(build_net, 30))
    calls: list[int] = []
    real = ns.analyse
    monkeypatch.setattr(ns, "analyse", lambda *a: calls.append(1) or real(*a))
    system = ns.NewtonSystem(Ybus, kernels)
    b = np.ones(pv.size + 2 * pq.size)
    for seed in (1, 2):
        assert system.solve(_voltage(30, seed), pv, pq, None, b) is not None
    ns.NewtonSystem(Ybus.copy(), kernels).solve(_voltage(30, 3), pv, pq, None, b)
    assert len(calls) == 1
    pq_more = np.sort(np.append(pq, pv[0]))
    assert system.solve(_voltage(30, 1), pv[1:], pq_more, None, np.ones(b.size + 1)) is not None
    assert len(calls) == 2


@kernel_sets
def test_unsuitable_systems_are_left_to_scipy(build_net, kernels) -> None:
    # Buses 2-3 are an island without a slack: its angles are free.
    net = build_net([2, 0, 0, 0], [(0, 1, 0.0, 0.1), (2, 3, 0.0, 0.1)], [0.0] * 4, [0.0] * 4)
    Ybus, pv, pq = _system(net)
    system = ns.NewtonSystem(Ybus, kernels)
    flat = np.ones(4, dtype=complex)
    assert system.solve(flat, pv, pq, None, np.ones(6)) is None
    assert system._analysis is None  # not tried again for these bus types

    Ybus, pv, pq = _system(_meshed_net(build_net, 10))
    b = np.ones(pv.size + 2 * pq.size)
    system = ns.NewtonSystem(Ybus, kernels)
    for bad in (0.0, np.nan):
        V = np.ones(10, dtype=complex)
        V[3] = bad
        assert system.solve(V, pv, pq, None, b) is None
    assert system.solve(np.ones(10, dtype=complex), pv, pq, None, b) is not None


@kernel_sets
def test_order_is_kept_when_only_the_bus_types_change(
    build_net, kernels, monkeypatch: pytest.MonkeyPatch
) -> None:
    Ybus, pv, pq = _system(_meshed_net(build_net, 30))
    calls: list[int] = []
    real = ns._minimum_degree
    monkeypatch.setattr(ns, "_minimum_degree", lambda *a: calls.append(1) or real(*a))
    system = ns.NewtonSystem(Ybus, kernels)
    system.solve(_voltage(30, 1), pv, pq, None, np.ones(pv.size + 2 * pq.size))
    pq_more = np.sort(np.append(pq, pv[0]))
    b = np.ones(pv.size + 2 * pq.size + 1)
    x = system.solve(_voltage(30, 1), pv[1:], pq_more, None, b)
    assert len(calls) == 1
    # The solution does not depend on what was solved before.
    monkeypatch.setattr(ns, "_recent", ())
    fresh = ns.NewtonSystem(Ybus, kernels).solve(_voltage(30, 1), pv[1:], pq_more, None, b)
    assert x is not None and np.array_equal(x, fresh)


@kernel_sets
def test_factors_of_all_buses(build_net, kernels) -> None:
    n = 40
    net = _meshed_net(build_net, n)
    Ybus, _, _ = _system(net)
    V, load = _voltage(n, 1), _voltage(n, 2)
    fixed_va, fixed_vm = net.bus_type == 2, net.bus_type != 0
    factors = ns.factorize_all_buses(Ybus, V, fixed_va, fixed_vm, load, kernels=kernels)
    assert factors is not None
    everyone = np.arange(n)
    J = build_jacobian(Ybus, V, everyone[:0], everyone, dS_load_dVm=load).toarray()
    fixed = np.concatenate([fixed_va, fixed_vm])
    J[fixed] = np.eye(2 * n)[fixed]
    b = np.random.default_rng(3).standard_normal((2 * n, 3))
    np.testing.assert_allclose(J @ factors.solve(b), b, atol=1e-9)
    np.testing.assert_array_equal(factors.solve(b)[:, 1], factors.solve(b[:, 1]))
    with pytest.raises(ValueError, match="rows"):
        factors.solve(np.ones(n))


@kernel_sets
def test_factors_of_all_buses_refuse_a_dead_island(build_net, kernels) -> None:
    net = build_net([2, 0, 0, 0], [(0, 1, 0.0, 0.1), (2, 3, 0.0, 0.1)], [0.0] * 4, [0.0] * 4)
    Ybus, _, _ = _system(net)
    slack = net.bus_type == 2
    flat = np.ones(4, dtype=complex)
    assert ns.factorize_all_buses(Ybus, flat, slack, slack, kernels=kernels) is None


@needs_numba
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_solve_agrees_with_scipy(build_net, seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    net = _meshed_net(build_net, 120, seed)
    options = PFOptions(method="nr")
    a = solve(net, options)
    fallbacks: list[int] = []
    real = nr.spsolve
    monkeypatch.setattr(nr, "spsolve", lambda *x: fallbacks.append(1) or real(*x))
    b = solve(net, replace(options, linear_solver="lu"))
    assert a.converged and b.converged and not fallbacks
    assert a.iterations_nr == b.iterations_nr
    np.testing.assert_allclose(b.V, a.V, rtol=0, atol=1e-10)


@needs_numba
def test_singular_jacobian_gives_the_same_result(build_net) -> None:
    net = build_net(
        [2, 0, 0, 0], [(0, 1, 0.0, 0.1), (2, 3, 0.0, 0.1)], [0.0, -0.1, -0.1, 0.0], [0.0] * 4
    )
    a = solve(net, PFOptions())
    b = solve(net, PFOptions(linear_solver="lu"))
    assert (a.converged, a.failure_reason) == (b.converged, b.failure_reason)


def test_without_numba_scipy_is_used(
    build_net, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "numba", None)
    monkeypatch.setattr(ns, "_compiled", None)
    monkeypatch.setattr(ns, "_compiled_ready", False)
    net = _meshed_net(build_net, 20)
    with caplog.at_level(logging.WARNING, logger="gridpf.algebra.newton_system"):
        res = solve(net, PFOptions(linear_solver="lu"))
    assert "needs numba" in caplog.text
    assert np.array_equal(res.V, solve(net, PFOptions()).V)


def test_unknown_linear_solver_is_rejected(build_net) -> None:
    with pytest.raises(ValueError, match="linear_solver"):
        solve(_meshed_net(build_net, 5), PFOptions(linear_solver="klu"))  # type: ignore[arg-type]
