"""Buses without a slack bus (``PFOptions.dead_islands``)."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

from gridpf import PFInput, PFOptions, solve
from gridpf._islands import live_buses, without_dead


DROP = PFOptions(dead_islands="drop")


def _net(build_net) -> PFInput:
    """Slack 1 feeds bus 3, slack 4 feeds bus 5; 0-2 is an island, 6 stands alone."""
    return build_net(
        [1, 2, 0, 0, 2, 0, 0],
        [(0, 2, 0.01, 0.05), (1, 3, 0.02, 0.06), (4, 5, 0.01, 0.08)],
        [0.4, 0.0, -0.3, -0.5, 0.0, -0.2, -0.1],
        [0.0, 0.0, -0.1, -0.2, 0.0, -0.1, 0.0],
        bus_v_set=[1.02, 1.0, np.nan, np.nan, 1.05, np.nan, np.nan],
        bus_va_set=[np.nan, 0.0, np.nan, np.nan, 0.1, np.nan, np.nan],
    )


def test_live_buses_with_several_slacks(build_net) -> None:
    assert live_buses(_net(build_net)).tolist() == [False, True, False, True, True, True, False]


def test_islands_are_switched_off_and_the_rest_is_solved(build_net) -> None:
    net = _net(build_net)
    res = solve(net, DROP)
    assert res.converged and res.bus_on is not None
    assert res.bus_on.tolist() == live_buses(net).tolist()
    assert np.all(res.V[~res.bus_on] == 0.0)
    assert res.S_from[0] == res.S_to[0] == 0.0
    assert np.array_equal(res.bus_ids, net.bus_ids)
    assert res.implausible_v_nodes == 0

    live = build_net(
        [2, 0, 2, 0],
        [(0, 1, 0.02, 0.06), (2, 3, 0.01, 0.08)],
        [0.0, -0.5, 0.0, -0.2],
        [0.0, -0.2, 0.0, -0.1],
        bus_v_set=[1.0, np.nan, 1.05, np.nan],
        bus_va_set=[0.0, np.nan, 0.1, np.nan],
    )
    alone = solve(live)
    assert np.array_equal(res.V[res.bus_on], alone.V)
    assert np.array_equal(res.S_from[1:], alone.S_from)


def test_warm_start_is_aligned_with_the_caller(build_net) -> None:
    net = _net(build_net)
    res = solve(net, DROP)
    again = solve(net, replace(DROP, method="nr"), init_v=res.V)
    assert again.converged and again.iterations_nr == 0


def test_default_keeps_the_islands(build_net) -> None:
    res = solve(_net(build_net))
    assert res.bus_on is None
    assert not res.converged and res.failure_reason == "no_slack_component"


def test_connected_network_is_untouched(two_bus: PFInput) -> None:
    res = solve(two_bus, DROP)
    assert res.bus_on is None
    assert np.array_equal(res.V, solve(two_bus).V)


def test_network_without_any_slack_is_still_an_error(build_net) -> None:
    net = build_net([1, 0], [(0, 1, 0.01, 0.05)], [0.1, -0.1], [0.0, 0.0])
    with pytest.raises(ValueError):
        solve(net, DROP)


def test_every_bus_and_branch_array_is_cut(build_net) -> None:
    net = _net(build_net)
    net = replace(
        net,
        **{
            f.name: np.arange(net.n_bus, dtype=float)
            for f in fields(net)
            if f.name.startswith("bus_") and getattr(net, f.name) is None
        },
    )
    sub, branch_on = without_dead(net, live_buses(net))
    assert branch_on.tolist() == [False, True, True]
    known = {"n_bus", "n_branch", "slack_idx", "base_mva"}
    for f in fields(net):
        value = getattr(sub, f.name)
        if f.name in known or f.name.startswith("load_model_seg"):
            continue
        size = sub.n_bus if f.name.startswith("bus_") else sub.n_branch
        assert value.shape[0] == size, f.name
    assert sub.from_idx.tolist() == [0, 2] and sub.to_idx.tolist() == [1, 3]
    assert sub.bus_type[sub.slack_idx] == 2


def test_unknown_value_is_rejected(two_bus: PFInput) -> None:
    with pytest.raises(ValueError, match="dead_islands"):
        solve(two_bus, PFOptions(dead_islands="keep"))  # type: ignore[arg-type]
