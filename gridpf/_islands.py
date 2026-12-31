"""Buses without a path to a slack bus: finding them and leaving them out of a run.

Such an island has no angle reference, so its power flow equations are singular.
With ``PFOptions.dead_islands="drop"`` it is switched off before the run: the
engine gets the network without it, and the result is put back on the buses and
branches of the caller.
"""

from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from gridpf.contract.types import SLACK, PFInput, PFResult


def live_buses(net: PFInput) -> np.ndarray:
    """Mask of the buses connected to a slack bus; there may be several slack buses."""
    n = net.n_bus
    adjacency = coo_matrix(
        (np.ones(net.n_branch, dtype=np.int8), (net.from_idx, net.to_idx)),
        shape=(n, n),
    )
    # A bus without branches is a component of its own.
    n_label, labels = connected_components(adjacency, directed=False)
    has_slack = np.zeros(n_label, dtype=bool)
    has_slack[labels[np.asarray(net.bus_type) == SLACK]] = True
    live: np.ndarray = has_slack[labels]
    return live


def without_dead(net: PFInput, live: np.ndarray) -> tuple[PFInput, np.ndarray]:
    """The network of the ``live`` buses and the mask of its branches."""
    # Both ends of a branch are in the same component.
    branch_on: np.ndarray = live[net.from_idx]
    position = np.cumsum(live) - 1
    changes: dict[str, Any] = {}
    for f in fields(net):
        value = getattr(net, f.name)
        if value is None:
            continue
        if f.name in ("from_idx", "to_idx"):
            changes[f.name] = position[value[branch_on]].astype(value.dtype)
        elif f.name.startswith("bus_"):
            changes[f.name] = np.asarray(value)[live]
        elif f.name.startswith("branch_") or f.name in ("tap_ratio", "phase_shift"):
            changes[f.name] = np.asarray(value)[branch_on]
    slack_idx = net.slack_idx
    if not live[slack_idx]:
        slack_idx = int(np.flatnonzero(np.asarray(net.bus_type) == SLACK)[0])
    return (
        replace(
            net,
            n_bus=int(live.sum()),
            n_branch=int(branch_on.sum()),
            slack_idx=int(position[slack_idx]),
            **changes,
        ),
        branch_on,
    )


def with_dead(res: PFResult, net: PFInput, live: np.ndarray, branch_on: np.ndarray) -> PFResult:
    """The result on the buses and branches of ``net``: zeros where it is switched off."""
    v = np.zeros(net.n_bus, dtype=np.complex128)
    v[live] = res.V
    s_from, s_to = (np.zeros(net.n_branch, dtype=np.complex128) for _ in range(2))
    s_from[branch_on], s_to[branch_on] = res.S_from, res.S_to
    return replace(res, V=v, bus_ids=net.bus_ids, S_from=s_from, S_to=s_to, bus_on=live)
