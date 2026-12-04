"""Exact cost-to-go and optimal action sets on a whole 0.25 m lattice at once (no reward involved).

ctg[l][i, j] = fewest actions to succeed from lattice node (i, j) with has_object = l.
Used by feature_probe.py as a supervised target. Cross-checked against optimum.optimal_steps.
"""

from __future__ import annotations

import heapq

import numpy as np

from common import W

S = W.AGENT_STEP
INF = 10**6
R_ = W.AGENT_RADIUS
MOVES = ((W.UP, 0, 1), (W.DOWN, 0, -1), (W.LEFT, -1, 0), (W.RIGHT, 1, 0))


def lattice(ox, oy):
    xs = ox + S * np.arange(int(W.WIDTH / S) + 1)
    ys = oy + S * np.arange(int(W.HEIGHT / S) + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    free = ~np.vectorize(W.is_collision)(X, Y)
    return X, Y, free


def _dijkstra(free, init):
    """init: array of initial costs (INF = not a source). Unit-cost 4-neighbour moves."""
    d = init.copy()
    pq = [(d[i, j], i, j) for i, j in zip(*np.nonzero(d < INF))]
    heapq.heapify(pq)
    nx, ny = free.shape
    while pq:
        c, i, j = heapq.heappop(pq)
        if c > d[i, j]:
            continue
        for _, di, dj in MOVES:
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny and free[a, b] and c + 1 < d[a, b]:
                d[a, b] = c + 1
                heapq.heappush(pq, (c + 1, a, b))
    return d


def cost_to_go(env_id, ox, oy, objects):
    X, Y, free = lattice(ox, oy)
    pick = free & np.any([np.hypot(X - o[0], Y - o[1]) <= W.PICKUP_DISTANCE + R_ for o in objects], axis=0)
    if env_id == 1:
        c0 = _dijkstra(free, np.where(pick, 1, INF))
        return X, Y, free, pick, None, (c0,)
    zone = free & np.vectorize(W.in_delivery)(X, Y)
    c1 = _dijkstra(free, np.where(zone, 1, INF))
    c0 = _dijkstra(free, np.where(pick, 1 + c1, INF))
    return X, Y, free, pick, zone, (c0, c1)



def action_costs(env_id, free, pick, zone, ctg, l, i, j):
    """Cost of each action from node (i, j), layer l (INF = episode lost)."""
    n_act = 5 if env_id == 1 else 6
    c = ctg[l]
    out = np.full(n_act, INF, dtype=float)
    nx, ny = free.shape
    for a, di, dj in MOVES:
        p, q = i + di, j + dj
        if 0 <= p < nx and 0 <= q < ny and free[p, q]:
            out[a] = 1 + c[p, q]
    if l == 0 and pick[i, j]:
        out[W.PICK] = 1 if env_id == 1 else 1 + ctg[1][i, j]
    else:
        out[W.PICK] = 1 + c[i, j]
    if env_id != 1:
        if l == 1:
            out[W.DROP] = 1 if zone[i, j] else INF
        else:
            out[W.DROP] = 1 + c[i, j]
    return out
