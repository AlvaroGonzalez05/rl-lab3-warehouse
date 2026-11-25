"""Candidate state representations (replacing tile coding, decision D1).

Design: Álvaro, 2026-11-25. Describe the agent by its distances to the perimeter walls, and try
subsets (3, 2, 1 walls) and expansions (2 walls + the delivery zone).
Marked "counter-proposal" = added by Claude to challenge the idea, not adopted.

Every feature map takes the env observation (11 values) and returns a 1-D array.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from common import W

R = W.AGENT_RADIUS
ZONE_C = (W.DELIVERY_AREA[0] + W.DELIVERY_AREA[2] / 2, W.DELIVERY_AREA[1] + W.DELIVERY_AREA[3] / 2)
WALLS = {
    "L": lambda x, y: x,
    "R": lambda x, y: W.WIDTH - x,
    "B": lambda x, y: y,
    "T": lambda x, y: W.HEIGHT - y,
}


def walls(names):
    def phi(obs):
        x, y = obs[0], obs[1]
        return np.array([WALLS[n](x, y) for n in names])
    return phi


def zone_rel(obs):
    return np.array([ZONE_C[0] - obs[0], ZONE_C[1] - obs[1]])


def zone_dist(obs):
    return np.array([np.hypot(ZONE_C[0] - obs[0], ZONE_C[1] - obs[1])])


def rays(obs):
    """Counter-proposal: free distance the agent can travel up, down, left and right before
    touching anything (perimeter or shelf). Not an affine function of (x, y)."""
    x, y = float(obs[0]), float(obs[1])
    up, down = (W.HEIGHT - R) - y, y - R
    left, right = x - R, (W.WIDTH - R) - x
    for sx, sy, sw, sh in W.SHELVES:
        x0, x1, y0, y1 = sx - R, sx + sw + R, sy - R, sy + sh + R
        if x0 <= x <= x1:
            if y < y0:
                up = min(up, y0 - y)
            if y > y1:
                down = min(down, y - y1)
        if y0 <= y <= y1:
            if x < x0:
                right = min(right, x0 - x)
            if x > x1:
                left = min(left, x - x1)
    return np.array([up, down, left, right])


def held(obs):
    return np.array([obs[8]])


def objects_raw(obs):
    return np.asarray(obs[2:8], dtype=float)


def concat(*parts):
    def phi(obs):
        return np.concatenate([p(obs) for p in parts])
    return phi


def candidates(env_id: int) -> dict:
    """name -> (phi, origin). has_object is appended in envs 2-3 (the state needs it)."""
    sets = {"xy (baseline)": (walls("LB"), "baseline")}
    sets["4 walls LRBT"] = (walls("LRBT"), "Álvaro")
    for c in combinations("LRBT", 3):
        sets[f"3 walls {''.join(c)}"] = (walls(c), "Álvaro")
    for c in combinations("LRBT", 2):
        kind = "parallel" if set(c) in ({"L", "R"}, {"B", "T"}) else "orthogonal"
        sets[f"2 walls {''.join(c)} ({kind})"] = (walls(c), "Álvaro")
    for c in "LRBT":
        sets[f"1 wall {c}"] = (walls(c), "Álvaro")
    sets["2 walls LB + zone (dx, dy)"] = (concat(walls("LB"), zone_rel), "Álvaro")
    sets["2 walls LB + zone distance"] = (concat(walls("LB"), zone_dist), "Álvaro")
    sets["rays (counter-proposal)"] = (rays, "counter-proposal")
    sets["4 walls + rays (counter-proposal)"] = (concat(walls("LRBT"), rays), "counter-proposal")
    sets["xy + rays"] = (concat(walls("LB"), rays), "Álvaro")
    if env_id >= 2:
        sets = {k: (concat(p, held), o) for k, (p, o) in sets.items()}
    if env_id == 3:
        sets["4 walls + objects raw"] = (concat(walls("LRBT"), held, objects_raw), "probe")
        sets["4 walls + rays + objects raw"] = (concat(walls("LRBT"), rays, held, objects_raw), "probe")
        sets["xy + rays + objects raw"] = (concat(walls("LB"), rays, held, objects_raw), "probe")
        sets["raw obs[0:9]"] = (lambda o: np.asarray(o[:9], dtype=float), "baseline")
    return sets
