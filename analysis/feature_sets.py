"""Every representation the feature probe tested (experiment record, not the solution).

The adopted representation and the shared building blocks (rays, can_pick, can_drop, corners, ...)
live in features.py; this file adds the experiment-only features and the probe's candidate list.
Names are kept exactly as logged in NOTEBOOK.md so every result stays reproducible.
Origin of each set: Álvaro's proposals (P1-P3), Claude's labelled counter-proposals, and checks.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

import geodesic
from common import W
from features import CORNERS, R, can_drop, can_pick, concat, corners, held, objects_raw, rays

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


def nearest_corner(obs):
    """Vector from the agent to the nearest shelf corner (Claude's compact variant of corners, round 2)."""
    d = CORNERS - np.asarray(obs[:2], dtype=float)
    return d[np.argmin(np.hypot(d[:, 0], d[:, 1]))]


ZONE_BOX = (W.DELIVERY_AREA[0], W.DELIVERY_AREA[1], W.DELIVERY_AREA[0] + W.DELIVERY_AREA[2], W.HEIGHT - R)
NORMS = {"euclidean": lambda dx, dy: np.hypot(dx, dy),
         "manhattan": lambda dx, dy: abs(dx) + abs(dy),
         "chebyshev": lambda dx, dy: max(abs(dx), abs(dy))}


def distances(metric):
    """Round 4 (Álvaro): distance from the agent to each object and to the zone under one metric.
    Point metrics measure to the object's centre and to the nearest point of the zone the centre can
    reach. Geodesic metrics measure the path around the shelves to the pick disc / the zone."""
    def phi(obs):
        x, y = float(obs[0]), float(obs[1])
        out = []
        for k in range(3):
            ox, oy = float(obs[2 + 2 * k]), float(obs[3 + 2 * k])
            if obs[8] and abs(ox - x) < 1e-4 and abs(oy - y) < 1e-4:
                out.append(0.0)  # the held object travels with the agent
            elif metric in NORMS:
                out.append(NORMS[metric](ox - x, oy - y))
            else:
                out.append(geodesic.to_object(x, y, k, ox, oy, int(metric[-1])))
        x0, y0, x1, y1 = ZONE_BOX
        dx, dy = max(0.0, x0 - x, x - x1), max(0.0, y0 - y, y - y1)
        out.append(NORMS[metric](dx, dy) if metric in NORMS else geodesic.to_zone(x, y, int(metric[-1])))
        return np.array(out)
    return phi


def margins(obs):
    """Signed distance to the pick reach and to the zone edge (Claude's middle ground between
    no flag and a binary flag, trust check 2026-11-25). <= 0 means the action would succeed."""
    x, y = float(obs[0]), float(obs[1])
    if obs[8]:
        pick = 10.0
    else:
        objs = np.asarray(obs[2:8], dtype=float).reshape(3, 2)
        pick = float(np.min(np.hypot(objs[:, 0] - x, objs[:, 1] - y))) - (W.PICKUP_DISTANCE + R)
    x0, y0, w, h = W.DELIVERY_AREA
    dx, dy = max(x0 - x, x - (x0 + w)), max(y0 - y, y - (y0 + h))
    inside = -min(-dx, -dy) if dx <= 0 and dy <= 0 else np.hypot(max(dx, 0), max(dy, 0))
    drop = float(inside) if obs[8] else 10.0
    return np.array([pick, drop])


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
    xy = walls("LB")
    for name, parts in {
        "xy + can_pick": (xy, can_pick),
        "xy + corners": (xy, corners),
        "corners only": (corners,),
        "rays + corners": (rays, corners),
        "xy + rays + can_pick": (xy, rays, can_pick),
        "xy + rays + corners": (xy, rays, corners),
        "xy + rays + can_pick + corners": (xy, rays, can_pick, corners),
    }.items():
        sets[name] = (concat(*parts), "Álvaro")
    sets["xy + rays + margins"] = (concat(xy, rays, margins), "Claude (trust check)")
    sets["xy + rays + can_pick + nearest corner"] = (concat(xy, rays, can_pick, nearest_corner), "Claude (round 2)")
    if env_id >= 2:
        sets["xy + rays + can_pick + can_drop"] = (concat(xy, rays, can_pick, can_drop), "Claude (round 2)")
    if env_id >= 2:
        sets = {k: (concat(p, held), o) for k, (p, o) in sets.items()}
        sets["xy + rays + can_pick, without has_object"] = (concat(xy, rays, can_pick), "check (D3)")
    sets["unified: xy + rays + can_pick + can_drop + held + objects raw"] = (
        concat(xy, rays, can_pick, can_drop, held, objects_raw), "Álvaro + Claude (round 3)")
    for m in ("euclidean", "manhattan", "chebyshev", "geo4", "geo8"):
        sets[f"xy + rays + flags + held + dist {m}"] = (
            concat(xy, rays, can_pick, can_drop, held, distances(m)), "Álvaro (round 4)")
        sets[f"unified + dist {m}"] = (
            concat(xy, rays, can_pick, can_drop, held, objects_raw, distances(m)), "Álvaro (round 4)")
    if env_id == 3:
        sets["4 walls + objects raw"] = (concat(walls("LRBT"), held, objects_raw), "probe")
        sets["4 walls + rays + objects raw"] = (concat(walls("LRBT"), rays, held, objects_raw), "probe")
        sets["xy + rays + objects raw"] = (concat(walls("LB"), rays, held, objects_raw), "probe")
        for name, parts in {
            "xy + rays + objects raw (D2)": (xy, rays),
            "xy + rays + can_pick + objects raw": (xy, rays, can_pick),
            "xy + rays + corners + objects raw": (xy, rays, corners),
            "xy + rays + can_pick + corners + objects raw": (xy, rays, can_pick, corners),
        }.items():
            sets[name] = (concat(*parts, held, objects_raw), "Álvaro")
        sets["xy + rays + can_pick + can_drop + objects raw"] = (concat(xy, rays, can_pick, can_drop, held, objects_raw), "Claude (round 2)")
        sets["xy + rays + margins + objects raw"] = (concat(xy, rays, margins, held, objects_raw), "Claude (trust check)")
        sets["raw obs[0:9]"] = (lambda o: np.asarray(o[:9], dtype=float), "baseline")
    return sets
