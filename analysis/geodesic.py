"""Geodesic distance fields: shortest path (in metres) for the agent's centre around the shelves.

Grid of H = 0.05 m over the free space of the centre (env.is_collision). conn=4: moves along the axes
only (the agent's own moves, so ≈ step count × 0.25). conn=8: diagonals too, without cutting corners
(≈ Euclidean length of the shortest path around the shelves).
Targets are regions: an object's pick disc (free cells within 0.8 m of it) or the delivery zone.
Env 3 objects can only sit at x = shelf + 0.05 or + 0.15 and y in [1.5, 5.5]: one field per allowed
position on a 0.05 m grid in y (nearest one is used, error <= 0.025 m in the object's y).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from common import RESULTS, W

H = 0.05
N = int(round(W.WIDTH / H))
C = (np.arange(N) + 0.5) * H
CX, CY = np.meshgrid(C, C, indexing="ij")
FREE = ~np.vectorize(W.is_collision)(CX, CY)
_, (NI, NJ) = distance_transform_edt(~FREE, return_indices=True)  # nearest free cell
REACH = W.PICKUP_DISTANCE + W.AGENT_RADIUS
YS = np.round(np.arange(1.5, 5.5 + 1e-9, 0.05), 4)
CACHE = RESULTS / "geodesic"


@lru_cache(maxsize=None)
def _graph(conn):
    idx = -np.ones((N, N), int)
    idx[FREE] = np.arange(FREE.sum())
    steps = [(1, 0, H), (0, 1, H)]
    if conn == 8:
        steps += [(1, 1, H * np.sqrt(2)), (1, -1, H * np.sqrt(2))]
    rows, cols, w = [], [], []
    for di, dj, c in steps:
        ia, ja = slice(max(0, -di), N - max(0, di)), slice(max(0, -dj), N - max(0, dj))
        ib, jb = slice(max(0, di), N - max(0, -di)), slice(max(0, dj), N - max(0, -dj))
        a, b = idx[ia, ja], idx[ib, jb]
        ok = (a >= 0) & (b >= 0)
        if di and dj:  # no corner cutting: both orthogonal neighbours must be free
            gi = np.arange(N)[ia][:, None]
            gj = np.arange(N)[ja][None, :]
            ok &= FREE[gi + di, gj] & FREE[gi, gj + dj]
        rows.append(a[ok])
        cols.append(b[ok])
        w.append(np.full(ok.sum(), c))
    r, cc, ww = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    n = int(FREE.sum())
    return coo_matrix((np.r_[ww, ww], (np.r_[r, cc], np.r_[cc, r])), shape=(n, n)).tocsr(), idx


def field(sources_mask, conn):
    g, idx = _graph(conn)
    src = idx[sources_mask & FREE]
    d = dijkstra(g, directed=False, indices=src, min_only=True)
    out = np.full((N, N), np.inf)
    out[FREE] = d
    return out


def _pick_mask(o):
    return FREE & (np.hypot(CX - o[0], CY - o[1]) <= REACH)


def zone_mask():
    return FREE & np.vectorize(W.in_delivery)(CX, CY)


@lru_cache(maxsize=None)
def fields(conn):
    """(zone field, fixed-object fields (3,N,N), random-object fields (3, 2, len(YS), N, N))."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"fields_conn{conn}_h{H}.npz"
    if f.exists():
        d = np.load(f)
        return d["zone"], d["fixed"], d["rand"]
    zone = field(zone_mask(), conn)
    fixed = np.array([field(_pick_mask(o), conn) for o in W.FIXED_OBJECTS])
    rand = np.array([[[field(_pick_mask((sx + fx * sw, y)), conn) for y in YS] for fx in (0.25, 0.75)]
                     for sx, sy, sw, sh in W.SHELVES]).astype(np.float32)
    np.savez_compressed(f, zone=zone, fixed=fixed, rand=rand)
    return zone, fixed, rand


def cell(x, y):
    i = min(N - 1, max(0, int(x / H)))
    j = min(N - 1, max(0, int(y / H)))
    return NI[i, j], NJ[i, j]


def to_zone(x, y, conn):
    return float(fields(conn)[0][cell(x, y)])


def to_object(x, y, k, ox, oy, conn):
    """Geodesic distance from (x, y) to the pick disc of object k at (ox, oy)."""
    zone, fixed, rand = fields(conn)
    c = cell(x, y)
    fo = W.FIXED_OBJECTS[k]
    if abs(ox - fo[0]) < 1e-3 and abs(oy - fo[1]) < 1e-3:
        return float(fixed[k][c])
    sx, sy, sw, sh = W.SHELVES[k]
    side = 0 if ox < sx + sw / 2 else 1
    m = int(np.clip(round((oy - 1.5) / 0.05), 0, len(YS) - 1))
    return float(rand[k, side, m][c])
