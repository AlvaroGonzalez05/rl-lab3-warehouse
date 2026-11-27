"""Group's reward proposal (2026-11-26), implemented literally and as variants that keep its logic.

The idea: geodesic distance (4-connected, around the shelves) from the agent to the nearest object's pick disc
(centre within 0.8 m of the object), alpha = agent_has_object.
  env 1:    R = -100 - (1-alpha) (d_obj(s) - d_obj(s'));  R(goal) = 1000
  env 2/3:  R = -1000 (1-alpha) - (1-alpha) d_obj + alpha (1000 - d_goal);  R(goal) = -50 + 100 (1-alpha)
Crash and failed drop were not specified; the literal versions give them the ordinary state formula.

All variants read only (obs, nueva_obs, evento), like the env requires. Distances can be in metres or in steps (/0.25).
"""

from __future__ import annotations

import numpy as np

import geodesic as G
from common import W

STEP = W.AGENT_STEP
CONN = 4
TERMINAL_EVENTS = {"choque", "entrega", "entrega_fallida"}


def d_obj_all(o):
    """Geodesic distance (m) from the agent to each object's pick disc."""
    x, y = float(o[0]), float(o[1])
    return [G.to_object(x, y, k, float(o[2 + 2 * k]), float(o[3 + 2 * k]), CONN) for k in range(3)]


def d_obj(o):
    return min(d_obj_all(o))


def d_goal(o):
    return G.to_zone(float(o[0]), float(o[1]), CONN)


# ---------------------------------------------------------------- "via object" distance (variant V2c)
# Distance from s to the zone going through a pick disc: min over the disc p of d(s, p) + d_zone(p).
_via_cache: dict = {}


def _via_field(mask):
    g, idx = G._graph(CONN)
    zone = G.fields(CONN)[0]
    n = g.shape[0]
    src = idx[mask & G.FREE]
    w = zone[mask & G.FREE]
    from scipy.sparse import coo_matrix, vstack, hstack
    from scipy.sparse.csgraph import dijkstra
    extra_row = coo_matrix((w, (np.zeros_like(src), src)), shape=(1, n))
    big = vstack([hstack([g, coo_matrix((n, 1))]), hstack([extra_row, coo_matrix((1, 1))])]).tocsr()
    d = dijkstra(big, directed=True, indices=n)[:n]
    out = np.full((G.N, G.N), np.inf)
    out[G.FREE] = d
    return out


def d_via(o):
    """min_k [ geodesic s -> pick disc k -> zone ] (m), i.e. the rest of the whole task when not holding."""
    x, y = float(o[0]), float(o[1])
    c = G.cell(x, y)
    best = np.inf
    for k in range(3):
        ox, oy = round(float(o[2 + 2 * k]), 3), round(float(o[3 + 2 * k]), 3)
        key = (k, ox, oy)
        if key not in _via_cache:
            _via_cache[key] = _via_field(G._pick_mask((ox, oy)))
        best = min(best, _via_cache[key][c])
    return float(best)


# ---------------------------------------------------------------- literal proposal
def her_env1(obs, accion, nueva_obs, evento):
    if evento == "recogida":
        return 1000.0
    a = nueva_obs[8]
    return -100.0 - (1 - a) * (d_obj(obs) - d_obj(nueva_obs))


def make_her_env2(goal_alpha="s"):
    """goal_alpha: which alpha enters R(goal) = -50 + 100(1-alpha): 's' (=1, gives -50) or "s'" (=0, gives +50)."""
    def r(obs, accion, nueva_obs, evento):
        if evento == "entrega":
            a = obs[8] if goal_alpha == "s" else nueva_obs[8]
            return -50.0 + 100.0 * (1 - a)
        a = nueva_obs[8]
        return -1000.0 * (1 - a) - (1 - a) * d_obj(nueva_obs) + a * (1000.0 - d_goal(nueva_obs))
    return r


# ---------------------------------------------------------------- variants that keep the logic
def make_env1(step=-1.0, goal=100.0, crash=-100.0, k=1.0, gamma=0.99, sign=+1, units="steps", pbrs=True):
    """V1: step cost + progress term on the geodesic distance to the nearest pick disc.
    sign=+1 rewards approaching (sign=-1 is the literal sign). pbrs=True uses gamma*Phi(s') - Phi(s) with Phi = -k d,
    and Phi(terminal) = 0; pbrs=False uses her d(s) - d(s') on every step, terminals included."""
    u = STEP if units == "steps" else 1.0

    def r(obs, accion, nueva_obs, evento):
        if evento == "recogida":
            base = goal
        elif evento == "choque":
            base = crash
        else:
            base = step
        ds = d_obj(obs) / u
        if pbrs:
            phi_s = -k * ds
            phi_n = 0.0 if evento in ("recogida", "choque") else -k * d_obj(nueva_obs) / u
            return base + gamma * phi_n - phi_s
        dn = 0.0 if evento == "recogida" else d_obj(nueva_obs) / u
        return base + sign * k * (ds - dn)
    return r


def make_env2(step=-1.0, goal=100.0, crash=-100.0, bad_drop=-100.0, C=None, k=1.0, gamma=0.99,
              units="steps", stage="const", terminal_phi="zero"):
    """V2: her env-2 terms read as a potential (stage offset C + distance to the current target):
         Phi(s) = -k [ (1-alpha) (C + d_obj) + alpha d_goal ]        (stage='const')
         Phi(s) = -k [ (1-alpha) d_via + alpha d_goal ]                (stage='via': C becomes object-specific)
       R = base(event) + gamma Phi(s') - Phi(s).  terminal_phi='zero' sets Phi=0 after crash/drop (Ng et al.),
       'state' keeps Phi of the observed terminal state (what you get by plugging nueva_obs in directly)."""
    u = STEP if units == "steps" else 1.0
    if C is None:
        C = 12.0 / u  # >= max geodesic distance from any pick disc to the zone (~11.1 m)

    def phi(o):
        a = float(o[8])
        if stage == "via":
            unl = d_via(o) / u
        else:
            unl = C + d_obj(o) / u
        return -k * ((1 - a) * unl + a * d_goal(o) / u)

    def r(obs, accion, nueva_obs, evento):
        base = {"entrega": goal, "choque": crash, "entrega_fallida": bad_drop}.get(evento, step)
        if evento in TERMINAL_EVENTS and terminal_phi == "zero":
            phi_n = 0.0
        else:
            phi_n = phi(nueva_obs)
        return base + gamma * phi_n - phi(obs)
    return r


def make_env2_absolute(step=-1.0, goal=100.0, crash=-100.0, bad_drop=-100.0, C=48.0, k=1.0, units="steps"):
    """V2-abs: her env-2 formula as a per-step penalty (no difference), with the holding branch made negative:
         R = step - k [ (1-alpha') (C + d_obj(s')) + alpha' d_goal(s') ] + terminal bonuses."""
    u = STEP if units == "steps" else 1.0

    def r(obs, accion, nueva_obs, evento):
        if evento == "entrega":
            return goal
        if evento == "choque":
            return crash
        if evento == "entrega_fallida":
            return bad_drop
        a = float(nueva_obs[8])
        return step - k * ((1 - a) * (C + d_obj(nueva_obs) / u) + a * d_goal(nueva_obs) / u)
    return r
