"""State representation: the current team solution (D4) and the pieces under debate.

D3 (team, 2026-11-25): s = (x, y, ray_up, ray_down, ray_left, ray_right, can_pick).
D4 (Álvaro, 2026-12-01): D3 + can_drop in envs 2-3 (RL without it never delivers, NOTEBOOK §3.2).
Under debate (documented, not adopted): the 12 shelf-corner distances.
Required for the state to be complete in later envs (not optional): has_object (envs 2-3),
object positions (env 3). Derivations and evidence: docs/state_representation.md.

Every feature is a deterministic function of the env observation plus the geometry published in
the handout (env.py constants). Nothing reads the env's internal state.

    phi, names = team_state(2)                          # D4 for env 2
    env = make_team_env(2, recompensa=r2, max_steps=1000)
    phi, names = state_features(has_object=True)        # any custom combination
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from common import W, make_env

R = W.AGENT_RADIUS
REACH = W.PICKUP_DISTANCE + R  # 0.8 m from the centre
CORNERS = np.array([(sx + dx, sy + dy) for sx, sy, sw, sh in W.SHELVES for dx in (0, sw) for dy in (0, sh)])


def rays(obs):
    """Free distance the centre can travel up, down, left and right before a collision.

    The agent (radius r) collides when its centre enters an obstacle grown by r: the perimeter
    becomes [r, 10 - r]^2 and each shelf [sx, sx+sw] x [sy, sy+sh] becomes
    [sx - r, sx+sw + r] x [sy - r, sy+sh + r] (env.is_collision tests exactly these boxes).
    Up: start from the top wall, (10 - r) - y. For each grown shelf whose x-band contains x and
    whose bottom is above the agent, the ray stops there: (sy - r) - y. Keep the minimum.
    The other three directions are symmetric. Moving k steps in a direction crashes at
    k = ceil(ray / 0.25).
    """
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


def can_pick(obs):
    """1 if PICK would succeed now: holding nothing and some object within 0.8 m of the centre."""
    if obs[8]:
        return np.array([0.0])
    pos = (float(obs[0]), float(obs[1]))
    objs = np.asarray(obs[2:8], dtype=float).reshape(3, 2)
    return np.array([float(any(W.can_pick(pos, tuple(o)) for o in objs))])


def can_drop(obs):
    """1 if DROP would deliver now: holding an object and the centre inside the zone."""
    return np.array([float(bool(obs[8]) and W.in_delivery(float(obs[0]), float(obs[1])))])


def corners(obs):
    """Euclidean distance from the centre to each of the 12 shelf corners."""
    return np.hypot(CORNERS[:, 0] - obs[0], CORNERS[:, 1] - obs[1])


def xy(obs):
    return np.array([obs[0], obs[1]], dtype=float)


def held(obs):
    return np.array([obs[8]])


def objects_raw(obs):
    return np.asarray(obs[2:8], dtype=float)


def concat(*parts):
    def phi(obs):
        return np.concatenate([p(obs) for p in parts])
    return phi


def state_features(has_object=False, objects=False, can_drop_flag=False, shelf_corners=False):
    """D3 plus optional blocks. Returns (phi, names); phi gives metres and 0/1 flags (unscaled)."""
    parts = [(xy, ["x", "y"]), (rays, ["ray_up", "ray_down", "ray_left", "ray_right"]), (can_pick, ["can_pick"])]
    if can_drop_flag:
        parts.append((can_drop, ["can_drop"]))
    if shelf_corners:
        parts.append((corners, [f"corner_{i}" for i in range(12)]))
    if has_object:
        parts.append((held, ["has_object"]))
    if objects:
        parts.append((objects_raw, ["o1x", "o1y", "o2x", "o2y", "o3x", "o3y"]))
    return concat(*(p for p, _ in parts)), [n for _, ns in parts for n in ns]


def team_state(env_id):
    """D4: D3 + can_drop, has_object (envs 2-3) + object positions (env 3). Returns (phi, names), unscaled."""
    return state_features(has_object=env_id >= 2, objects=env_id == 3, can_drop_flag=env_id >= 2)


def scaled(phi, names):
    """Lengths divided by 10 m (inputs roughly in [0, 1]) for networks; flags unchanged."""
    s = np.array([1.0 if n in ("can_pick", "can_drop", "has_object") else 1 / W.WIDTH for n in names])

    def f(obs):
        return phi(obs) * s
    return f


class FeatureWrapper(gym.ObservationWrapper):
    """Feeds phi(obs) instead of the raw observation (works with own agents and SB3)."""

    def __init__(self, env, phi, dim, low=-np.inf, high=np.inf):
        super().__init__(env)
        self.phi = phi
        self.observation_space = gym.spaces.Box(low=low, high=high, shape=(dim,), dtype=np.float32)

    def observation(self, obs):
        return np.asarray(self.phi(obs), dtype=np.float32)


def make_state_env(env_id, recompensa=None, max_steps=W.MAX_STEPS, render_mode=None, **blocks):
    phi, names = state_features(**blocks)
    kw = {"recompensa": recompensa} if recompensa else {}
    return FeatureWrapper(make_env(env_id, max_steps=max_steps, render_mode=render_mode, **kw),
                          scaled(phi, names), len(names))


def make_team_env(env_id, recompensa=None, max_steps=W.MAX_STEPS, render_mode=None):
    """WarehouseEnv wrapped with the D4 state, lengths scaled by 1/10 m."""
    phi, names = team_state(env_id)
    kw = {"recompensa": recompensa} if recompensa else {}
    return FeatureWrapper(make_env(env_id, max_steps=max_steps, render_mode=render_mode, **kw),
                          scaled(phi, names), len(names))


def raw_scaled(obs):
    """The 11 raw components with positions divided by 10 (pipeline smoke tests only)."""
    x = np.asarray(obs, dtype=np.float32).copy()
    x[:8] /= W.WIDTH
    return x
