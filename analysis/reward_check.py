"""Does maximising the return of a reward really mean "succeed, without crashing, in the fewest steps"?

It replays reference behaviours in the real env with your reward and compares discounted returns
with the optimal (BFS) path, episode by episode. It checks a design; it does not propose one.

    uv run python reward_check.py --env 2 --fn recompensa_2 [--gamma 0.99] [--n 200]

A row is a violation when that behaviour earns >= the optimal path in some episode.
"""

from __future__ import annotations

import argparse
import importlib

import numpy as np

from common import W, episodes, make_env, start_episode
from oracle import optimal_steps

PAIRS = ((W.UP, W.DOWN), (W.DOWN, W.UP), (W.LEFT, W.RIGHT), (W.RIGHT, W.LEFT))


def _free(env, a):
    dx, dy = W.MOVES[a]
    return not W.is_collision(env.agent_pos[0] + dx, env.agent_pos[1] + dy)


def _idle_action(env):
    if env.drop and env.held is None:
        return W.DROP
    if env.held is None and not any(W.can_pick(env.agent_pos, o) for o in env.objects):
        return W.PICK
    if env.held is not None:
        return W.PICK  # pick while holding: no effect
    return None


def _run(env, ep, prefix, then=None, H=1000, gamma=0.99):
    """Play prefix, then `then` ('crash', 'drop', 'oscillate', 'idle') until the end or H steps."""
    start_episode(env, ep)
    G, t, term, trunc = 0.0, 0, False, False

    def step(a):
        nonlocal G, t, term, trunc
        _, r, term, trunc, _ = env.step(a)
        G += gamma ** t * r
        t += 1

    for a in prefix:
        step(a)
        if term or trunc:
            return G, t, True
    if then == "crash":
        a = min(W.MOVES, key=lambda m: _steps_to_crash(env.agent_pos, m))
        while not (term or trunc):
            step(a)
    elif then == "drop":
        step(W.DROP)
    elif then == "oscillate":
        pair = next(p for p in PAIRS if _free(env, p[0]))
        while t < H and not (term or trunc):
            step(pair[t % 2])
    elif then == "idle":
        a = _idle_action(env)
        if a is None:
            return np.nan, 0, False
        while t < H and not (term or trunc):
            step(a)
    return G, t, term


def _steps_to_crash(pos, m):
    x, y = pos
    dx, dy = W.MOVES[m]
    k = 0
    while not W.is_collision(x, y):
        x, y, k = x + dx, y + dy, k + 1
    return k


def _with_detour(env, ep, plan):
    start_episode(env, ep)
    pair = next(p for p in PAIRS if _free(env, p[0]))
    return list(pair) + plan


def check(recompensa, env_id, gamma=0.99, n=200, seed=7, H=1000):
    env = make_env(env_id, recompensa=recompensa, max_steps=H + 200)
    res = {}
    for ep in episodes(env_id, n, seed):
        _, plan = optimal_steps(env_id, ep, True)
        pick_at = plan.index(W.PICK) + 1
        cases = {
            "optimal path": (plan, None),
            "optimal + 2-step detour": (_with_detour(env, ep, plan), None),
            "idle (no-effect action) first, then optimal": (None, None),
            "crash at once": ([], "crash"),
            "optimal minus last action, then crash": (plan[:-1], "crash"),
            f"oscillate for {H} steps": ([], "oscillate"),
            f"idle for {H} steps": ([], "idle"),
        }
        if env_id != 1:
            cases.update({
                "pick, then drop outside the zone": (plan[:pick_at], "drop"),
                f"pick, then oscillate {H} steps": (plan[:pick_at], "oscillate"),
                f"in the zone holding, oscillate {H} steps": (plan[:-1], "oscillate"),
                "pick, then crash": (plan[:pick_at], "crash"),
            })
        start_episode(env, ep)
        idle = _idle_action(env)
        if idle is not None:
            cases["idle (no-effect action) first, then optimal"] = ([idle] + plan, None)
        else:
            del cases["idle (no-effect action) first, then optimal"]
        base = None
        for name, (prefix, then) in cases.items():
            G, t, _ = _run(env, ep, prefix, then, H, gamma)
            if name == "optimal path":
                base = G
            res.setdefault(name, []).append((G, base))
    print(f"env {env_id}, gamma {gamma}, {n} episodes (seed {seed})")
    print(f"{'behaviour':48s} {'mean G':>10s} {'min G':>10s} {'max G':>10s}  >= optimal")
    for name, v in res.items():
        g = np.array([a for a, _ in v], float)
        b = np.array([c for _, c in v], float)
        ok = ~np.isnan(g)
        viol = "" if name == "optimal path" else f"{np.mean(g[ok] >= b[ok] - 1e-12) * 100:5.1f}%"
        print(f"{name:48s} {g[ok].mean():10.3f} {g[ok].min():10.3f} {g[ok].max():10.3f}  {viol}")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=int, required=True, choices=(1, 2, 3))
    p.add_argument("--fn", default="recompensa", help="function name in recompensa.py")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--H", type=int, default=1000)
    a = p.parse_args()
    fn = getattr(importlib.import_module("recompensa"), a.fn)
    check(fn, a.env, a.gamma, a.n, H=a.H)
