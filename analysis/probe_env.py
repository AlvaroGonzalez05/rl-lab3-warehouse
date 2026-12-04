"""Facts about the warehouse env, checked by running it. uv run python probe_env.py"""

from __future__ import annotations

import numpy as np

from common import W, episodes, make_env, start_episode
from optimum import optimal_steps

calls = []


def spy(obs, a, nobs, ev):
    calls.append((obs.copy(), a, nobs.copy(), ev))
    return 0.0


def last():
    o, a, n, ev = calls[-1]
    return f"event={ev:16s} obs[:2]={o[:2]} new[:2]={n[:2]} new[8:]={n[8:]}"


def main():
    print("== transitions (reward function sees obs, a, new_obs, event) ==")
    env = make_env(2, recompensa=spy)
    env.reset(options={"posicion": (0.4, 5.0)})
    _, _, term, _, _ = env.step(W.LEFT)
    print("crash into left wall from x=0.4:", last(), "terminated", term)

    env.reset(options={"posicion": (1.65, 3.0)})
    env.step(W.DROP)
    print("drop holding nothing:          ", last())
    env.step(W.PICK)
    print("pick next to object 1 (2,3):    ", last(), "\n   objects in new_obs:", calls[-1][2][2:8])
    env.step(W.PICK)
    print("pick again while holding:       ", last())
    env.step(W.DROP)
    print("drop outside zone:              ", last(), "objects:", calls[-1][2][2:8])

    env1 = make_env(1, recompensa=spy)
    env1.reset(options={"posicion": (1.65, 3.0)})
    _, _, term, _, _ = env1.step(W.PICK)
    print("env 1 pick:                     ", last(), "terminated", term)
    try:
        env1.step(W.DROP)
    except ValueError as e:
        print("env 1 action 5:                 ", e)

    print("\n== geometry on a 0.01 m grid of agent centres ==")
    g = np.arange(0.005, 10, 0.01)
    X, Y = np.meshgrid(g, g)
    free = ~np.vectorize(W.is_collision)(X, Y)
    print(f"free area for the centre: {free.mean() * 100:.1f} m2 of 100")
    for k, o in enumerate(W.FIXED_OBJECTS, 1):
        pk = free & (np.hypot(X - o[0], Y - o[1]) <= W.PICKUP_DISTANCE + W.AGENT_RADIUS)
        left, right = pk & (X < o[0]), pk & (X > o[0])
        print(f"object {k} {o}: pickable area {pk.mean() * 100:.2f} m2 "
              f"(left {left.mean() * 100:.2f}, right {right.mean() * 100:.2f}), y span "
              f"{Y[pk].min():.2f}-{Y[pk].max():.2f}")
    dz = free & np.vectorize(W.in_delivery)(X, Y)
    print(f"delivery zone for the centre: x {X[dz].min():.2f}-{X[dz].max():.2f}, "
          f"y {Y[dz].min():.2f}-{Y[dz].max():.2f}, area {dz.mean() * 100:.2f} m2 (zone is 5 m2)")

    print("\n== env 3 object placement (10 000 resets) ==")
    env3 = make_env(3)
    env3.reset(seed=0)
    objs = np.array([np.ravel(env3.reset()[0][2:8]) for _ in range(10000)])
    for k in range(3):
        xs, ys = objs[:, 2 * k], objs[:, 2 * k + 1]
        print(f"object {k + 1}: x in {sorted(set(np.round(xs, 3)))}, y {ys.min():.2f}-{ys.max():.2f}")

    print("\n== optimal steps (exact), 2000 validation episodes ==")
    for e in (1, 2, 3):
        eps = episodes(e, 2000)
        o = np.array([optimal_steps(e, ep) for ep in eps])
        print(f"env {e}: mean {o.mean():.1f}  median {np.median(o):.0f}  p95 {np.percentile(o, 95):.0f}  "
              f"max {o.max()}  min {o.min()}")
        if e == 1:
            print(f"        starts already in pick range: {(o == 1).mean() * 100:.1f}%")

    print("\n== which object the optimal env-2 path uses ==")
    counts = np.zeros(3, int)
    for ep in episodes(2, 2000):
        _, acts = optimal_steps(2, ep, True)
        env = make_env(2)
        start_episode(env, ep)
        for a in acts:
            env.step(a)
            if env.held is not None:
                counts[env.held] += 1
                break
    print("object 1/2/3 chosen:", counts, "(ties go to the lowest index, like env._pick)")

    print("\n== random policy, 200 episodes each ==")
    rng = np.random.default_rng(0)
    for e in (1, 2, 3):
        env = make_env(e)
        env.reset(seed=1)
        evs, lens = {}, []
        for _ in range(200):
            env.reset()
            for t in range(1, 20001):
                _, _, term, trunc, info = env.step(int(rng.integers(env.action_space.n)))
                if term or trunc:
                    break
            evs[info["evento"]] = evs.get(info["evento"], 0) + 1
            lens.append(t)
        print(f"env {e}: final events {evs}, mean length {np.mean(lens):.1f}")


if __name__ == "__main__":
    main()
