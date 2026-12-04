"""Greedy evaluation of any policy obs -> action on a fixed set of episodes.

Outcomes: success (pick in env 1, delivery in env 2/3), crash, failed_drop, timeout (no end in
max_steps: the policy loops). Steps are compared with the exact optimum of each episode.

    from evaluate import evaluate, summarize
    rows = evaluate(policy, env_id=2, n=500)
    print(summarize(rows))
"""

from __future__ import annotations

import csv
from functools import lru_cache

import numpy as np

from common import VALIDATION_SEED, episodes, make_env, start_episode
from optimum import optimal_steps

EVAL_MAX_STEPS = 300  # the worst optimum seen is 69 steps (env 3)
OUTCOME = {"recogida": "success", "entrega": "success", "choque": "crash",
           "entrega_fallida": "failed_drop"}


@lru_cache(maxsize=None)
def _optima(env_id, n, seed):
    return tuple(optimal_steps(env_id, ep) for ep in episodes(env_id, n, seed))


def evaluate(policy, env_id: int, n: int = 500, seed: int = VALIDATION_SEED,
             recompensa=None, gamma: float = 0.99, max_steps: int = EVAL_MAX_STEPS):
    """One row per episode. If recompensa is given, also the return and discounted return."""
    eps = episodes(env_id, n, seed)
    opt = _optima(env_id, n, seed)
    env = make_env(env_id, max_steps=max_steps, **({"recompensa": recompensa} if recompensa else {}))
    rows = []
    for k, ep in enumerate(eps):
        obs, _ = start_episode(env, ep)
        G = Gd = 0.0
        for t in range(1, max_steps + 1):
            obs, r, term, trunc, info = env.step(int(policy(obs)))
            G += r
            Gd += gamma ** (t - 1) * r
            if term or trunc:
                break
        outcome = OUTCOME.get(info["evento"], "timeout") if term else "timeout"
        if env_id == 1 and outcome == "failed_drop":
            outcome = "crash"
        rows.append({"episode": k, "x0": ep.start[0], "y0": ep.start[1], "outcome": outcome,
                     "steps": t, "optimal": opt[k],
                     "extra": t - opt[k] if outcome == "success" else np.nan,
                     "return": G if recompensa else np.nan,
                     "disc_return": Gd if recompensa else np.nan})
    return rows


def summarize(rows) -> dict:
    out = {o: np.mean([r["outcome"] == o for r in rows]) * 100
           for o in ("success", "crash", "failed_drop", "timeout")}
    ok = [r for r in rows if r["outcome"] == "success"]
    out["n"] = len(rows)
    out["mean_steps_success"] = float(np.mean([r["steps"] for r in ok])) if ok else np.nan
    out["mean_extra"] = float(np.mean([r["extra"] for r in ok])) if ok else np.nan
    out["mean_optimal"] = float(np.mean([r["optimal"] for r in rows]))
    out["mean_return"] = float(np.mean([r["return"] for r in rows]))
    return out


def fmt(s: dict) -> str:
    return (f"success {s['success']:5.1f}%  crash {s['crash']:5.1f}%  failed drop {s['failed_drop']:5.1f}%  "
            f"timeout {s['timeout']:5.1f}%  | steps {s['mean_steps_success']:.1f} "
            f"(optimum {s['mean_optimal']:.1f}, extra {s['mean_extra']:.2f})  n={s['n']}")


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    from optimum import optimal_steps as _o

    class OptimalPolicy:
        """Sanity check of the harness: follows the optimal plan, must score 100% and 0 extra."""

        def __init__(self, env_id, n, seed):
            self.plans = [_o(env_id, ep, True)[1] for ep in episodes(env_id, n, seed)]
            self.k, self.t = -1, 0

        def __call__(self, obs):
            if self.t == 0 or self.t >= len(self.plans[self.k]):
                self.k, self.t = self.k + 1, 0
            a = self.plans[self.k][self.t]
            self.t += 1
            return a

    rng = np.random.default_rng(0)
    for e in (1, 2, 3):
        print(f"env {e} optimal: {fmt(summarize(evaluate(OptimalPolicy(e, 200, VALIDATION_SEED), e, 200)))}")
        n_act = 5 if e == 1 else 6
        print(f"env {e} random: {fmt(summarize(evaluate(lambda o: rng.integers(n_act), e, 200)))}")
