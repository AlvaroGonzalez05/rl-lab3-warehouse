"""Are the can_pick / can_drop gains real, or tuned to the probe network?

Same probe (imitation of the exact optimal policy), but:
  * 4 network shapes (small, the probe's mlp, wide + long training, deep tanh),
  * scored on the validation seed AND a fresh seed never used for any decision (31415),
  * every failure classified by mechanism (stuck repeating a no-effect action, looping, crash, drop outside).

    MPLBACKEND=Agg uv run python trust_check.py
"""

from __future__ import annotations

import os
from multiprocessing import get_context

import numpy as np

from common import VALIDATION_SEED, W, episodes, make_env, start_episode
from feature_probe import OUT, fit

FRESH_SEED = 31415
ARCH_EPOCHS = {"small": 60, "mlp": 60, "wide": 200, "deep_tanh": 120}
SETS = {
    1: {"none": "xy + rays", "flags": "xy + rays + can_pick", "margins": "xy + rays + margins"},
    2: {"none": "xy + rays", "flags": "xy + rays + can_pick + can_drop", "margins": "xy + rays + margins"},
    3: {"none": "xy + rays + objects raw (D2)", "flags": "xy + rays + can_pick + can_drop + objects raw",
        "margins": "xy + rays + margins + objects raw"},
}
MAX_STEPS = 300


def rollouts(policy, env_id, seed, n=300):
    env = make_env(env_id, max_steps=MAX_STEPS)
    out = {"success": 0, "crash": 0, "drop_outside": 0, "stuck_no_effect": 0, "loop_moving": 0}
    for ep in episodes(env_id, n, seed):
        obs, _ = start_episode(env, ep)
        acts = []
        for _ in range(MAX_STEPS):
            a = policy(obs)
            obs, _, term, trunc, info = env.step(a)
            acts.append(a)
            if term or trunc:
                break
        ev = info["evento"]
        if term and ev in ("recogida", "entrega"):
            out["success"] += 1
        elif ev == "choque":
            out["crash"] += 1
        elif ev == "entrega_fallida":
            out["drop_outside"] += 1
        elif all(x == acts[-1] for x in acts[-20:]) and acts[-1] in (W.PICK, W.DROP):
            out["stuck_no_effect"] += 1  # a deterministic policy that picks a no-op never leaves the state
        else:
            out["loop_moving"] += 1
    return {k: v / n * 100 for k, v in out.items()}


def job(task):
    env_id, variant, arch, seed = task
    policy, info = fit(env_id, SETS[env_id][variant], seed, arch, epochs=ARCH_EPOCHS[arch])
    row = {"env": env_id, "variant": variant, "arch": arch, "seed": seed, "test_action_acc": info["test_action_acc"]}
    for tag, s in (("val", VALIDATION_SEED), ("fresh", FRESH_SEED)):
        row.update({f"{tag}_{k}": v for k, v in rollouts(policy, env_id, s).items()})
    return row


def main():
    import pandas as pd

    tasks = [(e, v, a, s) for e in (3, 2, 1) for v in SETS[e] for a in ARCH_EPOCHS for s in range(3)]
    with get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        rows = pool.map(job, tasks, chunksize=1)
    df = pd.DataFrame(rows).sort_values(["env", "variant", "arch", "seed"])
    df.to_csv(OUT / "trust_check_runs.csv", index=False)
    g = df.groupby(["env", "arch", "variant"], sort=False)
    summ = g[["val_success", "fresh_success", "fresh_crash", "fresh_drop_outside", "fresh_stuck_no_effect",
              "fresh_loop_moving"]].mean().round(1)
    summ.insert(2, "fresh_sd", g["fresh_success"].std().round(1))
    summ.to_csv(OUT / "trust_check_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
