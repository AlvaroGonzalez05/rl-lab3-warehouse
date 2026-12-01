"""Why do the trained DQN agents time out? Classifies every greedy failure of saved models.

    uv run python timeout_diagnosis.py                       # the six final_d3_can_drop runs of envs 2-3
    uv run python timeout_diagnosis.py --runs env3_final_d4_mask_s0 --out env3_final_d4_mask_s0

Classes: success, crash, drop outside, stuck (same no-effect PICK/DROP for the last 20 steps), loop2 (bouncing between
two moves), loop (longer cycle). Also records holding or not, can_pick at the stuck state, and the Q gap best - 2nd best.
→ results/timeout_diagnosis.txt
→ results/timeout_diagnosis_<out>.txt with --out (frontier.py keeps one file per run there)
"""

from __future__ import annotations

import argparse
import collections
import json

import numpy as np

from common import RESULTS, VALIDATION_SEED, W, episodes, make_env, start_episode
from features import can_pick, held
import train_reward as T
from dqn_variants import VariantDQN

RUNS = [f"env{e}_final_d3_can_drop_s{s}" for e in (2, 3) for s in range(3)]
NAMES = ["UP", "DOWN", "LEFT", "RIGHT", "PICK", "DROP"]
MAX_STEPS = 300


def diagnose(run, n):
    env_id = int(run[3])
    args = json.load(open(RESULTS / "reward_rl" / f"{run}.json"))["args"]
    phi, _ = T.features_for(args["features"], env_id)
    m = VariantDQN.load(str(RESULTS / "reward_rl" / run) + ".zip", device="cpu")
    env = make_env(env_id, max_steps=MAX_STEPS)
    c, gaps, stuck = collections.Counter(), [], collections.Counter()
    for ep in episodes(env_id, n, VALIDATION_SEED):
        obs, _ = start_episode(env, ep)
        acts, pos = [], []
        for _ in range(MAX_STEPS):
            x = phi(obs)[None]
            a = int(m.predict(x, deterministic=True)[0][0])
            prev = obs
            obs, _, term, trunc, info = env.step(a)
            acts.append(a)
            pos.append(tuple(np.round(obs[:2], 3)))
            if term or trunc:
                break
        ev = info["evento"]
        if term:
            c[{"entrega": "success", "recogida": "success", "choque": "crash", "entrega_fallida": "drop outside"}[ev]] += 1
            continue
        stage = "holding" if held(prev)[0] else "empty"
        if len(set(acts[-20:])) == 1 and acts[-1] in (W.PICK, W.DROP):
            q = m.q_net(m.q_net.obs_to_tensor(x)[0]).detach().numpy()[0]
            gaps.append(np.diff(np.sort(q)[-2:])[0])
            c[f"stuck {stage}"] += 1
            stuck[f"{NAMES[acts[-1]]} while {stage}, can_pick={int(can_pick(prev)[0])}"] += 1
        else:
            c[f"{'loop2' if len(set(pos[-20:])) == 2 else 'loop'} {stage}"] += 1
    pct = {k: round(v / n * 100, 1) for k, v in sorted(c.items())}
    return pct, dict(stuck), (float(np.mean(gaps)) if gaps else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=RUNS)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--out", default="", help="suffix of the output file, e.g. the run name")
    a = p.parse_args()
    lines = [f"greedy, {a.n} validation episodes (seed {VALIDATION_SEED}), {MAX_STEPS}-step cap; % of episodes"]
    for run in a.runs:
        pct, stuck, gap = diagnose(run, a.n)
        lines += [f"{run}: {pct}", f"    stuck on: {stuck}" + (f"   mean Q gap best-2nd at stuck states {gap:.4f}" if gap else "")]
        print(*lines[-2:], sep="\n", flush=True)
    out = RESULTS / (f"timeout_diagnosis_{a.out}.txt" if a.out else "timeout_diagnosis.txt")
    out.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
