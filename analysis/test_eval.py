"""Frontier runs on the test seed (500001), which no decision has used.

    uv run python test_eval.py            → results/test/test_seed.txt + test_seed.csv (the masked frontier, first proposal)
    uv run python test_eval.py nomask     → the same without action masking: test_seed_nomask.* (the final agents, D5)

For each env, every seed of the frontier run is scored on 500 test episodes (the method's spread), and one network is
named the env's agent. It is picked on validation only: highest validation success, ties broken by fewer extra steps.
So its test number is unbiased.
"""

from __future__ import annotations

import csv
import json

from common import RESULTS, TEST_SEED
from dqn_variants import VariantDQN
from evaluate import evaluate, summarize
import train_reward as T

FINAL = {1: "env1_final_d4_n3", 2: "env2_final_d4_lrdecay_mask", 3: "env3_final_d4_long_mask_lrdecay"}
NOMASK = {1: "env1_final_d4_n3", 2: "env2_final_d4_lrdecay", 3: "env3_final_d4_long_lrdecay"}
OUT = RESULTS / "test"


def policy(run, env_id):
    args = json.load(open(RESULTS / "reward_rl" / f"{run}.json"))["args"]
    phi, _ = T.features_for(args["features"], env_id)
    m = VariantDQN.load(str(RESULTS / "reward_rl" / run) + ".zip", device="cpu")

    def pol(obs):
        a, _ = m.predict(phi(obs)[None], deterministic=True)
        return int(a[0])
    return pol


def main(final=FINAL, name="test_seed"):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, lines = [], []
    for env_id, run in final.items():
        runs = sorted(f.stem for f in (RESULTS / "reward_rl").glob(f"{run}_s[0-9].json"))
        res = []
        for r in runs:
            val = json.load(open(RESULTS / "reward_rl" / f"{r}.json"))["final"]
            test = summarize(evaluate(policy(r, env_id), env_id, 500, seed=TEST_SEED))
            res.append((r, val, test))
            rows.append({"env": env_id, "run": r, **{f"val_{k}": val[k] for k in ("success", "mean_extra")},
                         **{f"test_{k}": test[k] for k in ("success", "crash", "failed_drop", "timeout", "mean_extra")}})
        pick = max(res, key=lambda x: (x[1]["success"], -x[1]["mean_extra"]))
        ts = [t["success"] for _, _, t in res]
        lines.append(f"env {env_id} ({run}, {len(res)} seeds): test success {sum(ts) / len(ts):.1f} "
                     f"(min {min(ts):.1f}, max {max(ts):.1f})")
        for r, v, t in res:
            mark = "  <- agent" if r == pick[0] else ""
            lines.append(f"  {r}: val {v['success']:5.1f}% extra {v['mean_extra']:.2f} | test {t['success']:5.1f}% crash {t['crash']:.1f}% "
                         f"drop {t['failed_drop']:.1f}% timeout {t['timeout']:.1f}% extra {t['mean_extra']:.2f}{mark}")
        print("\n".join(lines[-len(res) - 1:]), flush=True)
    (OUT / f"{name}.txt").write_text(f"test seed {TEST_SEED}, 500 greedy episodes per network\n" + "\n".join(lines) + "\n")
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    import sys
    main(NOMASK, "test_seed_nomask") if sys.argv[1:] == ["nomask"] else main()
