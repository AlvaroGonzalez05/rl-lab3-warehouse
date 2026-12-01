"""Variant sweep table: per env and tag, final greedy success on 500 validation episodes for the LAST network and for the
BEST checkpoint (--keep_best, picked on the selection set), mean ± sd over seeds, plus crash / timeout of the best.
Curve columns (selection-set checkpoints): takeoff = fraction of training at the first checkpoint ≥ 50% success,
swing = mean |change| in success between consecutive checkpoints after takeoff (points), best at = fraction of training
where the kept checkpoint was taken.

    uv run python summarize_variants.py            → results/reward_rl/variants_summary.txt
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from common import RESULTS

rows = defaultdict(list)
for f in sorted((RESULTS / "reward_rl").glob("env*_final_d4*_s*.json")):
    d = json.load(open(f))
    if "final_last" in d:
        rows[(d["env"], d["cfg"].replace("final_", ""))].append(d)

lines = []
for (e, c), ds in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][1] != "d4_kb", kv[0][1])):
    def ms(key, k="success"):
        v = np.array([d[key][k] for d in ds], float)
        return f"{np.nanmean(v):5.1f} ± {np.nanstd(v):4.1f}"
    last = " / ".join(f"{d['final_last']['success']:.0f}" for d in ds)
    best = " / ".join(f"{d['final']['success']:.0f}" for d in ds)
    takeoff, swing, best_at = [], [], []
    for d in ds:
        cur = np.array([r["success"] for r in d["curve"]])
        frac = np.array([r["t"] for r in d["curve"]]) / d["steps"]
        up = np.flatnonzero(cur >= 50)
        takeoff.append(frac[up[0]] if len(up) else np.nan)
        if len(up) > 1:
            swing.append(np.mean(np.abs(np.diff(cur[up[0]:]))))
        best_at.append(d["best_t"] / d["steps"] if d.get("best_t") else np.nan)
    lines.append(f"env {e} | {c:22s} | {ds[0]['steps']:7d} st | {len(ds)} seeds | last {ms('final_last')} ({last}) | "
                 f"best ckpt {ms('final')} ({best}) | crash {ms('final', 'crash')} | timeout {ms('final', 'timeout')} | "
                 f"extra {ms('final', 'mean_extra')} | takeoff {np.nanmean(takeoff):4.2f} | swing {np.mean(swing) if swing else np.nan:4.1f} | "
                 f"best at {np.nanmean(best_at):4.2f} | {np.mean([d['seconds'] for d in ds]):5.0f} s")
txt = "\n".join(lines)
print(txt)
(RESULTS / "reward_rl" / "variants_summary.txt").write_text(txt + "\n")
