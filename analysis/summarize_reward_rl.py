"""Table of the reward RL sweep: mean ± sd over seeds of the final greedy evaluation (500 validation episodes)."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from common import RESULTS

rows = defaultdict(list)
for f in sorted((RESULTS / "reward_rl").glob("env*.json")):
    d = json.load(open(f))
    rows[(d["env"], d["cfg"], d["steps"])].append(d)

lines = []
for (e, c, st), ds in sorted(rows.items()):
    def ms(k):
        v = np.array([d["final"][k] for d in ds], float)
        return f"{np.nanmean(v):5.1f} ± {np.nanstd(v):4.1f}"
    per_seed = " / ".join(f"{d['final']['success']:.0f}" for d in ds)
    auc = np.mean([np.mean([r["success"] for r in d["curve"]]) for d in ds])
    lines.append(f"env {e} | {c:16s} | {st:7d} steps | {len(ds)} seeds | success {ms('success')} ({per_seed}) | "
                 f"crash {ms('crash')} | drop {ms('failed_drop')} | timeout {ms('timeout')} | extra {ms('mean_extra')} | curve mean {auc:5.1f}")
txt = "\n".join(lines)
print(txt)
(RESULTS / "reward_rl" / "summary.txt").write_text(txt + "\n")