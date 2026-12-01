"""Numbers and figures for the presentation, from the final agents (D5).

    MPLBACKEND=Agg uv run python presentation.py
    → results/presentation/metrics.txt     test seed: success, crash, failed drop, timeout, episode length, return
    → results/presentation/curves.png      training curves of the three final configs, every seed
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS, TEST_SEED
from evaluate import evaluate, summarize
from final_agents import RUNS, load
from frontier import CAT, GRID, INK, INK2, MUTED, SURF, style
from reward_configs import CONFIGS

OUT = RESULTS / "presentation"
NAMES = {1: "env 1: n-step 3", 2: "env 2: lr decay", 3: "env 3: 1.5M steps + lr decay"}


def metrics():
    lines = [f"final agents (agents/), test seed {TEST_SEED}, 500 greedy episodes, 300-step cap, reward = recompensa.py (×0.1 scale)",
             "env | success | crash | failed drop | timeout | length (all) | length (success) | optimum | extra | mean return"]
    for e in RUNS:
        rows = evaluate(load(e), e, 500, seed=TEST_SEED, recompensa=CONFIGS[e]["final"])
        s = summarize(rows)
        length = np.mean([r["steps"] for r in rows])
        lines.append(f"{e} | {s['success']:.1f} | {s['crash']:.1f} | {s['failed_drop']:.1f} | {s['timeout']:.1f} | {length:.1f} | "
                     f"{s['mean_steps_success']:.1f} | {s['mean_optimal']:.1f} | {s['mean_extra']:.2f} | {s['mean_return']:.2f}")
        print(lines[-1], flush=True)
    (OUT / "metrics.txt").write_text("\n".join(lines) + "\n")


def curves():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), facecolor=SURF)
    for ax, (e, run) in zip(axes, RUNS.items()):
        style(ax)
        base = run.rsplit("_s", 1)[0]
        other = True
        for f in sorted((RESULTS / "reward_rl").glob(f"{base}_s[0-9].json")):
            d = json.load(open(f))
            t = np.array([p["t"] for p in d["curve"]]) / 1000
            y = [p["success"] for p in d["curve"]]
            pick = f.stem == run
            ax.plot(t, y, color=CAT[0] if pick else MUTED, lw=2 if pick else 1.2, zorder=3 if pick else 2,
                    label=f"seed {d['seed']} (agent)" if pick else ("other seeds" if other else None))
            other = other and pick  # label only the first grey line
            if pick:
                ax.axvline(d["best_t"] / 1000, color=CAT[1], lw=1, ls="--", zorder=1)
        ax.set_title(NAMES[e], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("training steps (thousands)", color=INK2, fontsize=9)
        ax.set_ylim(-3, 103)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("success % (200 selection episodes)", color=INK2, fontsize=9)
    fig.suptitle("Training curves of the final configs; dashed line = checkpoint handed over (keep-best)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=160)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    curves()
    metrics()
