"""Figure for the feature probe: rollout outcome per feature set and env (MLP, mean of seeds)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from feature_probe import OUT  # noqa: E402

df = pd.read_csv(OUT / "probe_runs.csv")
df = df[df.arch == "mlp"]
envs = sorted(df.env.unique())
fig, axes = plt.subplots(1, len(envs), figsize=(6 * len(envs), 8), sharex=True)
colors = {"success": "#1F5F8C", "crash": "#8C2F1F", "failed_drop": "#C9A227", "timeout": "#9A9A9A"}
for ax, e in zip(axes, envs):
    m = df[df.env == e].groupby("features", sort=False)[list(colors)].mean()
    left = 0
    for k, c in colors.items():
        ax.barh(m.index, m[k], left=left, color=c, label=k)
        left = left + m[k]
    sd = df[df.env == e].groupby("features", sort=False)["success"].std()
    ax.errorbar(m["success"], range(len(m)), xerr=sd, fmt="none", ecolor="black", capsize=2, lw=0.8)
    ax.invert_yaxis()
    ax.set_title(f"env {e}: imitation of the optimal policy, rollouts (%)")
    ax.set_xlim(0, 100)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "probe_outcomes.png", dpi=150)
print(OUT / "probe_outcomes.png")


# Iteration rounds (2026-11-25): D2 -> + can_pick -> + can_drop / unified, MLP, 5 seeds
steps = [("D2: xy + rays", {1: ("round1_env12", "xy + rays"), 2: ("round1_env12", "xy + rays"),
                             3: ("round1_env3", "xy + rays + objects raw (D2)")}),
         ("+ can_pick", {1: ("round1_env12", "xy + rays + can_pick"), 2: ("round1_env12", "xy + rays + can_pick"),
                         3: ("round1_env3", "xy + rays + can_pick + objects raw")}),
         ("+ can_drop", {2: ("round2_env12", "xy + rays + can_pick + can_drop"),
                         3: ("round2_env3", "xy + rays + can_pick + can_drop + objects raw")}),
         ("unified (15 inputs)", {e: ("round3_unified", "unified: xy + rays + can_pick + can_drop + held + objects raw")
                                  for e in (1, 2, 3)})]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, e in zip(axes, (1, 2, 3)):
    labels, pos, vals = [], [], {k: [] for k in colors}
    for y, (lab, src) in enumerate(steps):
        if e not in src:
            continue
        pos.append(y)
        tag, name = src[e]
        r = pd.read_csv(OUT / f"{tag}_runs.csv")
        r = r[(r.env == e) & (r.features == name)]
        labels.append(lab)
        for k in colors:
            vals[k].append(r[k].mean())
    left = [0] * len(labels)
    for k, c in colors.items():
        ax.barh(pos, vals[k], left=left, color=c, label=k)
        left = [a + b for a, b in zip(left, vals[k])]
    ax.set_yticks(range(len(steps)), [lab for lab, _ in steps] if e == 1 else [""] * len(steps))
    ax.set_ylim(len(steps) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_title(f"env {e}: rollout outcome (%), 5 seeds")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "rounds_progression.png", dpi=150)
print(OUT / "rounds_progression.png")
