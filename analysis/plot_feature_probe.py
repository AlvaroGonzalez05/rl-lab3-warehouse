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


# Round 5 (2026-11-25): distance metrics in the low-data regime
f5 = OUT / "round5_lowdata_runs.csv"
if f5.exists():
    r = pd.read_csv(f5)
    r["features"] = r.features.str.replace("unified: xy + rays + can_pick + can_drop + held + objects raw", "unified (15)")
    r["features"] = r.features.str.replace("unified + dist ", "+ ")
    order = list(dict.fromkeys(r.features))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, e in zip(axes, (1, 2, 3)):
        for k, (fr, c) in enumerate(((0.01, "#8C2F1F"), (0.05, "#1F5F8C"))):
            g = r[(r.env == e) & (r.frac == fr)].groupby("features")["success"]
            m, s = g.mean().reindex(order), g.std().reindex(order)
            x = [i + (k - 0.5) * 0.38 for i in range(len(order))]
            ax.bar(x, m, 0.38, yerr=s, color=c, capsize=2, label=f"{fr:.0%} of the training data")
        ax.set_xticks(range(len(order)), order, rotation=30, ha="right")
        ax.set_ylim(0, 100)
        ax.set_title(f"env {e}: rollout success (%), 5 seeds")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "round5_lowdata.png", dpi=150)
    print(OUT / "round5_lowdata.png")


# Trust check (2026-11-25): none / margins / flags x 4 architectures, fresh seed, failure mechanism
ft = OUT / "trust_check_runs.csv"
if ft.exists():
    t = pd.read_csv(ft)
    archs = ["small", "mlp", "wide", "deep_tanh"]
    variants = ["none", "margins", "flags"]
    mech = {"fresh_success": "#1F5F8C", "fresh_crash": "#8C2F1F", "fresh_drop_outside": "#C9A227",
            "fresh_stuck_no_effect": "#6B4C9A", "fresh_loop_moving": "#9A9A9A"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, e in zip(axes, (1, 2, 3)):
        m = t[t.env == e].groupby(["arch", "variant"])[list(mech)].mean()
        x = 0
        ticks, labels = [], []
        for a in archs:
            for v in variants:
                bottom = 0
                for k, c in mech.items():
                    val = m.loc[(a, v), k]
                    ax.bar(x, val, 0.8, bottom=bottom, color=c, label=k.replace("fresh_", "") if (a, v) == ("small", "none") else None)
                    bottom += val
                ticks.append(x)
                labels.append(v)
                x += 1
            ax.text(x - 2, -21, a, ha="center", fontsize=9, fontweight="bold")
            x += 0.6
        ax.set_xticks(ticks, labels, rotation=90, fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_title(f"env {e}: fresh seed 31415, 3 seeds per bar (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(OUT / "trust_check.png", dpi=150)
    print(OUT / "trust_check.png")
