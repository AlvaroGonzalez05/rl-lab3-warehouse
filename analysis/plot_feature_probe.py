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
