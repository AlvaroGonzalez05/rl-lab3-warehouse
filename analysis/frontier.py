"""Frontier lineage: how the best model of each env evolved, what changed at each step, why, and the evidence.

The lineage below is curated by hand (what was tried, in order, with its reasoning). Every number is read from the run files.
    uv run python frontier.py        → docs/frontier.md + results/frontier/*.png

Metric: "deployed" success = the network a run hands over (best checkpoint with --keep_best, else the last one), 500 validation
episodes (seed 2627), mean ± sd over seeds. Status: frontier = best measured so far in that env (adopting it is the team's call);
tested = tried, not better; rejected = clearly worse; pending = not run yet.
"""

from __future__ import annotations

import ast
import json
import os
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import RESULTS  # noqa: E402

RR = RESULTS / "reward_rl"
OUT = RESULTS / "frontier"
DOC = Path(__file__).resolve().parents[1] / "docs" / "frontier.md"

# ink and surfaces from the dataviz reference palette
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#9a9893", "#e6e5e0"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7b5cd6", "#6b6b6b"]
FAIL = {"stuck": "#eb6834", "loop2": "#1baf7a", "loop": "#eda100", "crash": "#e87ba4", "drop": "#7b5cd6"}

E = dict  # one lineage entry: id, run (file prefix), date, who, change, why, status
LINEAGE = {
    1: [
        E(id="1.0", run="env1_final", date="2026-11-27", who="Esperanza (reward), Claude (DQN to test it)", status="frontier",
          change="P4 reward in PBRS form, ×0.1 scale, k = 3; DQN 128×128; unified 15 inputs",
          why="With the literal P4 reward, crashing was optimal (reward_check). The potential-difference form of the same terms passes every check. The ×0.1 scale is there because the Huber loss clips TD errors at ±1."),
        E(id="1.1", run="env1_final_d3", date="2026-12-01", who="Álvaro (D3)", status="frontier",
          change="State D3: x, y, 4 rays, can_pick (7 inputs)",
          why="The simplest state that imitates the optimal policy at 100%. Same RL result as the 15 inputs, with half of them."),
        E(id="1.2", run="env1_final_d4_kb", date="2026-12-01", who="Álvaro (asked), Claude (ran)", status="frontier",
          change="Keep the best checkpoint (picked on selection episodes, not validation)",
          why="A protocol change for every env, because greedy DQN policies swing between checkpoints. In env 1 it changes nothing: it was already at about 98%."),
        E(id="1.x1", run="env1_final_d4_double", date="2026-12-01", who="Álvaro", status="tested",
          change="Double DQN",
          why="Expected to cut the overestimation that comes from a max over near-tied values. In env 1 the gain is within seed noise, and the last network is less steady (96.9)."),
        E(id="1.x2", run="env1_final_d4_dueling", date="2026-12-01", who="Claude", status="tested",
          change="Dueling head",
          why="Within noise (99.5), and the last network drops to 94.5."),
        E(id="1.x3", run="env1_final_d4_tu5k", date="2026-12-01", who="Claude", status="tested",
          change="Target network every 5000 steps",
          why="The best checkpoint is fine (99.1) but the last network falls to 75.1. A slower target makes the policy less steady."),
        E(id="1.x4", run="env1_final_d4_soft", date="2026-12-01", who="Claude", status="tested",
          change="Soft target updates, τ = 0.005",
          why="Within noise (98.8). One seed's last network falls to 71%."),
        E(id="1.x5", run="env1_final_d4_lrdecay", date="2026-12-01", who="Claude", status="tested",
          change="lr decay 5e-4 → 5e-5",
          why="The last network is steadier (99.7). The best checkpoint is within noise."),
        E(id="1.x6", run="env1_final_d4_lr1e4x2", date="2026-12-01", who="Claude", status="tested",
          change="lr 1e-4 with 2× the steps",
          why="Also steady (last 99.6), but it costs twice the steps for the same result."),
        E(id="1.x7", run="env1_final_d4_mask", date="2026-12-01", who="Claude", status="tested",
          change="Action masking",
          why="Env 1 has no stuck failures to remove, so the result is within noise."),
        E(id="1.3", run="env1_final_d4_n3", date="2026-12-01", who="Claude (plan, Unit 4.3)", status="frontier",
          change="n-step returns, n = 3",
          why="The only option at 100% on all 3 seeds of the first round. Episodes are short (about 12 optimal steps), so 3 real rewards reach the pick reward quickly and the value of approaching an object is learned in fewer bootstraps."),
        E(id="1.x8", run="env1_final_d4_n5", date="2026-12-01", who="Claude", status="tested",
          change="n-step returns, n = 5",
          why="Within noise (99.2), with a less steady last network (95.5). n = 3 is enough for episodes this short."),
        E(id="1.x9", run="env1_final_d4_net256", date="2026-12-01", who="Claude", status="tested",
          change="256×256 network",
          why="Within noise (99.4). The wider net swings more (17 points between checkpoints)."),
        E(id="1.4a", run="env1_final_d4_n3_lrdecay", date="2026-12-01", who="Claude", status="tested",
          change="n = 3 + lr decay",
          why="99.7 ± 0.2. Env 1 is saturated: this is within noise of n = 3 alone, which scores 99.8 ± 0.5 on 5 seeds (kb 98.2 ± 1.7 on the same 5)."),
        E(id="1.4b", run="env1_final_d4_n3_mask", date="2026-12-01", who="Claude", status="tested",
          change="n = 3 + masking",
          why="99.8 ± 0.3 and the steadiest last network (99.1, swing 5.4), but within noise of n = 3 alone. The simpler agent stays the frontier."),
        E(id="1.4c", run="env1_final_d4_n3_double", date="2026-12-01", who="Claude", status="tested",
          change="n = 3 + Double DQN",
          why="99.9 ± 0.1, within noise, and the last network is less steady (97.6)."),
    ],
    2: [
        E(id="2.0", run="env2_final", date="2026-11-27", who="Esperanza (reward), Claude (DQN)", status="frontier",
          change="P4 reward (PBRS, stage offset C = 48 steps), DQN, unified 15 inputs",
          why="PBRS keeps the optimal policy (Ng et al. 1999) and makes the 37-step delivery task learnable. A random policy delivers in 0 of 200 episodes."),
        E(id="2.r1", run="env2_final_d3", date="2026-12-01", who="Álvaro (D3)", status="rejected",
          change="State D3 without can_drop",
          why="RL never learns where DROP is safe (97% timeouts). A failed drop ends the episode at −100, so the agent stops dropping altogether."),
        E(id="2.1", run="env2_final_d3_can_drop", date="2026-12-01", who="Álvaro (D4)", status="frontier",
          change="State D4 = D3 + can_drop",
          why="The affordance flag makes the drop condition learnable. It matches the 15-input set with 9 inputs."),
        E(id="2.2", run="env2_final_d4_kb", date="2026-12-01", who="Álvaro (asked), Claude (ran)", status="frontier",
          change="Keep the best checkpoint",
          why="The timeout diagnosis showed that the last network is a random draw from a policy that keeps changing (curves swing by about 20 points). Picking the checkpoint on separate episodes recovers the peak: 83.9 → 98.5."),
        E(id="2.x1", run="env2_final_d4_double", date="2026-12-01", who="Álvaro", status="rejected",
          change="Double DQN",
          why="Overestimation isn't the bottleneck: Q(s0) is only 0.1 to 0.5 above the return the greedy policy gets. Worse in env 2 (93.9)."),
        E(id="2.x2", run="env2_final_d4_dueling", date="2026-12-01", who="Claude", status="rejected",
          change="Dueling head",
          why="Expected to help with near-tied actions. Worse in env 2 (91.9)."),
        E(id="2.x3", run="env2_final_d4_tu5k", date="2026-12-01", who="Claude", status="rejected",
          change="Target network every 5000 steps",
          why="Values propagate back about one step per target refresh, and 300k steps give only 60 refreshes. 76.9, last network 38.0."),
        E(id="2.x4", run="env2_final_d4_soft", date="2026-12-01", who="Claude", status="tested",
          change="Soft target updates, τ = 0.005",
          why="Within noise of the baseline (98.0), last network 89.6."),
        E(id="2.3", run="env2_final_d4_lrdecay", date="2026-12-01", who="Claude", status="frontier",
          change="lr decay 5e-4 → 5e-5",
          why="Shrinking step sizes let the estimates settle (S&B §2.7). Swing 20.5 → 12.5, last network 83.9 → 98.1, and almost no failures left."),
        E(id="2.x5", run="env2_final_d4_lr1e4x2", date="2026-12-01", who="Claude", status="tested",
          change="lr 1e-4 with 2× the steps",
          why="A smaller constant step also steadies the curve (swing 5.1), but it needs twice the steps and the last network is lower (94.5)."),
        E(id="2.x6", run="env2_final_d4_mask", date="2026-12-01", who="Claude", status="tested",
          change="Action masking",
          why="Removes every stuck failure (1.1 → 0.0%) and takes off earlier (0.40 → 0.23 of training), but the best checkpoint was already at 98.5%."),
        E(id="2.x7", run="env2_final_d4_n3", date="2026-12-01", who="Claude", status="rejected",
          change="n-step returns, n = 3",
          why="Takeoff moves to 65% of training, with pessimistic values while ε is high. One seed never takes off (97 / 0 / 99)."),
        E(id="2.x8", run="env2_final_d4_n5", date="2026-12-01", who="Claude", status="rejected",
          change="n-step returns, n = 5",
          why="Worse than n = 3 (54.8), and the first option with real crashes (7.5%)."),
        E(id="2.x9", run="env2_final_d4_n3_expl01", date="2026-12-01", who="Claude", status="rejected",
          change="n = 3, ε decay over 10% (hypothesis test)",
          why="Tests whether n-step is delayed by random-ε data in the buffer. Still 98 / 99 / 0 with takeoff at 0.70, so the hypothesis isn't supported. The cause of the delay is open."),
        E(id="2.x10", run="env2_final_d4_net256", date="2026-12-01", who="Claude", status="tested",
          change="256×256 network",
          why="No gain (93.7 ± 4.9). With one fixed layout, capacity isn't what's missing."),
        E(id="2.x11", run="env2_final_d4_init", date="2026-12-01", who="Claude", status="rejected",
          change="Start from env-1 weights, ε from 1.0",
          why="The random phase overwrites the transferred values (0 / 96 / 8%)."),
        E(id="2.x12", run="env2_final_d4_init_e03", date="2026-12-01", who="Claude", status="tested",
          change="Start from env-1 weights, ε from 0.3",
          why="Steady last network (96.7 ± 2.2), but the env-1 net knows nothing about DROP, so the best checkpoint doesn't improve."),
        E(id="2.4a", run="env2_final_d4_lrdecay_mask", date="2026-12-01", who="Claude", status="frontier",
          change="lr decay + masking",
          why="The two fix different things. Masking removes the stuck failures and turns every random action into a move (takeoff 0.43 → 0.17), and lr decay lets the policy settle. Best checkpoint 99.7 ± 0.2, and the last network is 100 / 100 / 100."),
        E(id="2.4b", run="env2_final_d4_lrdecay_init_e03", date="2026-12-01", who="Claude", status="tested",
          change="lr decay + env-1 init (ε 0.3)",
          why="98.7 ± 0.5. The env-1 start adds nothing once lr decay is on, since the env-1 net knows nothing about DROP."),
        E(id="2.4c", run="env2_final_d4_lrdecay_mask_init_e03", date="2026-12-01", who="Claude", status="tested",
          change="lr decay + masking + env-1 init",
          why="99.1 ± 0.3: no better than lr decay + masking, and it needs the transfer question answered."),
        E(id="2.4d", run="env2_final_d4_lrdecay_soft", date="2026-12-01", who="Claude", status="tested",
          change="lr decay + soft target",
          why="98.3 ± 1.1. Soft targets add nothing to lr decay."),
        E(id="2.5a", run="env2_final_d4_mask_lr275e6", date="2026-12-01", who="Álvaro (asked), Claude (ran)", status="tested",
          change="masking + fixed lr 2.75e-4 (the decay's mean step)",
          why="99.0 ± 0.5, but the last network swings like a fixed 5e-4 (84.9 ± 16.6, one seed 62%). A smaller average step is not what the decay adds."),
        E(id="2.5b", run="env2_final_d4_mask_lr1e4", date="2026-12-01", who="Álvaro (asked), Claude (ran)", status="tested",
          change="masking + fixed lr 1e-4",
          why="Steady (last 97.8, swing 7.7) but lower (97.9 ± 2.2) and less direct paths (2.4 extra steps vs 0.4)."),
        E(id="2.5c", run="env2_final_d4_mask_lr5e5", date="2026-12-01", who="Álvaro (asked), Claude (ran)", status="tested",
          change="masking + fixed lr 5e-5 (the decay's last step)",
          why="Steady (last 98.6) but 98.6 ± 1.6 and 1.7 extra steps. Small steps from the start settle, but they learn a worse policy in 300k steps."),
    ],
    3: [
        E(id="3.0", run="env3_final", date="2026-11-27", who="Esperanza (reward), Claude (DQN)", status="frontier",
          change="P4 reward with exact per-episode object fields, DQN, unified 15 inputs",
          why="Same reward as env 2. The geodesic fields are recomputed for each object layout."),
        E(id="3.r1", run="env3_final_d3", date="2026-12-01", who="Álvaro (D3)", status="rejected",
          change="State D3 without can_drop",
          why="Never delivers (96% timeouts), by the same mechanism as env 2."),
        E(id="3.1", run="env3_final_d3_can_drop", date="2026-12-01", who="Álvaro (D4)", status="frontier",
          change="State D4 = D3 + can_drop",
          why="Same information as the 15-input set, and slightly better (68.6 vs 63.5, within noise)."),
        E(id="3.2", run="env3_final_d4_kb", date="2026-12-01", who="Álvaro (asked), Claude (ran)", status="frontier",
          change="Keep the best checkpoint",
          why="Same swinging curves as env 2: the best checkpoint scores 85.0 against a last network at 68.6."),
        E(id="3.x1", run="env3_final_d4_double", date="2026-12-01", who="Álvaro", status="rejected",
          change="Double DQN",
          why="No gain (83.7). The Q(s0) error here is about which action wins, not a uniform upward bias."),
        E(id="3.x2", run="env3_final_d4_dueling", date="2026-12-01", who="Claude", status="rejected",
          change="Dueling head",
          why="No gain (82.8). Only the curve is steadier (swing 8.9)."),
        E(id="3.x3", run="env3_final_d4_tu5k", date="2026-12-01", who="Claude", status="rejected",
          change="Target network every 5000 steps",
          why="Worse (78.1), for the same reason as in env 2."),
        E(id="3.3", run="env3_final_d4_soft", date="2026-12-01", who="Claude", status="frontier",
          change="Soft target updates, τ = 0.005",
          why="90.1 ± 2.8 against 85.0 ± 4.3. Env 3 is the only env where soft targets help, and the last network still swings (79.0 ± 15.9)."),
        E(id="3.x4", run="env3_final_d4_lrdecay", date="2026-12-01", who="Claude", status="tested",
          change="lr decay 5e-4 → 5e-5",
          why="90.1 ± 5.2: the same mean as soft targets, with more spread. The last network is steadier (88.5)."),
        E(id="3.x5", run="env3_final_d4_lr1e4x2", date="2026-12-01", who="Claude", status="tested",
          change="lr 1e-4 with 2× the steps",
          why="No gain (83.7) and more crashes (2.5%)."),
        E(id="3.4", run="env3_final_d4_mask", date="2026-12-01", who="Claude", status="frontier",
          change="Action masking",
          why="Removes every stuck failure (2.4 → 0.0%). Every random action is now a move, and it takes off at 30% of training instead of 50%. 93.1 ± 1.8, last network 92.4."),
        E(id="3.x6", run="env3_final_d4_n3", date="2026-12-01", who="Claude", status="rejected",
          change="n-step returns, n = 3",
          why="Takes off at 85% of training (64.7 ± 20.2)."),
        E(id="3.x7", run="env3_final_d4_n5", date="2026-12-01", who="Claude", status="rejected",
          change="n-step returns, n = 5",
          why="Never takes off in 300k steps. The values stay pessimistic."),
        E(id="3.x8", run="env3_final_d4_n3_expl01", date="2026-12-01", who="Claude", status="rejected",
          change="n = 3, ε decay over 10% (hypothesis test)",
          why="Worse than n = 3 with the default schedule (24.6 vs 64.7). Shorter exploration doesn't fix n-step here."),
        E(id="3.x9", run="env3_final_d4_net256", date="2026-12-01", who="Claude", status="tested",
          change="256×256 network, 300k steps",
          why="89.8 ± 3.7. A wider net alone isn't the answer."),
        E(id="3.5", run="env3_final_d4_long", date="2026-12-01", who="Claude", status="frontier",
          change="1.5M steps, 500k buffer, 256×256",
          why="Data was the limit: the imitation probe reaches 98.7% with these inputs. 2-cell loops fall from 12.5% to 4.1%, and the best checkpoints come at about 1.15M steps."),
        E(id="3.x10", run="env3_final_d4_init", date="2026-12-01", who="Claude", status="rejected",
          change="Start from env-2 weights, ε from 1.0",
          why="83.0 ± 6.8, last network 57.2. The random phase undoes the transfer, as in env 2."),
        E(id="3.x11", run="env3_final_d4_init_e03", date="2026-12-01", who="Claude", status="tested",
          change="Start from env-2 weights, ε from 0.3",
          why="90.3 ± 2.5, taking off at 27% of training instead of 50%. The env-2 agent already delivers on its own layout."),
        E(id="3.x12", run="env3_final_d4_rel_rel", date="2026-12-01", who="Claude", status="tested",
          change="Objects relative to the agent (not D4)",
          why="88.3 ± 6.4, within noise of the baseline. One seed is stuck in 16% of episodes."),
        E(id="3.6a", run="env3_final_d4_mask_lrdecay", date="2026-12-01", who="Claude", status="tested",
          change="masking + lr decay (300k)",
          why="93.3 ± 2.3. The last network is steadier (94.0) but no higher than masking alone: at 300k steps data is still the limit."),
        E(id="3.6b", run="env3_final_d4_mask_init_e03", date="2026-12-01", who="Claude", status="tested",
          change="masking + env-2 init (300k)",
          why="93.2 ± 4.6. It takes off at 17% of training but spreads over seeds."),
        E(id="3.6c", run="env3_final_d4_mask_lrdecay_init_e03", date="2026-12-01", who="Claude", status="frontier",
          change="masking + lr decay + env-2 init (300k)",
          why="96.5 ± 0.3, last network 96.7: the best result at the 300k budget. The env-2 start gives a head start (takeoff 0.17), masking removes the stuck failures and lr decay lets it settle. It needs the lecturer's OK on transfer."),
        E(id="3.6d", run="env3_final_d4_rel_mask_rel", date="2026-12-01", who="Claude", status="tested",
          change="masking + relative objects (300k)",
          why="94.0 ± 1.2 vs 93.1 with absolute objects. Within noise, so not worth changing D4 for."),
        E(id="3.6e", run="env3_final_d4_mask_soft", date="2026-12-01", who="Claude", status="rejected",
          change="masking + soft target (300k)",
          why="90.1 ± 3.1, last network 78.7 ± 14.8. Soft targets undo the steadiness that masking gave."),
        E(id="3.7a", run="env3_final_d4_long_mask", date="2026-12-01", who="Claude", status="frontier",
          change="long + masking",
          why="97.0 ± 1.4. More data (fewer 2-cell loops) and masking (no stuck failures) fix different failure classes, so they add up."),
        E(id="3.7b", run="env3_final_d4_long_mask_lrdecay", date="2026-12-01", who="Claude", status="frontier",
          change="long + masking + lr decay",
          why="99.2 ± 0.2, last network 99.5 ± 0.1 (100 / 100 / 99), swing 3.7. Each change covers one problem: data the loops, masking the stuck no-ops, lr decay a policy that keeps changing. It no longer needs checkpoint selection."),
        E(id="3.8a", run="env3_final_d4_long_mask_lr275e6", date="2026-12-01", who="Álvaro (asked), Claude (ran)", status="tested",
          change="long + masking + fixed lr 2.75e-4",
          why="97.3 ± 0.7, last network 86.7 ± 7.6: the same as a fixed 5e-4 (97.0, last 87.5). The mean step size doesn't explain the decay's gain."),
        E(id="3.8b", run="env3_final_d4_long_mask_lr1e4", date="2026-12-01", who="Álvaro (asked), Claude (ran)", status="tested",
          change="long + masking + fixed lr 1e-4",
          why="The closest fixed rate: 98.7 ± 0.6, last network 97.4 ± 1.6, 2-cell loops 1.3%. Still below the decay (99.2, last 99.5 ± 0.1, loops 0.7%)."),
        E(id="3.8c", run="env3_final_d4_long_mask_lr5e5", date="2026-12-01", who="Álvaro (asked), Claude (ran)", status="tested",
          change="long + masking + fixed lr 5e-5",
          why="Steady (last 96.3) but lower (96.4 ± 0.7), with more loops (3.6%). Too small a step for the first part of training."),
        E(id="3.9", run="env3_final_d4_long_lrdecay", date="2026-12-01", who="Álvaro (asked), Claude (ran)", status="tested",
          change="long + lr decay, no masking",
          why="98.6 ± 0.6, last network 98.1 ± 0.8, against 99.2 / 99.5 with masking. Without the mask it takes off much later (0.45 vs 0.27 of training; one seed only at 55%) and keeps a few stuck no-ops (0.7%), but it ends close. On the test seed its picked network scores 99.2, the same as the masked agent."),
    ],
}


def load(run):
    ds = [json.load(open(f)) for f in sorted(RR.glob(f"{run}_s[0-9].json"))]
    return [d for d in ds if "final" in d]


def diag(run, seed):
    """Failure classes of one run (cached by timeout_diagnosis.py; computed here if missing and the model exists)."""
    f = RESULTS / f"timeout_diagnosis_{run}_s{seed}.txt"
    if not f.exists():
        if not (RR / f"{run}_s{seed}.zip").exists():
            return None
        os.system(f"uv run python timeout_diagnosis.py --runs {run}_s{seed} --out {run}_s{seed} > /dev/null 2>&1")
    d = ast.literal_eval(f.read_text().splitlines()[1].split(": ", 1)[1])
    out = {}
    for k, v in d.items():
        cls = {"drop outside": "drop"}.get(k, k.split()[0])
        out[cls] = out.get(cls, 0) + v
    return out


def stats(entry):
    ds = load(entry["run"])
    if not ds:
        return None
    dep = np.array([d["final"]["success"] for d in ds])
    last = np.array([d.get("final_last", d["final"])["success"] for d in ds])
    dg = [x for x in (diag(entry["run"], d["seed"]) for d in ds) if x]
    fails = {k: np.mean([x.get(k, 0) for x in dg]) for k in FAIL} if dg else None
    return dict(n=len(ds), dep=dep, last=last, steps=ds[0]["steps"], curves=[d["curve"] for d in ds], fails=fails)


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_lineage(env, rows):
    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=SURF)
    style(ax)
    xs, front = [], []
    for i, (e, s) in enumerate(rows):
        if s is None:
            continue
        m = s["dep"].mean()
        col = CAT[0] if e["status"] == "frontier" else MUTED
        if e["status"] == "pending":
            ax.scatter([i], [m], s=60, color=SURF, edgecolor=MUTED, lw=1.2, linestyle="--", zorder=3)
            ax.annotate(f"{m:.1f}\n({s['n']} seed{'s' if s['n'] > 1 else ''})", (i, m), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=7, color=MUTED)
            continue
        ax.scatter(np.full(len(s["dep"]), i), s["dep"], s=12, color=col, alpha=0.45, lw=0, zorder=2)
        ax.scatter([i], [m], s=60, zorder=3, color=col if e["status"] == "frontier" else SURF,
                   edgecolor=col, lw=2, marker="o" if e["status"] != "rejected" else "X")
        ax.annotate(f"{m:.1f}", (i, m), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8,
                    color=INK if e["status"] == "frontier" else INK2)
        xs.append(i)
        if e["status"] == "frontier":
            front.append((i, m))
    if front:
        fx, fy = zip(*front)
        ax.plot(fx, fy, color=CAT[0], lw=2, zorder=1)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([textwrap.shorten(f"{e['id']} {e['change']}", 44, placeholder="…") for e, _ in rows],
                       rotation=35, ha="right", fontsize=7.5, color=INK2)
    ax.set_ylim(-5, 116)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("deployed success % (500 val. episodes)", color=INK2, fontsize=9)
    ax.set_title(f"Env {env}: frontier lineage (blue = best so far; hollow = tested; × = rejected; dashed = still running; dots = seeds)",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / f"lineage_env{env}.png", dpi=160)
    plt.close(fig)


def plot_curves(env, rows):
    # keep_best changes the model handed over, not training: its curve is its parent's, so it is not drawn twice
    fr = [(e, s) for e, s in rows if s and e["status"] == "frontier" and len(s["curves"][0]) > 1
          and not e["change"].startswith("Keep the best")]
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURF)
    style(ax)
    for k, (e, s) in enumerate(fr[-len(CAT):]):
        n = min(len(c) for c in s["curves"])
        t = np.array([r["t"] for r in s["curves"][0][:n]])
        y = np.array([[r["success"] for r in c[:n]] for c in s["curves"]])
        col = CAT[k % len(CAT)]
        ax.fill_between(t, y.min(0), y.max(0), color=col, alpha=0.12, lw=0)
        ax.plot(t, y.mean(0), color=col, lw=2, marker="o", ms=4, label=textwrap.shorten(f"{e['id']} {e['change']}", 48, placeholder="…"))
    ax.set_xlabel("training steps", color=INK2, fontsize=9)
    ax.set_ylabel("success % on selection episodes", color=INK2, fontsize=9)
    ax.set_ylim(-3, 103)
    ax.set_title(f"Env {env}: learning curves of the frontier models (line = seed mean, band = min–max)", loc="left", fontsize=10, color=INK)
    ax.legend(fontsize=7.5, frameon=False, labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / f"curves_env{env}.png", dpi=160)
    plt.close(fig)


def plot_failures(env, rows):
    rows = [(e, s) for e, s in rows if s and s["fails"] and e["status"] != "pending"]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.2), facecolor=SURF)
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    for i, (e, s) in enumerate(rows):
        left = 0.0
        for k, col in FAIL.items():
            v = s["fails"][k]
            if v > 0:
                ax.barh(i, v, left=left, color=col, height=0.6, edgecolor=SURF, lw=1)
                left += v
        ax.text(left + 0.3, i, f"{left:.1f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([textwrap.shorten(f"{e['id']} {e['change']}", 42, placeholder="…") for e, _ in rows], fontsize=7.5, color=INK2)
    ax.invert_yaxis()
    ax.set_xlabel("% of validation episodes failed, by mechanism", color=INK2, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAIL.values()]
    ax.legend(handles, ["stuck on a no-op", "2-cell loop", "longer loop", "crash", "drop outside"], fontsize=7.5, frameon=False,
              labelcolor=INK2, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    ax.set_title(f"Env {env}: how the deployed models fail", loc="left", fontsize=10, color=INK, pad=22)
    fig.tight_layout()
    fig.savefig(OUT / f"failures_env{env}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fmt(s):
    if s is None:
        return "not run yet", "", ""
    dep = f"**{s['dep'].mean():.1f} ± {s['dep'].std():.1f}** ({' / '.join(f'{v:.0f}' for v in s['dep'])})"
    last = f"{s['last'].mean():.1f}"
    f = s["fails"]
    fails = f"stuck {f['stuck']:.1f} · loops {f['loop2'] + f['loop']:.1f} · crash {f['crash']:.1f}" if f else ""
    return dep, last, fails


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Frontier lineage: how the best model of each env evolved",
          "",
          "Generated by `analysis/frontier.py`. Edit the lineage there and rerun; every number is read from `analysis/results/reward_rl/`.",
          "Deployed is the network a run hands over (the best checkpoint with keep_best, else the last), on 500 validation episodes, mean ± sd with the per-seed values.",
          "Last is the network at the end of training. Failures are the `timeout_diagnosis.py` classes, in % of episodes.",
          "Status: frontier is the best measured so far in that env (adopting it is the team's call), tested is not better, rejected is clearly worse, pending is not run yet.",
          "`CHANGELOG.md` says which commit added each step.",
          "Test-seed numbers (500001) come only at the end, for the final agents.",
          "The final agents (D5, NOTEBOOK §3.3.5) drop masking: env 1 n = 3, env 2 lr decay, env 3 long + lr decay; test seed 100.0 / 100.0 / 99.2.", ""]
    for env, entries in LINEAGE.items():
        rows = [(e, stats(e)) for e in entries]
        plot_lineage(env, rows)
        plot_curves(env, rows)
        plot_failures(env, rows)
        best = [(e, s) for e, s in rows if s and e["status"] == "frontier"][-1]  # latest frontier step
        md += [f"## Env {env}", "",
               f"Current frontier: **{best[0]['id']} {best[0]['change']}** at {best[1]['dep'].mean():.1f}% (`{best[0]['run']}_s*`).", "",
               f"![lineage](../analysis/results/frontier/lineage_env{env}.png)", "",
               "| step | date | who | change | status | deployed success | last | failures | why |",
               "|---|---|---|---|---|---|---|---|---|"]
        for e, s in rows:
            dep, last, fails = fmt(s)
            st = f"**{e['status']}**" if e["status"] == "frontier" else e["status"]
            md.append(f"| {e['id']} | {e['date']} | {e['who']} | {e['change']} | {st} | {dep} | {last} | {fails} | {e['why']} |")
        md += ["", f"![curves](../analysis/results/frontier/curves_env{env}.png)",
               f"![failures](../analysis/results/frontier/failures_env{env}.png)", ""]
    DOC.write_text("\n".join(md) + "\n")
    print(f"wrote {DOC} and {OUT}/*.png")


if __name__ == "__main__":
    main()
