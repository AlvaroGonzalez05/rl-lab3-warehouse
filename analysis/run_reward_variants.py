"""Runs reward_check.check on the group reward proposal and its variants. Output: results/reward_variants.txt

    uv run python run_reward_variants.py [--n 100]
"""

from __future__ import annotations

import argparse
import contextlib
import io

import numpy as np

import reward_variants as V
from common import RESULTS
from reward_check import check


def summary(res):
    """Rows where the behaviour earns >= the optimal path in some episode (violation %)."""
    out = {}
    for name, v in res.items():
        g = np.array([a for a, _ in v], float)
        b = np.array([c for _, c in v], float)
        ok = ~np.isnan(g)
        out[name] = (g[ok].mean(), np.mean(g[ok] >= b[ok] - 1e-12) * 100)
    return out


def run(label, fn, env_id, n, gamma, H, log):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = check(fn, env_id, gamma=gamma, n=n, H=H)
    s = summary(res)
    opt = s["optimal path"][0]
    viol = {k: p for k, (m, p) in s.items() if k != "optimal path" and p > 0}
    line = f"[env {env_id}] {label:70s} G*={opt:10.2f}  violations: " + (
        ", ".join(f"{k} {p:.0f}%" for k, p in viol.items()) if viol else "none")
    print(line)
    log.write(line + "\n" + buf.getvalue() + "\n")
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--H", type=int, default=1000)
    a = p.parse_args()
    g = 0.99
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "reward_variants.txt", "w") as log:
        E1 = [
            ("L1 literal (-100 step, -(d-d'), +1000, crash=step), metres", V.her_env1),
            ("V1a sign fixed, otherwise literal (metres)", V.make_env1(-100, 1000, -100, 1, g, +1, "m", False)),
            ("V1b sign fixed + crash -1000", V.make_env1(-100, 1000, -1000, 1, g, +1, "m", False)),
            ("V1c sign fixed + crash -3000", V.make_env1(-100, 1000, -3000, 1, g, +1, "m", False)),
            ("V1d ratio 1:10 (step -1, goal +10, crash -10), steps, her shaping", V.make_env1(-1, 10, -10, 1, g, +1, "steps", False)),
            ("V1e step -1, goal +100, crash -100, steps, her shaping (gamma=1 form)", V.make_env1(-1, 100, -100, 1, g, +1, "steps", False)),
            ("V1f step -1, goal +100, crash -100, steps, PBRS (gamma form)", V.make_env1(-1, 100, -100, 1, g, +1, "steps", True)),
            ("V1g = V1f with k=5", V.make_env1(-1, 100, -100, 5, g, +1, "steps", True)),
            ("V1i literal sign, step -1, goal +100, crash -100, steps, k=1", V.make_env1(-1, 100, -100, 1, g, -1, "steps", False)),
            ("V1j literal sign, no step cost, k=1", V.make_env1(0, 100, -100, 1, g, -1, "steps", False)),
            ("V1h no step cost: goal +100, crash -100, PBRS k=1", V.make_env1(0, 100, -100, 1, g, +1, "steps", True)),
        ]
        for label, fn in E1:
            run(label, fn, 1, a.n, g, a.H, log)
        E2 = [
            ("L2 literal, R(goal) with alpha(s)=1 -> -50", V.make_her_env2("s")),
            ("L2' literal, R(goal) with alpha(s')=0 -> +50", V.make_her_env2("s'")),
            ("V2-abs absolute penalty, holding branch negative, C=48", V.make_env2_absolute()),
            ("V2-abs with crash -5000, bad drop -5000", V.make_env2_absolute(crash=-5000, bad_drop=-5000)),
            ("V2a PBRS, Phi=-(C+d_obj | d_goal), C=48, Phi(term)=0", V.make_env2(gamma=g)),
            ("V2b = V2a but Phi(term)=Phi(observed terminal)", V.make_env2(gamma=g, terminal_phi="state")),
            ("V2c PBRS with d_via (object-specific C)", V.make_env2(gamma=g, stage="via")),
            ("V2d = V2a, C=0 (no stage offset)", V.make_env2(gamma=g, C=0.0)),
            ("V2e = V2a with her gamma=1 difference", V.make_env2(gamma=1.0)),
            ("V2f = V2a, crash -10, bad drop -10", V.make_env2(gamma=g, crash=-10, bad_drop=-10)),
            ("V2g = V2a, k=5", V.make_env2(gamma=g, k=5.0)),
            ("V2h = V2a, step 0 (no step cost)", V.make_env2(gamma=g, step=0.0)),
        ]
        for env_id in (2, 3):
            for label, fn in E2:
                run(label, fn, env_id, a.n, g, a.H, log)
