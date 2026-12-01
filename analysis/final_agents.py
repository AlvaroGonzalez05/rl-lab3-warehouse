"""The final agent of each env: saved to agents/, loaded from there, and recorded as MP4.

    uv run python final_agents.py save          → agents/env{1,2,3}.zip + .json (weights and training config)
    uv run python final_agents.py check         → test success of the saved copies (must match results/test/test_seed_nomask.txt)
    uv run python final_agents.py video [N]     → results/videos/agent_env{E}_test{K}.mp4, the first N test episodes,
                                                  and agent_env{E}.mp4 with those episodes one after another

    from final_agents import load
    policy = load(3)                            # obs -> action, greedy
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from common import RESULTS, TEST_SEED, episodes
from dqn_variants import VariantDQN
from evaluate import evaluate, summarize
import train_reward as T
from video import record

AGENTS = Path(__file__).resolve().parents[1] / "agents"
FPS = 4  # slow enough to follow on a slide
RUNS = {1: "env1_final_d4_n3_s1", 2: "env2_final_d4_lrdecay_s1", 3: "env3_final_d4_long_lrdecay_s0"}  # no masking; picked in test_eval.py nomask


def save():
    AGENTS.mkdir(exist_ok=True)
    for e, run in RUNS.items():
        shutil.copy(RESULTS / "reward_rl" / f"{run}.zip", AGENTS / f"env{e}.zip")
        shutil.copy(RESULTS / "reward_rl" / f"{run}.json", AGENTS / f"env{e}.json")
        print(f"env {e}: {run} → agents/env{e}.zip")


def load(env_id):
    args = json.load(open(AGENTS / f"env{env_id}.json"))["args"]
    phi, _ = T.features_for(args["features"], env_id)
    m = VariantDQN.load(str(AGENTS / f"env{env_id}.zip"), device="cpu")

    def policy(obs):
        a, _ = m.predict(phi(obs)[None], deterministic=True)
        return int(a[0])
    return policy


def check():
    for e in RUNS:
        s = summarize(evaluate(load(e), e, 500, seed=TEST_SEED))
        print(f"env {e}: test success {s['success']:.1f}%  crash {s['crash']:.1f}%  timeout {s['timeout']:.1f}%  extra {s['mean_extra']:.2f}")


def video(n=3):
    for e in RUNS:
        pol = load(e)
        for k, ep in enumerate(episodes(e, n, TEST_SEED)):
            path, last = record(pol, e, ep, RESULTS / "videos" / f"agent_env{e}_test{k}.mp4", fps=FPS)
            print(f"{path.name}: {last}")
        stitch([RESULTS / "videos" / f"agent_env{e}_test{k}.mp4" for k in range(n)], RESULTS / "videos" / f"agent_env{e}.mp4")


def stitch(parts, out):
    """Joins MP4s with the same size and codec into one, without re-encoding (ffmpeg concat)."""
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)], check=True)
    lst.unlink()
    print(f"{out.name}: {len(parts)} episodes")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "save"
    {"save": save, "check": check}.get(cmd, lambda: video(int(sys.argv[2]) if len(sys.argv) > 2 else 3))()
