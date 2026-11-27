"""Train one DQN agent (stable-baselines3) with one reward configuration and evaluate it greedily.
Same algorithm, features and hyperparameters for every reward: only the reward changes.

    uv run python train_reward.py --env 1 --cfg k1 --seed 0 --steps 100000
Writes results/reward_rl/env{E}_{cfg}_s{seed}.json (learning curve + final evaluation).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

torch.set_num_threads(1)

from stable_baselines3 import DQN  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

import feature_sets as F  # noqa: E402
from common import RESULTS, make_env  # noqa: E402
from evaluate import evaluate, summarize  # noqa: E402
from features import FeatureWrapper  # noqa: E402
from reward_configs import CONFIGS  # noqa: E402

OUT = RESULTS / "reward_rl"
SCALE = np.array([10, 10, 10, 10, 10, 10, 1, 1, 1, 10, 10, 10, 10, 10, 10], np.float32)
PHI = F.concat(F.walls("LB"), F.rays, F.can_pick, F.can_drop, F.held, F.objects_raw)  # unified 15 (round 3)


def phi(obs):
    return PHI(obs) / SCALE


class Curve(BaseCallback):
    def __init__(self, env_id, every, n_eval):
        super().__init__()
        self.env_id, self.every, self.n_eval, self.rows = env_id, every, n_eval, []

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            s = summarize(evaluate(policy_of(self.model), self.env_id, self.n_eval))
            self.rows.append({"t": self.num_timesteps, **{k: s[k] for k in ("success", "crash", "failed_drop", "timeout", "mean_extra")}})
            print(f"  t={self.num_timesteps:7d} success {s['success']:5.1f}% crash {s['crash']:5.1f}% drop {s['failed_drop']:5.1f}% timeout {s['timeout']:5.1f}%", flush=True)
        return True


def policy_of(model):
    def pol(obs):
        a, _ = model.predict(phi(obs)[None], deterministic=True)
        return int(a[0])
    return pol


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=int, required=True)
    p.add_argument("--cfg", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--every", type=int, default=0)
    p.add_argument("--n_eval", type=int, default=200)
    a = p.parse_args()
    rew = CONFIGS[a.env][a.cfg]
    env = FeatureWrapper(make_env(a.env, recompensa=rew, max_steps=a.max_steps), phi, 15)
    env.reset(seed=1000 + a.seed)
    model = DQN("MlpPolicy", env, learning_rate=5e-4, buffer_size=100_000, learning_starts=2_000,
                batch_size=128, gamma=0.99, train_freq=4, gradient_steps=1, target_update_interval=1_000,
                exploration_fraction=0.3, exploration_final_eps=0.05, max_grad_norm=10,
                policy_kwargs={"net_arch": [128, 128]}, seed=a.seed, verbose=0, device="cpu")
    every = a.every or max(a.steps // 5, 1)
    cb = Curve(a.env, every, a.n_eval)
    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=cb)
    dt = time.time() - t0
    final = summarize(evaluate(policy_of(model), a.env, 500))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"env{a.env}_{a.cfg}_s{a.seed}"
    json.dump({"env": a.env, "cfg": a.cfg, "seed": a.seed, "steps": a.steps, "seconds": dt,
               "curve": cb.rows, "final": final}, open(OUT / f"{tag}.json", "w"), indent=1, default=float)
    model.save(OUT / tag)
    print(f"{tag}: {dt:.0f}s  final(500 val): success {final['success']:.1f}% crash {final['crash']:.1f}% "
          f"drop {final['failed_drop']:.1f}% timeout {final['timeout']:.1f}% extra {final['mean_extra']:.2f}", flush=True)


if __name__ == "__main__":
    main()
