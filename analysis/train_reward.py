"""Train one DQN agent (stable-baselines3) with one reward configuration and evaluate it greedily.

    uv run python train_reward.py --env 1 --cfg final --seed 0 --steps 150000
    uv run python train_reward.py --env 2 --cfg final --seed 0 --steps 600000 --keep_best --lr 1e-4 --target_update 5000 --tag stable
    uv run python train_reward.py --env 3 --cfg final --features d3 --seed 0 --steps 300000

--keep_best: during training, evaluate every --every steps on a SELECTION set (different episodes from validation)
and keep the network with the highest success; the final evaluation (500 validation episodes) uses that network.
Selecting on other episodes keeps the final number unbiased. The last network is scored too ("final_last" in the json).
DQN extensions (dqn_variants.py): --double, --dueling, --tau, --lr_end, --mask, --n_steps, --init / --expl_init, --features d4_rel.
Writes results/reward_rl/env{E}_{cfg}{_tag}_s{seed}.json (+ .zip model).
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import torch

torch.set_num_threads(1)

from stable_baselines3 import DQN  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

import feature_sets as F  # noqa: E402
from common import RESULTS, VALIDATION_SEED, make_env  # noqa: E402
from evaluate import evaluate, summarize  # noqa: E402
from dqn_variants import DuelingPolicy, VariantDQN, transplant  # noqa: E402
from features import FeatureWrapper, concat, scaled, state_features, team_state  # noqa: E402
from reward_configs import CONFIGS  # noqa: E402

OUT = RESULTS / "reward_rl"
SELECTION_SEED = VALIDATION_SEED + 10_000  # episodes used only to pick the best checkpoint
SCALE = np.array([10, 10, 10, 10, 10, 10, 1, 1, 1, 10, 10, 10, 10, 10, 10], np.float32)
PHI = F.concat(F.walls("LB"), F.rays, F.can_pick, F.can_drop, F.held, F.objects_raw)  # unified 15 (round 3)


def unified15(obs):
    return PHI(obs) / SCALE


REL = ["o1dx", "o1dy", "o2dx", "o2dy", "o3dx", "o3dy"]


def objects_rel(obs):
    """Object positions relative to the agent (an experiment, not part of D4)."""
    return np.asarray(obs[2:8], dtype=float) - np.tile(np.asarray(obs[0:2], dtype=float), 3)


def names_for(name, env_id):
    """Feature names of a feature set, to find the flag columns and to match inputs between envs."""
    if name == "d4_rel" and env_id == 3:
        return team_state(3)[1][:9] + REL
    if name == "d4":
        return team_state(env_id)[1]
    if name in ("d3", "d3_can_drop", "d4_rel"):
        return state_features(has_object=env_id >= 2, objects=env_id == 3, can_drop_flag=name != "d3")[1]
    raise ValueError(f"no feature names for {name}")


def features_for(name, env_id):
    """(phi, dim). d3: x, y, 4 rays, can_pick, + has_object (envs 2-3), + object positions (env 3). d3_can_drop adds can_drop. d4 = team state (= d3_can_drop)."""
    if name == "unified15":
        return unified15, 15
    if name in ("d4", "d4_rel"):
        f, names = team_state(env_id)
        if name == "d4_rel" and env_id == 3:
            f, names = concat(state_features(has_object=True, can_drop_flag=True)[0], objects_rel), names[:9] + REL
        return scaled(f, names), len(names)
    f, names = state_features(has_object=env_id >= 2, objects=env_id == 3, can_drop_flag=name == "d3_can_drop")
    return scaled(f, names), len(names)


phi = unified15


def policy_of(model):
    def pol(obs):
        a, _ = model.predict(phi(obs)[None], deterministic=True)
        return int(a[0])
    return pol


class Curve(BaseCallback):
    """Learning curve on the selection set; with keep_best, stores the best network's weights."""

    def __init__(self, env_id, every, n_eval, keep_best):
        super().__init__()
        self.env_id, self.every, self.n_eval, self.keep_best = env_id, every, n_eval, keep_best
        self.rows, self.best, self.best_t, self.best_state = [], -1.0, None, None

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            s = summarize(evaluate(policy_of(self.model), self.env_id, self.n_eval, seed=SELECTION_SEED))
            self.rows.append({"t": self.num_timesteps, **{k: s[k] for k in ("success", "crash", "failed_drop", "timeout", "mean_extra")}})
            mark = ""
            if self.keep_best and s["success"] > self.best:
                self.best, self.best_t = s["success"], self.num_timesteps
                self.best_state = copy.deepcopy(self.model.policy.state_dict())
                mark = "  <- best"
            print(f"  t={self.num_timesteps:7d} success {s['success']:5.1f}% crash {s['crash']:5.1f}% "
                  f"drop {s['failed_drop']:5.1f}% timeout {s['timeout']:5.1f}%{mark}", flush=True)
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=int, required=True)
    p.add_argument("--cfg", required=True, help="reward name in reward_configs.py ('final' = recompensa.py)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--max_steps", type=int, default=200, help="episode limit during training")
    p.add_argument("--every", type=int, default=0, help="evaluate every N steps (default: steps/10)")
    p.add_argument("--n_eval", type=int, default=200, help="episodes per checkpoint evaluation")
    p.add_argument("--keep_best", action="store_true", help="final evaluation with the best checkpoint, not the last")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--target_update", type=int, default=1_000)
    p.add_argument("--expl_frac", type=float, default=0.3, help="fraction of training with decaying epsilon")
    p.add_argument("--buffer", type=int, default=100_000, help="replay size; 1 with --batch 1 --train_freq 1 = no replay")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--train_freq", type=int, default=4)
    p.add_argument("--net", default="128,128", help="hidden layers, e.g. 256,256")
    p.add_argument("--tag", default="", help="suffix for the output files, e.g. 'stable'")
    p.add_argument("--features", default="unified15", choices=("unified15", "d3", "d3_can_drop", "d4", "d4_rel"))
    p.add_argument("--double", action="store_true", help="Double DQN target")
    p.add_argument("--dueling", action="store_true", help="dueling head v + A - mean A")
    p.add_argument("--tau", type=float, default=1.0, help="soft target update (use with --target_update 1)")
    p.add_argument("--lr_end", type=float, default=None, help="linear learning-rate decay from --lr to this")
    p.add_argument("--mask", action="store_true", help="PICK only if can_pick, DROP only if can_drop")
    p.add_argument("--n_steps", type=int, default=1, help="n-step returns")
    p.add_argument("--init", default=None, help="start from this run's network, e.g. env1_final_d4_kb_s0")
    p.add_argument("--expl_init", type=float, default=1.0, help="initial epsilon")
    a = p.parse_args()

    global phi
    phi, dim = features_for(a.features, a.env)
    rew = CONFIGS[a.env][a.cfg]
    env = FeatureWrapper(make_env(a.env, recompensa=rew, max_steps=a.max_steps), phi, dim)
    env.reset(seed=1000 + a.seed)
    lr = a.lr if a.lr_end is None else (lambda left: a.lr_end + (a.lr - a.lr_end) * left)
    mask_cols = None
    if a.mask:
        names = names_for(a.features, a.env)
        mask_cols = (names.index("can_pick"), names.index("can_drop") if "can_drop" in names else None)
    model = VariantDQN(DuelingPolicy if a.dueling else "MlpPolicy", env, double=a.double,
                       mask_cols=mask_cols,
                       learning_rate=lr,
                       tau=a.tau,
                       n_steps=a.n_steps,
                       exploration_initial_eps=a.expl_init,
                       buffer_size=a.buffer, learning_starts=2_000, batch_size=a.batch, gamma=0.99, train_freq=a.train_freq,
                       gradient_steps=1, target_update_interval=a.target_update, exploration_fraction=a.expl_frac,
                       exploration_final_eps=0.05, max_grad_norm=10, policy_kwargs={"net_arch": [int(n) for n in a.net.split(",")]},
                       seed=a.seed, verbose=0, device="cpu")
    if a.init:
        src_args = json.load(open(OUT / f"{a.init}.json"))["args"]
        src = DQN.load(str(OUT / a.init) + ".zip", device="cpu")
        transplant(src, names_for(src_args["features"], src_args["env"]), model, names_for(a.features, a.env))
    every = a.every or max(a.steps // 10, 1)
    cb = Curve(a.env, every, a.n_eval, a.keep_best)
    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=cb)
    dt = time.time() - t0
    final_last = summarize(evaluate(policy_of(model), a.env, 500))
    if a.keep_best and cb.best_state is not None:
        model.policy.load_state_dict(cb.best_state)
        print(f"  using best checkpoint: t={cb.best_t} ({cb.best:.1f}% on the selection set)", flush=True)

    final = summarize(evaluate(policy_of(model), a.env, 500))
    OUT.mkdir(parents=True, exist_ok=True)
    name = a.cfg + ("" if a.features == "unified15" else f"_{a.features}") + (f"_{a.tag}" if a.tag else "")
    tag = f"env{a.env}_{name}_s{a.seed}"
    json.dump({"env": a.env, "cfg": name, "seed": a.seed, "steps": a.steps, "seconds": dt, "args": vars(a),
               "best_t": cb.best_t, "curve": cb.rows, "final": final, "final_last": final_last},
              open(OUT / f"{tag}.json", "w"), indent=1, default=float)
    model.save(str(OUT / tag) + ".zip")
    print(f"{tag}: {dt:.0f}s  last {final_last['success']:.1f}%  final(500 val): success {final['success']:.1f}% "
          f"crash {final['crash']:.1f}% "
          f"drop {final['failed_drop']:.1f}% timeout {final['timeout']:.1f}% extra {final['mean_extra']:.2f}", flush=True)


if __name__ == "__main__":
    main()
