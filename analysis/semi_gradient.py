"""Semi-gradient Sarsa and Q-learning from Lab 3 session 1 (P3 sarsa.py / q_learning.py), with q̂ an MLP instead of tile coding.

Same episode loop and update as the lab: one transition at a time, no replay buffer, no target network,
    w <- w + alpha [R + gamma q̂(S', A' or argmax) - q̂(S, A)] grad q̂(S, A)      (terminated: target R; truncated: bootstrap)
done as plain SGD on 0.5 delta^2 with the target detached. Epsilon: P3's schedule (eps0 -> 0 by 70% of training), here
over environment steps. State D4, reward recompensa.py ('final'), 128x128 net and step budget as the DQN runs (train_reward.py).

    uv run python semi_gradient.py --env 1 --alg sarsa --alpha 1e-3 --seed 0 --steps 150000
Writes results/semi_gradient/env{E}_{alg}_a{alpha}_s{seed}.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)

from common import RESULTS, VALIDATION_SEED, make_env  # noqa: E402
from evaluate import evaluate, summarize  # noqa: E402
from features import FeatureWrapper, scaled, team_state  # noqa: E402
from reward_configs import CONFIGS  # noqa: E402

OUT = RESULTS / "semi_gradient"
SELECTION_SEED = VALIDATION_SEED + 10_000


def epsilon_greedy(q, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(len(q)))
    return int(rng.choice(np.flatnonzero(q == q.max())))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=int, required=True)
    p.add_argument("--alg", choices=("sarsa", "q_learning"), required=True)
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=150_000)
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--eps0", type=float, default=0.1)
    p.add_argument("--eps_end", type=float, default=0.7, help="fraction of training where epsilon reaches 0")
    p.add_argument("--net", default="128,128")
    p.add_argument("--n_eval", type=int, default=200)
    p.add_argument("--tag", default="")
    a = p.parse_args()

    f, names = team_state(a.env)
    phi = scaled(f, names)
    env = FeatureWrapper(make_env(a.env, recompensa=CONFIGS[a.env]["final"], max_steps=a.max_steps), phi, len(names))
    n_act = env.action_space.n
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    sizes = [len(names), *[int(n) for n in a.net.split(",")]]
    layers = [m for i, o in zip(sizes, sizes[1:]) for m in (nn.Linear(i, o), nn.ReLU())]
    qnet = nn.Sequential(*layers, nn.Linear(sizes[-1], n_act))
    opt = torch.optim.SGD(qnet.parameters(), lr=a.alpha)

    def q(s):
        with torch.no_grad():
            return qnet(torch.as_tensor(s)).numpy()

    def greedy(obs):
        return int(np.argmax(q(np.asarray(phi(obs), np.float32))))

    def update(s, act, target):
        loss = 0.5 * (target - qnet(torch.as_tensor(s))[act]) ** 2
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(qnet.parameters(), 10)  # same clip as the DQN runs
        opt.step()

    def eps(t):
        return max(0.0, a.eps0 * (1 - t / (a.eps_end * a.steps)))

    every, curve, t, episodes = a.steps // 10, [], 0, 0
    t0 = time.time()
    s, _ = env.reset(seed=1000 + a.seed)
    while t < a.steps:
        act = epsilon_greedy(q(s), eps(t), rng)
        while True:
            s2, r, term, trunc, _ = env.step(act)
            t += 1
            q2 = q(s2)
            if a.alg == "sarsa":
                act2 = epsilon_greedy(q2, eps(t), rng)
                target = r if term else r + 0.99 * q2[act2]
            else:
                target = r if term else r + 0.99 * q2.max()
                act2 = epsilon_greedy(q2, eps(t), rng)
            update(s, act, float(target))
            if t % every == 0:
                st = summarize(evaluate(greedy, a.env, a.n_eval, seed=SELECTION_SEED))
                curve.append({"t": t, **{k: st[k] for k in ("success", "crash", "failed_drop", "timeout", "mean_extra")}})
                print(f"  t={t:7d} success {st['success']:5.1f}% crash {st['crash']:5.1f}% "
                      f"drop {st['failed_drop']:5.1f}% timeout {st['timeout']:5.1f}%", flush=True)
            if term or trunc or t >= a.steps:
                break
            s, act = s2, act2
        episodes += 1
        s, _ = env.reset()
    dt = time.time() - t0
    if not all(torch.isfinite(p_).all() for p_ in qnet.parameters()):
        final = {"success": 0.0, "crash": np.nan, "failed_drop": np.nan, "timeout": np.nan, "mean_extra": np.nan, "diverged": True}
    else:
        final = summarize(evaluate(greedy, a.env, 500))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"env{a.env}_{a.alg}_a{a.alpha:g}{'_' + a.tag if a.tag else ''}_s{a.seed}"
    json.dump({"env": a.env, "alg": a.alg, "alpha": a.alpha, "seed": a.seed, "steps": a.steps, "episodes": episodes,
               "seconds": dt, "args": vars(a), "curve": curve, "final": final},
              open(OUT / f"{tag}.json", "w"), indent=1, default=float)
    print(f"{tag}: {dt:.0f}s {episodes} episodes  final(500 val): success {final['success']:.1f}% crash {final['crash']:.1f}% "
          f"drop {final['failed_drop']:.1f}% timeout {final['timeout']:.1f}% extra {final['mean_extra']:.2f}", flush=True)


if __name__ == "__main__":
    main()
