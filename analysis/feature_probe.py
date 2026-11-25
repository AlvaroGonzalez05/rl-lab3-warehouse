"""Reward-free test of a state representation: can a fixed network, fed only these features,
represent the optimal policy and cost-to-go? If it can't, no reward or RL algorithm will fix it.

Target: exact optimal action set and cost-to-go (optimal_maps.py). Train on some lattices (or object
layouts in env 3), test on unseen ones, then run the learned argmax policy in the real env (evaluate.py).
An "upper bound" test: imitation with perfect labels is easier than RL.

    MPLBACKEND=Agg uv run python feature_probe.py [--envs 1 2 3] [--seeds 3]
"""

from __future__ import annotations

import argparse
import os
from multiprocessing import get_context

import numpy as np

from common import RESULTS, VALIDATION_SEED, W, episodes
from optimal_maps import INF, S, action_costs, cost_to_go

OUT = RESULTS / "feature_probe"
SIZES = {1: (24, 6), 2: (24, 6), 3: (600, 150)}  # train / test lattices (env 3: object layouts)
PER_LAYOUT = 150  # env 3: nodes sampled per layer and layout
HIDDEN, EPOCHS, LR, BATCH = 128, 60, 1e-3, 256


def _obs(x, y, objects, held):
    o = np.zeros(11)
    o[0:2] = x, y
    for k, ob in enumerate(objects):
        o[2 + 2 * k: 4 + 2 * k] = (x, y) if held == k else ob
    o[8] = held is not None
    return o


def build_dataset(env_id, n_layouts, seed):
    rng = np.random.default_rng(seed)
    layouts = (episodes(3, n_layouts, seed=10_000 + seed) if env_id == 3 else [None] * n_layouts)
    obs, mask, ctg_v = [], [], []
    for lay in layouts:
        objects = lay.objects if lay else W.FIXED_OBJECTS
        ox, oy = rng.uniform(0, S, 2)
        X, Y, free, pick, zone, ctg = cost_to_go(env_id, ox, oy, objects)
        nodes = np.argwhere(free)
        for l in range(len(ctg)):
            sel = nodes if env_id != 3 else nodes[rng.choice(len(nodes), PER_LAYOUT, replace=False)]
            for i, j in sel:
                c = action_costs(env_id, free, pick, zone, ctg, l, i, j)
                if c.min() >= INF:
                    continue
                held = int(rng.integers(3)) if l else None
                obs.append(_obs(X[i, j], Y[i, j], objects, held))
                mask.append(c == c.min())
                ctg_v.append(ctg[l][i, j])
    return np.array(obs), np.array(mask), np.array(ctg_v, float)


def datasets(env_id):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"data_env{env_id}.npz"
    if not f.exists():
        ntr, nte = SIZES[env_id]
        tr, te = build_dataset(env_id, ntr, seed=0), build_dataset(env_id, nte, seed=1)
        np.savez_compressed(f, **{f"tr{k}": a for k, a in enumerate(tr)}, **{f"te{k}": a for k, a in enumerate(te)})
    d = np.load(f)
    return (d["tr0"], d["tr1"], d["tr2"]), (d["te0"], d["te1"], d["te2"])


ARCHS = {  # name -> (hidden widths, activation)
    "mlp": ((HIDDEN, HIDDEN), "relu"),
    "linear": ((), None),
    "small": ((64, 64), "relu"),
    "wide": ((256, 256), "relu"),
    "deep_tanh": ((256, 256, 256), "tanh"),
}


def fit(env_id, name, seed, arch="mlp", frac=1.0, epochs=EPOCHS):
    """Train the probe network on one feature set. Returns (policy, info)."""
    import torch
    from torch import nn

    from feature_sets import candidates

    torch.set_num_threads(1)
    phi, origin = candidates(env_id)[name]
    (otr, mtr, ctr), (ote, mte, cte) = datasets(env_id)
    if frac < 1.0:  # low-data regime: a random fraction of the training states
        keep = np.random.default_rng(seed).choice(len(otr), int(frac * len(otr)), replace=False)
        otr, mtr, ctr = otr[keep], mtr[keep], ctr[keep]
    Ftr = np.array([phi(o) for o in otr], np.float32)
    Fte = np.array([phi(o) for o in ote], np.float32)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    n_act = mtr.shape[1]

    torch.manual_seed(seed)
    d = Ftr.shape[1]
    widths, act = ARCHS[arch]
    layers, w_in = [], d
    for w in widths:
        layers += [nn.Linear(w_in, w), nn.ReLU() if act == "relu" else nn.Tanh()]
        w_in = w
    net = nn.Sequential(*layers, nn.Linear(w_in, n_act + 1)) if widths else nn.Linear(d, n_act + 1)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    X = torch.tensor((Ftr - mu) / sd)
    T = torch.tensor(mtr / mtr.sum(1, keepdims=True), dtype=torch.float32)
    V = torch.tensor(ctr / 30.0, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=g).split(BATCH):
            out = net(X[idx])
            loss = (-(T[idx] * torch.log_softmax(out[:, :n_act], 1)).sum(1).mean()
                    + 0.5 * ((out[:, n_act] - V[idx]) ** 2).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        out = net(torch.tensor((Fte - mu) / sd)).numpy()

    def policy(obs):
        with torch.no_grad():
            z = torch.tensor(((phi(obs) - mu) / sd).astype(np.float32))
            return int(net(z)[:n_act].argmax())

    info = {"env": env_id, "features": name, "origin": origin, "arch": arch, "seed": seed, "dim": d,
            "frac": frac, "n_train": len(otr), "epochs": epochs,
            "test_action_acc": mte[np.arange(len(mte)), out[:, :n_act].argmax(1)].mean() * 100,
            "test_ctg_mae": np.abs(out[:, n_act] * 30 - cte).mean()}
    return policy, info


def run(task, eval_seed=VALIDATION_SEED):
    from evaluate import evaluate, summarize

    env_id, name, arch, seed, *rest = task
    frac, epochs = rest or (1.0, EPOCHS)
    policy, info = fit(env_id, name, seed, arch, frac, epochs)
    s = summarize(evaluate(policy, env_id, n=300, seed=eval_seed))
    return {**info, "eval_seed": eval_seed, "success": s["success"], "crash": s["crash"],
            "failed_drop": s["failed_drop"], "timeout": s["timeout"], "extra": s["mean_extra"]}


def main():
    import pandas as pd

    from feature_sets import candidates

    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--arch", nargs="+", default=["mlp", "linear"])
    p.add_argument("--only", nargs="+", help="exact feature-set names to run (default: all)")
    p.add_argument("--tag", default="probe", help="prefix of the output files")
    p.add_argument("--frac", type=float, nargs="+", default=[1.0], help="fractions of the training data")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    a = p.parse_args()
    for e in a.envs:
        datasets(e)
    tasks = [(e, n, ar, s, fr, a.epochs) for e in a.envs for n in candidates(e) if not a.only or n in a.only
             for ar in a.arch for s in range(a.seeds) for fr in a.frac]
    with get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{a.tag}_runs.csv", index=False)
    summ = (df.groupby(["env", "arch", "frac", "features", "origin", "dim"], sort=False)
              [["test_action_acc", "test_ctg_mae", "success", "crash", "failed_drop", "timeout", "extra"]]
              .agg(["mean", "std"]).round(2))
    summ.to_csv(OUT / f"{a.tag}_summary.csv")
    with open(OUT / f"{a.tag}_summary.txt", "w") as f:
        for (e, ar, fr), g in df.groupby(["env", "arch", "frac"], sort=False):
            m = g.groupby("features", sort=False)[["dim", "test_action_acc", "test_ctg_mae", "success", "crash", "timeout", "extra"]].mean()
            sd = g.groupby("features", sort=False)["success"].std()
            m.insert(4, "success_sd", sd)
            f.write(f"\n=== env {e} · {ar} · {a.seeds} seeds · {fr:g} of the training data ===\n{m.round(2).to_string()}\n")
    print(open(OUT / f"{a.tag}_summary.txt").read())


if __name__ == "__main__":
    main()
