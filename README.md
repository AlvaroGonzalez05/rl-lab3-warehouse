<div align="center">

# Warehouse robot: pick and deliver with DQN

**One agent learns to find an object in a warehouse, pick it up and carry it to the delivery zone without hitting a shelf.**

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Gymnasium](https://img.shields.io/badge/gymnasium-env-0081A5)
![Stable-Baselines3](https://img.shields.io/badge/stable--baselines3-DQN-8A2BE2)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9)

| Env 1 · pick | Env 2 · pick and deliver | Env 3 · objects move every episode |
|:---:|:---:|:---:|
| <img src="docs/media/env1.gif" width="260"> | <img src="docs/media/env2.gif" width="260"> | <img src="docs/media/env3.gif" width="260"> |
| **100.0 %** success | **100.0 %** success | **99.2 %** success |

Final project of *Reinforcement Learning* (Comillas ICAI, MUIINT 2026/27), group G3: Ana Paula, Esperanza and Álvaro.

</div>

## Results

500 greedy episodes per env on a test seed that was never used for any decision.

| env | task | success | crashes | drops outside the zone | mean length | optimal length |
|---|---|---:|---:|---:|---:|---:|
| 1 | reach and pick up an object | 100.0 % | 0 | n/a | 13.2 | 12.6 |
| 2 | pick up and deliver, fixed objects | 100.0 % | 0 | 0 | 38.0 | 37.5 |
| 3 | pick up and deliver, objects placed at random | 99.2 % | 0 | 0 | 37.9 | 35.4 |

The optimal length comes from an exact breadth-first search over the 0.25 m lattice (`analysis/oracle.py`), and successful episodes take less than one step more than the shortest path on average (0.63 / 0.45 / 0.33). The four env-3 failures are timeouts.

![Training curves of the final agents](analysis/results/presentation/curves.png)

## How it works

**The world.** A 10 × 10 m warehouse with three shelves and a delivery zone at the top. The agent is a disc that moves 0.25 m per step and can pick an object within 0.8 m. A random walk never delivers in envs 2 and 3, so the problem is mostly one of exploration.

**Reward.** Potential-based shaping on the geodesic distance (the shortest path around the shelves): first to the nearest object, then, once the agent holds one, to the zone. On top of it, −1 per step, +100 for the pick (env 1) or the delivery (envs 2 and 3), and −100 for a crash or a drop outside the zone. Shaping of this form can't change which policy is optimal, and `analysis/reward_check.py` confirms that no detour, loop or early crash beats the optimal path. The code is in [`session2_warehouse/recompensa.py`](session2_warehouse/recompensa.py).

**State.** Position (x, y), four distance rays to the nearest obstacle, and a `can_pick` flag (would a pick work right now?). Envs 2 and 3 add `can_drop` and whether the agent holds an object, and env 3 adds the object positions. We chose these features before running any RL, by training a network to imitate the exact optimal policy from each candidate feature set (`analysis/feature_probe.py`).

**Algorithm.** DQN from Stable-Baselines3 with a 2-layer MLP. On the same network, semi-gradient Sarsa and Q-learning (the earlier labs' updates, without replay or a target network) lose in every env, and the gap grows with the task. Removing replay or the target network one at a time shows that replay with large minibatches matters most.

**Per-env tuning.** We tested Double DQN, a dueling head, slower and soft target updates, n-step returns, learning-rate decay, action masking, transfer between envs, bigger networks and longer training, one at a time and then in combination. What survived:

| env | final agent | steps |
|---|---|---:|
| 1 | 3-step returns | 150k |
| 2 | learning rate decaying 5e-4 → 5e-5 | 300k |
| 3 | 256 × 256 network, 500k replay buffer, learning-rate decay | 1.5M |

Failed ideas are logged too. Every experiment is in [`NOTEBOOK.md`](NOTEBOOK.md), every change is a [`CHANGELOG.md`](CHANGELOG.md) entry, and [`docs/frontier.md`](docs/frontier.md) traces how each env's best model came to be.

## Try it

```bash
git clone https://github.com/AlvaroGonzalez05/rl-lab3-warehouse.git
cd rl-lab3-warehouse
uv sync
cd analysis
uv run python final_agents.py check     # the three saved agents on the test seed: 100.0 / 100.0 / 99.2
uv run python final_agents.py video 3   # record MP4s → results/videos/
```

To walk through the whole project, open [`lab_notebook.ipynb`](lab_notebook.ipynb) with the project's `.venv`. It covers the env, the reward, the state, why DQN, every option we tried, and a live evaluation of the final agents. Running it takes about a minute.

## What's in the repo

| path | what |
|---|---|
| [`lab_notebook.ipynb`](lab_notebook.ipynb) | the whole project in order, executed, with every table, figure and video |
| [`agents/`](agents) | the three final agents (SB3 weights + training config) |
| [`analysis/`](analysis) | every tool: oracle, evaluation, reward checker, features, DQN variants, training, plots, videos |
| [`deliverables/`](deliverables) | what we handed in: lab notebook (PDF and .ipynb), presentation, agents, videos, and the exact prompts we gave the AI assistant |
| [`NOTEBOOK.md`](NOTEBOOK.md) | the working lab notebook: env facts, design decisions, experiment log |

The design (reward, state, algorithm, training plan) is the team's. The code was written with an AI coding assistant, and every prompt we gave it is quoted in [`deliverables/PROMPTS.md`](deliverables/PROMPTS.md). The environment, `session2_warehouse/env.py`, comes from the course lecturers and is unchanged.

# Reference

The task is in the course handout (`P3S2_RL_MUIINT_2627.pdf`) and the rules in the project guide (`P3_project_guide_2627.pdf`). Both belong to the lecturers, so they are not in this repository; the docs cite them by name.

## Setup
Install [uv](https://docs.astral.sh/uv/), then from the repo root:
```bash
uv sync                      # creates .venv with Python 3.12 + numpy, gymnasium, torch, stable-baselines3, ...
cd session2_warehouse && uv run python env.py     # should end with "El entorno funciona."
```
Add a dependency with `uv add <pkg>` and commit `pyproject.toml` + `uv.lock` together. Don't `pip install` by hand.
VS Code / Jupyter: pick `.venv/bin/python` (Windows: `.venv\Scripts\python.exe`).

## Layout
| path | what |
|---|---|
| `session2_warehouse/env.py` | `WarehouseEnv` from the lecturers. **Do not modify.** |
| `session2_warehouse/recompensa.py` | our reward functions (one per env, same signature) |
| `analysis/` | measuring tools, run from inside `analysis/` (see below) |
| `docs/state_representation.md` | current state representation (x, y, rays, can_pick, can_drop): definition, ray math, evidence, legality concern |
| `docs/frontier.md` | frontier lineage per env: every model tried, why, evidence, figures (generated by `analysis/frontier.py`) |
| `CHANGELOG.md` | one entry per commit: what changed, why, and what the numbers said |
| `docs/improvement_plan.md` | the DQN improvements we planned per env (all run; results in NOTEBOOK §3.3 and `docs/frontier.md`) |
| `agents/` | the final agent of each env, no masking (`env{1,2,3}.zip` + training config `.json`); load with `analysis/final_agents.py` |
| `docs/presentation_script.md` | the 8-minute presentation: slides, spoken text, timing, and answers for the individual questions |
| `docs/RL_Lab3_G3_Lab_Notebook.docx` | the Word source of the lab notebook; the PDF exported from it is in `deliverables/` |
| `deliverables/` | **what we hand in**: lab notebook (PDF and executed .ipynb), presentation, `recompensa.py`, the three agents, videos, the prompts given to the AI assistant (`PROMPTS.md`) |
| `lab_notebook.ipynb` | **the hand-in notebook**: the whole project in order (env, reward, state, algorithm, DQN options, final agents, test evaluation, videos, conclusions). Runs in about a minute with the project `.venv`; reads `analysis/results/` and runs the saved agents live |
| `NOTEBOOK.md` | the working lab notebook the guide requires: env facts, tools, **design decisions**, experiment log. Everyone logs here. |

## Tools (`cd analysis`)
```bash
uv run python probe_env.py                              # verified env facts → results/probe_env.txt
uv run python evaluate.py                               # harness self-test: oracle 100 %, random baseline
uv run python reward_check.py --env 2 --fn recompensa_2 # does max return ⇔ succeed fast without crashing?
MPLBACKEND=Agg uv run python feature_probe.py           # reward-free test of the feature sets (~10 min, 10 cores)
uv run python plot_feature_probe.py                     # → results/feature_probe/probe_outcomes.png
./run_variants.sh jobs/16_no_mask.txt                   # DQN runs in parallel (train_reward.py) → results/reward_rl/
uv run python summarize_variants.py                     # → results/reward_rl/variants_summary.txt
uv run python frontier.py                               # → docs/frontier.md + figures
uv run python test_eval.py nomask                       # test seed → results/test/test_seed_nomask.txt
uv run python final_agents.py check                     # the saved agents on the test seed (100.0 / 100.0 / 99.2)
uv run python final_agents.py video 3                   # → results/videos/agent_env{E}.mp4
MPLBACKEND=Agg uv run python presentation.py            # → results/presentation/{metrics.txt, curves.png}
```
- `oracle.py`: exact minimum steps per episode (BFS); `evaluate.py`: success / crash / failed drop / timeout and steps over the optimum.
- `feature_sets.py`: every representation we tested (experiment record); `feature_probe.py` scores each by imitating the exact optimal policy (`optimal_maps.py`), no reward needed.
- `geodesic.py`: shortest-path distance fields around the shelves (used by the distance features).
- `features.py`: **the current state**. `make_team_env(env_id, recompensa=...)` gives a wrapped env for any agent (own or SB3); `team_state(env_id)` returns (phi, names); `state_features(...)` builds any other combination. `video.py`: GIF/MP4 for the presentation.
- `train_reward.py`: trains one DQN run (reward config, features, variant flags); `dqn_variants.py`: Double DQN, masking, dueling, n-step on top of SB3 `DQN`.
- `timeout_diagnosis.py`: classifies every greedy failure (crash, stuck no-op, loops); `frontier.py`: the lineage in `docs/frontier.md`.
- `final_agents.py`: `load(env_id)` gives the greedy policy of the saved agent. Videos of the final agents are in `analysis/results/videos/` (tracked).
- Seeds: validation 2627 for decisions, test 500001 only for the final numbers.

## Working rules
- Rules from the guide: solve envs in order 1 → 2 → 3, one set of weights per env (no ensembles), engineered features (no image input).
- Team decision: no tile coding; the same approach in all three envs.
- Every experiment, including failed ones, goes in `NOTEBOOK.md` §4 with date, env, what and result.
