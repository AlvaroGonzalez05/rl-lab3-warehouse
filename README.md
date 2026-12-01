# RL Lab 3 · Session 2 · Warehouse operation

Final project of Reinforcement Learning (Comillas ICAI, MUIINT 2026/27): train one agent that picks up an object (env 1) and
delivers it to the zone (envs 2 and 3; env 3 moves the objects every episode). The rules and what the presentation grades
are in `P3_project_guide_2627.pdf`, and the task is in `P3S2_RL_MUIINT_2627.pdf`.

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
| `docs/state_representation.md` | current state representation (D4 = D3 + can_drop): definition, ray math, evidence, legality concern |
| `docs/improvement_plan.md` | what to try next, in order, per env (directions for the team, not decisions) |
| `NOTEBOOK.md` | the lab notebook the guide requires: env facts, tools, **design decisions**, experiment log. Everyone logs here. |

## Tools (`cd analysis`)
```bash
uv run python probe_env.py                              # verified env facts → results/probe_env.txt
uv run python evaluate.py                               # harness self-test: oracle 100 %, random baseline
uv run python reward_check.py --env 2 --fn recompensa_2 # does max return ⇔ succeed fast without crashing?
MPLBACKEND=Agg uv run python feature_probe.py           # reward-free test of the feature sets (~10 min, 10 cores)
uv run python plot_feature_probe.py                     # → results/feature_probe/probe_outcomes.png
```
- `oracle.py`: exact minimum steps per episode (BFS); `evaluate.py`: success / crash / failed drop / timeout and steps over the optimum.
- `feature_sets.py`: every representation we tested (experiment record); `feature_probe.py` scores each by imitating the exact optimal policy (`optimal_maps.py`), no reward needed.
- `geodesic.py`: shortest-path distance fields around the shelves (used by the distance features).
- `features.py`: **the current state (D4)**. `make_team_env(env_id, recompensa=...)` gives a wrapped env for any agent (own or SB3); `team_state(env_id)` returns (phi, names); `state_features(...)` builds any other combination. `video.py`: GIF/MP4 for the presentation.
- Seeds: validation 2627 for decisions, test 500001 only for the final numbers.

## Working rules
- Rules from the guide: solve envs in order 1 → 2 → 3, one set of weights per env (no ensembles), engineered features (no image input).
- Team decision D1: no tile coding; the same approach in all three envs.
- Every experiment, including failed ones, goes in `NOTEBOOK.md` §4 with date, env, what and result.
