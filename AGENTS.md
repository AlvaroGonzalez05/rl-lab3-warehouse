# Agent instructions: RL Lab 3 · Session 2 (warehouse)

Read `README.md` (setup, layout, tools) and `NOTEBOOK.md` (verified env facts §1, design decisions §3, experiment log §4) first.

## Who owns what
- The **design is the team's**: reward functions, state features, algorithm choice and training plan. The agent writes code, runs
  experiments and asks questions. It gives directions, trade-offs and counter-examples (e.g. `analysis/reward_check.py` output), but never hands
  over a ready design or fills `recompensa.py` on its own. When a team member proposes an idea, implement it faithfully, test it, and report what breaks.
- The work is credited to the whole team, never to one person, and decisions are described in words, not with codes (no D1/P4-style labels). Log failed experiments too.

## Hard rules
- Never modify `session2_warehouse/env.py`. `max_steps`, `recompensa` and `render_mode` are constructor arguments.
- Solve in order env 1 → 2 → 3. One set of weights per env (no ensembles). No image input. No tile coding (team decision).
- Use `uv run` / `uv add`; never `pip install` into a system Python. Python 3.12 (`.python-version`).
- Scripts in `analysis/` run from inside that folder (flat imports, `common.py` puts `session2_warehouse/` on the path).
- Decisions use the validation seed (2627). The test seed (500001) is only for the final numbers.
- Batch runs and plots: `MPLBACKEND=Agg`. Don't open render windows in experiments.

## Current state representation
- Final state (2026-12-01): x, y, 4 rays, can_pick, can_drop, from `analysis/features.py` (`team_state(env_id)`, `make_team_env`);
  + has_object (envs 2–3), + object positions (env 3). Corners are under debate. Details: `docs/state_representation.md`. Don't change it without a team decision.

## Final agents
- Final agents (2026-12-01), no action masking: `agents/env{1,2,3}.zip` + `.json`, loaded with `analysis/final_agents.py` (`load(env_id)`): env 1 n-step 3, env 2 lr decay,
  env 3 1.5M steps + 500k buffer + 256×256 + lr decay. Test seed 100.0 / 100.0 / 99.2 (NOTEBOOK §3.3.3–3.3.5). Every change is a commit with a `CHANGELOG.md` entry.

## Env traps (details in NOTEBOOK §1)
- On `choque`, `nueva_obs` keeps the **old** position. Read crashes from `evento`.
- `sin_efecto` actions never end an episode, and truncation is at 20 000 steps. Set `max_steps` for training.
- The zone fits the agent's centre only for y 9.0–9.8. After a pick, the held object's coordinates jump to the agent's. Env 1 has 5 actions.

## Style
- Code: simple, minimal comments (only on tricky points). The handout code is in Spanish, and our notes are in English.
- Verify claims by running code. Record numbers in `NOTEBOOK.md` with the script that produced them.
