# Lab 3 · Session 2 · Warehouse operation: lab notebook

Handout: `P3S2_RL_MUIINT_2627.pdf` (4 pp.). Project guide: `P3_project_guide_2627.pdf` (2 pp.). Code: `session2_warehouse/`.
Hand-in version: `lab_notebook.ipynb` (the same story, curated and runnable, with the tables recomputed from `analysis/results/`). This file stays the full working log.
Tools (Claude's, outside the handout code): `analysis/`. Setup: see `README.md` (`uv sync`). Every number here comes from a script named next to it, run with `uv run python <script>` from `analysis/`.

**How this notebook is split.** §1–2 are facts and measuring tools. They contain no design choices.
§3 is the design: the reward, the features, the algorithm and the training plan. **The ideas in §3 are Álvaro's.** Claude writes the code
and asks questions, but doesn't propose the solution. §4 is the experiment log, including failures, as the guide requires.

---

## 0 · What is asked, and what is graded

- **Task.** Train one agent per environment, solved in order 1 → 2 → 3 (mandatory). Env 1: reach and pick up an object in the fewest steps.
  Env 2 and env 3: deliver an object to the zone in the fewest steps. Env 3 randomises the objects every episode, so the agent must generalise.
- **Rules (guide §1).**
  - Feature engineering is required, and *tile coding alone is not enough*. The env image can't be the input (that's deep RL).
  - **No ensembles.** One set of weights solves each environment (no "reach" net plus a separate "deliver" net).
  - The same algorithm is allowed in every env. Hyperparameters, training length and reward will likely differ.
  - Ready-made agents (stable-baselines3) are allowed. **Non-linear approximation is recommended.** Eligibility traces and experience replay
    "will be viewed favourably". Policy gradient is not required.
- **Presentation (guide §2).** Last lab session, 15 min per group: **8 min hard limit**, then *individual* questions to each member.
  Contents: intro (very short) · S1 results (optional) · methodology for S2 · MDP and hyperparameters · training results (metrics, plots)
  · evaluation results (metrics **and videos**) · conclusions (results, difficulties, improvements).
  Suggested metrics: mean reward, mean episode length, % successes, % collisions.
  Slot choice: the S1 arrivals-ranking winner picks first, then the steps-ranking winner.
- **Notebook (guide §3).** Everything done in the two work sessions: designs, experiments (*including those that didn't work*), results.
  It's handed in on presentation day and read only if something looks odd.

## 1 · Environment facts (verified 2026-11-20, `analysis/probe_env.py` → `analysis/results/probe_env.txt`)

`env.py` is not to be modified. `env.py` md5 `08bf6c0d…`, `recompensa.py` md5 `d3fb4199…` (as received).

**Geometry and dynamics**
- The arena, shelves and agent are the same as in S1 (shelves = S1's walls: 0.2 × 5 m at x = 1.9, 4.9, 7.9, y 1–6). Step 0.25 m, radius 0.2 m.
- The collision test is **inclusive** (`x <= r`, `sx − r <= x`). Example: centre at x = 1.7 touches shelf 1, and `reset(options={"posicion": (1.7, 3)})` raises.
- Free area for the agent's centre: 82.4 m² of 100.
- Delivery zone (2.5, 9)–(7.5, 10), but the centre can only be in **x 2.5–7.5, y 9.0–9.8** (4 m², not 5), because the top wall is at 10 − r.
- Pick reach is 0.8 m from the centre. Each fixed object is pickable from **both sides** of its shelf (0.54 m² per side, 1.07 m² in total),
  over y ± 0.73. In env 3 objects sit at y 1.5–5.5 on the shelf, at x = sx + 0.05 or sx + 0.15 (two values only).
  An object at y ≈ 5.5 is also pickable **from above** the shelf end (centre at y ≥ 6.2, distance ≤ 0.8). The same holds from below for y ≈ 1.5.
- With two objects in range, `_pick` takes the lowest index.

**What one step looks like** (the reward gets `obs, accion, nueva_obs, evento`)
| situation | event | `nueva_obs[0:2]` | flags `[8, 9, 10]` | ends? |
|---|---|---|---|---|
| move into a wall or shelf | `choque` | **unchanged** (stays put) | `[·, 1, 0]` | terminated |
| move | `movimiento` | new position | — | no |
| pick in range, empty-handed | `recogida` | same | `[1, 0, 0]` | env 1 yes, env 2/3 no |
| pick out of range, or already holding | `sin_efecto` | same | — | no |
| drop, holding, centre in zone | `entrega` | same | `[0, 0, 1]` | terminated |
| drop, holding, outside zone | `entrega_fallida` | same | `[0, 0, 0]` | terminated |
| drop, empty-handed | `sin_efecto` | same | — | no |
| action 5 in env 1 | `ValueError` | | | |

- ⚠ **This differs from S1.** There, on a collision, `nueva_pos` was where the agent *tried* to go. Here `nueva_obs` keeps the old position, and the crash shows up in `evento`/`obs[9]`.
- ⚠ When the agent picks something up, that object's coordinates in `nueva_obs` **jump** to the agent's position (up to 0.8 m). Anything computed
  from object coordinates sees that jump.
- ⚠ `obs[9]` and `obs[10]` are only ever 1 in a terminal observation. The agent never chooses an action from a state where they're 1.
- ⚠ No-effect actions (`sin_efecto`) don't end the episode. A policy can stand still forever, until truncation at **20 000** steps.
  `max_steps` is a constructor argument, so you can shorten it for training without touching `env.py`.
- Reproducibility: `step()` never uses `np_random`. A seed in the first `reset` fixes the whole sequence of starts (and objects in env 3),
  whatever the policy does. `analysis/common.episodes(env_id, n, seed)` relies on this.
- Is the observation Markov? Env 1 and env 2 have fixed objects, so (x, y, has_object) is the whole state. Env 3 is Markov too, since the object positions are in `obs[2:8]`.
  Which object is held is implicit: the one whose coordinates equal the agent's.

**Scale of the problem** (2000 validation episodes, seed 2627, exact BFS optimum on the 0.25 m lattice)
| env | optimal steps mean · median · p95 · max · min | random policy, 200 episodes |
|---|---|---|
| 1 | 12.3 · 11 · 26 · 32 · 1 (3.9% start in range) | 9% pick, 91% crash, 79 steps on average |
| 2 | 37.3 · 37 · 51 · 59 · 21 | **0 deliveries**, 6% failed drops, 94% crash |
| 3 | 35.2 · 35 · 50 · 69 · 15 | **0 deliveries**, 10% failed drops, 90% crash |

- Object used by the optimal env-2 path: object 1 38%, object 2 9%, object 3 53%. Which object is best depends on the start.
- Raw env speed is ≈ 267k steps/s, so time goes to the learner, not to the env.

## 2 · Tools (written by Claude, design-neutral; `analysis/`)

| file | what it does | checked |
|---|---|---|
| `common.py` | path to the handout code, `make_env`, reproducible `episodes(env, n, seed)`, `start_episode` (restores the exact objects in env 3) | — |
| `oracle.py` | `optimal_steps(env, ep)`: BFS over (lattice position, holding), using the env's own `is_collision`, `can_pick` and `in_delivery` | its plans replayed in the real env: 900/900 successes |
| `evaluate.py` | `evaluate(policy, env, n, seed)`: greedy, 300-step cap. Outcome success / crash / failed_drop / timeout, steps, **extra over the optimum**, return | oracle policy 100%, 0 extra in all 3 envs |
| `reward_check.py` | replays reference behaviours through *your* reward: optimal, +2 detour, idle, oscillate, crash now or late, pick then drop outside, pick then loop, loop in the zone. Flags any that earn ≥ the optimal path | mechanics tested with constant rewards only |
| `features.py` | `FeatureWrapper(env, phi, dim)` (a gymnasium wrapper: works with your own agents and with SB3), `raw_scaled` | SB3 DQN runs 2000 steps through it (pipeline smoke test with raw inputs, not a design) |
| `optimal_maps.py` | exact cost-to-go and optimal action set for every node of a 0.25 m lattice (Dijkstra over (position, holding)) | equals `oracle.py` on 450/450 episodes (envs 1–3) |
| `feature_sets.py` | the candidate representations of §3.2 (Álvaro's wall-distance family, plus Claude's labelled counter-proposals) | `rays` vs real env crash step: 0/12 000 mismatches |
| `feature_probe.py` | reward-free representation test (§3.2): imitate the optimal policy with a fixed MLP, score on unseen states and in real rollouts | — |
| `geodesic.py` | geodesic distance fields (0.05 m grid, 4- or 8-connected, scipy Dijkstra) to the pick discs (incl. every env-3 object position) and the zone; cached in `results/geodesic/` | geo4 → steps exact in 89–90% vs BFS, mean error 0.1 step |
| `trust_check.py` | flags vs margins vs none across 4 network shapes, validation + fresh seed 31415, failures classified by mechanism | reproduces earlier probe runs bit for bit (`fit` refactor) |
| `video.py` | `record(policy, env, ep, "x.gif" / "x.mp4")` for the presentation (ffmpeg present) | MP4 of an oracle run |
| `timeout_diagnosis.py` | classifies every greedy failure of saved DQN models: stuck on a no-op PICK/DROP, 2-cell loop, longer loop, holding or not, Q gap at stuck states | — |
| `test_eval.py` | the frontier runs of each env on the test seed (500001, 500 episodes per network); names one network per env, picked on validation only | — |
| `presentation.py` | the presentation's numbers and figure: test-seed metrics of the final agents (success, crash, length, return) and the training curves of their configs | — |
| `final_agents.py` | saves the proposed agents to `agents/`, loads them (`load(env_id)` → greedy policy), checks them on the test seed, records MP4s | saved copies reproduce the test numbers exactly |

- The oracle **uses the map**, so it's a measuring stick. Whether map knowledge goes into a reward or a feature is a §3 decision.
  In S1, PBRS geodesic did exactly that, and the methodological question was noted then.
- Splits: validation `VALIDATION_SEED = 2627` for decisions, test `TEST_SEED = 500001` only for final numbers (same discipline as S1 §10).

## 3 · Design (Álvaro's decisions; Claude only codes and questions them)

Status: D1 decided; state representation **D4** (= D3 + can_drop) decided (below, and `docs/state_representation.md`). Each block lists the questions the handout or guide forces, and what a good answer must justify.

**Decision D1 (Álvaro, 2026-11-20): no tile coding, and one approach for all three environments.**
We know tile coding would most likely work for env 1, but we use the same approach for the whole lab, envs 1–3.
Consequence: the value function is approximated non-linearly from engineered features (the guide recommends this and says tile coding alone isn't enough for the new envs).
Why one approach for all three (to write in our own words for the presentation): ⏳

### 3.1 Reward, one per environment (`recompensa.py`: `recompensa_1/2/3`, same signature)
- Criterion (from `recompensa.py`'s docstring): maximising the return ⇔ succeed, without crashing, in the fewest steps. Check every design with
  `uv run python reward_check.py --env N --fn recompensa_N`.
- Questions to answer:
  - Env 1 is S1's task with a different goal region. What carries over from the S1 reward comparison (course workspace `LAB_LOG.md` § Practice 3: sparse vs step cost vs PBRS) and what doesn't?
  - Env 2 has two stages and two irreversible endings (a failed drop and a crash). How do they rank against each other, and against a slow success?
  - A random policy delivers **0/200**. What does that mean for how often a sparse signal is ever seen during early training?
  - The checker includes "pick, then loop" and "loop inside the zone". What kind of reward would those rows catch?
  - If you shape: what is the shaping a function *of*, does it stay valid when `has_object` flips, and do you accept using the map?
  - Env 3: does the env-2 reward still describe the task when the objects move, or does it secretly assume fixed objects?

**Proposal P4 (Esperanza, 2026-11-26): reward from the geodesic distance to the nearest object's pick disc (0.8 m), alpha = has_object.**
- Env 1: R = −100 − (1−α)(d_obj(s) − d_obj(s')), R(goal) = 1000. Env 2/3: R = −1000(1−α) − (1−α) d_obj + α(1000 − d_goal), R(goal) = −50 + 100(1−α). Magnitudes indicative.
- Implemented literally and as variants that keep its terms (`analysis/reward_variants.py`, run `run_reward_variants.py`, 200 val. episodes, γ = 0.99, log `results/reward_variants.txt`).

| variant | env 1 | env 2 | env 3 |
|---|---|---|---|
| literal (crash/failed drop not priced) | crash at once ≥ optimal in 34% | pick-then-loop 100%, loop in zone 100%, crash before delivering 100% | same as env 2 |
| env 1, sign fixed, crash −1000 / −3000 | 12% / none | | |
| env 2 absolute penalty, holding branch negative | | crash at once 97%, drop outside 66% | 93% / 52% |
| same with crash, failed drop −5000 | | none | none |
| **PBRS form**: Φ = −k[(1−α)(C + d_obj) + α d_goal], C = 48 steps, Φ(terminal) = 0, step −1, goal +100, crash/failed drop −100 | none (α ≡ 0) | none | none |
| PBRS, C = 0 · Φ(terminal) = Φ(observed) · γ = 1 difference · object-specific C (d_via) · k = 5 · no step cost | none in every case | | |

- Findings: (1) env-1 sign rewards moving away; (2) 0.25 m of shaping vs −100 per step is ~0.25% of the signal; (3) with a big step cost and no crash penalty, crashing is optimal; (4) env-2 holding branch is positive (+~1000/step) → never deliver; (5) any absolute per-step penalty makes ending early (crash, failed drop) attractive; (6) the difference (PBRS) form of the same terms passes every check and the stage offset C becomes a pick bonus ≈ C − d_goal.
- Nearest object (geodesic) ≠ object of the optimal path in 14.0% (env 2) / 14.5% (env 3) of starts.
- The checker only tests paths built on the optimal one: it can't judge how good the guidance is. That needs RL.
- **RL test (2026-11-27)**: SB3 DQN (chosen by Claude to test rewards; algorithm still open in §3.3), unified 15 features, [128,128], lr 5e-4, 150k steps (env 1) / 250k (env 2), final greedy policy on 500 val. episodes (`train_reward.py`, `sweep.sh`, `summarize_reward_rl.py` → `results/reward_rl/summary.txt`).
  - Env 1: literal 0% success / 100% crash. PBRS k=1 unscaled 94.8 ± 4.3% (crash 4.9%). **Scaling the whole reward ×0.1 matters**: DQN's Huber loss clips TD errors at ±1, so with ±100 rewards crash −100 and −200 gave bit-identical training. ×0.1: k=0 83.8 ± 15.4% (+3.9 extra steps), k=1 95.7 ± 1.9%, **k=3 97.9 ± 2.9%** (0% crash, +0.3 steps), no step cost 79.9 ± 16.1%, γ=1 difference 91.5 ± 8.1%. ×0.01: 50–60%.
  - Env 2 (incomplete, sweep stopped): C=48, k=1, ×0.1: 87.9 ± 0.9% (2 seeds, 0% crash, curve still rising). k=0: 0% (1 seed). Other variants and env 3 not trained.
  - 3 seeds, untuned DQN: differences of 2–3 points (k=3 vs k=1) are not conclusive. Scale/k conclusions are DQN-specific.
- **In `recompensa.py`**: R = 0.1·[base + 0.99·Φ(s') − Φ(s)], Φ(terminal)=0; env 1 Φ = −3·d_obj; env 2/3 Φ = −[(1−α)(48 + d_obj) + α·d_goal]; base −1 step, +100 pick (env 1)/delivery, −100 crash / failed drop. `reward_check` passes in envs 1–3. Env 3 computes exact object fields per episode (cached).

### 3.2 State representation (features)
- Questions:
  - S1 used only (x, y). Which of the 11 components does each env actually need, and which are constant or useless (§1)?
  - Env 1 and env 2 have fixed objects. Is (x, y, has_object) already enough there? If env 1 is to validate the env-3 method (D1), should env 1 already use env 3's features?
  - Env 3: with absolute coordinates, what has to be learned separately for every object placement? What representation would make
    "go to the object" look the same in every episode?
  - Which object should the agent go for, and does the representation let it compare them?
  - Input scaling for the network. How does `has_object` enter: as one more input, or by changing what the other inputs mean?

**Proposal P1 (Álvaro, 2026-11-25): describe the agent by its distances to the walls.** Each state = its distances to the 4 perimeter walls.
Variants: subsets (any 3, any 2, 1 wall) and expansions (2 walls + the delivery zone). Goal: a representation that replaces tile coding and is the same in all three envs (D1).

*Claude's challenge before testing.* d_L = x, d_R = 10 − x, d_B = y, d_T = 10 − y. So the 4 walls are an **affine transform of (x, y)**: no new information,
and d_L + d_R = 10 is redundant. Any one vertical + one horizontal wall is (x, y) up to a sign and a shift. A parallel pair or one wall throws away an axis, so it can't be unique.
The delivery zone is fixed, so (dx, dy) to it is affine in (x, y) again, and in env 1 the goal is the objects, not the zone.
An MLP's first layer absorbs any affine map (and inputs are standardised), so prediction: every orthogonal set ≈ (x, y), and parallel or single-wall sets fail.
Counter-proposal for discussion (Claude's, **not adopted**): `rays` = free distance to the nearest obstacle up, down, left and right, **shelves included**.
That is not affine in (x, y): it's what "relative to the walls" adds once the inner walls (shelves) count.

*How it's tested (`analysis/feature_probe.py`, reward-free and algorithm-free).* For each feature set, a fixed network (MLP 2×128 ReLU, Adam 1e-3, 60 epochs; or linear)
learns the **exact optimal action set + cost-to-go** (`optimal_maps.py`). It trains on 24 random lattices (env 3: 600 object layouts) and is tested on 6 unseen ones (150 layouts).
Then its argmax policy runs on 300 validation episodes in the real env. 3 seeds. It's an imitation upper bound: if a representation fails here, a reward or an RL algorithm won't rescue it.
If it passes, RL may still struggle (it has no labels). Output `analysis/results/feature_probe/` (`probe_summary.txt`, `probe_runs.csv`, `probe_outcomes.png`).

*Results 2026-11-25* (MLP, rollout success % mean ± sd over 3 seeds · test action accuracy):
| set | env 1 | env 2 | env 3 |
|---|---|---|---|
| (x, y) baseline | 80.3 ± 3.5 · 98.4 | 79.3 ± 1.8 · 99.3 | 0.1 · 95.8 |
| 4 walls | 80.3 ± 3.0 · 98.3 | 81.2 ± 5.3 · 99.3 | 0 |
| any 3 walls (range of the 4) | 78.9–82.1 | 81.0–83.8 | 0 |
| 2 orthogonal walls (range of the 4) | 79.6–81.8 | 79.3–85.4 | 0–0.1 |
| 2 parallel walls (LR / BT) | **0** (100% crash) | 0 | 0 |
| 1 wall (any) | **0** | 0 | 0 |
| 2 walls + zone (dx, dy) / distance | 81.2 / 79.6 | 81.4 / 85.3 | 0 |
| rays only (counter-proposal) | 40.7 (0 crashes, 59% loops) | 19.8 | 0 |
| 4 walls + rays (counter-proposal) | **94.0 ± 2.3** · 99.6, 0 crashes | **88.6 ± 1.8** · 99.7, 0.4% crashes | 0 |
| 4 walls + objects raw (env 3 only) | | | 81.3 ± 1.2 · 99.1 |
| 4 walls + rays + objects raw | | | 83.7 ± 7.4 · 99.5 |
| raw obs[0:9] | | | 82.6 ± 1.6 · 99.1 |
| *linear*, every set | 0 | 0 | 0 |

Follow-up (Álvaro, 2026-11-25): **(x, y) + rays** instead of 4 walls + rays. Same probe, 3 seeds (`results/feature_probe/probe_xy_rays.csv`), success % per seed:
| env | (x, y) + rays | 4 walls + rays |
|---|---|---|
| 1 | **94.8 ± 3.7** (92.3 / 99.0 / 93.0), 0 crashes | 94.0 ± 2.3 (92.3 / 96.7 / 93.0) |
| 2 | **88.6 ± 2.0** (88.3 / 86.7 / 90.7), 0.1% crashes | 88.6 ± 1.8 (87.3 / 87.7 / 90.7) |
| 3 (+ held + objects raw) | 80.9 ± 2.9 | 83.7 ± 7.4 (one seed at 91.7) |
Identical within seed noise, as expected: the 4 walls are an affine copy of (x, y). So (x, y) + rays gives the same result with 2 fewer inputs.

**Decision D2 (Álvaro, 2026-11-25, provisional): (x, y) + rays** (+ `has_object` in envs 2–3) is the base representation for now. It may be extended for env 3 (objects); keep exploring.

**Proposal P2 (Álvaro, 2026-11-25): mix (x, y), rays, `can_pick` and distances to the obstacles' corners, "in any capacity", and iterate.**
Definitions (`feature_sets.py`): `can_pick` = 1 if PICK would succeed now (holding nothing and an object within 0.8 m of the centre).
`corners` = Euclidean distance to the 12 shelf corners (3 shelves × 4). Checked against the env **from the float32 observation** (the env decides in float64):
`can_pick` 0 mismatches in 43 671 real pick attempts near objects (envs 1–3), rays 0/80 000.
Same probe as P1, MLP only, **5 seeds** (seed sd was 2–4 points). Runs are deterministic per seed, so baselines repeat exactly across rounds.

*Round 1 (Álvaro's combinations)*: rollout success % · failure mix (`results/feature_probe/round1_*`)
| set | env 1 | env 2 | env 3 (+ held + raw objects) |
|---|---|---|---|
| xy + rays (D2) | 93.9 · 6.1 loops | 89.5 · 6.0 failed drop, 4.2 loops | 82.4 · 6.8 failed drop, 9.9 loops |
| xy + can_pick | 89.4 · 10.6 crash | 88.5 · 9.6 crash | |
| xy + corners | 85.0 | 87.4 | |
| corners only | 85.3 | 84.9 | |
| rays + corners | 92.2 | 89.5 | |
| **xy + rays + can_pick** | **100.0 (all 5 seeds)** | **94.6** · 4.9 failed drop, 0 loops | **92.0** · 6.6 failed drop, 0.4 loops |
| xy + rays + corners | 90.9 | 89.6 | 83.9 |
| xy + rays + can_pick + corners | 99.9 | 93.0 | 89.7 |
- `can_pick` removes the loops: they were the agent hesitating at the edge of the 0.8 m pick reach.
- The 12 corner distances are just another way to encode position: corners only ≈ (x, y) (85 vs 80–85 %), and adding them to the best set changes nothing (within noise, slightly worse).
- What's left in envs 2–3 is mostly **failed drops**: the same all-or-nothing boundary, now for the zone.

*Round 2 (Claude's iteration on P2)*: `can_drop` = 1 if DROP would deliver now (holding and centre in the zone). It mirrors Álvaro's `can_pick`, and checks 0/40 000 vs real drops.
Plus a compact corner variant, `nearest corner` = (dx, dy) to the nearest shelf corner.
| set | env 1 | env 2 | env 3 (+ held + raw objects) |
|---|---|---|---|
| xy + rays + can_pick | 100.0 | 94.6 ± 3.5 | 92.0 ± 4.4 |
| + nearest corner | 100.0 | 96.7 ± 2.2 (within noise) | |
| **+ can_drop** | n/a (no drop) | **99.6 ± 0.2**, 0 failed drops | **98.7 ± 0.7**, 0 failed drops |

*Round 3 (D1 check)*: one **unified 15-input representation** for all three envs: (x, y) + rays (4) + can_pick + can_drop + has_object + raw objects (6).
In envs 1–2, the object inputs are constant and can_drop / has_object partly so. Result: **env 1 100.0 (5/5 seeds), env 2 99.3 ± 0.4, env 3 98.7 ± 0.7**. The extra inputs don't hurt envs 1–2.
Figure: `results/feature_probe/rounds_progression.png`.

*Caveats to defend in the questions:*
- This is imitation with perfect labels. It says what the representation *allows*, not what RL will learn without labels.
- `can_pick` / `can_drop` use the env's own `can_pick` / `in_delivery` and constants on the observation. They encode the exact success condition of the action, which is a lot of task knowledge built in. Legal (no image, no internals), but the team should be ready to justify it.
- The objects still enter as raw absolute coordinates. Remaining env 3 failures: 0.8% crash, 0.5% loops.

**Proposal P3 (Álvaro, 2026-11-25): distances to the targets, geodesic and Euclidean, "and different distance calculations".**
Implemented (`feature_sets.distances`, `geodesic.py`): 4 numbers per metric = distance to each object and to the zone (held object → 0).
- Point metrics to the object's centre and to the nearest reachable point of the zone (x 2.5–7.5, y 9–9.8): **Euclidean, Manhattan (L1), Chebyshev (L∞)**.
- Geodesic = shortest path for the centre around the shelves to the pick disc or the zone, on a 0.05 m grid, no corner cutting:
  **geo4** (axis moves only, like the agent) and **geo8** (with diagonals ≈ Euclidean path around shelves). Env 3: one field per allowed object position (2 x × 81 y per shelf).
- Validated against the BFS optimum of the pick task: geo4 → steps = ⌈geo4/0.25⌉ + 1 is exact in 90% (env 1) / 89% (env-3 layouts), mean error 0.11 / 0.12 steps, corr 0.999.
  geo8 under-counts by 1.2–1.4 steps (the agent can't move diagonally). geo8 ≤ geo4 and ≥ Euclidean-to-disc: 0 violations in 13 497 checks.
- Challenge before testing: **geo4 to the nearest pick disc is almost the optimal cost-to-go of env 1** (the S1 "PBRS geodesic" idea as a feature). It hands the agent much of the solution.

*Round 4 (full data, 5 seeds; `round4_distances_*`)*: rollout success %
| set | env 1 | env 2 | env 3 |
|---|---|---|---|
| unified (15), reference | 100.0 | 99.3 | 98.7 |
| xy + rays + flags + held + **distances instead of raw objects** (13), any metric | 100.0 | 99.3–99.6 | **73.1–74.2** (25–27% loops) |
| **unified + distances** (19), any metric | 100.0 | 99.3–99.4 | 98.3–98.8 |
- At full data everything is at the ceiling in envs 1–2. Value-prediction error barely moves (env 1: 0.44 → 0.38–0.44 steps), because the target's floor is ≈ ±0.4 steps:
  the optimal step count from a continuous (x, y) depends on where the 0.25 m lattice falls.
- Env 3: a distance has **no direction**. Without the object coordinates, the agent knows how far but not which way, and loops. That holds for every metric, geodesic included.

*Round 5 (low-data regime as a proxy for sample efficiency; 1% / 5% of the training states, same 60 epochs, 5 seeds; `round5_lowdata_*`, figure `round5_lowdata.png`)*: success % at 1% · 5%
| set | env 1 | env 2 | env 3 |
|---|---|---|---|
| unified (15) | 35.8 · 73.6 | 21.3 · 79.6 | 35.0 · 78.1 |
| + Euclidean | 67.9 · 80.6 | 30.3 · 78.2 | 40.0 · 82.7 |
| + Manhattan | **69.0** · 81.9 | 35.9 · 80.2 | 38.5 · 80.1 |
| + Chebyshev | 63.9 · 80.2 | 30.1 · 73.2 | 40.7 · 82.5 |
| + geo4 | 65.8 · **82.1** | **37.0** · 78.0 | 40.5 · 81.7 |
| + geo8 | 56.6 · 79.7 | 33.1 · 75.1 | 40.3 · 80.5 |
Seed sd is 3–16 points, so only the env-1 1% gap (unified 36 vs any distance 57–69) is clearly beyond noise.

*What the numbers say (facts; the conclusions are the team's):*
1. Distances help only when data is scarce (clearly in env 1, weakly in envs 2–3). With enough data, the network computes them itself from (x, y) + objects.
2. **The metric hardly matters.** Geodesic gives no clear advantage over Manhattan or Euclidean in this probe, even though geo4 ≈ the exact cost-to-go. The rays + flags already carry the local obstacle information.
3. Distances can't **replace** the object coordinates in env 3 (no direction → ~73%).
4. Limit of the probe: imitation with labels. Where geodesic information could matter more is RL (exploration, reward shaping), which this can't measure.
   Using geo4 as a feature or in the reward also means the agent uses a map-derived optimal-cost estimate: see NOTEBOOK §5 (ask the lecturer).

**Trust check (Álvaro's doubt, 2026-11-25): are `can_pick`/`can_drop` real feature engineering, or are we tuning the probe MLP?** (`trust_check.py`, figure `trust_check.png`)
Four checks that could prove the doubt right:
1. *How much do the flags give away?* On the probe's test states: **can_pick = 1 ⇔ PICK is optimal (100% both ways), and can_drop = 1 ⇔ DROP is optimal (100% both ways)**, in every env.
   The action's precondition equals its optimality here, because a pick or drop always moves the task forward and waiting never helps.
   They cover only 2–4% of states. They say nothing about the moves (the other 96–98% of decisions). In envs 2–3 a move is often *also* optimal when can_pick = 1 (82%), so they don't force the pick either.
2. *Does the gain depend on the network?* 4 networks: small 2×64 ReLU (60 epochs), the probe's 2×128 ReLU (60), wide 2×256 ReLU (200), deep 3×256 tanh (120). 3 seeds each.
3. *Does it depend on the episodes we selected on?* Every net is scored on the validation seed and on a **fresh seed (31415) never used for any decision**.
4. *Is the mechanism what we think?* Every failure is classified: crash, drop outside, stuck repeating a no-effect pick/drop, or looping while moving.
   Plus a middle ground (Claude): **signed margins**, i.e. (distance to nearest object − 0.8) and signed distance to the zone edge (≤ 0 ⇔ the action works; sign checked 0/70 000 vs the flags).

Fresh-seed success %, mean of 3 seeds (range over the 4 networks):
| env | none (xy + rays) | margins | flags |
|---|---|---|---|
| 1 | 94.1–95.3 | 96.4–97.1 | **99.8–100.0** |
| 2 | 85.0–94.1 | 87.2–94.6 | **98.0–99.6** |
| 3 (+ held + raw objects) | 83.1–88.7 | 84.4–90.4 | **97.0–98.8** |
Validation vs fresh seed: within ~1–4 points for every cell (e.g. env 3 flags/mlp 98.2 → 98.8). There's no sign we over-selected on the validation episodes.
Failure mechanism without flags (fresh seed): **stuck repeating a no-effect pick/drop 3–7%** (just outside the reach or the zone) and **drops just outside the zone 1–7%**. With flags, **both are 0** in every network. What remains is 0.4–1.6% crashes and ≤ 2.3% loops.

*Verdict (facts):*
- Not an artefact of one network: the gain is the same in all 4 shapes (ReLU/tanh, 64–256 wide, 2–3 layers, 60–200 epochs) and on unseen starts. Only "wide" narrows it (env 2 none 94.1 vs flags 98.0), the same "more capacity learns the boundary" effect as with the rays.
- The mechanism is exactly the all-or-nothing boundaries. A deterministic greedy policy that picks a no-effect action never changes state, so it's stuck forever. That's a property of greedy evaluation, and it will hit RL agents too.
- Margins (same information, one continuous input) help only ~1–3 points: making the *boundary itself* an input is what works, not making it easier to compute.
- The doubt is right on one point: the flags are the **strongest kind of feature engineering**, because they state the exact condition (and here the optimality) of the two non-move actions.
  They add no information (a deterministic function of obs + the handout's published 0.8 m and zone rules, like the rays), and they read no env internals. But they remove the hardest part of learning *when* to pick or drop.
  In RL terms they are **affordance** features ("what can I do here?"; Khetarpal et al., ICML 2020).
- Still unproven: RL. The real test is an RL ablation **with vs without flags** under the same reward, once the reward exists.

Bigger-network check (2×256, 200 epochs, 2 seeds, envs 1–2): (x, y) rises to 91.7–97.3%. 4 walls + rays reaches 92.3–98.3%, with 0–0.3% crashes vs 1.3–3%.

*What the numbers say (facts; the conclusions for the presentation are the team's):*
1. The challenge holds: all sets with one vertical and one horizontal wall are **statistically identical to (x, y)** (differences < 1 seed sd). Adding redundant walls or the zone changes nothing.
2. Parallel pairs and single walls are **not unique**: 0% in every env. Linear readouts fail with every set, so a non-linear approximator is required (consistent with D1).
3. Rays alone keep the agent from crashing but alias states (same rays in different places), so it loops. Walls + rays was the only set that beat (x, y) at this network size.
   With a bigger network (x, y) catches up, so the rays mainly make the problem **easier to learn** (and safer), not more informative.
4. **Env 3: anything that doesn't see the objects is ~0%** (it learns the average layout and loops). Raw object coordinates bring it to ~82%. How the objects enter (raw, relative, nearest...) is the open §3.2 question.
5. ~99% per-state accuracy still means ~80–95% episode success: errors compound over 12–40 steps, and one wrong action next to a shelf is a crash.

**Decision D3 (Álvaro, 2026-11-25): the state is (x, y, ray_up, ray_down, ray_left, ray_right, can_pick)**, "the simplest, most elegant solution".
Code: `analysis/features.py` (`state_features()`, `make_state_env()`). The ray math, the evidence and the legality concern are written up in `docs/state_representation.md`.
- Required on top in later envs (the state isn't complete without them): `has_object` (envs 2–3) and the object positions (env 3).
- Kept documented **for debate**, not adopted: `can_drop`, the 12 shelf-corner distances (and the P3 distances).
- Check (2026-11-25, 5 seeds, `results/feature_probe/d3_no_held_*`): env 2, D3 + has_object **94.6 ± 3.5%** vs D3 without has_object **13.1 ± 2.9%** (86.5% timeouts). has_object is required.
- Open: the flags' legality (trust check above) is settled only by an RL ablation with vs without flags under the same reward.
- **RL check, P4 reward × D3 (2026-12-01, Álvaro asked to retrain P4 with D3)**: same DQN as the P4 sweep (`train_reward.py --cfg final --features …`, defaults, 150k steps env 1 / 300k envs 2–3),
  seeds 0–2, final greedy policy on 500 validation episodes (`results/reward_rl/summary.txt`). The 15-input baseline was completed to 3 seeds.

  | env | unified 15 (Esperanza's runs) | D3 (+ has_object, + objects in env 3) | D3 + can_drop |
  |---|---|---|---|
  | 1 | 98.5 ± 0.9 (98 / 100 / 98) | 98.5 ± 1.5 (100 / 96 / 99) | — (no drop action) |
  | 2 | 86.7 ± 4.6 (90 / 80 / 90) | **2.3 ± 3.3** (0 / 0 / 7), 97% timeouts | 83.9 ± 17.4 (95 / 59 / 98) |
  | 3 | 63.5 ± 1.9 (63 / 61 / 66) | **0.1** (0 / 0 / 0), 96% timeouts | 68.6 ± 4.0 (65 / 74 / 66) |

  - Without `can_drop`, RL never delivers: 0% failed drops, almost all timeouts. A drop outside the zone ends the episode at −100, and without the flag the network doesn't learn where DROP is safe.
    The imitation probe (D3 + has_object 94.6% in env 2, without can_drop) didn't show this: the flag matters for learnability under RL, not for information.
  - With `can_drop`, D3 matches the 15-input set (env 3: it is the same information, x, y = the two wall distances). Env 2 seed 1 at 59% shows the run-to-run spread.
  - Reproducibility: rerunning Esperanza's env 1 seed 0 here gives 96.4% vs her 97.8% (`env1_final_repro_s0`), so DQN runs are not bit-identical across machines/trainer versions; ±2 points is noise.
  - **For the team**: this is evidence on the open can_drop debate, not a decision.

**Decision D4 (Álvaro, 2026-12-01): add `can_drop` to D3 in envs 2–3.** Code: `features.team_state(env_id)`, `make_team_env`; `train_reward.py --features d4`.

### 3.3 Algorithm and approximator
- Since D1, the approximator is a neural network. What remains open (trade-offs only, the choice is yours):
  | option | for | against |
  |---|---|---|
  | own DQN (torch MLP, replay, target net) | experience replay is explicitly "viewed favourably"; you know every line for the questions | more code and hyperparameters, slower to get working |
  | stable-baselines3 DQN (or sb3-contrib QR-DQN) | quick to a working agent, logging built in, already installed | a black box in the individual questions; you still have to explain replay, target network and ε schedule |
  | own NN-based Sarsa(λ) / Q(λ) (traces, no replay) | eligibility traces are also "viewed favourably" | traces plus non-linear FA is less standard and less stable; few references |
- **Why the D4 agents time out (2026-12-01, Claude; `timeout_diagnosis.py` → `results/timeout_diagnosis.txt`).** The 6 `final_d3_can_drop` (= D4) models of envs 2–3,
  greedy, 500 validation episodes, 300-step cap. Failures are only timeouts (0 crashes, 0 failed drops), and every one of them is one of two kinds:

  | env | success | stuck repeating a no-op PICK/DROP | bouncing between 2 cells (empty / holding) | longer loops |
  |---|---|---|---|---|
  | 2 | 83.9 (94.8 / 59.4 / 97.6) | 9.4 (3.6 / 23.0 / 1.6) | 6.7 (5.8 / 0.9) | 0 |
  | 3 | 68.6 (65.4 / 74.4 / 66.0) | 8.5 (13.8 / 6.2 / 5.6) | 22.9 (13.0 / 9.9) | 0 |

  - Stuck states: mostly PICK or DROP while empty-handed with can_pick = 0 (e.g. env 2 s1: PICK 91×, DROP 24× of 500). In env 3 s0, 48/500 episodes repeat DROP empty-handed
    **with can_pick = 1**, i.e. next to an object where PICK would work.
  - At the stuck states the network ranks the no-op first, only 0.010–0.024 above the second action (mean per seed). Under the P4 reward a no-op costs about one
    step (0.1 after scaling) more than the best move, so the learned action values are wrong by more than that gap. A deterministic greedy policy that picks a no-op never leaves the state.
  - The 2-cell loops are the same problem for moves: the greedy action at A leads to B and at B back to A.
  - The learning curves swing by up to ±40 points between checkpoints (env 2 s1: 97% at 210k → 59% final). Best checkpoint on the selection set: env 2 98 / 97 / 98, env 3 90 / 86 / 86.
    None of these runs used `--keep_best`.
  - Directions for the team (not decisions): `docs/improvement_plan.md`.
- Questions: which one can you defend line by line in the individual questions? Does the same algorithm cover env 1 → 3?
  Does transferring weights from env 1 to env 2 count as one agent (5 vs 6 actions)? (to confirm with the lecturer)
- **Lab algorithms vs DQN (2026-12-01, Álvaro asked to try the Sarsa / Q-learning of the previous labs)**. `semi_gradient.py`: P3's semi-gradient
  Sarsa / Q-learning loop and update (one transition at a time, no replay, no target net; terminated → target R, truncated → bootstrap),
  with q̂ = the same 128×128 MLP as DQN instead of tile coding (D1; choice confirmed by Álvaro), plain SGD, grad clip 10, P3's ε (0.1 → 0 by 70%).
  State D4, reward `final`, same step budget as DQN (150k env 1, 300k envs 2–3), 500 validation episodes.
  α swept on seed 0 (3e-4 … 1e-1): 1e-2 is best everywhere, above it learning collapses. Seeds 0–2 at α = 1e-2:

  | env | DQN (D4 = d3_can_drop runs) | semi-gradient Q-learning | semi-gradient Sarsa |
  |---|---|---|---|
  | 1 | **98.5 ± 1.5** (crash 0) | 93.9 ± 2.7 (90 / 97 / 95), crash 5.0% | 89.5 ± 7.1 (99 / 81 / 89), crash 5.3% |
  | 2 | **83.9 ± 17.4** (crash 0) | 47.7 ± 25.7 (49 / 15 / 78), crash 21% | 15.1 ± 21.4 (0 / 45 / 0) |
  | 3 | **68.6 ± 4.0** | 5.0 ± 7.1 (0 / 15 / 0) | 0.0 |

  - DQN is better in every env, and the gap grows with the task (env 3: 69% vs ≤ 5%). α was picked on seed 0, which favours the lab algorithms, and they still lose.
  - ε from 1.0 (DQN's start) instead of 0.1: env 2 Q-learning 24.8 ± 7.0% (worse), Sarsa / env 3: 0% (seed 0). Exploration isn't the bottleneck.
  - Reading (hypothesis, not tested separately): without replay, consecutive transitions are strongly correlated and each update moves the whole network
    (the "deadly triad": function approximation + bootstrapping + off-policy for Q-learning). Replay and the target network are what DQN adds to the same update.
    A replay-only or target-only ablation would test which of the two matters.
  - Sarsa < Q-learning here, unlike P3: with ε → 0 on a network, the on-policy target chases a noisy policy.
- **Ablation: what makes DQN win (2026-12-01, Álvaro)**. SB3 DQN, D4, reward `final`, defaults otherwise, 3 seeds, 500 validation episodes; one change per row
  (`train_reward.py --features d4 --tag …`: `notarget` = `--target_update 1`; `noreplay` = `--buffer 1 --batch 1 --train_freq 1`; `neither` = both;
  `replay_b1` = buffer 100k but `--batch 1 --train_freq 1`).

  | config | replay buffer | minibatch | target net | env 1 | env 2 | env 3 |
  |---|---|---|---|---|---|---|
  | full DQN | 100k | 128 | every 1000 | **98.5 ± 1.5** | **83.9 ± 17.4** | **68.6 ± 4.1** |
  | no target | 100k | 128 | — | 76.9 ± 26.8 | 77.3 ± 10.9 | 36.0 ± 26.2 |
  | replay, batch 1 | 100k | 1 | every 1000 | 65.8 ± 6.6 | 13.8 ± 19.5 | 0.0 |
  | no replay | — | 1 | every 1000 | 13.9 ± 13.3 | 0.0 | 0.0 |
  | neither | — | 1 | — | 72.3 ± 21.6 | 32.8 ± 23.2 | 2.1 ± 2.9 |
  | lab Q-learning (SGD, MSE, above) | — | 1 | — | 93.9 ± 2.7 | 47.7 ± 25.7 | 5.0 ± 7.1 |

  - **Replay with a large minibatch is the main ingredient**: without it, envs 2–3 fall to 0–33%. Keeping the buffer but sampling 1 transition recovers little
    (65.8 / 13.8 / 0), so most of the gain is the minibatch of 128 decorrelated transitions (averaged gradient), not the buffer alone.
  - **The target network matters more as the task grows**: removing it costs 22 points in env 1, 7 in env 2, 33 in env 3, and makes runs less consistent.
  - Interaction: with batch 1, a target frozen for 1000 steps is worse than no target (env 1: 13.9 vs 72.3). Hypothesis, not tested: noisy single-sample updates
    move the online net far from a stale target. The target net only helps once the updates are averaged.
  - Online, the lab's SGD + MSE beats SB3's Adam + Huber (env 1: 93.9 vs 72.3), so optimizer and loss also matter without replay. Secondary to replay.
  - Caveat: `noreplay` / `replay_b1` also do 4× more gradient steps (train_freq 1 vs 4) on 1 sample each; the comparison is at equal environment steps.

#### 3.3.1 DQN extensions, one at a time (2026-12-01; Álvaro asked for Double DQN first, then every option alone, then combinations per env)
Goal (Álvaro): one agent per environment, each tuned for its own env. What works in env 1 need not work in env 3, so every option is judged per env.
Each option has its own commit and its own entry in `CHANGELOG.md`. The single options were all run on 2026-12-01 and are logged here one at a time.

Protocol: D4 + reward `final`, 128×128, the defaults of `train_reward.py` unless stated, seeds 0–2, 150k steps (env 1) / 300k (envs 2–3), every run with `--keep_best`
(10 checkpoints scored on 200 selection episodes, seed 2627 + 10 000). Both networks are scored on the same 500 validation episodes. The last network is the one at the end of
training, and the best is the checkpoint picked on the selection set. That pick is unbiased, because selection and validation episodes differ.
Runs: `run_variants.sh jobs/NN_*.txt` (parallel) → `summarize_variants.py` → `results/reward_rl/variants_summary.txt`.
Curve columns: takeoff is the fraction of training at the first checkpoint ≥ 50%, and swing is the mean |change| between consecutive checkpoints after takeoff (points).
Failure classes: `timeout_diagnosis.py --runs <run> --out <run>` → `results/timeout_diagnosis_<run>.txt`.
Code (Claude): `dqn_variants.py` subclasses SB3's `DQN` as `VariantDQN`. Each option is a flag in `train_reward.py`. With every option off,
`VariantDQN` gives bit-identical weights to SB3's `DQN` (8k steps, env 2), and rerunning the baseline reproduced the earlier last-network numbers exactly, per seed.

Best-checkpoint success %, mean ± sd over seeds, with the last network's mean in brackets:

| option (one change) | env 1 | env 2 | env 3 |
|---|---|---|---|
| baseline `kb` (plain DQN, keep best) | 98.2 ± 1.7 (last 98.5, 5 seeds) | 98.5 ± 0.8 (last 83.9) | 85.0 ± 4.3 (last 68.6) |
| Double DQN `--double` | 99.9 ± 0.1 (last 96.9) | 93.9 ± 1.8 (last 84.1) | 83.7 ± 2.0 (last 66.3) |
| dueling head `--dueling` | 99.5 ± 0.5 (last 94.5) | 91.9 ± 5.4 (last 76.9) | 82.8 ± 3.3 (last 82.0) |
| target network every 5000 steps | 99.1 ± 1.1 (last 75.1) | 76.9 ± 10.4 (last 38.0) | 78.1 ± 5.9 (last 71.5) |
| soft target, τ = 0.005 `--tau` | 98.8 ± 0.4 (last 90.0) | 98.0 ± 1.3 (last 89.6) | 90.1 ± 2.8 (last 79.0) |
| lr decay 5e-4 → 5e-5 `--lr_end` | 99.4 ± 0.5 (last 99.7) | 99.7 ± 0.4 (last 98.1) | 90.1 ± 5.2 (last 88.5) |
| lr 1e-4, 2× steps | 99.5 ± 0.5 (last 99.6) | 99.0 ± 0.6 (last 94.5) | 83.7 ± 2.6 (last 81.1) |
| action masking `--mask` | 99.0 ± 1.1 (last 98.3) | 98.4 ± 0.6 (last 85.0) | 93.1 ± 1.8 (last 92.4) |
| n-step, n = 3 `--n_steps` | 99.8 ± 0.5 (last 98.8, 5 seeds) | 65.3 ± 46.2 (last 65.5) | 64.7 ± 20.2 (last 63.4) |
| n-step, n = 5 | 99.2 ± 0.2 (last 95.5) | 54.8 ± 32.2 (last 54.3) | 0.0 ± 0.0 (last 0.0) |
| n = 3, ε decay over 10% of training | — | 65.9 ± 46.6 (last 64.5) | 24.6 ± 34.8 (last 24.9) |
| 256×256 net, same steps | 99.4 ± 0.4 (last 95.7) | 93.7 ± 4.9 (last 90.0) | 89.8 ± 3.7 (last 78.1) |
| long: 1.5M steps, 500k buffer, 256×256 | — | — | 94.8 ± 1.7 (last 85.9) |
| transfer from the previous env, ε from 1.0 `--init` | — | 34.8 ± 43.7 (last 33.2) | 83.0 ± 6.8 (last 57.2) |
| transfer, ε from 0.3 `--expl_init` | — | 97.7 ± 1.7 (last 96.7) | 90.3 ± 2.5 (last 88.0) |
| objects relative to the agent (`d4_rel`, not D4) | — | — | 88.3 ± 6.4 (last 75.5) |

Failure classes of the best checkpoints in envs 2–3 (`timeout_diagnosis.py`, 500 validation episodes, mean over seeds, % of episodes):

| env · option | success | stuck on a no-op | 2-cell loop | longer loop | crash |
|---|---|---|---|---|---|
| 2 · baseline | 98.5 | 1.1 | 0.3 | 0.0 | 0.0 |
| 2 · Double DQN | 93.9 | 3.3 | 2.7 | 0.0 | 0.0 |
| 2 · dueling head | 91.9 | 5.3 | 2.9 | 0.0 | 0.0 |
| 2 · target network every 5000 steps | 76.9 | 8.0 | 14.7 | 0.0 | 0.4 |
| 2 · soft target, τ = 0.005 | 98.0 | 1.5 | 0.5 | 0.0 | 0.0 |
| 2 · lr decay 5e-4 → 5e-5 | 99.7 | 0.2 | 0.1 | 0.0 | 0.0 |
| 2 · lr 1e-4, 2× steps | 99.0 | 0.2 | 0.8 | 0.0 | 0.0 |
| 2 · action masking | 98.4 | 0.0 | 1.6 | 0.0 | 0.0 |
| 2 · n-step, n = 3 | 65.3 | 16.8 | 17.7 | 0.0 | 0.1 |
| 2 · n-step, n = 5 | 54.8 | 23.3 | 14.4 | 0.0 | 7.5 |
| 2 · n = 3, ε decay over 10% of training | 65.9 | 27.9 | 6.3 | 0.0 | 0.0 |
| 2 · 256×256 net, same steps | 93.7 | 2.1 | 4.2 | 0.0 | 0.0 |
| 2 · transfer from the previous env, ε from 1.0 | 34.8 | 35.0 | 28.2 | 1.5 | 0.5 |
| 2 · transfer, ε from 0.3 | 97.7 | 0.6 | 1.7 | 0.0 | 0.0 |
| 3 · baseline | 85.0 | 2.4 | 12.5 | 0.0 | 0.1 |
| 3 · Double DQN | 83.7 | 5.7 | 10.4 | 0.1 | 0.2 |
| 3 · dueling head | 82.8 | 7.1 | 9.8 | 0.3 | 0.0 |
| 3 · target network every 5000 steps | 78.1 | 6.6 | 14.5 | 0.0 | 0.8 |
| 3 · soft target, τ = 0.005 | 90.1 | 1.7 | 7.7 | 0.0 | 0.4 |
| 3 · lr decay 5e-4 → 5e-5 | 90.1 | 3.3 | 6.1 | 0.1 | 0.5 |
| 3 · lr 1e-4, 2× steps | 83.7 | 6.5 | 7.3 | 0.0 | 2.5 |
| 3 · action masking | 93.1 | 0.0 | 6.7 | 0.1 | 0.1 |
| 3 · n-step, n = 3 | 64.7 | 12.3 | 21.0 | 0.0 | 1.9 |
| 3 · n-step, n = 5 | 0.0 | 37.5 | 60.5 | 1.1 | 0.9 |
| 3 · n = 3, ε decay over 10% of training | 24.6 | 36.0 | 38.0 | 1.1 | 0.3 |
| 3 · 256×256 net, same steps | 89.8 | 3.3 | 4.2 | 0.0 | 2.7 |
| 3 · long: 1.5M steps, 500k buffer, 256×256 | 94.8 | 1.1 | 4.1 | 0.0 | 0.1 |
| 3 · transfer from the previous env, ε from 1.0 | 83.0 | 4.5 | 12.2 | 0.1 | 0.1 |
| 3 · transfer, ε from 0.3 | 90.3 | 4.3 | 5.2 | 0.1 | 0.2 |
| 3 · objects relative to the agent (`d4_rel`, not D4) | 88.3 | 7.0 | 4.5 | 0.0 | 0.2 |

What each option does, and why it helped or not. The facts come first, then our reading; the conclusions are the team's.

- Keep the best checkpoint. DQN's greedy policy keeps changing after it has learned the task. One update shifts Q in nearby states too (function approximation), and when two actions are almost tied a small shift flips the argmax. So the last network is a random draw from a policy that keeps changing, not the best one it learned. The curves swing by 10–20 points between checkpoints after takeoff (swing 9.6 / 20.5 / 14.5). Picking the checkpoint on separate episodes lifts the baseline from 83.9 ± 17.4 to 98.5 ± 0.8 in env 2 and from 68.6 to 85.0 in env 3. This is model selection, not better learning. It's legitimate because the selection episodes are never used for the reported number. It becomes the baseline `kb` for every option below.
- Double DQN (Unit 6 map). The max in the target over noisy, near-tied values is biased upward, so we expected Double DQN to help. It didn't in any env, and env 2 got worse (93.9). At the start state, the baseline's Q overestimates the return its own greedy policy gets by 0.1 to 0.5 in env 2 and by 1.5 to 3.0 in env 3 (scaled reward). In env 3 most of that gap is the agent believing it will succeed in episodes where it then loops, so the error is in which action wins, not a uniform upward bias. Overestimation isn't the bottleneck here.
- Dueling head. V(s) carries the shared value and A(s, a) only has to learn the small differences between actions, which is exactly our near-tie problem. It didn't help: env 2 91.9, env 3 82.8. Env 3's curve is steadier (swing 8.9), and that's all.
- Target network every 5000 steps instead of 1000. It's worse in every env, most of all env 2 (76.9, last network 38.0). Our hypothesis: bootstrapped values propagate back about one step per target refresh, and 300k steps give only 60 refreshes.
- Soft target updates (τ = 0.005, every step). Within noise in envs 1–2. In env 3 it gives 90.1 ± 2.8 against 85.0, the first single option to beat the baseline there, but its last network still swings (79.0 ± 15.9).
- Learning-rate decay, 5e-4 → 5e-5 over training (S&B §2.7: step sizes must shrink for the estimates to settle, Σα = ∞, Σα² < ∞). With a constant α every new minibatch moves the weights by the same amount, so the policy never settles. With a decaying α the late updates are small and the policy stops changing. It cuts the swing (env 2 20.5 → 12.5, env 3 14.5 → 9.4) and brings the last network up to the best one (env 2 98.1 ± 1.3 against 83.9 ± 17.4; env 3 88.5 against 68.6). Env 2 is left with almost no failures (stuck 0.2%, loops 0.1%). It's the best single option in env 2 (99.7 ± 0.4).
- A smaller constant rate (1e-4) with twice the steps also steadies the curves (env 2 swing 5.1) but costs twice the training and doesn't beat the decay.
- Action masking: PICK only if can_pick and DROP only if can_drop, in the greedy choice, in the ε-random choice and in the target's max. The diagnosis showed that the stuck timeouts were greedy policies repeating a no-effect PICK or DROP whose Q was wrong by a tiny margin. Masking removes those actions where they can't work, so that error can't happen. It also makes exploration cheaper: in most states 2 of the 6 random actions were wasted no-ops, and now every random action moves the agent. Stuck failures fall to 0.0% in envs 2 and 3 (from 1.1 and 2.4%), and takeoff comes earlier (env 2 0.40 → 0.23, env 3 0.50 → 0.30). It's the best 300k-step option in env 3 (93.1 ± 1.8, last network 92.4). What's left are 2-cell loops (6.7% in env 3), which masking can't fix because they are moves. Masking is built-in knowledge, the same affordance as D4's flags, so we'll have to justify it.
- n-step returns (Unit 4.3). In env 1, n = 3 is the only option at 100% on every seed, with a last network at 99.9 and a low swing (4.7). Episodes are short (about 12 optimal steps), so 3 real rewards reach the pick reward quickly. In envs 2–3 it isn't a collapse but a delay. Every n-step run sits at 0% for 50–90% of training (takeoff env 2 0.65, env 3 0.85, against 0.40 / 0.50), and the runs that do take off finish high (env 2 97 / 99%, env 3 seed 2 92%). Before takeoff the values are pessimistic: Q(s₀) ≈ −3, against +8 to +10 for working agents. n = 5 is worse everywhere (env 3 never takes off).
- Our hypothesis for the delay: SB3's n-step target uses the logged actions without an off-policy correction. While ε is high (1 → 0.05 over 90k steps) those are random actions that often crash within 3–5 steps, and the 100k buffer keeps that data until about 190k steps. The SB3 buffer itself handles episode ends correctly (we read the code). We tested it with n = 3 and ε decaying over 10% of training (`n3_expl01`, run after the combinations). Env 2 gave 98 / 99 / 0 (takeoff 0.70) and env 3 24.6 ± 34.8, worse than 64.7. The hypothesis isn't supported. The delay is real, but its cause is still open.
- A 256×256 network with the same steps doesn't help anywhere (env 3 89.8 ± 3.7).
- Long training in env 3: 1.5M steps, a 500k buffer and 256×256. Env 3 changes the object layout every episode, so 300k steps (about 8k episodes) cover few layouts. The imitation probe reached 98.7% with these inputs, so the representation was enough and data was the limit. The best checkpoint gives 94.8 ± 1.7, and 2-cell loops fall from 12.5% to 4.1%. The best checkpoints come at about 1.15M steps (77% of training), so 300k was far too short. This run changes three things at once (steps, buffer, width), and the wider net alone at 300k doesn't explain it (89.8).
- Transfer from the previous env (curriculum, `transplant` in `dqn_variants.py`). The env-1 network already goes to an object and picks it up, and the env-2 network already delivers on its own fixed layout. Inputs are matched by feature name, and a new action (DROP from env 1 to env 2) keeps fresh weights. Before any training, the env-1 network picks the object up in 100% of env-2 episodes, and the env-2 network delivers in 57.5% of env-3 episodes.
- It works only if ε restarts low. With ε from 1.0, the random phase fills the buffer with random-policy data and overwrites the transferred values (env 2: 0 / 96 / 8%). With ε from 0.3, env 2 gives 97.7 (last network 96.7 ± 2.2, steadier than the baseline) and env 3 gives 90.3, taking off at 0.27 of training instead of 0.50. In env 2 it takes off later than the baseline (0.53 vs 0.40), because the env-1 network knows nothing about the drop and ε = 0.3 explores less. In env 3 it starts from an agent that already delivers. The lecturer still has to confirm that this counts as one agent (§5).
- Objects relative to the agent (`d4_rel`, an experiment, not D4). Our idea: "go to the object" looks the same in every layout. It gives 88.3 ± 6.4 against 85.0 ± 4.3, within seed noise, and one seed is stuck in 16% of episodes. Not conclusive at 300k steps.

#### 3.3.2 Combinations, chosen per env from what helped that env (2026-12-01)
We only combined options that helped that env (Álvaro: one agent per env, each maximised on its own). Same protocol, 3 seeds; env 1 kb and n = 3 have 5.

| env | combination | best ckpt | last network (per seed) | takeoff · swing | stuck · 2-cell loop |
|---|---|---|---|---|---|
| 1 | baseline `kb` (plain DQN, keep best) (5 seeds) | 98.2 ± 1.7 | 98.5 ± 1.6 (100 / 96 / 99 / 97 / 100) | 0.10 · 10.6 | 0.7 · 1.0 |
| 1 | n-step, n = 3 `--n_steps` (5 seeds) | 99.8 ± 0.5 | 98.8 ± 2.3 (100 / 100 / 100 / 100 / 94) | 0.12 · 6.6 | 0.0 · 0.2 |
| 1 | n = 3 + lr decay | 99.7 ± 0.2 | 98.1 ± 0.9 (99 / 97 / 98) | 0.10 · 6.8 | 0.0 · 0.1 |
| 1 | n = 3 + masking | 99.8 ± 0.3 | 99.1 ± 0.7 (100 / 98 / 99) | 0.13 · 5.4 | 0.0 · 0.2 |
| 1 | n = 3 + Double DQN | 99.9 ± 0.1 | 97.6 ± 1.7 (96 / 97 / 100) | 0.17 · 9.4 | 0.0 · 0.1 |
| 2 | lr decay + masking | 99.7 ± 0.2 | 99.8 ± 0.2 (100 / 100 / 100) | 0.17 · 12.3 | 0.0 · 0.3 |
| 2 | lr decay + env-1 init (ε 0.3) | 98.7 ± 0.5 | 98.3 ± 0.2 (98 / 98 / 99) | 0.50 · 14.3 | 0.6 · 0.7 |
| 2 | lr decay + masking + env-1 init | 99.1 ± 0.3 | 99.5 ± 0.2 (100 / 99 / 99) | 0.23 · 8.2 | 0.0 · 0.9 |
| 2 | lr decay + soft target | 98.3 ± 1.1 | 98.5 ± 1.2 (97 / 98 / 100) | 0.43 · 7.9 | 0.7 · 1.0 |
| 3 | masking + lr decay (300k) | 93.3 ± 2.3 | 94.0 ± 1.8 (97 / 93 / 93) | 0.30 · 8.9 | 0.0 · 6.5 |
| 3 | masking + env-2 init (300k) | 93.2 ± 4.6 | 86.7 ± 4.8 (93 / 81 / 86) | 0.17 · 9.4 | 0.0 · 6.7 |
| 3 | masking + lr decay + env-2 init (300k) | 96.5 ± 0.3 | 96.7 ± 0.5 (97 / 96 / 97) | 0.17 · 10.1 | 0.0 · 3.5 |
| 3 | masking + relative objects (300k) | 94.0 ± 1.2 | 85.1 ± 5.1 (80 / 84 / 92) | 0.30 · 10.4 | 0.0 · 5.8 |
| 3 | masking + soft target (300k) | 90.1 ± 3.1 | 78.7 ± 14.8 (90 / 89 / 58) | 0.40 · 9.7 | 0.0 · 9.9 |
| 3 | long + masking | 97.0 ± 1.4 | 87.5 ± 7.6 (79 / 87 / 97) | 0.25 · 7.9 | 0.0 · 2.8 |
| 3 | long + masking + lr decay | 99.2 ± 0.2 | 99.5 ± 0.1 (100 / 100 / 99) | 0.27 · 3.7 | 0.0 · 0.7 |

- Env 1. With two more seeds, n = 3 alone gives 99.8 ± 0.5, and kb gives 98.2 ± 1.7 on the same 5. Adding lr decay, masking or Double DQN to it stays within noise (99.7 / 99.8 / 99.9); masking gives the steadiest last network (99.1). Env 1 is saturated. Nothing is left to fix (no stuck failures, about 98% already), and n-step returns, which hurt envs 2–3, are the one thing that gave every seed 100% on short episodes.
- Env 2. lr decay + masking gives 99.7 ± 0.2, and its last network is 100 / 100 / 100. It takes off at 17% of training instead of 43%. A single fixed layout means 300k steps are enough data, so what was left were the stuck no-ops (fixed by masking) and the swinging policy (fixed by lr decay). Transfer and soft targets add nothing on top of lr decay (98.7 / 99.1 / 98.3).
- Env 3 at 300k steps. masking + lr decay is steadier but not higher (93.3): data is still the limit. masking + env-2 init starts fast but spreads over seeds (93.2 ± 4.6). All three together give 96.5 ± 0.3, the best at this budget and still rising at 300k. Relative objects stay within noise of absolute ones (94.0), and soft targets make it worse (90.1, last 78.7 ± 14.8).
- Env 3 with long training. long + masking gives 97.0 ± 1.4, and long + masking + lr decay gives 99.2 ± 0.2 with a last network at 99.5 ± 0.1 (100 / 100 / 99). Each change was checked on its own above, and each fixes a different failure class, so the effects add up instead of overlapping. Long training with a big buffer gives enough object layouts, which cuts the 2-cell loops (12.5 → 4.1%). Masking removes the stuck no-ops (→ 0.0%) and makes exploration move the agent. lr decay makes the late updates small, so the policy stops changing: swing 3.7 points, and the last network matches the best checkpoint. Masking also halves the takeoff of the long run (0.45 → 0.25 of training), because the bigger net and buffer otherwise spend the whole ε phase without a single delivery.

Frontier per env so far (validation seed; the test seed is for the final agents only, and adopting them is the team's call):
env 1 is n = 3 (99.8 ± 0.5, 5 seeds), env 2 is lr decay + masking (99.7 ± 0.2, last network 99.8), and env 3 is long + masking + lr decay (99.2 ± 0.2, last network 99.5).
The full lineage with reasoning, figures and failure classes is in `docs/frontier.md`, generated by `analysis/frontier.py`.
The final agents (D5, §3.3.5) are the no-masking versions of these: env 1 n = 3, env 2 lr decay, env 3 long + lr decay.

#### 3.3.3 Test seed (2026-12-01)
`test_eval.py` → `results/test/test_seed.txt`. This is the first time the test seed (500001) was used. Every seed of the three frontier runs plays 500 greedy test episodes.
One network per env is proposed as the agent, picked on validation alone (highest validation success, ties broken by fewer extra steps), so its test number is unbiased. Adopting it is the team's call.

| env | frontier run | test success, all seeds (mean, min–max) | proposed agent | its validation | its test | extra steps on test |
|---|---|---|---|---|---|---|
| 1 | n = 3 (5 seeds) | 99.8 (99.4–100.0) | `env1_final_d4_n3_s1` | 100.0 | 100.0 | 0.63 |
| 2 | lr decay + masking | 99.7 (99.4–99.8) | `env2_final_d4_lrdecay_mask_s1` | 100.0 | 99.8 | 0.58 |
| 3 | long + masking + lr decay | 99.3 (99.2–99.6) | `env3_final_d4_long_mask_lrdecay_s1` | 99.4 | 99.2 | 0.26 |

No test episode ends in a crash or a failed drop. The few failures are timeouts. The test numbers sit within a point of the validation ones (99.8 / 99.7 / 99.2), so the choices we made on validation didn't overfit those 500 episodes.

Superseded by D5 (§3.3.5): the agents in `agents/` are now the no-mask ones. The masked agents below were the first proposal. The three proposed agents are saved in `agents/` (`env{1,2,3}.zip` with the training config in `env{1,2,3}.json`), so they no longer depend on the run files.
`final_agents.py check` loads the saved copies and gives the same test numbers (100.0 / 99.8 / 99.2). `final_agents.py video 3` records the first 3 test episodes of each env
to `results/videos/agent_env{E}_test{K}.mp4` (4 fps, tracked in git), plus one clip per env with the 3 episodes in a row, `agent_env{E}.mp4`; all 9 episodes are successes.

#### 3.3.4 Fixed learning rate instead of the decay (2026-12-01; Álvaro asked)
Question: is the decay what helps, or would a smaller fixed step do the same? Same final configs, with `--lr` fixed instead of `--lr_end` (`jobs/15_fixed_lr.txt`, 3 seeds).
2.75e-4 is the mean step of the 5e-4 → 5e-5 decay, and 5e-5 is its last step. The fixed 5e-4 rows are the existing `mask` / `long_mask` runs.

| env | lr | best ckpt | last network (per seed) | swing | extra steps | 2-cell loops |
|---|---|---|---|---|---|---|
| 2 (masking, 300k) | fixed 5e-4 | 98.4 ± 0.6 | 85.0 ± 13.9 (92 / 66 / 98) | 16.3 | 0.7 | 1.6 |
| 2 | fixed 2.75e-4 | 99.0 ± 0.5 | 84.9 ± 16.6 (62 / 99 / 94) | 17.0 | 1.2 | 1.0 |
| 2 | fixed 1e-4 | 97.9 ± 2.2 | 97.8 ± 1.2 (99 / 97 / 97) | 7.7 | 2.4 | 1.8 |
| 2 | fixed 5e-5 | 98.6 ± 1.6 | 98.6 ± 1.4 (100 / 99 / 97) | 7.8 | 1.7 | 1.4 |
| 2 | decay 5e-4 → 5e-5 | **99.7 ± 0.2** | **99.8 ± 0.2 (100 / 100 / 100)** | 12.3 | **0.4** | **0.3** |
| 3 (long + masking) | fixed 5e-4 | 97.0 ± 1.4 | 87.5 ± 7.6 (79 / 87 / 97) | 7.9 | 0.5 | 2.8 |
| 3 | fixed 2.75e-4 | 97.3 ± 0.7 | 86.7 ± 7.6 (97 / 85 / 79) | 10.0 | 0.7 | 2.6 |
| 3 | fixed 1e-4 | 98.7 ± 0.6 | 97.4 ± 1.6 (95 / 97 / 99) | 4.7 | 0.8 | 1.3 |
| 3 | fixed 5e-5 | 96.4 ± 0.7 | 96.3 ± 2.9 (97 / 99 / 92) | 4.7 | 1.7 | 3.6 |
| 3 | decay 5e-4 → 5e-5 | **99.2 ± 0.2** | **99.5 ± 0.1 (100 / 100 / 99)** | **3.7** | **0.3** | **0.7** |

No fixed rate matches the decay in either env. The fixed mean step (2.75e-4) behaves like the fixed 5e-4: a good best checkpoint, but a last network that still swings (one seed at 62% in env 2, 79% in env 3).
So the gain isn't a smaller average step. Small fixed rates (1e-4, 5e-5) do settle: the last network is close to the best checkpoint and the swing drops (env 2 16.3 → 7.7, env 3 7.9 → 4.7). But they learn a worse policy in the same steps,
with lower success and longer paths (1.7–2.4 extra steps in env 2 against 0.4).
The closest is 1e-4 in env 3 (98.7, last 97.4), still below the decay on every column.
Our reading: the decay gets both halves. Large early steps learn the task fast, and small late steps stop the policy from changing. That is the S&B §2.7 argument for shrinking step sizes, and it is what the data shows. The decay stays.

#### 3.3.5 Without action masking (2026-12-01; Álvaro asked)
Question: do the final agents need masking? Masking isn't forbidden by the guide or the handout, and no slide mentions it. The closest course support is the MDP definition with a
state-dependent action set, a ∈ 𝒜(s) (Unit 2, slide 6). It's still built-in knowledge, and it rules out failed drops by construction. So we checked what the final configs give without it.
Env 1's agent never used masking. Env 2 without masking is the existing `lrdecay` run. Env 3 without masking is new: `long_lrdecay` (`jobs/16_no_mask.txt`, 3 seeds).

| env | config | best ckpt | last network (per seed) | takeoff | stuck · 2-cell loops | test seed, picked network (all seeds) |
|---|---|---|---|---|---|---|
| 2 | lr decay + masking | 99.7 ± 0.2 | 99.8 ± 0.2 (100 / 100 / 100) | 0.17 | 0.0 · 0.3 | 99.8 (99.7) |
| 2 | lr decay, no masking | 99.7 ± 0.4 | 98.1 ± 1.3 (97 / 100 / 97) | 0.43 | 0.2 · 0.1 | 100.0 (99.3) |
| 3 | long + masking + lr decay | 99.2 ± 0.2 | 99.5 ± 0.1 (100 / 100 / 99) | 0.27 | 0.0 · 0.7 | 99.2 (99.3) |
| 3 | long + lr decay, no masking | 98.6 ± 0.6 | 98.1 ± 0.8 (99 / 98 / 97) | 0.45 | 0.7 · 0.7 | 99.2 (98.3) |

The test column uses `test_eval.py nomask` → `results/test/test_seed_nomask.txt`; the network is again picked on validation only.
Without masking the agents still reach the same final level. The picked networks score 100.0 and 99.2 on the test seed, the same as the masked ones, and there are no failed drops either:
the agent learns not to drop outside the zone. What masking buys is learning speed and steadiness. Without it, env 3 takes off at 45% of training instead of 27%
(seed 2 only delivered after 825k steps), the last network is about a point lower, and a few stuck no-ops come back (0.7%). In env 2 the last network varies more (97 / 100 / 97).
So the no-mask agents are a valid fallback if the lecturer rules masking out (§5), at the cost of a slower, less steady training. Keeping or dropping masking is the team's call.

**D5** (Álvaro, 2026-12-01): the final agents don't use masking. They reach the same test numbers, and the legality question goes away.
`agents/` now holds `env1_final_d4_n3_s1` (n = 3), `env2_final_d4_lrdecay_s1` (lr decay) and `env3_final_d4_long_lrdecay_s0` (long + lr decay), all picked on validation.
`final_agents.py check` gives 100.0 / 100.0 / 99.2 on the test seed, and the 9 test-episode videos were re-recorded from them, all successes.
The masked runs stay in the log as the faster-training variant.

### 3.4 Training and evaluation protocol
Final agents (D5), from `agents/env{1,2,3}.json`. All use SB3 DQN through `train_reward.py`, reward P4 (`final`), state D4, no masking.

| | env 1 | env 2 | env 3 |
|---|---|---|---|
| training steps | 150k | 300k | 1.5M |
| network | 128×128 | 128×128 | 256×256 |
| replay buffer | 100k | 100k | 500k |
| learning rate | 5e-4 | 5e-4 → 5e-5 (linear) | 5e-4 → 5e-5 (linear) |
| n-step | 3 | 1 | 1 |
| seed (picked on validation) | 1 | 1 | 0 |

Shared: γ = 0.99, batch 128, train every 4 steps, learning starts at 2000, hard target update every 1000 steps, ε 1.0 → 0.05 over the first 30% of training,
gradient clipping 10, training episodes capped at 200 steps (`max_steps`; the env default is 20 000).
Keep-best: the network handed over is the best checkpoint on 200 selection episodes (seed 2627 + 10 000), so neither validation nor test is used to pick it.
Evaluation: 500 greedy validation episodes (seed 2627) for every decision, 3 training seeds per config (5 for env 1's final). The test seed (500001, 500 episodes) was used only for §3.3.3 and §3.3.5.
Metrics: success %, crash %, failed-drop %, timeout %, extra steps over the BFS optimum (`evaluate.py`), failure classes (`timeout_diagnosis.py`), learning curves and videos.

## 4 · Experiment log

| date | env | what | result | kept? |
|---|---|---|---|---|
| 2026-11-20 | all | **D1**: no tile coding; same approach in envs 1–3 (Álvaro) | — | ✅ |
| 2026-11-20 | 1 | pipeline smoke test: SB3 DQN, raw scaled obs, zero reward, 2000 steps | runs end to end (no learning expected) | tooling only |
| 2026-11-25 | 1–3 | **P1** feature probe: wall-distance family (4/3/2/1 walls, + zone) vs (x, y), + counter-proposal rays; MLP and linear, 3 seeds (`feature_probe.py`) | orthogonal sets ≡ (x, y) ≈ 80%; parallel/1 wall 0%; walls+rays 94/89%; env 3 needs object info (0% without, ~82% with raw objects); linear 0% | open: team decides |
| 2026-11-25 | 1–3 | (x, y) + rays vs 4 walls + rays (Álvaro's follow-up) | 94.8 / 88.6 / 80.9 vs 94.0 / 88.6 / 83.7: same within noise, 2 fewer inputs | open: team decides |
| 2026-11-25 | 1–3 | **D2** (Álvaro): adopt (x, y) + rays for now, keep exploring | — | ✅ provisional |
| 2026-11-25 | 1–3 | **P2** round 1 (Álvaro): xy / rays / can_pick / corners combinations, 5 seeds | xy+rays+can_pick 100 / 94.6 / 92.0; corners no gain | ✅ can_pick |
| 2026-11-25 | 2–3 | P2 round 2 (Claude's iteration): + can_drop, + nearest corner | can_drop 99.6 / 98.7, failed drops → 0; nearest corner within noise | can_drop: team decides |
| 2026-11-25 | 1–3 | P2 round 3: unified 15-input set for all envs (D1) | 100 / 99.3 / 98.7 | team decides |
| 2026-11-25 | 1–3 | **P3** round 4 (Álvaro): distances to objects + zone; Euclidean, Manhattan, Chebyshev, geodesic 4/8-conn; replacing or added to unified | added: no change (ceiling); replacing raw objects: env 3 → ~73% (no direction) | no |
| 2026-11-25 | 1–3 | P3 round 5: same metrics with 1% / 5% of the data | any distance helps at 1% (env 1: 36 → 57–69%); metric differences within noise; geodesic not better than Manhattan | team decides |
| 2026-11-25 | 1–3 | **trust check** (Álvaro's doubt): none / margins / flags × 4 networks × 3 seeds, validation + fresh seed, failure mechanism | flags 97–100% in all nets and on the fresh seed; flags ⇔ optimal pick/drop (100%); without flags fails stuck on no-ops at the boundaries; margins only +1–3 | flags kept provisionally; RL ablation pending |
| 2026-11-25 | 1–2 | bigger net (2×256, 200 epochs) for (x, y) vs walls+rays | (x, y) 92–97%, walls+rays 92–98% (fewer crashes) → rays help learnability, not information | — |
| 2026-11-25 | 2 | D3 without has_object (check) | 13.1% vs 94.6% with it (86.5% timeouts) | has_object required |
| 2026-11-25 | 1–3 | **D3** (Álvaro): x, y, 4 rays, can_pick; can_drop / corners kept for debate | — | ✅ |
| 2026-11-26 | 1–3 | **P4** reward (Esperanza): literal + variants through `reward_check` (`run_reward_variants.py`) | literal fails (suicide in env 1, never delivers in env 2/3); PBRS form of the same terms: no violations in envs 1–3 | team decides |
| 2026-11-27 | 1–2 | **P4** RL sweep (DQN): reward scale ×0.1, k, step cost, γ form, C | env 1 best k=3 ×0.1 97.9%; env 2 C=48 k=1 ×0.1 87.9% (incomplete); env 3 not trained | P4 in `recompensa.py` |
| 2026-12-01 | 1–3 | P4 (`final`) retrained with D3 vs unified 15 vs D3 + can_drop, 3 seeds (Álvaro) | env 1 equal (98.5); envs 2–3: D3 2.3% / 0.1% (never delivers); D3 + can_drop 83.9% / 68.6% ≈ unified 15 (86.7% / 63.5%) | team decides can_drop |
| 2026-12-01 | 2–3 | **D4** (Álvaro): D3 + can_drop | — | ✅ |
| 2026-12-01 | 1–3 | keep the best checkpoint (`kb`, §3.3.1), 3 seeds | best checkpoint 98.1 / 98.5 / 85.0 against last network 98.5 / 83.9 / 68.6 | ✅ new baseline |
| 2026-12-01 | 1–3 | Double DQN (§3.3.1; Álvaro) | 99.9 / 93.9 / 83.7: no gain, worse in env 2; Q(s0) bias is small in env 2 | no |
| 2026-12-01 | 1–3 | dueling head (§3.3.1) | 99.5 / 91.9 / 82.8: no gain | no |
| 2026-12-01 | 1–3 | target network every 5000 steps; soft target τ = 0.005 (§3.3.1) | tu5k 99.1 / 76.9 / 78.1 (worse); soft 98.8 / 98.0 / 90.1 (env 3 only) | soft: env 3 frontier |
| 2026-12-01 | 1–3 | lr decay 5e-4 → 5e-5; lr 1e-4 with 2× steps (§3.3.1) | lr decay 99.4 / 99.7 / 90.1, last network 99.7 / 98.1 / 88.5; lr 1e-4 99.5 / 99.0 / 83.7 | lr decay: env 2 frontier |
| 2026-12-01 | 1–3 | action masking (§3.3.1) | 99.0 / 98.4 / 93.1; stuck failures 0.0% in envs 2–3 | env 3 frontier |
| 2026-12-01 | 1–3 | n-step n = 3 / 5, and the ε hypothesis test (§3.3.1) | n = 3: 100.0 / 65.3 / 64.7; n = 5: 99.2 / 54.8 / 0.0; delayed takeoff in envs 2–3, hypothesis not supported | n = 3: env 1 frontier |
| 2026-12-01 | 1–3 | 256×256 net; long env 3 (1.5M steps, 500k buffer, 256×256) (§3.3.1) | net256 99.4 / 93.7 / 89.8; long 94.8, loops 12.5 → 4.1% | long: env 3 frontier |
| 2026-12-01 | 2–3 | transfer from the previous env, ε from 1.0 / 0.3 (§3.3.1) | ε 1.0: 34.8 / 83.0; ε 0.3: 97.7 / 90.3, earlier takeoff in env 3 | no (lecturer to confirm transfer) |
| 2026-12-01 | 3 | objects relative to the agent, `d4_rel` (§3.3.1) | 88.3 ± 6.4, within noise | no |
| 2026-12-01 | 1 | combinations with n = 3, + 2 seeds for kb and n = 3 (§3.3.2) | n = 3 99.8 ± 0.5 on 5 seeds (kb 98.2); combinations within noise | n = 3 stays |
| 2026-12-01 | 2 | combinations with lr decay (§3.3.2) | lr decay + masking 99.7 ± 0.2, last network 100 / 100 / 100 | env 2 frontier |
| 2026-12-01 | 3 | combinations with masking, at 300k and long (§3.3.2) | long + masking + lr decay 99.2 ± 0.2, last network 99.5 | env 3 frontier |
| 2026-12-01 | 1–3 | frontier runs on the test seed 500001 (§3.3.3, `test_eval.py`) | all seeds 99.8 / 99.7 / 99.3; proposed agents (picked on validation) 100.0 / 99.8 / 99.2; no crashes or failed drops | team to adopt |
| 2026-12-01 | 2–3 | fixed lr (2.75e-4, 1e-4, 5e-5) instead of the decay, on the final configs (§3.3.4; Álvaro) | env 2 best 97.9–99.0 vs decay 99.7; env 3 96.4–98.7 vs 99.2; fixed 2.75e-4 still swings (last 85 / 87), small fixed rates settle but learn less | decay stays |
| 2026-12-01 | 2–3 | final configs without masking (§3.3.5; Álvaro) | env 3 long + lr decay 98.6 (last 98.1) vs 99.2 with masking; takeoff 0.45 vs 0.27; test seed 100.0 / 99.2 vs 99.8 / 99.2 masked | fallback if masking is ruled out |
| 2026-12-01 | 1–3 | **D5** (Álvaro): final agents without masking: env 1 n3 s1, env 2 lrdecay s1, env 3 long_lrdecay s0 (§3.3.5) | test seed 100.0 / 100.0 / 99.2 | ✅ |
| 2026-12-01 | 2–3 | timeout diagnosis of the D4 DQN models (`timeout_diagnosis.py`, §3.3) | all failures are timeouts: stuck on a no-op PICK/DROP (env 2 9.4%, env 3 8.5%) or 2-cell loops (6.7% / 22.9%); Q gap at stuck states 0.01–0.02; curves swing ±40 points | diagnosis; plan in `docs/improvement_plan.md` |
| 2026-12-01 | 1–3 | P3's semi-gradient Sarsa / Q-learning with an MLP (no replay, no target net) vs DQN, D4, reward `final`, α sweep + 3 seeds (Álvaro) | DQN 98.5 / 83.9 / 68.6; Q-learning 93.9 / 47.7 / 5.0; Sarsa 89.5 / 15.1 / 0.0 | DQN stays |
| 2026-12-01 | 1–3 | DQN ablation: target net, replay, minibatch (Álvaro), 3 seeds | full 98.5 / 83.9 / 68.6; no target 76.9 / 77.3 / 36.0; replay batch 1 65.8 / 13.8 / 0; no replay 13.9 / 0 / 0; neither 72.3 / 32.8 / 2.1 | replay + minibatch + target all kept |

## 5 · Open questions for the lecturer
- Presentation date and room split (handout: 1 work session + 1 presentation session).
- Is map knowledge (e.g. a geodesic distance) acceptable as an engineered feature or a reward shaping term?
- Does training on env 1 and fine-tuning the same weights on env 2 count as one agent? Env 2 adds the drop action. (Moot for the final agents: each is trained from scratch.)
- Is action masking allowed? Settled by D5: the final agents don't use it (§3.3.5).

