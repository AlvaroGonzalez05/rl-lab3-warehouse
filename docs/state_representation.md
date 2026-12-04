# State representation (status 2026-12-01)

Code: `analysis/features.py` (current solution) · `analysis/feature_sets.py` (every set we tested) · full log: `NOTEBOOK.md` §3.2 and §4.

## 1 · Current solution: the base state + `can_drop`

**Decision (2026-12-01): add `can_drop` (envs 2–3).** The RL ablation §6 asked for settled it. With our reward and DQN
(3 seeds, 500 validation episodes), the base state without `can_drop` almost never delivers (env 2: 2.3%, env 3: 0.1%, ~97% timeouts),
and with it reaches 83.9% / 68.6%, the level of the 15-input set (86.7% / 63.5%). Details: NOTEBOOK §3.2.

```python
from features import team_state, make_team_env
phi, names = team_state(3)                       # x, y, 4 rays, can_pick, can_drop, has_object, 6 object coords
env = make_team_env(3, recompensa=r3, max_steps=200)
```

### The base state (2026-11-25)

**Decision (2026-11-25).** The state the agent sees is

$$
s = \big(x,\ y,\ \rho_\uparrow,\ \rho_\downarrow,\ \rho_\leftarrow,\ \rho_\rightarrow,\ \texttt{can\_pick}\big) \in \mathbb{R}^7
$$

- $(x, y)$: the agent's position (obs[0:2]).
- $\rho_\uparrow, \rho_\downarrow, \rho_\leftarrow, \rho_\rightarrow$: the 4 **rays** (§2), the free distance before a collision in each move direction.
- `can_pick` (§3): 1 if PICK would succeed now.

It is the simplest set that reaches the ceiling in env 1 (100.0% on all 5 seeds of the probe, §5). Envs 2 and 3 add what the
task needs to be fully observed (§4.2). Usage:

```python
from features import state_features, make_state_env
phi, names = state_features()                              # base state, env 1
env = make_state_env(2, recompensa=r2, has_object=True)    # base state + has_object, env 2
env = make_state_env(3, recompensa=r3, has_object=True, objects=True)  # env 3
```
`make_state_env` wraps `WarehouseEnv` in `FeatureWrapper` (works with our own agents and with SB3) and scales lengths by 1/10 m, so
every input is roughly in [0, 1]. Flags stay 0/1.

## 2 · How the rays are computed

Geometry (handout / `env.py` constants): the arena is $[0, 10]^2$ m, the agent is a disc of radius $r = 0.2$, each move is
$\Delta = 0.25$ m along one axis, and shelf $k$ is the rectangle $[s_x, s_x + w] \times [s_y, s_y + h]$ with $w = 0.2$, $h = 5$,
$s_x \in \{1.9, 4.9, 7.9\}$, $s_y = 1$.

**Grow the obstacles by $r$ (configuration space).** The disc collides exactly when its centre enters an obstacle grown by $r$.
`env.is_collision` uses this box test, which also counts the shelf corners as square, not rounded. So for the centre $p = (x, y)$:

- the perimeter becomes the free box $[r,\ 10 - r]^2$,
- shelf $k$ becomes $B_k = [s_x - r,\ s_x + w + r] \times [s_y - r,\ s_y + h + r] = [x_0^k, x_1^k] \times [y_0^k, y_1^k]$.

**Ray up.** Start from the top wall, then let every grown shelf that lies in the agent's column and above it cut the ray:

$$
\rho_\uparrow(x, y) = \min\Big( (10 - r) - y,\ \ \min_{k:\ x_0^k \le x \le x_1^k,\ \ y < y_0^k} \big(y_0^k - y\big) \Big)
$$

The other three directions are symmetric:

$$
\rho_\downarrow = \min\Big( y - r,\ \min_{k:\ x \in [x_0^k, x_1^k],\ y > y_1^k} (y - y_1^k) \Big), \quad
\rho_\rightarrow = \min\Big( (10 - r) - x,\ \min_{k:\ y \in [y_0^k, y_1^k],\ x < x_0^k} (x_0^k - x) \Big), \quad
\rho_\leftarrow = \min\Big( x - r,\ \min_{k:\ y \in [y_0^k, y_1^k],\ x > x_1^k} (x - x_1^k) \Big)
$$

**What a ray means for the agent.** Moving $n$ times in direction $d$ crashes on move

$$
n^\ast_d = \left\lceil \rho_d / \Delta \right\rceil
$$

The collision test is inclusive, so landing exactly on the grown boundary already counts as a crash. Checked against the env's own
collision test: **0 mismatches in 80 000 checks** (20 000 random free positions × 4 directions).
In particular $\rho_d \le 0.25 \Leftrightarrow$ "moving in $d$ now crashes".

**Why rays and not wall distances.** The 4 wall distances are $(x, 10 - x, y, 10 - y)$, an affine copy of $(x, y)$. They add no
information (the wall-distance probe measured them as identical to $(x, y)$). Rays are piecewise linear with jumps at the shelf columns, because they count the
shelves as walls too. That is what "distance to the walls" adds once the inner walls count. They do not add information either
(they are a function of $(x, y)$ and the fixed map). What they add is **learnability**: the network doesn't have to carve the shelf
boundaries out of $(x, y)$ by itself. With a 2×128 MLP, $(x, y)$ gives 80% and $(x, y)$ + rays 94%. With a 2×256 MLP trained 3× longer,
$(x, y)$ catches up to 92–97%.

## 3 · `can_pick`

$$
\texttt{can\_pick}(o) = \mathbb{1}\Big[\ \texttt{has\_object} = 0\ \ \wedge\ \ \exists k:\ \lVert p - o_k \rVert_2 \le 0.6 + r = 0.8\ \text{m}\ \Big]
$$

It uses the object positions $o_k$ from the observation and the 0.6 m pick distance from the handout (`W.can_pick`). Checked against
the env: 0 mismatches in 43 671 real pick attempts near objects (envs 1–3, computed from the float32 observation).
Why it's there: without it, the agent hesitates at the edge of the 0.8 m reach. A deterministic greedy policy that chooses PICK one step
too early gets `sin_efecto`, stays in the same state, and repeats it forever (§5).

## 4 · Beyond the base state

### 4.1 Under debate (implemented and measured, not adopted)

| block | definition | evidence | open question |
|---|---|---|---|
| `can_drop` | $\mathbb{1}[\texttt{has\_object} = 1 \wedge p \in \text{zone}]$ (`W.in_delivery`) | env 2: 94.6 → 99.6%, env 3: 92.0 → 98.7%. Failed drops 5–7% → 0 | the same legality question as `can_pick` (§6), and strictly more of it |
| 12 shelf-corner distances | $\lVert p - c_j \rVert_2$ for the 4 corners of each shelf | no gain anywhere (xy + rays + can_pick + corners 99.9 / 93.0 / 89.7 vs 100 / 94.6 / 92.0). Corners alone ≈ $(x, y)$ | probably drop it: another encoding of the position |
| distances to targets | Euclidean, Manhattan, Chebyshev, geodesic (4/8-conn.) to each object and to the zone | no gain at full data. They help with 1% of the data (env 1: 36 → 57–69%), and geodesic is no better than Manhattan. Replacing the object coordinates in env 3 drops it to ~73% (no direction) | maybe useful for RL sample efficiency or shaping; is map knowledge allowed (§6)? |

### 4.2 Required later (not optional)

- **`has_object` (envs 2–3).** Without it, the same $(x, y)$ needs "go to the object" before a pick and "go to the zone" after it:
  the state is not Markov. Measured on env 2: base state + `has_object` **94.6 ± 3.5%**, without it **13.1 ± 2.9%** (86.5% timeouts, looping).
- **Object positions (env 3).** The objects move every episode. Without their coordinates the agent learns the average layout: ~0%.
  With the raw coordinates (6 inputs): 92.0% (base state + `has_object` + objects), 98.7% with `can_drop`. How they should enter (raw, relative to the agent,
  only the nearest) is still open.

## 5 · Evidence trail (feature probe, reward-free)

Method (`analysis/feature_probe.py`): an MLP (2×128 ReLU) imitates the **exact optimal policy and cost-to-go** (Dijkstra on the 0.25 m lattice,
`optimal_maps.py`, which matches the exact optimum on 450/450 episodes). It trains on some lattices or layouts, is tested on unseen ones, and then its
argmax policy runs 300 validation episodes (seed 2627) in the real env. It is an **upper bound**: a set that fails here can't be rescued by a reward
or an algorithm. A set that passes may still be hard for RL.

| step | set | env 1 | env 2 | env 3 |
|---|---|---|---|---|
| baseline | $(x, y)$ | 80.3 | 79.3 | 0.1 |
| wall distances | 4 / 3 / 2 orthogonal walls | ≈ $(x, y)$ | ≈ $(x, y)$ | 0 |
| wall distances | parallel pair, 1 wall | 0 | 0 | 0 |
| wall follow-up | $(x, y)$ + rays | 94.8 | 88.6 | 80.9 (+ objects) |
| combinations → **base state** | $(x, y)$ + rays + `can_pick` | **100.0** | 94.6 | 92.0 (+ objects) |
| combinations, round 2 | + `can_drop` | n/a | 99.6 | 98.7 |
| target distances | + distances (any metric) | 100.0 | 99.3–99.4 | 98.3–98.8 |
| check | base state without `has_object` | | 13.1 | |

Envs 2–3 always include `has_object` except in the last row. 5 seeds from the combination rounds on (3 for the wall distances). Seed sd is 0–4 points. Linear readouts give 0% with every set.

**Trust check** (`trust_check.py`): are the flags real or tuned to the probe network? Four networks (2×64, 2×128, 2×256 for 200 epochs,
3×256 tanh) × 3 seeds, scored on the validation seed and on a **fresh seed (31415) never used for any decision**. Fresh-seed success, range over the 4 networks:

| env | no flags | signed margins | flags |
|---|---|---|---|
| 1 | 94.1–95.3 | 96.4–97.1 | 99.8–100.0 |
| 2 | 85.0–94.1 | 87.2–94.6 | 98.0–99.6 |
| 3 | 83.1–88.7 | 84.4–90.4 | 97.0–98.8 |

Without flags, the failures are the agent stuck repeating a no-effect PICK/DROP (3–7%) and drops just outside the zone (1–7%). With flags, both are 0 in every network.

## 6 · The "legality" concern (our open doubt)

Is this still state engineering, or are we handing the agent the answer?

**For it:**
- Every feature is a **deterministic function of the observation plus rules published in the handout** (arena size, shelf rectangles,
  radius 0.2, pick distance 0.6 m, zone rectangle). Nothing reads the env's internal state, and nothing uses an image. The guide asks for engineered features.
- The flags add **no information**: a big enough network could compute them from $(x, y)$ and the objects. They add learnability, the same as the rays.
- The gain holds across 4 network shapes and on unseen starts, so it's not an artefact of the probe network.
- They have a name in the literature: **affordances** ("which actions can succeed here?"; Khetarpal et al., *What can I do here? A theory of affordances in RL*, ICML 2020).

**Against it (why we're not comfortable yet):**
- On the probe's states, `can_pick = 1` ⇔ PICK is optimal, and `can_drop = 1` ⇔ DROP is optimal, **100% both ways**. In this task the precondition of the action
  *is* its optimality condition, because picking or dropping always moves the task forward. So the flags state the optimal decision for 2 of the 5–6 actions.
  They cover only 2–4% of the states, though, and say nothing about the moves (96–98% of decisions).
- They encode exact env rules (0.8 m reach, zone limits). A real robot would need a sensor or a learned classifier for "can I grab it?".
- The rays and geodesic distances use the **map**. Is map knowledge allowed? It's the question for the lecturer (NOTEBOOK §5).

**Settled 2026-12-01:** the RL ablation below was run, and without `can_drop` RL never delivers, so it is kept. The legality concerns above still belong in the presentation.

**Where we stood (2026-11-25):** keep `can_pick` in the base state, keep `can_drop` under debate, and settle it with RL, not with the probe:
an **RL ablation with vs without the flags under the same reward** once the reward exists. If RL without flags reaches the same success,
we drop them and the doubt disappears. If it doesn't, we have a measured reason to keep them for the presentation.

## 7 · Reproduce

```bash
uv sync                                     # scipy was added on this branch
cd analysis
MPLBACKEND=Agg uv run python feature_probe.py --envs 1 2 3 --seeds 5 --arch mlp \
    --only "xy + rays + can_pick" "xy + rays + can_pick + objects raw" --tag d3
MPLBACKEND=Agg uv run python trust_check.py
MPLBACKEND=Agg uv run python plot_feature_probe.py
```
Probe datasets (`results/feature_probe/data_env*.npz`) and geodesic fields (`results/geodesic/`) are rebuilt on the first run (gitignored).
