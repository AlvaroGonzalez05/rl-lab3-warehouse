# Improvement plan: what to try next, per environment

Written on 2026-12-01 as **directions, not decisions**. The team chooses what to try, and the reward and features stay the team's design (AGENTS.md).
Every number comes from NOTEBOOK.md, and the script that produced it is named there. Log each try in NOTEBOOK §4, failures included.

Status 2026-12-01: steps 2.1–2.6 and 3.1–3.4 have been run, one at a time and then combined per env. Results and reasoning are in NOTEBOOK §3.3.1–3.3.2, and the lineage with figures is in `docs/frontier.md`.
The final agents (NOTEBOOK §3.3.5) use n-step 3 (env 1), lr decay (env 2) and long training + lr decay (env 3), without masking or transfer. This file is kept as the record of what was planned.

## Where we start

DQN (SB3 2.9.2) with the final state, our reward (`recompensa.py`), a 128×128 MLP and 3 seeds. Scores are the final greedy policy on 500 validation episodes.

| env | success | how it fails | train time per run |
|---|---|---|---|
| 1 | 98.5 ± 1.5 | 1.5% timeouts | ~40 s (150k steps) |
| 2 | 83.9 ± 17.4 (95 / 59 / 98) | timeouts only: 9.4% stuck on a no-op, 6.7% loops between 2 cells | ~80 s (300k) |
| 3 | 68.6 ± 4.1 | timeouts only: 8.5% stuck on a no-op, 22.9% loops between 2 cells | ~130 s (300k) |

Three facts drive the plan (NOTEBOOK §3.3, `timeout_diagnosis.py`):
1. **The learning curves swing up to ±40 points**, and the final network is not the best one. The best checkpoint on the selection set reached 98 / 97 / 98 in env 2 and 90 / 86 / 86 in env 3.
2. **Stuck agents are near-ties.** At the stuck states, the network ranks a no-op PICK or DROP first, by only 0.01–0.02. Under our reward, a no-op should cost about one step (0.1 after scaling) more than the best move.
   A greedy policy that picks a no-op never leaves the state.
3. **Replay with a 128-transition minibatch is the main ingredient, and the target network matters more as the task grows** (NOTEBOOK §3.3, DQN ablation).
   Without replay, envs 2–3 fall to 0–33%. Without the target network: 76.9 / 77.3 / 36.0. The lab's semi-gradient Sarsa and Q-learning score at most 94 / 48 / 5.
   So the steps below change *how* DQN learns, not whether to use it.

**SB3 pretrained models.** None fit our task. The `sb3` organisation on Hugging Face has 28 DQN/QR-DQN models, all for Atari (image input, forbidden) or for CartPole, MountainCar, Acrobot and LunarLander.
Their observation and action spaces don't match ours (7–15 inputs, 5–6 actions). The only weights worth fine-tuning are our own: env 1 → 2 → 3 (step 2.5 and step 3.3).

**How the steps are written.** Order = expected gain per hour of work. Each step says what to change, how to adapt it to that env, and what counts as success.
Keep everything else fixed: seeds 0–2, validation seed 2627 for decisions, test seed 500001 only for the final numbers.
Change one thing at a time unless a step says otherwise. Promote a change when its 3-seed mean beats the baseline by more than the seed spread.

---

## Env 2: start here (biggest gap)

### 2.1 Keep the best checkpoint
- **What.** Score the network every N steps on the selection episodes (seed 2627 + 10 000, never used for the final number), keep the best weights, and give the final evaluation to that network.
- **How.** It already exists: `uv run python train_reward.py --env 2 --cfg final --features d4 --seed S --steps 300000 --keep_best --every 15000 --tag kb`.
  Use `--every 15000` (20 checkpoints) instead of the default steps/10. Each checkpoint costs 200 greedy episodes, which is cheap.
- **Expect.** Env 2 seed 1 goes from 59% to near its 97% peak. This doesn't fix learning, it stops it from being thrown away. Say so in the presentation: it's model selection, not a better algorithm.

### 2.2 Make DQN steadier (deadly triad, Unit 5.2)
- **What.** Reduce how much each update moves the target: a smaller learning rate, a target network that changes more slowly, and more steps to make up for both.
- **How.** One factor per run, all with `--keep_best`:
  - `--lr 1e-4` (from 5e-4) with `--steps 600000`
  - `--target_update 5000` (from 1000)
  - both together. That's the "stable" preset in `train_reward.py`'s docstring.
  - Optional: soft target updates (SB3 `tau=0.005`, `target_update_interval=1`) and a linearly decaying learning rate. SB3 accepts a callable `learning_rate`. Both need a new flag in `train_reward.py`.
- **Adapt.** Env 2 episodes are about 37 optimal steps, 3× env 1's, so plan on 2× env 1's step budget per factor tried.
- **Expect.** A curve that rises and stays up, with seed spread under ~5 points. Plot the 3 curves together, since steadiness is the claim.

### 2.3 Decide how to handle no-ops (team decision)
The diagnosis says 9.4% of env 2 episodes end stuck on PICK or DROP while empty-handed, with `can_pick = 0`. There are three ways in, and they aren't exclusive:
- **(a) Reward.** The question for the team: should a no-effect PICK or DROP cost more than a move? Today our reward charges it like a step. If you change it, run
  `uv run python reward_check.py --env 2 --fn recompensa_2` (the `idle` row must stay below the optimal path) and retrain.
- **(b) Action masking.** Don't let the agent choose PICK when `can_pick = 0` or DROP when `can_drop = 0`. In the state these are input columns 6 and 7, and the mask is read from the observation.
  The mask has to apply in **two places**: when choosing the action (greedy and ε-greedy), and in the target's `max_a' Q(s', a')`. Without the second one, the targets still bootstrap from impossible actions.
  It's a subclass of SB3 `DQN` (implementation notes, below). Justify it as the next step after the state's affordance flags: "the agent knows what it can do here".
  It's also more built-in knowledge, so expect a question about it.
- **(c) Dueling network** (Unit 6 algorithm map). Q(s,a) = V(s) + A(s,a) − mean A. When all actions are nearly equal, V carries the shared value and A only has to learn the small differences.
  That's exactly the near-tie we see. It needs a custom `QNetwork` (implementation notes).
- **Measure.** Rerun `timeout_diagnosis.py --runs <your run>`. The "stuck" column should go to 0 with (b), and fall with (a) or (c).

### 2.4 Double DQN (Unit 6 algorithm map)
- **What.** The target uses the online network to choose a' and the target network to score it: y = r + γ Q_target(s', argmax_a' Q_online(s', a')).
  The plain max over noisy, near-tied values is biased upward, and we have near-ties everywhere (fact 2).
- **How.** SB3's DQN is vanilla. Subclass it and change 2 lines in `train()` (implementation notes). Add `--double` to `train_reward.py`.
- **Adapt.** Nothing env-specific. Run it on top of the best setting from 2.1–2.3.
- **Expect.** A small gain with less spread, not a fix for the 2-cell loops on its own. If it changes nothing, that's still a slide: "we tested overestimation; it wasn't our bottleneck".

### 2.5 Start from env 1's weights (curriculum)
- **What.** Begin env 2 from the env-1 network, which already knows how to go to an object and pick it up. All 3 env-2 seeds sit at 0% success for the first 60–90k steps, and that's the phase to shorten.
- **How (network surgery, no change to the state).** Env 1 has 7 inputs and 5 actions. Env 2 has 9 inputs (the same 7, then `can_drop` and `has_object`) and 6 actions (+DROP).
  - First layer: copy the 7 columns and set the 2 new columns to zero, so the copied network ignores them at first.
  - Hidden layers: copy as is.
  - Output layer: copy rows 0–4, and initialise the DROP row as new (default init, or with the bias set to the mean of the others).
  - Then train on env 2 as usual. Don't carry the replay buffer over (different MDP), and decide whether to restart ε at 1.0 or start lower (e.g. 0.3). Try both.
- **Before you present it.** Ask the lecturer whether this counts as one agent (NOTEBOOK §5). The final env-2 agent is still one set of weights, so the no-ensembles rule isn't broken, but confirm.
- **Expect.** The 0% phase gets shorter and the same budget gives a higher final score. Compare curves from scratch vs from env 1 on the same plot.

### 2.6 n-step returns (Unit 4.3)
- **What.** The target uses n real rewards before bootstrapping: y = Σ_{k<n} γ^k R_{t+k+1} + γ^n max Q(S_{t+n}, ·). Credit travels n steps per update instead of 1.
- **How.** One argument in SB3 2.9 (`DQN(..., n_steps=n)`, which uses `NStepReplayBuffer` and handles γ^n and episode ends). Add `--n_steps` to `train_reward.py` and try n = 3 and n = 5.
- **Adapt.** Our reward is PBRS, and the shaping still telescopes inside an n-step return (Σ γ^k F_k = γ^n Φ(S_{t+n}) − Φ(S_t)), so the optimal policy is unchanged.
  The delivery is 20–60 steps away, but PBRS already gives a dense signal, so the gain may be small. Keep n ≤ 5: Q-learning's n-step target is off-policy for n > 1 (it follows ε-greedy actions without correction).
- **Expect.** A faster rise in the curve more than a higher final score.

### 2.7 Optional, if time is left
- **Prioritized replay** (the "Rainbow" family on the Unit 6 map). Delivery transitions are rare early on, and PER replays high-|δ| transitions more often.
  SB3 doesn't have it, so it means a sum-tree buffer plus importance-sampling weights in the loss. About 60–80 lines. Only worth it if 2.5 doesn't fix the slow start.
- **Bigger network** (`--net 256,256`). Cheap. Try it if the curves are steady but plateau below ~95%.

---

## Env 3: after env 2 (generalising over object layouts)

Carry over whatever won in env 2 (2.1–2.4) **first**, then try the env-3 specific steps.

### 3.1 Keep the best checkpoint
- Same as 2.1. Evaluate every 30k steps over a 600k+ budget. The curve best points were 90 / 86 / 86 vs a final 65 / 74 / 66.

### 3.2 Much more training data
- **What.** 300k steps ≈ 8k episodes, which is few when every episode has a new layout. The imitation probe reached 98.7% with these same inputs, so the representation is enough. This is an RL data problem.
- **How.** `--steps 1500000` (about 11 min per run at 128×128, more at 256×256), `--buffer 500000` (so the buffer holds tens of thousands of layouts instead of the last ~3k), `--net 256,256`, `--keep_best --every 50000`.
  Use the lr / target-update settings that won in 2.2.
- **Expect.** A curve still rising at 300k should keep rising. If it plateaus near 70%, the bottleneck is the input (3.4), not the data.

### 3.3 Start from env 2's weights (curriculum)
- **How.** Env 3's state is env 2's 9 inputs followed by 6 object coordinates (o1x … o3y), and both have 6 actions. Copy the whole network and add 6 zero-initialised columns to the first layer.
  At the start, the env-3 agent behaves exactly like the env-2 agent (fixed objects), then it learns to read the coordinates.
- **Adapt.** The env-2 object layout is one valid env-3 layout, so the starting policy is right in some episodes and wrong in most. Restart ε higher than in 2.5.
- Same lecturer question as 2.5.

### 3.4 Objects relative to the agent (team decision: changes the state)
- **What.** Give the network (dx, dy) = object − agent instead of absolute object coordinates. "Go to the object" then looks the same in every layout. This is the open §3.2 question.
  Distances alone failed (73% in the probe, no direction). Relative vectors keep the direction.
- **How.** Add an `objects_rel` block to `features.py`. Test it **in the probe first** (`feature_probe.py`, a few minutes), at full data and at 1% / 5% data, against the current state.
  If it holds up, run 3 RL seeds with the best env-2 setup. A `has_object` caveat: the held object's coordinates jump to the agent's, so its relative vector becomes (0, 0). That's arguably cleaner than today.
- **Also look at.** 9.9% of env-3 episodes loop **while holding**. In that stage the object inputs are irrelevant but still change between layouts. Whether to zero them while holding is a team question.
  Rerun `timeout_diagnosis.py` and check the "loop2 holding" column.

### 3.5 n-step returns, Double, Dueling
- Same as 2.4 / 2.6 / 2.3(c). Run them only if they helped in env 2, so env 3's budget goes to 3.2–3.4.

---

## Env 1: already solved, so use it as the cheap lab for class concepts

Every run takes ~40 s, so the ablations that show the class concepts are cheapest here. They add little to env 1's score (98.5%). They are presentation material.

### 1.1 Replay and target network (Unit 5.2): done
- Done for all 3 envs (fact 3). It's the most important slide on "why DQN". One open point from its caveat: `noreplay` also does 4× more gradient steps.
  A rerun of `noreplay` with `--train_freq 4` (same number of updates as full DQN) would close it, at ~40 s per env-1 seed.

### 1.2 n-step returns (Unit 4.3)
- `--n_steps 1 / 3 / 5`, 3 seeds each, plotting the learning curves on one figure. Env 1 episodes are short (~12 optimal steps), so n = 5 already covers half an episode.

### 1.3 Eligibility traces: Sarsa(λ) with the MLP (Unit 4.3, S&B §12.7)
- **What.** Backward-view TD(λ) for control. Each weight has a trace z ← γλz + ∇q̂(S, A, w), and the update is w ← w + α δ z. Traces reset at the start of each episode.
- **How.** Extend `semi_gradient.py`, which already has the tile-coding lab's loop with the MLP. Add one trace tensor per parameter, and use plain SGD (not Adam) so the update is S&B's equation.
  Try λ = 0, 0.5, 0.8, 0.9 with α = 1e-2 (that script's best α). λ = 0 must reproduce the current Sarsa numbers. Use that as the correctness check.
  For Q(λ), Watkins' version cuts the traces to zero after an exploratory action.
- **Expect.** Honestly: semi-gradient Sarsa without replay scores 89.5% in env 1 and 15% in env 2. Traces should speed up credit assignment, but they don't fix the correlated, non-stationary updates that replay fixes.
  Present it as "λ helps the lab algorithm, but replay and a target network are what make it scale". Traces don't combine with random replay (they need consecutive steps), and that's why n-step returns (1.2) are the replay-friendly approximation of the λ-return. A good answer to have ready for the individual questions.

### 1.4 Final numbers
- 5 seeds with the final env-1 setup, test seed 500001, plus a video (`video.py`). Do this last for every env, once that env's setup is frozen.

---

## Implementation notes (code to write once the team picks a step)

Double DQN (2.4): inside a `DQN` subclass, replace the target block in `train()`:
```python
with th.no_grad():
    next_a = self.q_net(replay_data.next_observations).argmax(dim=1, keepdim=True)
    next_q = th.gather(self.q_net_target(replay_data.next_observations), 1, next_a)
    target_q = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q
```

Action masking (2.3b): the mask is computed from the features, e.g. `mask[:, PICK] = obs[:, 6] > 0.5` and `mask[:, DROP] = obs[:, 7] > 0.5`. Moves are always allowed.
Apply it in `q_net._predict` (set masked Q to −inf before the argmax), in the ε-greedy random action (sample among allowed actions), and to the target's `next_q_values` before `.max`.

Dueling (2.3c): a `QNetwork` subclass whose `forward` returns `V + A − A.mean(1, keepdim=True)`, from a shared trunk with a V head (1 output) and an A head (n actions),
plus a `DQNPolicy` subclass whose `make_q_net` builds it. Pass it as `DQN(DuelingPolicy, ...)`.

Network surgery (2.5, 3.3): load the source `.zip`, build the target model, then copy the layer weights one by one in its `q_net` **and** `q_net_target`, padding the first layer's input columns with zeros and adding the new output row as described. The `.zip` files are in `analysis/results/reward_rl/` (ignored by git, so regenerate them on each machine).

## Questions to settle with the lecturer before presenting
- Does starting env 2 from env 1's weights (and env 3 from env 2's) count as one agent? (2.5, 3.3) Moot now: the final agents don't use transfer.
- Is it acceptable to mask actions with the affordance flags? (2.3b) Moot now: the final agents don't use masking.
- Map knowledge in the reward (it uses geodesic distances): already in NOTEBOOK §5.
