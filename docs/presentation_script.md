# Presentation script (group G3)

Follows `P3_project_guide_2627.pdf` §2: **8 minutes, strictly enforced**, then individual questions to each member.
The guide grades intro, session 1 (optional), methodology, MDP and hyperparameters, training results, evaluation results with videos, and conclusions.
Every number below comes from `NOTEBOOK.md`, `docs/frontier.md` or `analysis/results/`, and the source is named under each slide.
The spoken text is about 1000 words, roughly 7½ minutes at a normal pace. That leaves 30 s of slack, so rehearse with a timer.

Speakers are a suggestion (each person presents the part they designed). Change them as you like. Items in [brackets] are for the team to fill in.

| # | slide | speaker | start | length |
|---|---|---|---|---|
| 1 | Task and result | Álvaro | 0:00 | 0:30 |
| 2 | Session 1 in one slide (optional) | Anapau | 0:30 | 0:25 |
| 3 | Methodology | Anapau | 0:55 | 0:55 |
| 4 | MDP: state and actions | Álvaro | 1:50 | 0:55 |
| 5 | MDP: reward | Esperanza | 2:45 | 1:00 |
| 6 | Algorithm and hyperparameters | Esperanza | 3:45 | 0:55 |
| 7 | Training results | Álvaro | 4:40 | 1:05 |
| 8 | Evaluation results and videos | Anapau | 5:45 | 1:05 |
| 9 | Conclusions | Esperanza | 6:50 | 0:40 |
| | slack | | 7:30 | 0:30 |

If you run long, drop slide 2 first (the guide marks it optional), then shorten the video on slide 8 to the env 3 clip.

## 1 · Task and result (0:30)

**On screen.** Title, group G3, names. One line per env: env 1 pick up an object, env 2 deliver it, env 3 deliver with objects that move every episode.
Big numbers: test success **100.0 / 100.0 / 99.2 %**, 0 crashes.

**Say.**
"We trained one agent per environment of the warehouse, in order. Env 1 picks up an object, env 2 delivers it to the zone, and env 3 does the same with objects that move every episode.
We used the same method in all three: engineered features, a shaped reward and DQN. On 500 test episodes the final agents succeed 100, 100 and 99.2 percent of the time, with no crashes."

## 2 · Session 1 in one slide (0:25, optional)

**On screen.** Tile coding navigation: reward step −1, crash −100, goal 0 plus PBRS with a geodesic potential. Sarsa 8×8 tiles and Q-learning 20×20 tiles, 8 tilings, α = 0.0375 (nα = 0.3).
Both 1000/1000 on three unseen sets of 1000 starts, 0.05–0.07 and 0.01 extra steps over the shortest path. [leaderboard position]

**Say.**
"In session 1 we navigated with tile coding. The reward that worked was a step cost with a potential-based term from the geodesic distance to the goal.
Both Sarsa and Q-learning reached every goal on 3000 unseen starts, less than a tenth of a step longer than the shortest path. That reward idea is what we carried into session 2."

*Source: course `Lab/LAB_LOG.md` § Practice 3, `Lab/P3/NOTEBOOK.md`.*

## 3 · Methodology (0:55)

**On screen.** A pipeline, left to right: *measure the env* → *check the reward* → *test the features without RL* → *train DQN* → *diagnose failures* → *change one thing* → back to train.
Under it: three seed sets. Validation (2627) for decisions, selection (2627 + 10 000) for picking checkpoints, test (500001) used once at the end.

**Say.**
"Before training anything we built measuring tools. A breadth-first search gives the exact shortest path for every start, so we can report extra steps over the optimum, not only success.
A reward checker replays reference behaviours, such as crashing early or looping, and flags any reward that pays them more than the optimal path.
We also tested each feature set without RL, by imitating the optimal policy, so state and reward problems never got mixed up.
Then we trained DQN and classified every failure: crash, stuck on a useless action, or looping. Each change targeted one failure class, was tried alone on three seeds, and was kept only if it beat noise.
We took every decision on validation episodes, and touched the test seed only once, at the end. [one sentence on why one approach for all three envs, decision D1]"

*Source: NOTEBOOK §2, §3.3.1 protocol; `docs/frontier.md`.*

## 4 · MDP: state and actions (0:55)

**On screen.** Table of inputs per env, the agent drawn with its four rays.

| input | env 1 | env 2 | env 3 |
|---|---|---|---|
| x, y | ✓ | ✓ | ✓ |
| 4 rays: free distance up, down, left, right | ✓ | ✓ | ✓ |
| can_pick | ✓ | ✓ | ✓ |
| can_drop, has_object | | ✓ | ✓ |
| 3 object positions | | | ✓ |
| **inputs** | **7** | **9** | **15** |

Actions: up, down, left, right, pick (env 1, 5 actions) + drop (envs 2–3, 6 actions). Steps of 0.25 m.

**Say.**
"The state is engineered features, never the image. Position plus four rays, the free distance before a collision in each direction, so the network sees walls and shelves directly.
can_pick and can_drop say whether the action would work right now. They aren't optional: without can_drop, env 2 delivered in 2 percent of episodes, and with it 84.
Env 2 adds whether we hold the object, and env 3 adds the three object positions, which change every episode. In each env these inputs make the state Markov."

*Source: NOTEBOOK §1, §3.2; `docs/state_representation.md`; frontier steps 2.r1 / 2.1.*

## 5 · MDP: reward (1:00)

**On screen.**
R = 0.1 · [ base + 0.99 · Φ(s′) − Φ(s) ], Φ(terminal) = 0.
base: −1 per step, +100 pick (env 1) or delivery (envs 2–3), −100 crash or drop outside the zone.
Φ env 1 = −3 · d_obj. Φ envs 2–3 = −[(1 − α)(48 + d_obj) + α · d_goal], α = has_object, d = geodesic distance around the shelves.
Side box: "literal version: crashing at once was optimal in 34% of env 1 starts".

**Say.**
"The reward is a step cost plus a big reward for finishing and a big penalty for crashing or dropping outside the zone. On top there's a shaping term from the geodesic distance, around the shelves, to the nearest object, and once we hold it, to the zone.
Our first version added those distances directly, and the checker showed it rewarded crashing early. Written as a potential difference, gamma Φ of the next state minus Φ of this one, the same terms keep the optimal policy unchanged, and it passes every check in the three envs.
The 48 is a stage offset: picking the object up raises the potential by 48 minus the distance to the zone, so the pick itself is rewarded.
We scale everything by 0.1, because DQN's Huber loss clips errors at 1, and without the scale a crash at −100 and at −200 trained identically."

*Source: NOTEBOOK §3.1 (P4, Esperanza); `session2_warehouse/recompensa.py`; `analysis/reward_check.py`.*

## 6 · Algorithm and hyperparameters (0:55)

**On screen.** DQN (stable-baselines3), MLP, experience replay, target network. Hyperparameter table:

| | env 1 | env 2 | env 3 |
|---|---|---|---|
| training steps | 150k | 300k | 1.5M |
| network | 128×128 | 128×128 | 256×256 |
| replay buffer | 100k | 100k | 500k |
| learning rate | 5e-4 | 5e-4 → 5e-5 | 5e-4 → 5e-5 |
| n-step return | 3 | 1 | 1 |

Shared: γ 0.99, batch 128, target every 1000 steps, ε 1 → 0.05 over 30%, episodes capped at 200 steps, best checkpoint kept.
Side box, ablation on env 3: full DQN 68.6% · no target 36.0 · no replay 0 · lab Q-learning 5.0.

**Say.**
"We use DQN with a two-layer network. We checked why: the semi-gradient Q-learning from the earlier labs, with the same network, reached 5 percent in env 3, and DQN 69. Removing replay drops it to 0, and removing the target network to 36. Replay and the target network are what make it work.
The hyperparameters differ per env. Env 1 uses 3-step returns, because its episodes are short. Envs 2 and 3 decay the learning rate linearly. Env 3 needs five times the data, a bigger buffer and a wider network, because every episode has a different object layout.
We keep the best checkpoint, chosen on separate episodes, because the greedy policy keeps changing during training."

*Source: NOTEBOOK §3.3 (ablation, lab algorithms), §3.4; `agents/env*.json`.*

## 7 · Training results (1:05)

**On screen.** `analysis/results/presentation/curves.png` (success vs training steps, every seed, agent's seed highlighted, dashed line = checkpoint kept).
Under it, how each env got there (validation success, mean of 3 seeds):

| env | starting point | + keep best | + the env's change | final config |
|---|---|---|---|---|
| 1 | 98.5 | 98.2 | n-step 3 | **99.8** (5 seeds) |
| 2 | 83.9 | 98.5 | lr decay | **99.7** |
| 3 | 68.6 | 85.0 | 1.5M steps → 94.8, + lr decay | **98.6** |

**Say.**
"These are the training curves of the final configs, success on held-out episodes, every seed.
Env 1 learns in about 60 thousand steps. Envs 2 and 3 sit at zero during the random phase, because a random policy never delivers, then take off. Env 3 needs around 400 thousand steps to take off, and one seed only delivered after 800 thousand.
The table shows how we got there. In env 2, the failures were a policy that kept swinging between checkpoints, so keeping the best checkpoint gave 98.5 and the decaying learning rate let it settle, at 99.7.
In env 3 the agent looped between two cells in 12 percent of episodes. More data fixed most of that, and the learning-rate decay did the rest: 98.6.
We also tried Double DQN, dueling, soft targets and transfer between envs. None of them made it into the final agents, and they're all in the notebook."

*Source: `docs/frontier.md`; NOTEBOOK §3.3.1–3.3.2, §3.3.5; `analysis/presentation.py`.*

## 8 · Evaluation results and videos (1:05)

**On screen.** Metrics on the test seed, 500 greedy episodes per env:

| env | success | crash | drop outside | timeout | mean length (all episodes) | shortest path | extra steps (successes) |
|---|---|---|---|---|---|---|---|
| 1 | 100.0 % | 0 | 0 | 0 | 13.2 | 12.6 | 0.63 |
| 2 | 100.0 % | 0 | 0 | 0 | 38.0 | 37.5 | 0.45 |
| 3 | 99.2 % | 0 | 0 | 0.8 % | 37.9 | 35.4 | 0.33 |

Video: `analysis/results/videos/agent_env3.mp4` (3 test episodes, 34 s), or the three first episodes `agent_env{1,2,3}_test0.mp4` (4 + 11 + 14 s).

**Say.**
"Here are the final agents on the test seed, 500 episodes no decision ever used.
Envs 1 and 2 succeed in every episode, and env 3 in 99.2. There are no crashes and no drops outside the zone. The four failures in env 3 are timeouts.
The paths are close to optimal: on successful episodes, less than one step more than the shortest path on average.
[play video] Here the env 3 agent walks to an object, picks it up and carries it around the shelves to the zone. The objects are in a new place every episode.
The test numbers are within a point of validation, so our choices didn't overfit the validation episodes."

*Source: `analysis/results/presentation/metrics.txt`, `results/test/test_seed_nomask.txt`; NOTEBOOK §3.3.3, §3.3.5.*

## 9 · Conclusions (0:40)

**On screen.** Three columns.
- Results: one method, three envs, 100 / 100 / 99.2 % on test, under one extra step.
- Difficulties: a literal reward that paid for crashing; an agent stuck on useless PICK/DROP; policies that swing during training; env 3 needs 1.5M steps.
- Improvements: action masking (same test result, takes off at 27% instead of 45% of training); prioritized replay; objects relative to the agent.

**Say.**
"To sum up: one method solved all three envs with near-optimal paths.
The hardest parts were the reward, which had to be in potential form to stop paying for crashes, and the stability of DQN, which we fixed with checkpoint selection and a decaying learning rate.
To improve, action masking, which only allows pick and drop when they would work, makes env 3 take off at 27 percent of training instead of 45, with the same test result. We left it out because the test numbers are the same without it, and it settles whether masking is allowed. Prioritized replay could also shorten env 3's slow start. Thank you."

*Source: NOTEBOOK §3.3.5 (D5), §3.1; `docs/frontier.md` failure classes.*

## Questions to prepare (each member answers alone)

Answers are short on purpose; the full reasoning is in the cited section.

- **Why DQN and not the Sarsa/Q-learning of the labs?** Same network, same steps: Q-learning 93.9 / 47.7 / 5.0 vs DQN 98.5 / 83.9 / 68.6 (before the extensions). Without replay, consecutive samples are correlated and every update moves the whole network. NOTEBOOK §3.3.
- **What do replay and the target network each do?** Replay with a minibatch of 128 decorrelates the updates (batch 1 with replay: env 3 0%). The target network keeps the bootstrap target fixed for 1000 steps, so the network isn't chasing itself (without it env 3 36%). NOTEBOOK §3.3 ablation.
- **Why is PBRS safe?** F = γΦ(s′) − Φ(s) adds the same telescoping sum to every path from a state, so the ranking of policies doesn't change (Ng et al. 1999). Φ(terminal) = 0 keeps it exact for episodic tasks. NOTEBOOK §3.1.
- **Doesn't the geodesic distance use the map?** Yes, the reward knows the map; the agent's state does not (it only sees rays). This is listed as an open question for the lecturer in NOTEBOOK §5.
- **Why the 0.1 scale?** SB3's DQN uses a Huber loss, which treats TD errors above 1 as 1. Unscaled, a −100 and a −200 crash trained bit-identically. NOTEBOOK §3.1.
- **Why does the mean return look small (12–13)?** It is the ×0.1 reward, including the shaping term, so it mixes path length and start position. Success and extra steps are the cleaner metrics. `results/presentation/metrics.txt`.
- **Why n-step 3 only in env 1?** In env 1 it gave 100% on every seed. In envs 2–3 it delayed takeoff (env 2 65.3 ± 46.2, one seed at 0). We tested whether early random data was the cause, and it wasn't; the cause is open. frontier steps 2.x7–2.x9.
- **Why the learning-rate decay, and not just a smaller fixed rate?** Fixed rates either swing (5e-4, 2.75e-4: last networks 85 / 87) or settle on a worse policy (1e-4, 5e-5: up to 2.4 extra steps). Large steps early learn fast, small steps late stop the policy changing (S&B §2.7). NOTEBOOK §3.3.4.
- **Why keep the best checkpoint; isn't that cheating?** It is chosen on selection episodes (seed 2627 + 10 000), separate from both validation and test. NOTEBOOK §3.4.
- **Why not masking, if it trains faster?** It is built-in knowledge of which actions work, and the guide doesn't mention it. Without it the test result is the same (100.0 / 99.2). D5, NOTEBOOK §3.3.5.
- **Why can_pick / can_drop?** Without can_drop the agent never learns where dropping is safe, since a failed drop ends the episode at −100: 2.3% in env 2. With it, 83.9%. frontier 2.r1 / 2.1.
- **Is it one agent per env, no ensemble?** Yes: one network per env, trained from scratch, one greedy policy. `agents/env{1,2,3}.zip`.
- **How do you know it generalises in env 3?** Test seed 500001 has object layouts never used in any decision: 99.2%, within a point of validation. NOTEBOOK §3.3.3.
- **What are the env 3 failures?** 4 timeouts out of 500, no crashes or failed drops. The diagnosis classes for the no-mask config are stuck 0.7% and 2-cell loops 0.7% on validation. frontier step 3.9.
- **Double DQN didn't help: why?** In env 2, Q(s0) is only 0.1 to 0.5 above the return the greedy policy actually gets, so there was little overestimation to remove. frontier 2.x1.
- **Why a 200-step cap in training?** No-effect actions never end an episode and the env truncates only at 20 000 steps. The longest optimal path is 69 steps. NOTEBOOK §1.
