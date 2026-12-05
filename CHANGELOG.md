# Changelog

One entry per commit, newest first. Each entry says what changed, why, and what the numbers said. The full reasoning is in
`NOTEBOOK.md` §3.3.1–3.3.5, and the lineage of the best model per env, with figures, is in `docs/frontier.md`.
All numbers are the validation seed (2627), 500 episodes, mean ± sd over 3 seeds unless stated; the test seed (500001) appears only in the test and final-agent entries.

## Deck without speaker notes

The speaker notes were removed from all 15 slides of `deliverables/RL_Lab3_G3_Presentation.pptx`; the slides themselves are unchanged. The spoken text is still in `docs/presentation_script.md`.

## Wording: the exact optimum

The docs, notebook, docstrings and lab notebook (.docx and PDF) now call the reference the exact optimum or an exact shortest-path search, without naming the search algorithm. The search module is now `analysis/optimum.py` (same `optimal_steps`); `evaluate.py` still scores the optimal policy at 100 % in every env. No code behaviour or numbers changed.

## CLAUDE.md and PROMPTS.md kept local

`CLAUDE.md` and `deliverables/PROMPTS.md` are no longer in the repository, and history was rewritten to remove them from every commit. Both stay on our machines (gitignored); the prompts are still part of the hand-in.

## Public repository and a new README

The repository is now public. The README opens with what the project is, one GIF per env (made from the first test video of each final agent, `docs/media/`),
the test results, the training curves, a short account of the reward, state, algorithm and tuning, and how to run the agents. The setup, layout and tools sections follow under "Reference".
The two handout PDFs belong to the lecturers, so they are no longer tracked (still in old commits); `env.py` stays because the code needs it.
The repo link in the deliverables README and the notebook now says public. No numbers changed.

## Lab notebook as PDF

We hand in the lab notebook as a PDF, not a .docx. The Word file moved to `docs/` as the source, and `deliverables/RL_Lab3_G3_Lab_Notebook.pdf` was exported from it with Word (5 pages).

## Deliverables

`deliverables/` holds what we hand in, like the session-1 hand-in: the lab notebook as .docx and as the executed .ipynb, the presentation, `recompensa.py`,
the three final agents (`agents/G3_env{1,2,3}.zip` + config), one video per env, and `PROMPTS.md` with the prompts given to the AI assistant, quoted from the session transcripts.
The .docx now credits the reward to the team, the notebook typo is fixed, and NOTEBOOK.md says who wrote the code, as the notebook does. No numbers changed.

## Team credit, no decision codes

The docs now credit the work to the whole team and describe decisions in words instead of D1–D5 / P1–P4 codes: NOTEBOOK.md, README, AGENTS.md,
`docs/` and the lineage in `analysis/frontier.py` (its "who" column is gone; `docs/frontier.md` and the figures regenerated). Run names and flags such as
`final_d4_n3` or `--features d4` are file names and code, so they stay. No numbers changed.

## Hand-in notebook

`lab_notebook.ipynb` tells the project in order for the hand-in: the env and its scale (exact optimum, random policy), the reward with a live `reward_check`, the state decisions with the probe and RL evidence,
why DQN (semi-gradient methods, replay and target ablation), every DQN option and combination per env, the fixed-lr and masking checks, the final agents with their training curves,
and a live test-seed evaluation (100.0 / 100.0 / 99.2), trajectories and the embedded videos. Every table is computed from `analysis/results/` or from the saved agents, so it matches NOTEBOOK.md.
No new experiments and no numbers changed.

## Presentation script

`docs/presentation_script.md` follows the guide's 8-minute structure: 9 slides with what goes on screen, the spoken text (about 1000 words), timing, and answers for the individual questions, each with its source.
`analysis/presentation.py` adds what the guide asks for and we didn't have: mean episode length and mean return of the final agents on the test seed (13.2 / 38.0 / 37.9 steps), and the training curves of the three final configs.

## Documentation synced with the final agents

README lists the training and final-agent tools, NOTEBOOK §3.4 gives the final hyperparameters and protocol, and §5 marks the masking and transfer questions as moot.
`docs/improvement_plan.md` and `docs/frontier.md` point to the final agents. No code or numbers changed.

## Final agents without masking

We decided the final agents don't use masking: they reach the same test numbers, and the question of whether masking is allowed goes away.
`agents/` now holds env 1 n = 3 (seed 1), env 2 lr decay (seed 1) and env 3 long + lr decay (seed 0), all picked on validation. The saved copies score 100.0 / 100.0 / 99.2 on the test seed.
The videos were re-recorded from these agents; all 9 test episodes are successes.

## Without action masking

Masking isn't in the rules or the slides, so we checked whether the final agents need it. The closest course support is the MDP's state-dependent action set 𝒜(s) (Unit 2).
Env 3 with long training and lr decay but no masking gives 98.6 ± 0.6 (last network 98.1) against 99.2 with masking. It takes off much later (45% of training against 27%; one seed only delivered after 825k steps).
On the test seed the no-mask networks, picked on validation, score 100.0 (env 2) and 99.2 (env 3), the same as the masked ones, with no failed drops.
So masking speeds up and steadies training but isn't needed for the final level. The no-mask agents are a fallback if the lecturer rules it out (`test_eval.py nomask`). Details in NOTEBOOK §3.3.5.

## Fixed learning rate instead of the decay

We checked whether a fixed rate would do as well as the decay. We reran the final env-2 and env-3 configs with fixed rates of 2.75e-4 (the decay's mean step), 1e-4 and 5e-5 (its last step).
None matches the decay. Env 2: 97.9–99.0 against 99.7. Env 3: 96.4–98.7 against 99.2.
The mean step behaves like the fixed 5e-4 and still swings (last network 85 in env 2, 87 in env 3). The small rates settle but learn a worse policy in the same steps, with longer paths.
The decay gets both: fast learning early and a policy that stops changing late. It stays. Details in NOTEBOOK §3.3.4.

## Saved agents and videos

The three proposed agents are copied to `agents/` (weights + training config), and `analysis/final_agents.py` loads them from there. The saved copies give the same test numbers (100.0 / 99.8 / 99.2).
It also records MP4s of the first 3 test episodes per env for the presentation (`results/videos/`, not tracked); all 9 are successes.

## Test seed for the final agents

We ran the three frontier runs on the test seed (500001) for the first time, 500 greedy episodes per network (`analysis/test_eval.py`).
Every seed: env 1 99.8, env 2 99.7, env 3 99.3. One network per env is proposed as the agent, picked on validation alone so its test score stays unbiased: env 1 seed 1 (100.0), env 2 seed 1 (99.8), env 3 seed 1 (99.2).
No crashes or failed drops; the few failures are timeouts. Test and validation agree within a point, so choosing on validation didn't overfit it.

## Frontier per env

Where each env stands on the validation seed: env 1 n = 3 (99.8 ± 0.5, 5 seeds), env 2 lr decay + masking (99.7 ± 0.2, last network 99.8), env 3 long + masking + lr decay (99.2 ± 0.2, last network 99.5).
Adopting them is the team's call. The test seed (500001) is still unused and is kept for the final agents.

## Env 3 combinations

At 300k steps the best is masking + lr decay + env-2 init (96.5 ± 0.3), but it relies on transfer.
With long training, masking adds up (97.0), and long + masking + lr decay reaches 99.2 ± 0.2 with a last network at 99.5 ± 0.1. Each part fixes a different failure: more data cuts the loops, masking removes the stuck no-ops, and lr decay stops the policy from changing.
Env 3 frontier: long + masking + lr decay.

## Env 2 combinations

lr decay + masking gives 99.7 ± 0.2, and the last network is 100 / 100 / 100. The two fix different problems: masking removes the stuck no-ops and makes exploration move the agent, and lr decay lets the policy settle.
Transfer and soft targets add nothing on top of lr decay.
Env 2 frontier: lr decay + masking.

## Env 1 combinations

With 5 seeds, n = 3 gives 99.8 ± 0.5 against kb's 98.2 ± 1.7 on the same seeds. Adding lr decay, masking or Double DQN stays within noise (99.7 / 99.8 / 99.9).
Env 1 is saturated, so the simplest agent stays: n = 3.

## Relative object positions

"Go to the object" looks the same in every layout if the object is given relative to the agent. In env 3 this gives 88.3 ± 6.4 against 85.0, within noise, and one seed gets stuck in 16% of episodes.
It isn't the final state, and the gain doesn't justify changing it. Not kept.

## Transfer from the previous env

The env-1 network already picks objects up, and the env-2 network already delivers on its own layout, so starting from them could save training.
With ε from 1.0 the random phase overwrites what was transferred (env 2: 0 / 96 / 8%). With ε from 0.3 it works: env 2 97.7 with a steady last network, env 3 90.3 taking off at 27% of training instead of 50%.
No frontier change. Whether this still counts as one agent is a question for the lecturer.

## Network size and long training

A 256×256 network with the same steps doesn't help (99.4 / 93.7 / 89.8).
Env 3 changes the object layout every episode, so 300k steps see few layouts, and the imitation probe had shown the inputs are enough. With 1.5M steps, a 500k buffer and 256×256 it reaches 94.8 ± 1.7, and the 2-cell loops fall from 12.5% to 4.1%. The best checkpoints come at about 1.15M steps.
Env 3 frontier: long training, 94.8 ± 1.7.

## n-step returns

n = 3 gives 100% on every env-1 seed: episodes are short, so 3 real rewards reach the pick reward fast. In envs 2–3 it delays learning instead (65.3 / 64.7, takeoff at 65–85% of training), with pessimistic values before takeoff. n = 5 is worse everywhere.
We thought the delay came from random-ε data in the n-step targets, so we reran n = 3 with ε decaying over 10% of training. It didn't help (env 2 98 / 99 / 0, env 3 24.6), so the cause is still open.
That test ran after the combinations, and it's logged here with the option it tests.
Env 1 frontier: n = 3, 100.0 on 3 seeds.

## Action masking

The stuck timeouts were greedy policies repeating a PICK or DROP that can't work. Masking removes those actions where the state's flags say they have no effect, in the action choice and in the target.
Stuck failures fall to 0.0% in envs 2 and 3, and every random action is now a move, so learning takes off earlier (env 3 at 30% of training instead of 50%).
Results: 99.0 / 98.4 / 93.1. It's the same affordance as the state's flags, so it is built-in knowledge we'll have to justify.
Env 3 frontier: masking, 93.1 ± 1.8.

## Learning rate

With a constant step size every minibatch moves the weights by the same amount, so the policy never settles (S&B §2.7). A linear decay from 5e-4 to 5e-5 makes the late updates small.
Env 2 goes to 99.7 ± 0.4 and its last network from 83.9 to 98.1, with almost no failures left. Env 3 gets 90.1 with a steadier last network (88.5), and env 1 stays within noise.
A smaller constant rate (1e-4) with twice the steps steadies the curves too, but costs double and doesn't beat the decay.
Env 2 frontier: lr decay, 99.7 ± 0.4.

## Target network schedule

A slower target should make DQN steadier. Updating it every 5000 steps instead of 1000 made every env worse (99.1 / 76.9 / 78.1), probably because values then propagate back one step per refresh and 300k steps give only 60 refreshes.
Soft updates (τ = 0.005) are within noise in envs 1–2 and give 90.1 in env 3, the first single option to beat the env-3 baseline. Its last network still swings, though.
Env 3 frontier: soft targets, 90.1 ± 2.8.

## Dueling head

The stuck agents were near-ties between actions, and a dueling head only has to learn the differences between actions on top of a shared V(s).
It didn't help: 99.5 / 91.9 / 82.8. Env 3's curve is steadier, and that's all. Not kept.

## Double DQN

We tried Double DQN first. The online network picks the next action and the target network scores it, which should remove the upward bias of the max over near-tied values.
No gain anywhere: 99.9 / 93.9 / 83.7 against 98.1 / 98.5 / 85.0, and env 2 got worse.
The baseline's Q(s0) is only 0.1 to 0.5 above the return its greedy policy gets in env 2, so overestimation was not the bottleneck. Not kept.

## Keep the best checkpoint (`kb`)

The timeout diagnosis showed that the last network is a random draw from a policy that keeps changing: curves swing by 10 to 20 points between checkpoints.
So each run now scores a checkpoint every 10% of training on separate selection episodes and hands over the best one. The last network is still scored, as `final_last`.
Best checkpoint against last network: env 1 98.1 vs 98.5, env 2 98.5 vs 83.9, env 3 85.0 vs 68.6.
This is model selection, not better learning, and it becomes the baseline for every option that follows.

## Changelog and frontier lineage tooling

We want to explain how each env's best model came to be, so from now on every upgrade is its own commit with an entry here.
`analysis/frontier.py` keeps a hand-written lineage per env (what changed, who decided it, why) and reads every number from the run files.
It writes `docs/frontier.md` and three figures per env: the lineage, the learning curves of the frontier models and the failure classes.
`timeout_diagnosis.py` gets `--out` so each run has its own diagnosis file, and env-1 pickups now count as successes.
The lineage starts with what we already had: our reward, the state x, y, rays, can_pick, and the same state + can_drop.
