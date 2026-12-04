# G3 · Lab 3, session 2 (warehouse): hand-in

Ana Paula · Esperanza · Álvaro

Repository with all the code, results and history: <https://github.com/AlvaroGonzalez05/rl-lab3-warehouse> (private; we can give access on request).

| file | what |
|---|---|
| `RL_Lab3_G3_Lab_Notebook.pdf` | the lab notebook the guide asks for: what we did, in order, including what didn't work |
| `RL_Lab3_G3_Lab_Notebook.ipynb` | the same project as a runnable notebook, executed, with every table, figure and video |
| `RL_Lab3_G3_Presentation.pptx` | the presentation |
| `recompensa.py` | our reward functions, `recompensa_1/2/3` (the file with gaps from the handout) |
| `agents/G3_env{1,2,3}.zip` | the final agent of each env (SB3 DQN weights), with its training config in the `.json` |
| `videos/G3_env{1,2,3}.mp4` | each agent on its first three test episodes |
| `PROMPTS.md` | the prompts we gave the AI assistant, quoted exactly |

Test seed 500001, 500 greedy episodes per env: 100.0 / 100.0 / 99.2% success, no crashes and no drops outside the zone.

The notebook reads its data from the project repository (`analysis/results/`, `agents/`), so it runs from the repository root, not from this folder.
To load an agent there: `cd analysis` and `from final_agents import load; policy = load(3)` (observation → action, greedy).
