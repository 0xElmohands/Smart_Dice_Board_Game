# Smart Dice Board Game

**An empirical study of reinforcement learning on deterministic Snakes and Ladders**

Smart Dice gives the player control of the die. At each square, the player selects a value from 1 to 6 and must land exactly on the goal. The research question is whether agents learn to finish in as few moves as possible when the original reward also pays for ladders. A shortest-path solver supplies a reference for efficient play.

[Academic report](docs/report.md) · [Research questions](docs/analysis.md) · [Demonstration guide](docs/demo.md) · [Project status](PROJECT_STATUS.md)

## Features

- Three fixed boards with 30, 50 and 100 squares.
- Human play, a uniform Random baseline, a Breadth-First Search (BFS) baseline and five trained algorithms.
- Animated moves, board and seed selection, speed controls, pause, single-step and reset.
- Live position, reward, episode outcome and deterministic loop indicators.
- 75 frozen primary checkpoints ready to load. The desktop game uses the original reward for both winning and reward-exploiting policies.

## Game screenshots

![BFS reaches the final square on the 30-square board in three moves](docs/assets/game-small-bfs-win.png)

*Small board. The BFS baseline reaches square 30 in three moves.*

![PPO seed 8 paused on the 100-square board with a four-move loop worth plus nineteen reward](docs/assets/game-large-ppo-cycle.png)

*Large board. PPO seed 8 repeats a four-move cycle that earns +19 reward per traversal.*

## System architecture

```mermaid
flowchart LR
    Config["Board JSON and reward settings"] --> Env["Gymnasium environment"]
    Trainer["NumPy agents and Stable-Baselines3 trainers"] <--> Env
    Trainer --> Models["Saved checkpoints"]
    Trainer --> Logs["Training and evaluation logs"]
    Models --> Player["Human or agent controller"]
    Player --> Env
    Env --> UI["Pygame board and live metrics"]
    Models --> Analysis["Evaluation and comparison"]
    Logs --> Analysis
    Analysis --> Figures["Tables and figures"]
```

The environment defines legal state transitions, event rewards and episode termination. The same implementation serves training, evaluation and the game. The [MDP specification](docs/mdp.md) describes the discrete state and action spaces, exact-landing rule and 200-move truncation.

| Algorithm | Implementation |
|---|---|
| Q-Learning | Off-policy tabular temporal-difference control |
| SARSA | On-policy tabular temporal-difference control |
| DQN | Neural Q-values, experience replay and a target network |
| PPO | Actor–critic with a clipped policy objective |
| A2C | Synchronous advantage actor–critic |

**Technology stack** · Python 3.12, NumPy, Gymnasium, Stable-Baselines3, CPU PyTorch, Pygame, pandas, Matplotlib and pytest.

## Primary experiment

Each algorithm was trained on every board with seeds 5–9 and exactly 100,000 environment steps per run. That gives 75 training runs with the original reward. Evaluation follows the saved greedy policy. Each cell shows successful seeds and mean moves among those successes.

| Board | BFS moves | Q-Learning | SARSA | DQN | PPO | A2C |
|---|---:|---:|---:|---:|---:|---:|
| Small | 3 | 5/5, 3.0 | 5/5, 3.0 | 5/5, 3.4 | 5/5, 3.0 | 5/5, 3.0 |
| Medium | 3 | 5/5, 3.0 | 5/5, 3.0 | 5/5, 3.0 | 5/5, 3.0 | 5/5, 3.0 |
| Large | 7 | 0/5, N/A | 5/5, 9.0 | 5/5, 10.0 | 3/5, 7.0 | 5/5, 7.4 |

Of 75 policies, 68 reached the goal and 57 matched BFS. The Random baseline averaged 16.3, 23.5 and 52.9 moves on successful episodes across Small, Medium and Large.

[Individual runs](results/final_all_runs.csv) · [Aggregate results](results/final_all_summary.csv) · [Baselines](results/baselines_summary.csv) · [Comparison table](results/comparison_table.csv)

![BFS gap for the five learned algorithms across the three board sizes](results/plots/fig_rl_vs_bfs.png)

*Gap from BFS in moves. Only goal-reaching policies contribute to this metric.*

![Evaluation learning curves for the five algorithms on the Large board](results/plots/curves_all_large.png)

*Large-board learning curves. Q-Learning reached the goal at early checkpoints before all five policies shifted to the reward loop.*

## Reward exploitation and optimization

The original reward assigns +100 for the goal, +20 for a ladder, −1 for an ordinary move, −20 for a snake and −10 for an overshoot. On Large, a snake, an ordinary move and two ladders form a four-transition loop worth **+19**. All seven failed final policies exploited this loop and reached the 200-move limit.

A paired experiment on Large replaced all non-goal rewards with −1 and retained +100 at the goal. The known loop then cost four points. Every nonterminal state-action transition was checked, and replay confirmed zero positive loops among the 15 alternative-reward policies.

| Algorithm | Original success | Alternative success | Original winning moves | Alternative winning moves |
|---|---:|---:|---:|---:|
| Q-Learning | 0/5 | 5/5 | N/A | 7.0 |
| PPO | 3/5 | 5/5 | 7.0 | 7.0 |
| A2C | 5/5 | 5/5 | 7.4 | 7.0 |

All 15 alternative-reward policies met both registered convergence criteria. [Paired protocol and results](docs/reward_optimization.md) · [Paired CSV](results/reward_optimization/paired_summary.csv) · [Convergence definition](docs/convergence_definition.md)

## Install and run on Windows

Use Git and Python 3.12. The original checkpoints and figures were verified with Python 3.12.2, Gymnasium 1.4.0, Stable-Baselines3 2.9.2, PyTorch 2.16.0+cpu and Pygame 2.6.1.

```powershell
git clone https://github.com/0xElmohands/Smart_Dice_Board_Game.git
cd Smart_Dice_Board_Game
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt "stable-baselines3==2.9.2" "gymnasium==1.4.0" "pygame==2.6.1"
.\.venv\Scripts\python.exe -m game
```

Select a board, a player mode and, for a trained algorithm, a seed. Use **Start** for continuous play and **Step** for one agent action. In Human mode, press **Start** and choose a die from 1 to 6. Clone access follows the repository's GitHub visibility settings.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluation.audit_final --board large --algo ppo --seed 8
.\.venv\Scripts\python.exe -m visualization.comparison_plots --output results/reproduced/plots
```

See the [artifact and reproducibility guide](docs/artifacts.md) for the full audit, plot commands and research evidence package.

## Repository structure

| Path | Contents |
|---|---|
| [configs/](configs) | Fixed board definitions |
| [environments/](environments) | Gymnasium environment, event rewards and BFS solver |
| [algorithms/](algorithms) | Tabular agents and Random/BFS baselines |
| [training/](training) | Experiment runners and frozen training settings |
| [game/](game) | Pygame app and checkpoint loading |
| [models/](models) | Primary tabular and neural checkpoints |
| [evaluation/](evaluation) and [visualization/](visualization) | Trajectory replay, aggregation and plots |
| [results/](results) and [docs/](docs) | Selected evidence, academic report and demonstration guide |
| [tests/](tests) | Environment, training and interface tests |

## Limitations and future work

The three layouts vary together in size and placement. The five seeds per algorithm measure training variation on these fixed, deterministic boards. Results support comparisons on these boards and this seed set. Training times reflect the machine and software used.

Deferred advanced experiments are stochastic dice, multiplayer, special actions, dynamic boards and controlled snake/ladder placement variants. Follow-up studies could use more layouts and seeds to isolate the effects of board size and placement.
