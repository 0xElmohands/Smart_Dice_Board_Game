# Smart Dice Board Game
## Learning to Win Using Reinforcement Learning

Smart Dice is a deterministic version of Snakes and Ladders. The player
chooses each die value from 1 to 6. The project compares Q-Learning, SARSA,
DQN, PPO and A2C on 30-, 50- and 100-square boards against Random and
Breadth-First Search (BFS) baselines. The desktop application plays the saved
policies for the original reward, including policies that fail to reach the goal.

- [Project report](docs/report.md) and [answers to the ten instructor questions](docs/analysis.md)
- [University demonstration guide](docs/demo.md)
- [Optional reward experiment protocol](docs/reward_optimization.md)
- [Project status](PROJECT_STATUS.md)

## Install on Windows

Run from the repository root with Python 3.12 installed. If an existing
environment points to a removed Python installation, create a fresh environment
with a different directory name and substitute its path in the commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe check_setup.py
```

The original experiments used Python 3.12.2, NumPy 2.5.5, Gymnasium 1.4.0,
Stable-Baselines3 2.9.2 and PyTorch 2.16.0+cpu. The interface was tested with
Pygame 2.6.1. Use the recorded package versions when reproducing the
experiments exactly. All commands below assume that `python` is the
environment interpreter. Activate it with `.\.venv\Scripts\Activate.ps1` or use
the full interpreter path shown above.

## Play and test

```powershell
python -m game
python -m pytest -q
```

Select a board and player, then select a seed for a trained algorithm. Use
**Start** for continuous playback, **Step** for one agent action and **Reset**
to return to square 1. In Human mode, press **Start** and choose a die by
clicking 1–6 or pressing the corresponding number key.

The desktop demo finds final checkpoints under `models/tabular` and
`models/drl`. Copy these folders from the project workspace when moving the
demo to another computer. A fresh Git checkout has the Human, Random and BFS
modes immediately after dependency installation. The repository excludes saved
checkpoints, local logs and generated outputs. The checked-in ZIP archives in
`docs/pilot_archive` contain the final figures and tables, 45 final DRL logs
and pilot evidence. The complete 75-run audit also requires the 30 final
tabular logs under `logs/tabular`.

## Evaluate saved policies and reproduce plots

```powershell
python -m evaluation.audit_final --board large --algo ppo --seed 8
python -m evaluation.audit_final
python -m evaluation.aggregate_final --output results/reproduced
python -m visualization.learning_curves --output results/reproduced/plots
python -m visualization.comparison_plots --output results/reproduced/plots
```

The complete audit independently rebuilds the aggregation in a temporary
directory, checks it against the original tables and replays every final
model. The learning-curve command reads the original logs. The comparison-plot
command reads the original final and baseline tables. With the output paths
above, generated material goes under `results/reproduced`.

## Reproduce primary training

The following commands reproduce the frozen training design in separate
`*_reproduction` folders. The 75 historical runs already exist in the working
copy. See the [tabular settings](docs/final_tabular_config.md) and
[DRL settings](docs/final_drl_config.md).

```powershell
python -m training.run_tabular --seed-start 5 --seeds 5 --steps 100000 --alpha 0.05 --decay-steps 50000 --eval-interval 1000 --tag reproduction
python -m training.run_drl_final --tag reproduction --dry-run
python -m training.run_drl_final --tag reproduction
```

## Optional reward optimization

```powershell
python -m training.reward_optimization --dry-run
python -m training.reward_optimization --report-only
python -m training.reward_optimization --train
```

The last command trains the registered treatment on Large, with Q-Learning,
PPO and A2C at seeds 5–9. Rerun it to resume from the last completed seed.
The baseline tables and checkpoints are required for the paired comparison.
Treatment checkpoints, histories and paired CSV tables are kept under
`results/reward_optimization`. See the [protocol](docs/reward_optimization.md)
for expected runtime, metrics and reward design.
