# Artifacts and reproducibility

## Clone-ready game

The 30 tabular NPZ files in `models/tabular` and 45 Stable-Baselines3 ZIP files in `models/drl` are the final original-reward checkpoints. Together they occupy approximately 8.01 MiB. The largest checkpoint is approximately 0.28 MiB. Keeping these 75 fixed checkpoints in Git gives each clone all boards, algorithms and final seeds without a separate download or training run. Use checkpoints from the project or another trusted source. [GitHub file size guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

The repository includes the primary results and baselines, paired reward-optimization CSVs, four comparison figures and two screenshots from the native Pygame application. Pilot archives remain in [docs/pilot_archive](pilot_archive).

## Full experiment evidence

The companion package `smart-dice-experiment-evidence.zip` contains the raw logs for all 75 primary runs, remaining final figures and tables, pilot result CSVs and the 15 reward-optimization checkpoints and histories. Its contents supplement the files already in Git. The prepared package and its SHA-256 checksum are local publication artifacts under `dist/`. For a university submission, provide the ZIP and checksum alongside the repository. The same files can serve as release assets after publication approval.

Verify the ZIP against its accompanying checksum and extract it into the repository root. The ZIP contains only paths absent from a clean clone. The primary models, result tables and figures included with Git stay in place.

```powershell
Get-FileHash .\smart-dice-experiment-evidence.zip -Algorithm SHA256
Expand-Archive .\smart-dice-experiment-evidence.zip -DestinationPath .
.\.venv\Scripts\python.exe -m evaluation.audit_final
.\.venv\Scripts\python.exe -m evaluation.aggregate_final --output results/reproduced
.\.venv\Scripts\python.exe -m visualization.learning_curves --output results/reproduced/plots
.\.venv\Scripts\python.exe -m visualization.comparison_plots --output results/reproduced/plots
```

The audit regenerates the aggregate tables in a temporary directory, checks the recorded tables and figures, and replays all 75 primary policies. The visualization commands write regenerated files to `results/reproduced`. One-model replay and the comparison plots work with the tracked files alone. The all-run audit and learning curves also use the companion evidence.

## Historical training protocols

The [tabular protocol](final_tabular_config.md), [DRL protocol](final_drl_config.md) and [paired reward protocol](reward_optimization.md) record the seed choices, budgets and hyperparameters used to produce the artifacts. For separately authorized reproduction, the primary runners accept `--tag reproduction` to write to distinct model and log folders. The reward experiment supports `--dry-run` and `--report-only` for checking the experiment and evaluating the completed runs.

## Suggested GitHub metadata

**Description** · A reproducible reinforcement-learning study of deterministic Snakes and Ladders, with five trained agents, BFS benchmarks and a Pygame demo.

**Topics** · `reinforcement-learning`, `gymnasium`, `stable-baselines3`, `pygame`, `q-learning`, `sarsa`, `dqn`, `ppo`, `a2c`, `snakes-and-ladders`, `reward-design`, `reproducible-research`

The repository currently has no license file. Select a license before publication if you intend to grant reuse rights to others.
