# DRL Hyperparameter Pilot: Design and Selection Criteria

Recorded BEFORE running the experiments.

## Design
- Board: large (original). Reward: original. Episode limit: 200. gamma = 0.99.
- Seeds: 0-4 (pilot only). Final experiments use independent seeds 5-9, which are never used here.
- Budget: exactly 100,000 environment steps, one training environment, evaluation every
  1,000 training steps on a separate environment (not counted in the budget), plus a final
  evaluation after the last update.
- Network: MlpPolicy [64, 64], CPU.

| Algorithm | Config | Settings (everything else = Stable-Baselines3 default) |
|---|---|---|
| DQN | P0 (baseline) | train_freq=4, buffer_size=100000 (lr 1e-4, target_update_interval 10000) |
| DQN | D1 | P0 + target_update_interval=1000 |
| DQN | D2 | P0 + learning_rate=1e-3 |
| PPO | P0 (baseline) | n_steps=1000, batch_size=100 |
| PPO | P1 | P0 + n_steps=500 (batch_size stays 100) |
| A2C | P0 (baseline) | n_steps=5 |
| A2C | A1 | P0 + n_steps=20 |

The reasons for D1, D2, P1 and A1 are hypotheses to be tested, not results.

## Runs
- 35 runs in total (15 DQN, 10 PPO, 10 A2C).
- The 3 baseline seed-0 runs already exist (models/drl_bench, logs/drl_bench). They are reused
  without retraining, only if their recorded algo_kwargs match the P0 settings above.
- 32 new runs: DQN 14, PPO 9, A2C 9.
- Estimated time from the benchmark (133 s, 157 s, 226 s per run): about 5,309 s (88.5 min).
  This assumes the alternative configurations run at the same speed (not measured).
- Each run is saved immediately. Completed runs are skipped when the script is restarted.

## Selection criteria (separately for each algorithm, no shared configuration)
1. Metric: final deterministic evaluation of each run (after the last model update).
2. Highest mean success rate over seeds 0-4.
3. Tie-break: lowest mean BFS gap over the successful runs only.
   If a configuration has no successful run, its gap is reported as N/A (never 0)
   and it ranks last in this tie-break.
4. Tie-break: the baseline configuration P0. If P0 is not among the tied ones,
   the alphabetically first configuration.
5. All configurations and all runs are reported, not only the selected one.
6. Every run with success < 1 is traced (policy trajectory) to look for a positive reward
   cycle. A cycle is claimed only when the trace shows a repeated loop with positive net reward.
7. The selection never uses seeds 5-9.

## Known limitations
- Final-evaluation success is coarse (0 or 1 per run).
- The gap is averaged over successful runs only, so it can be based on few runs. The number
  of successful runs is reported next to it.
- The standard deviations in the pilot summaries use ddof=0.
- The pilot uses the large board only.