# Frozen DRL Configuration (final experiments)

Selected by the pre-registered rule in docs/drl_hp_selection_criteria.md (pilot: large board, seeds 0-4).

| Algorithm | Config | Settings (everything else = Stable-Baselines3 default) |
|---|---|---|
| DQN | P0 | train_freq=4, buffer_size=100000 |
| PPO | P1 | n_steps=500, batch_size=100 |
| A2C | A1 | n_steps=20 |

- Network: MlpPolicy [64, 64], CPU, gamma 0.99, one training environment.
- Budget: exactly 100,000 environment steps per run, evaluation every 1,000 steps on a separate
  environment (not counted), plus a final evaluation after the last update.
- Boards: small, medium, large (original). Reward: original. Episode limit: 200.
- Seeds: 5, 6, 7, 8, 9 (independent of the pilot seeds 0-4).
- Runs: 3 algorithms x 3 boards x 5 seeds = 45.
- No tuning on final results. Failures and reward cycles are documented, not fixed.

## Pilot facts that must be reported honestly
- PPO P1 succeeded in 3/5 pilot runs only (P0: 1/5). Two P1 runs failed with a positive reward cycle.
  The gain of P1 over P0 may be due to n_steps or to chance (5 seeds).
- DQN P0 succeeded 5/5 but with larger BFS gaps (mean 3.4). DQN D2 failed 5/5 with a cycle.
- A2C succeeded 10/10 with both settings.
- The selection was made per algorithm, not with a shared configuration.
- Benchmark times were higher than the pilot times for A2C; the final runs time themselves.