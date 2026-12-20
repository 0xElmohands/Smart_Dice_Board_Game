# Frozen Tabular Configuration (final experiments)

Selected by the pre-registered rule in docs/hp_selection_criteria.md: Configuration D.

- alpha = 0.05, gamma = 0.99
- epsilon: exponential, 1.0 -> 0.05 over 50,000 environment steps
- Budget: 100,000 environment steps, eval every 1,000 steps, max episode steps 200
- Boards: small, medium, large (original). Reward: original.
- Algorithms: Q-Learning, SARSA. Seeds: 5, 6, 7, 8, 9 (independent of pilot seeds 0-4).
- No tuning on final results.

Pilot finding (seeds 0-4, large board, 100k steps):
- Configuration D improved SARSA (success 5/5) but did NOT solve Q-Learning's
  reward exploitation (0/5 under every tested configuration).
- D was selected on the mean over both algorithms; the gain comes entirely from SARSA.
  D is not claimed to be optimal.
- Reward cycles are confirmed only where docs/findings (trace_cycles output) shows a repeated
  loop with positive net reward.

Command:
    python -m training.run_tabular --seed-start 5 --seeds 5 --steps 100000 --alpha 0.05 --decay-steps 50000 --eval-interval 1000