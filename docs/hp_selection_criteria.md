# Tabular Hyperparameter Pilot: Design and Selection Criteria

Recorded BEFORE running the experiments.

## Design
- Board: large (original). Reward: original. No change to board or reward.
- Algorithms: Q-Learning and SARSA.
- Seeds: 0-4 (pilot only). Final experiments use independent seeds 5-9.
- Budget: 100,000 environment steps, eval every 1,000 steps, exponential epsilon schedule,
  epsilon 1.0 -> 0.05, gamma 0.99, max episode steps 200.

| Config | alpha | decay-steps |
|---|---:|---:|
| A (reference) | 0.1 | 50,000 |
| B | 0.1 | 20,000 |
| C | 0.1 | 80,000 |
| D | 0.05 | 50,000 |
| E | 0.2 | 50,000 |

Total: 5 configs x 2 algorithms x 5 seeds = 50 runs.

## Selection criteria (one shared configuration for both algorithms)
1. Metric: success rate of the FINAL deterministic evaluation of each run (0 or 1).
2. Highest mean success rate over the 10 runs of a configuration (2 algorithms x 5 seeds).
3. Tie-break: lowest standard deviation of the final success rate across those 10 runs.
4. If still tied: prefer configuration A. If A is not among the tied ones, the alphabetically first.
5. All configurations and all results are reported, not only the selected one.
6. The reward-cycle finding is preserved and reported regardless of the selected configuration.

## Known limitations
- Final-evaluation success is a coarse metric (each run is 0 or 1).
- The pilot uses the large board only. The selected configuration is then also used for small and medium.
- A non-successful run with positive reward is flagged as "possible cycle". This is a heuristic
  and must be verified by tracing the policy.