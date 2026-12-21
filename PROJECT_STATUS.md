# Project status

## Primary project

| Phase | Status | Evidence |
|---|---|---|
| 1–4 · Setup, environment and baselines | Complete | Gymnasium environment, three original board files, Random agent and BFS solver. |
| 5–8 · Agents, pilots and final training | Complete | Q-Learning, SARSA, DQN, PPO and A2C. Frozen settings and 75 final runs, seeds 5–9 and exactly 100,000 environment steps per run. |
| 9 · Evaluation and figures | Complete | Final logs re-aggregated. All 75 final checkpoints replayed against the recorded results. 15 figures in PNG and PDF. |
| 10 · Desktop interface | Complete | Manual, Random, BFS and five saved-policy modes with board and seed selection, animated transitions, playback and live episode metrics. |
| 11 · Optional reward experiment | Complete | 15 paired treatment runs. All final policies matched the seven-move BFS optimum. Verified zero positive loops and checked all 594 nonterminal state-action transitions. |
| 12 · Documentation | Complete | README, academic report, ten instructor answers, demonstration guide and paired results. |

## Verified primary findings

- BFS minimum moves are 3, 3 and 7. There were 57 minimum-move policies
  across the 75 final runs: 24 on Small, 25 on Medium and 8 on Large.
- All 50 Small and Medium runs succeeded. Large successes were Q-Learning
  0/5, SARSA 5/5, DQN 5/5, PPO 3/5 and A2C 5/5.
- The seven failed large-board runs all repeated a four-transition cycle
  worth +19 per iteration. The intermediate move after square 41 ended on
  square 45, 46 or 47, depending on the trained policy.
- All five Large Q-Learning seeds first succeeded at step 1,000 and
  permanently lost evaluated success between steps 17,000 and 30,000.
- Standard convergence on Large was 0/5, 5/5, 1/5, 3/5 and 5/5, respectively.
  See the [registered definition](docs/convergence_definition.md).

## Deliverables

- [README and reproduction commands](README.md)
- [Academic report](docs/report.md) and [ten instructor answers](docs/analysis.md)
- [Demonstration guide](docs/demo.md)
- [Optional reward protocol](docs/reward_optimization.md)
- [Original reward-cycle findings](docs/findings_reward_cycle.md)
- [Frozen tabular configuration](docs/final_tabular_config.md) and
  [frozen DRL configuration](docs/final_drl_config.md)

The original project data are stored locally in models, logs and results.
Checked-in experiment archives are under docs/pilot_archive. The primary
boards, rewards and frozen hyperparameters are preserved. The optional
reward experiment publishes its own checkpoints and paired tables under
results/reward_optimization.

## Final quality checks

- 92 tests passed on Windows with Python 3.12.2. Dependency validation found
  no broken requirements.
- A native Pygame window launched successfully and displayed the positive
  loop from the original Large PPO seed 8.
- Regenerated all 15 PNG and PDF figure pairs in a temporary folder. All
  PNG pixels matched the existing figures, and regenerated comparison
  statistics matched the original table.
- The experiment resume check skipped all 15 completed treatment runs.
- Original models and logs retained their recorded hashes. Original result
  tables and figures matched the checked-in archives.
