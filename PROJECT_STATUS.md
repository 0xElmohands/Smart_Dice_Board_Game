# PROJECT STATUS

## Completed
- Phase 1: project setup (Python 3.12 venv, Git + GitHub, folder structure, dependencies, documentation files, check_setup.py passed).

## Completed (Phases 2-3)
- Boards (JSON), Board class, rewards, SnakesLaddersEnv, BFS solver, docs/mdp.md.
- Gymnasium and SB3 check_env passed on all 3 boards. 21 pytest tests passed.
- BFS minimum moves: small 3, medium 3, large 7.
- Still missing tests (added later): seed reproducibility, model save/load, training smoke tests.

## Completed (Phase 5, in progress)
- TabularAgent base, Q-Learning, SARSA, tabular training loop, run_tabular.py. 69 tests passing.
- Pilot (2 seeds, 30k steps) archived in docs/pilot_archive/tabular_pilot_phase5.zip.

## Key Finding (pilot, to be confirmed with 5 seeds)
- Positive reward cycle on the large board: snake 99->41, then ladders 51->72 and 78->94, net +19 per 4 steps.
- Q-Learning (seeds 0,1): success 0.0, reward 967. SARSA (seeds 0,1): success 1.0, 9 moves, reward 155.
- Details: docs/findings_reward_cycle.md. SARSA avoiding the cycle is NOT established.


## Final results, all 75 runs (seeds 5-9, original boards/reward, 100k steps; evaluation/aggregate_final.py)
- Files: results/final_all_runs.csv, final_all_summary.csv, baselines_summary.csv. Convergence: docs/convergence_definition.md.
- small/medium: all 5 algorithms 5/5 success, about 3 moves (BFS 3). Differences only in convergence speed.
- large success: Q-Learning 0/5, SARSA 5/5 (gap 2), DQN 5/5 (gap 3.0 mean), PPO 3/5, A2C 5/5 (gap 0.4).
- Failed runs (7): Q-Learning large x5, PPO large seeds 8,9; all traced: positive cycle +19.
- Large standard convergence rate: Q-L 0/5, SARSA 5/5, DQN 1/5, PPO 3/5, A2C 5/5.
- Mean reward is misleading on large (cycle runs score 946-967 vs BFS 157).
- Random: success 1.0/1.0/0.99, moves 16.3/23.5/52.9. BFS: 3/3/7 moves.

## Final tabular results (seeds 5-9, frozen config D, 100k steps, original boards/reward)
- small, medium: Q-Learning and SARSA 5/5 success, 3 moves, BFS gap 0, reward 140.
- large, Q-Learning: 0/5 success, reward 946-967, positive cycle (+19 per loop) confirmed by trace in 5/5 runs.
- large, SARSA: 5/5 success, 9 moves (BFS gap 2; BFS optimum 7), reward 155, no cycle (traced).
- Not generalized: under config A, SARSA also cycled in the pilot (0/5 success).
- Std in final summary uses ddof=1 (pandas); the pilot summary used ddof=0.
- Files: results/final_tabular_runs.csv, results/final_tabular_summary.csv, logs/tabular, models/tabular.

## Decisions after the pilot
- Option A: keep the original large board and original reward in the primary experiments.
- Advanced experiments (one factor at a time, all five algorithms): original board + original reward, original board + optimized reward, modified board + original reward.
## Pending
4. Random agent and BFS agent wrapper (NEXT)
5. Q-Learning and SARSA
6. DQN, PPO, A2C
7. Pilot experiments
8. Full training experiments (75 runs)
9. Evaluation and result analysis
10. Pygame interface
11. Advanced experiments
12. Final documentation

## Environment (verified by check_setup.py)
- OS: Windows, IDE: VS Code
- Project path: C:\SMART DICE BOARD GAME
- GitHub: https://github.com/0xElmohands/Smart_Dice_Board_Game (branch: main)
- Python 3.12.2 in .venv (system also has Python 3.15, not used)
- numpy 2.5.5, gymnasium 1.4.0, stable_baselines3 2.9.2, torch 2.16.0+cpu
- pygame 2.6.1, matplotlib 3.11.2, seaborn 0.13.2, pandas 3.1.2, pytest 9.2.0
- CUDA not used; training on CPU by default

## Design Decisions
- Observation: Discrete(N), zero-indexed (square = obs + 1).
- Action: Discrete(6), dice value = action + 1.
- Reward (original, used for primary experiments): goal +100, ladder +20, normal -1, snake -20, invalid -10.
- Reward precedence: invalid > goal > snake > ladder > normal.
- Invalid moves count toward the episode step limit (max 200).
- BFS is used only for board validation and as a baseline, never for training.
- Convergence is measured in both environment steps and training episodes.
- Alternative rewards are implemented separately for reward-optimization experiments.

## Instructor Requirements
- Complete environment: state, action, reward, transition.
- Epsilon-greedy exploration; Q-Learning vs SARSA.
- Boards of 30, 50, 100 squares.
- Report average moves, success rate, cumulative reward, convergence.
- Visualize training; compare with BFS; demonstrate agent before/after training.
- DRL: DQN, PPO, A2C (Stable-Baselines3).
- Advanced: random dice, limited special actions, dynamic boards, multiple players, reward optimization.

## Report Questions and Where They Are Answered
1-2. MDP document (Phase 2)
3. Reward optimization experiments (Phase 11)
4. Epsilon decay pilot experiments (Phase 7)
5-6. Q-Learning vs SARSA analysis (Phases 5 and 9)
7. Board comparison and snake/ladder placement analysis (Phase 9)
8. Learning curves with varying episode budgets (Phase 9)
9. Board size comparison 30/50/100 (Phase 9)
10. Learned policy vs BFS (Phase 9)

## Current Issues
- Q-Learning exploits a reward cycle on large (pilot). Needs confirmation on 5 seeds; epsilon decay and alpha still to be validated.

## Next Step

Plots and comparison tables (Phase 9), then Pygame (Phase 10), advanced experiments (Phase 11).


