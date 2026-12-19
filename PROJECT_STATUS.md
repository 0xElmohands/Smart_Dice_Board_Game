# PROJECT STATUS

## Completed
- Phase 1, Steps 1-5: Python 3.12 venv, Git init, folder structure, dependencies, documentation files.

## Pending
1. Phase 1: check_setup.py verification and first Git commit (IN PROGRESS)
2. Gymnasium environment implementation
3. Environment testing and validation
4. Random agent and BFS
5. Q-Learning and SARSA
6. DQN, PPO, A2C
7. Pilot experiments
8. Full training experiments (75 runs)
9. Evaluation and result analysis
10. Pygame interface
11. Advanced experiments
12. Final documentation

## Environment
- OS: Windows, IDE: VS Code
- Project path: C:\SMART DICE BOARD GAME
- Python 3.12.2 in .venv (system also has Python 3.15, not used)
- PyTorch CPU build; training on CPU by default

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
- None.

## Next Step
- Run check_setup.py, make the first commit, then start Phase 2 (environment).
