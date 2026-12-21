# Registered protocol for the optional reward optimization experiment

## Reward design

The original large board and its transition function define both conditions.
The alternative gives +100 for a goal transition and −1 for every other
transition, including ladders, snakes, invalid actions and the last transition
before a time-limit truncation.

A cycle of length k contains no goal transition, since reaching the goal ends
the episode. Its undiscounted reward is −k and its discounted reward is
−(1 − γ^k)/(1 − γ) for 0 ≤ γ < 1. The known four-step cycle changes from +19 to
−4. The edge validation enumerates all state-action pairs, including invalid
self-loops, and requires a reward of −1 on each nonterminal edge. This covers
all possible cycles without sampling.

A successful path of length T has undiscounted return 101 − T. Its discounted
return is −sum from i = 0 to T − 2 of γ^i, plus 100γ^(T−1). Extending a
successful path by one move reduces this return at the registered γ = 0.99.
Every goal-reaching path within the episode limit also has a higher return than
an episode of 200 non-goal moves, which rewards reaching the goal even when
exploration produces a long route.

## Paired design

- Conditions: original saved baseline and uniform step-penalty treatment.
- Board: original 100-square layout. CPU, 100,000 environment steps, 1,000-step
  evaluations, 200-move episode limit and frozen hyperparameters.
- Algorithms: Q-Learning and PPO, with A2C as a control.
- Seeds: 5–9 in each condition, paired by algorithm and seed. Five seeds per
  algorithm support descriptive comparisons only.
- Compare success, mean moves and BFS gap conditional on wins, standard and
  strict convergence rates and their conditional step counts, confirmed
  positive-return cycles, and training time excluding evaluation. A trace
  confirms exploitation when a deterministic failed policy repeats states
  with strictly positive net reward. Negative-reward loops remain failures.
- Keep the original convergence definition. Failed-run moves and undefined
  convergence times are N/A. Use each reward scale only within its own
  condition. No cross-condition raw-return ranking.
- Save each treatment checkpoint and history together under
  results/reward_optimization/runs. Publishing a completed run is atomic.
  Rerunning skips published runs and restarts any interrupted seed. Paired
  tables include only seeds with both conditions present.
- The original large-board training times total approximately 11.4 minutes
  across these algorithms. Allow about 12–16 minutes on the same CPU,
  including checkpoint evaluation and report generation.

## Commands

    python -m training.reward_optimization --dry-run
    python -m training.reward_optimization --report-only
    python -m training.reward_optimization --train

The training command requires the project owner's approval. The dry run checks
the reward and plan without training.

## Results

All 15 treatment runs completed exactly 100,000 environment steps. The
paired comparison covers all five registered seeds per algorithm. Convergence
cells show converged seeds and mean environment steps among those seeds.
Training time excludes evaluation.

| Algorithm | Reward | Success | Winning moves | BFS gap | Standard convergence | Strict convergence | Confirmed positive loops | Mean training (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Q-Learning | Original | 0/5 | N/A | N/A | 0/5, N/A | 0/5, N/A | 5 | 5.59 |
| Q-Learning | Optimized | 5/5 | 7.0 | 0.0 | 5/5, 5,600 | 5/5, 6,200 | 0 | 2.25 |
| PPO | Original | 3/5 | 7.0 | 0.0 | 3/5, 20,000 | 3/5, 79,667 | 2 | 72.00 |
| PPO | Optimized | 5/5 | 7.0 | 0.0 | 5/5, 25,200 | 5/5, 46,200 | 0 | 81.90 |
| A2C | Original | 5/5 | 7.4 | 0.4 | 5/5, 29,200 | 4/5, 59,000 | 0 | 59.63 |
| A2C | Optimized | 5/5 | 7.0 | 0.0 | 5/5, 21,600 | 5/5, 37,600 | 0 | 68.16 |

Q-Learning improved from 0/5 to 5/5 successful seeds and PPO from 3/5 to
5/5. A2C maintained 5/5 success and reduced the mean gap from 0.4 moves to
zero. All treatment policies matched the BFS minimum at final evaluation.
The replay verified seven positive loops in the original condition and zero
in the treatment. All treatment seeds met both convergence definitions.

PPO's standard mean convergence step increased from 20,000 to 25,200 as the
converged set expanded from three to all five seeds. Within the three shared
converged seeds, PPO's average standard convergence step was 25,333 after
the reward change. The convergence-rate comparison retains all five paired
seeds. Wall-clock training measurements reflect separate runs on the same
CPU and can vary with background load.

- [Paired run results](../results/reward_optimization/paired_runs.csv)
- [Paired summary](../results/reward_optimization/paired_summary.csv)
