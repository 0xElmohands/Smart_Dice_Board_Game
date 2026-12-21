# Convergence Definition (registered BEFORE computing final results)

This is EMPIRICAL PERFORMANCE convergence of the greedy policy, not theoretical convergence
of the value function or the policy.

## Per-checkpoint condition
A checkpoint (a deterministic evaluation of the greedy policy) is "good" if
- success_rate == 1.0, and
- bfs_gap <= 2 moves (standard), or bfs_gap == 0 (strict).

## Run-level definition
- Checkpoints with the same training step count are collapsed: the LAST record at each distinct
  step is kept (for DRL this is the final evaluation after the last update).
- A run converges at checkpoint i if checkpoints i..end are all good AND at least 3 distinct
  checkpoints satisfy this (sustained until the end of training).
- The first such checkpoint is the convergence point. Reported in environment steps and in
  completed training episodes (evals[i]["episodes"]).
- Runs that never satisfy it are "non-converged". They stay in all comparisons and tables.

## Reporting
- Convergence rate (converged runs / 5) and mean convergence step/episodes among converged
  runs are reported separately, for the standard and the strict threshold.
- Success rate, moves, reward and BFS gap use the final evaluation of each run.
- Training time = train_time_seconds (evaluation time excluded). Tabular and DRL times come from
  different implementations (NumPy loop vs PyTorch), so they are not a like-for-like algorithm cost.
- Std = sample std (ddof=1) over the 5 seeds.

## Baselines
- Random agent: 100 evaluation episodes with a fixed seed. BFS: one deterministic episode.
  Neither is trained, so neither has a convergence value.

## Known limitations
- 5 seeds per cell; the evaluation granularity is 1,000 steps.
- Sustained-for-3-checkpoints is a heuristic and the threshold gap <= 2 is a choice.
- A converged run has a good greedy policy, which does not rule out a positive reward cycle
  elsewhere. Cycles are checked separately by trace (large board).
- Maximum cumulative reward is not the same as minimum moves (see docs/findings_reward_cycle.md).