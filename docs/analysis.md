# Analysis of the Smart Dice Board Game Experiments

Status: written after Phase 9 (75 final runs). Questions 3 and 7 are only PARTIALLY answered and
will be updated after the Phase 11 advanced experiments.

## 0. Scope and conventions

Evidence labels used throughout:
- **[E] Empirical**: recorded in the experiment files listed below.
- **[T] Theoretical**: follows from definitions or standard theory, not measured here.
- **[H] Hypothesis**: plausible but not tested. It must not be read as a finding.

Final experiments: 5 algorithms (Q-Learning, SARSA, DQN, PPO, A2C) x 3 boards (small 30, medium 50,
large 100 squares) x 5 independent seeds (5-9) = 75 runs, 100,000 environment steps each, original
boards and original reward (goal +100, ladder +20, normal -1, snake -20, invalid -10), episode limit 200.
Hyperparameters were selected on pilot seeds 0-4 with pre-registered rules and then frozen.

Sources:
- `results/final_all_runs.csv`, `results/final_all_summary.csv`, `results/comparison_table.csv`
- `results/baselines_summary.csv` (Random Agent: 100 episodes, fixed seed; BFS: one deterministic episode)
- `results/plots/` (figures, PNG 300 DPI and PDF, with `captions.md`)
- `docs/mdp.md`, `docs/convergence_definition.md`, `docs/findings_reward_cycle.md`
- `docs/hp_selection_criteria.md`, `docs/drl_hp_selection_criteria.md`, `docs/final_tabular_config.md`,
  `docs/final_drl_config.md`
- `results/hp_pilot_*.csv`, `results/drl_hp_*.csv` and the archives in `docs/pilot_archive/`

Metric notes. Moves and BFS gap are averaged over successful runs only, with the number of successful
runs reported; a cell without successful runs is reported as N/A, never as zero. Standard deviations in
the final tables are sample standard deviations (ddof = 1) over 5 seeds. Convergence is EMPIRICAL
PERFORMANCE convergence of the greedy policy (success rate 1.0 and BFS gap <= 2 for the standard
definition, gap = 0 for the strict one, sustained over at least 3 distinct checkpoints until the end of
training), not theoretical convergence of values or policies.

## 1. Summary of the final results

Final deterministic evaluation of each run, mean over seeds 5-9 (k/5 = successful runs).

| Board | Algorithm | Success | Moves (successful) | BFS gap (successful) | Mean reward | Std. conv. | Strict conv. |
|---|---|---:|---:|---:|---:|---:|---:|
| small | Q-Learning | 5/5 | 3.0 | 0.0 | 140.0 | 5/5 | 5/5 |
| small | SARSA | 5/5 | 3.0 | 0.0 | 140.0 | 5/5 | 5/5 |
| small | DQN | 5/5 | 3.4 | 0.4 | 139.6 | 5/5 | 3/5 |
| small | PPO | 5/5 | 3.0 | 0.0 | 140.0 | 5/5 | 5/5 |
| small | A2C | 5/5 | 3.0 | 0.0 | 140.0 | 5/5 | 5/5 |
| medium | all five algorithms | 5/5 | 3.0 | 0.0 | 140.0 | 5/5 | 5/5 |
| large | Q-Learning | 0/5 | N/A | N/A | 962.8 | 0/5 | 0/5 |
| large | SARSA | 5/5 | 9.0 | 2.0 | 155.0 | 5/5 | 0/5 |
| large | DQN | 5/5 | 10.0 | 3.0 | 154.0 | 1/5 | 1/5 |
| large | PPO | 3/5 | 7.0 (n=3) | 0.0 (n=3) | 473.4 | 3/5 | 3/5 |
| large | A2C | 5/5 | 7.4 | 0.4 | 156.6 | 5/5 | 4/5 |

Baselines (`results/baselines_summary.csv`):

| Board | BFS moves | BFS reward | Random success | Random moves | Random reward |
|---|---:|---:|---:|---:|---:|
| small | 3 | 140 | 1.00 | 16.3 | 37.0 |
| medium | 3 | 140 | 1.00 | 23.5 | 43.55 |
| large | 7 | 157 | 0.99 | 52.9 | 5.3 |

Seven of the 75 final runs failed: Q-Learning on large (seeds 5-9) and PPO on large (seeds 8 and 9).
Each of these seven was traced (`evaluation/trace_cycles.py`, `evaluation/trace_drl.py`) and each one
ends in the positive reward cycle described in Section 5.

## 2. Answers to the ten instructor questions

### Question 1. Why can this game be modelled as a Markov Decision Process?
**Status: answered.**
- [T] The next square and the reward depend only on the current square and the chosen dice value
  (move, then ladder or snake resolution, then reward by the precedence invalid > goal > snake > ladder >
  normal). The history of earlier moves does not matter, which is the Markov property. The environment is
  deterministic in the core setting, so P(s'|s,a) is a point mass. The terminal state is the final square.
- [T] The step limit of 200 is a time limit imposed by the environment and is not part of the state. This
  is the reason truncation is treated differently from termination: a truncated step still bootstraps
  from the next state, a terminated step does not.
- [E] The treatment was verified in the installed Stable-Baselines3 2.9.2 by source inspection and tests
  (`tests/test_train_drl.py`): the replay buffer stores `timeouts = 1` for truncated and `0` for
  terminated transitions. The tabular agents pass the true `terminated` flag only
  (`tests/test_tabular_agent.py`).
- Reference: `docs/mdp.md`.

### Question 2. What is the difference between the state space and the action space?
**Status: answered.**
- [T] The state space is where the agent is: `Discrete(N)`, the current square, zero-indexed
  (N = 30, 50, 100). The action space is what the agent may choose: `Discrete(6)`, the dice value
  (action + 1). The agent observes a state, selects an action, and the environment returns the next
  state, the reward and the termination or truncation signals.
- [E] Both spaces are validated by the Gymnasium and Stable-Baselines3 environment checkers on all three
  boards and by the unit tests. A Q-table therefore has N x 6 entries (180, 300 and 600 values).
- Consequence [T]: invalid actions (a dice value that passes the goal) are part of the action space and
  are handled by the environment with a penalty and no movement, rather than by action masking.

### Question 3. How does the reward function affect the learned policy?
**Status: PARTIALLY answered. To be completed with the Phase 11 reward-optimization experiments.**
- [E] With the original reward the learned policy depends strongly on the board layout. On small and
  medium, all five algorithms learned the minimum-move solution. On large, 7 of 25 final runs
  (Q-Learning 5/5, PPO 2/5) learned a policy that never reaches the goal and instead repeats a cycle
  that collects a positive reward (Section 5). Their mean reward (962.8 for Q-Learning, 473.4 for PPO)
  is higher than the reward of the BFS path (157).
- [E] Therefore maximum cumulative reward within the 200-step limit is not the same objective as reaching
  the goal in the minimum number of moves. The agents optimised what the reward function paid for.
- [T] On this board the reward satisfies: snake (-20) + normal (-1) + ladder (+20) + ladder (+20) = +19
  per 4-step loop, whereas reaching the goal pays +100 once and ends the episode. A rough discounted
  estimate for repeating the loop with gamma = 0.99 is about 19/4/(1 - 0.99) = 475, which exceeds 100.
  This is an approximate theoretical estimate, not a measurement, and it ignores the finite horizon.
- [H] Whether a modified reward (for example a larger goal reward or a penalty for revisiting squares)
  removes the exploitation, and at what cost to the other metrics, has NOT been tested yet.
- Planned (one factor at a time, all five algorithms): original board + original reward, original board +
  optimized reward, modified board + original reward.

### Question 4. What is the role of epsilon-greedy exploration?
**Status: answered for the mechanism; the quantitative effect is only partly characterised.**
- [T] With probability epsilon the agent takes a random dice value, otherwise the greedy one. Early in
  training the Q-table is uninformative, so exploration is needed to discover ladders, snakes and the
  goal; later, a small epsilon (0.05) keeps some exploration while the policy is exploited. In this
  project epsilon decays exponentially from 1.0 to 0.05 over a configurable number of environment steps
  (not episodes), so all boards and algorithms use the same schedule definition.
- [E] The learned greedy policies are evaluated with epsilon = 0 (deterministic), so epsilon only shapes
  the training data. DQN used epsilon-greedy with exploration fraction 0.1 (decay over 10,000 steps);
  PPO and A2C explore through their stochastic policy with an entropy coefficient of 0
  (`hyperparameters` in `logs/drl/*.json`).
- [E] Sensitivity on the large board (tabular pilot, seeds 0-4, one factor changed at a time from
  configuration A: alpha 0.1, decay 50,000 steps): SARSA succeeded in 0/5 runs with decay 50,000, 2/5
  with decay 20,000 and 0/5 with decay 80,000; Q-Learning succeeded in 0/5 runs in every configuration
  (`results/hp_pilot_per_algo.csv`). The pattern with decay length is not monotonic and rests on 5 seeds,
  so no rule about the decay length is claimed.
- [H] That the cycle policy is related to how exploration visits the snake at square 99 was not tested.
  No ablation without exploration or with constant epsilon was run.

### Question 5. What is the difference between Q-Learning and SARSA?
**Status: answered (theory) with empirical comparison.**
- [T] Q-Learning is off-policy: Q(s,a) <- Q(s,a) + alpha [r + gamma max_a' Q(s',a') - Q(s,a)]; the target
  uses the greedy action in s' whatever the behaviour policy does. SARSA is on-policy:
  Q(s,a) <- Q(s,a) + alpha [r + gamma Q(s',a') - Q(s,a)], where a' is the action actually selected by
  the epsilon-greedy policy. The only code difference in this project is the bootstrap value
  (`algorithms/q_learning.py`, `algorithms/sarsa.py`); the training loop is shared.
- [E] On small and medium the final results are identical (5/5 success, 3 moves, gap 0, convergence at
  the first checkpoint of 1,000 steps in all runs, hence bounded by the evaluation granularity).
  On large, under the frozen configuration (alpha 0.05, decay 50,000 steps), Q-Learning failed 5/5 and
  SARSA succeeded 5/5 with 9 moves (gap 2, strict convergence 0/5).

### Question 6. Why might Q-Learning converge to a different policy from SARSA?
**Status: partially supported. The mechanism is a hypothesis.**
- [T] Because the targets differ, the two methods estimate the value of different policies: Q-Learning
  of the greedy policy, SARSA of the epsilon-greedy behaviour policy. They can therefore settle on
  different greedy policies when exploration changes the value of risky states.
- [E] The difference is real on the large board only in some settings. Under configuration D SARSA
  succeeded 5/5 and Q-Learning 0/5 (pilot and final). Under configuration A both algorithms failed
  (SARSA 0/5, Q-Learning 0/5), and every one of the 10 runs traced (hpA) ended in the cycle. SARSA also
  failed with decay 80,000 (C) and alpha 0.2 (E) and succeeded in 2/5 runs with decay 20,000 (B).
- Consequence: SARSA "avoiding the cycle" is NOT a general property of the algorithm in these
  experiments; it depends on the hyperparameters (D improved SARSA but did not change Q-Learning).
- [H] The explanation that SARSA accounts for exploration risk near the snake is untested. The effect of
  the smaller learning rate of D is also untested (no ablation separates alpha from the decay length
  beyond the one-factor pilot).

### Question 7. How do the number and location of snakes and ladders affect learning?
**Status: PARTIALLY answered. To be completed with the modified-board experiment of Phase 11.**
- [E] The three boards have 3/3, 5/5 and 8/8 snakes and ladders. On the large board the specific
  placement contains a snake (99 -> 41) that sends the player just before two consecutive ladders
  (51 -> 72 and 78 -> 94). Every traced failed run uses exactly this structure
  (Section 5), so the placement, not an implementation error, is what creates the exploitable cycle.
- [E] No failure was observed on small and medium (all 50 runs of the five algorithms succeeded),
  although the existence or absence of positive cycles on those boards was not analysed separately.
- Limitation: the number and the location of snakes and ladders are not varied independently; only three
  fixed boards exist, and board size changes with them (see Question 9). No claim about the effect of
  the number of snakes or ladders alone can be made yet.
- Planned: a board with the same size and the cycle-creating placement removed, evaluated with the
  original reward, and an analytic check of positive cycles in the transition graph of each board.

### Question 8. Can the agent learn a good policy with fewer training episodes?
**Status: answered from existing logs, with caveats.**
Mean number of completed training episodes at the first checkpoint of the sustained good suffix
(standard convergence), from `results/comparison_table.csv`:

| Board | Q-Learning | SARSA | DQN | PPO | A2C |
|---|---:|---:|---:|---:|---:|
| small | 67.2 | 67.8 | 12,260 | 262.2 | 3,170.6 |
| medium | 39.6 | 42.2 | 12,248 | 4,743.2 | 431.6 |
| large | no run converged | 267.2 | 7,551 (1 run) | 682 (3 runs) | 1,925.2 |

- [E] Yes, on the deterministic boards a good policy is reached with few episodes: the tabular agents
  were already good at the first evaluation (1,000 environment steps), after about 40 to 68 episodes on
  small and medium, and SARSA on large after about 267 episodes. A2C needed about 430 to 3,200 episodes
  on small and medium and 1,925 on large. DQN needed far more (about 12,000 episodes on small and
  medium). In environment steps the same ordering holds (`results/comparison_table.csv`).
- Caveats: (i) the tabular values are bounded by the evaluation granularity (1,000 steps), so the true
  numbers may be smaller; (ii) the episode count at convergence depends on the length of the early
  episodes, which differs between algorithms, so steps are the fairer unit; (iii) the means are over
  converged runs only and the number of such runs is given in the table of Section 1 (large: DQN 1/5,
  PPO 3/5); (iv) these are the convergence points of runs trained with a fixed 100,000-step budget and an
  epsilon schedule tied to 50,000 steps, so they are not the result of re-training with a smaller budget,
  which was not done.
- [E, reading of `results/plots/curves_all_large.png`, not yet verified per seed] The mean success curve of
  Q-Learning on large reaches high values early and then falls to 0 between roughly 15,000 and 30,000
  steps. If confirmed per seed, a good policy can be found early and then lost, so that reaching a good
  policy with few episodes does not imply keeping it. This must be verified from the individual logs
  before it is stated as a finding.

### Question 9. What happens when the board size increases?
**Status: answered for the observed trends; the effect of size alone cannot be isolated.**
- [E] The reference difficulty grows with size: BFS minimum moves are 3, 3 and 7, and the Random Agent
  needs 16.3, 23.5 and 52.9 moves (success 1.00, 1.00, 0.99).
- [E] Learned performance degrades on the largest board only: all 50 runs on small and medium succeeded,
  while on large Q-Learning failed 5/5 and PPO 2/5; the BFS gap of the successful runs rose from 0
  (almost everywhere) to 2.0 (SARSA), 3.0 (DQN) and 0.4 (A2C) (`fig_board_size.png`, `fig_rl_vs_bfs.png`).
- [E] Convergence in steps does not grow monotonically with size for every algorithm (A2C: 14,600, 6,000
  and 29,200 steps on small, medium and large), so no general scaling law is claimed. Training time is
  nearly independent of size because the budget is fixed at 100,000 steps (tabular 5.1-6.4 s, DRL 58-72 s).
- Limitation: board size and the number and placement of snakes and ladders vary simultaneously, so their
  individual effects cannot yet be separated. In particular the failures on large are explained by the
  placement-induced cycle (Section 5), not necessarily by size itself.

### Question 10. How does the learned policy compare with the optimal policy obtained using BFS?
**Status: answered, with a distinction between two notions of optimality.**
- [T] BFS gives the minimum number of moves on the deterministic board. This is not the same as the
  maximum cumulative reward in the original MDP with a 200-step limit.
- [E] Minimum-move optimality (final policies, BFS gap = moves - BFS minimum):
  small and medium: 24 of 25 successful runs per board group are optimal (all 25 on medium; on small one
  DQN run had gap 2, mean gap 0.4); on large: A2C reached gap 0 in 4 of 5 runs (mean 0.4), PPO gap 0 in
  all 3 successful runs, SARSA gap 2 in 5/5 runs, DQN gaps 0, 3, 3, 5 and 4 (mean 3.0).
- [E] The 4 of 5 DQN final policies with gap above 2 alone prevent standard convergence for DQN on large
  (1/5); the low convergence rate is therefore explained by the final policy quality at the last
  checkpoint and not necessarily by oscillation.
- [E] Reward optimality is different: policies that never reach the goal on large obtain 946-967 reward,
  more than the BFS path (157). Thus BFS is optimal in moves but not in the return achievable within the
  horizon. The return-optimal policy has not been computed; exact dynamic programming on the known
  deterministic model would give it and is a candidate reference for Phase 11.
- BFS was used only for board validation and as a baseline; it was never used to train an agent.

## 3. Hyperparameter sensitivity

All selections used pilot seeds 0-4 on the large board and rules registered before running; final seeds
5-9 were never used for selection. All pilot runs are preserved (`docs/pilot_archive/`).

Tabular pilot (success of the final evaluation, 5 seeds per cell, `results/hp_pilot_per_algo.csv`):

| Config | alpha | decay steps | Q-Learning | SARSA |
|---|---:|---:|---:|---:|
| A | 0.1 | 50,000 | 0/5 | 0/5 |
| B | 0.1 | 20,000 | 0/5 | 2/5 |
| C | 0.1 | 80,000 | 0/5 | 0/5 |
| D (selected) | 0.05 | 50,000 | 0/5 | 5/5 |
| E | 0.2 | 50,000 | 0/5 | 0/5 |

D was selected by the pre-registered rule (highest mean success over both algorithms); the whole gain
comes from SARSA. D is not claimed to be optimal. Traces confirmed a +19 cycle in all 15 failed runs of
configurations A and D; the failed runs of B, C and E were flagged only by the heuristic
"success 0 and reward > 0" and were not traced individually.

DRL pilot (`results/drl_hp_summary.csv`, selection per algorithm):

| Algorithm | Config | Success | Mean BFS gap (successful runs) | Positive-cycle runs (traced) |
|---|---|---:|---:|---:|
| DQN | P0 (selected) | 5/5 | 3.4 | 0 |
| DQN | D1 (target update 1,000) | 1/5 | 8.0 (n=1) | 3 |
| DQN | D2 (learning rate 1e-3) | 0/5 | N/A | 5 |
| PPO | P0 (n_steps 1000) | 1/5 | 0.0 (n=1) | 4 |
| PPO | P1 (n_steps 500, selected) | 3/5 | 0.33 (n=3) | 2 |
| A2C | P0 (n_steps 5) | 5/5 | 1.8 | 0 |
| A2C | A1 (n_steps 20, selected) | 5/5 | 0.4 | 0 |

Findings [E]: DQN and PPO were sensitive to the tested settings (DQN D1 and D2 failed in most runs; PPO
P1 improved on P0), A2C succeeded 10/10 with both settings. One DQN D1 failure (seed 1) had no positive
cycle (net -1) and was not explained. The pilot and final results agree in direction for the selected
configurations (D, DQN P0, PPO P1, A2C A1), but with 5 seeds the PPO difference between P0 and P1 may be
due to chance [H]. The mean A2C P0 training time of the pilot (119 s) includes the benchmark run (217 s)
that was measured under different machine load; the final A2C runs took about 59-60 s. Timing is
therefore reported only as approximate.

## 4. Convergence

Definition and thresholds: `docs/convergence_definition.md`, registered before the final results were
computed. Results are in Section 1 and `results/plots/fig_convergence_rate.png`,
`fig_convergence_steps.png`.
- [E] Tabular agents on small and medium converge at the first checkpoint (1,000 steps) in 100% of runs;
  PPO and A2C converge later (A2C 6,000 to 14,600 steps; PPO 3,400 steps on small, 27,800 on medium);
  DQN needs about 56,000 steps (standard) on small and medium.
- [E] Non-converged runs are reported and kept in all comparisons: Q-Learning on large (0/5), DQN on large
  (4/5 not converged), PPO on large (2/5), SARSA on large under the strict definition (0/5), A2C on large
  under the strict definition (1/5), DQN on small under the strict definition (2/5).
- Limitation: sustained convergence over 3 checkpoints and the threshold gap <= 2 are heuristic choices;
  the evaluation interval is 1,000 steps. Convergence rate and mean convergence steps are reported
  separately because the mean is conditional on the converged runs only.

## 5. Confirmed reward exploitation cycles

All items below are [E] (traces of the saved greedy policies on the large board).
- Cycle: from square 94 the policy reaches 99 (snake to 41), moves to 45-47, reaches 51 (ladder to 72)
  and 78 (ladder to 94), then repeats. Net reward +19 per loop (-20 - 1 + 20 + 20). A failed run plays
  200 steps and obtains 946-967 reward.
- Tabular pilot: all 15 failed runs of configurations A and D traced to this cycle (net +19).
- DRL pilot: positive-cycle runs were PPO P0 4, PPO P1 2 (net +18 and +19), DQN D1 3 (net +13 to +18),
  DQN D2 5 (net +19).
- Final runs: Q-Learning seeds 5-9 and PPO seeds 8-9 on large, all net +19.
- No algorithm is immune in general: SARSA, DQN and A2C also cycled under some pilot settings, even
  though they did not in the final frozen configurations. The cause of the difference between algorithms
  and seeds is not established. PPO succeeded on seeds 5-7 and failed on seeds 8-9 with identical settings.
- Details and the pilot archive: `docs/findings_reward_cycle.md`.

## 6. Limitations

- Five seeds per cell, and a deterministic environment: seeds measure the stability of learning, not
  diversity of behaviour, and the final policies of several seeds coincide.
- Fixed boards: size, number and placement of snakes and ladders are confounded.
- Hyperparameters were tuned only on the large board and on a few one-factor changes; the same
  configuration was then used on small and medium.
- Final-evaluation success is a coarse binary metric per run; convergence is bounded by a 1,000-step
  evaluation interval.
- Training times mix a NumPy implementation (tabular) with Stable-Baselines3 on PyTorch (DRL) on one
  laptop, so they are not a like-for-like algorithmic cost.
- The standard deviation of a 0/1 success indicator is only a rough indication of spread, and
  ddof differs between the early pilot summaries (0) and the final tables (1).
- The return-optimal policy, the existence of positive cycles on small and medium, and all
  advanced-experiment questions (stochastic dice, dynamic boards, reward optimization, modified board) are
  not yet analysed.

## 7. Update plan after Phase 11

1. Questions 3 and 7: add the three controlled comparisons (original/original, original board with
   optimized reward, modified board with original reward) for all five algorithms.
2. Question 8: verify per seed the early success and later loss of Q-Learning on large, from the existing logs.
3. Question 9: if the modified board has the same size as large, separate size from placement.
4. Question 10: add the return-optimal reference policy by dynamic programming (no learning).
5. Re-state this document with the new tables and figures; keep the labels [E], [T], [H].