# Finding: Positive Reward Cycle on the Large Board

Status: observed in a pilot (2 seeds). To be confirmed on the full 5-seed runs.

## Setup of the pilot
- Boards: small, medium, large. Algorithms: Q-Learning, SARSA. Seeds: 0 and 1.
- 30,000 environment steps, epsilon decay over 15,000 steps, eval every 1,000 steps.
- Original reward function and original boards (decision: Option A).
- Archive: `docs/pilot_archive/tabular_pilot_phase5.zip`.
- These settings are pilot settings, not the final experimental settings.

## Observed results (final deterministic evaluation, large board)
| Algorithm | Seeds | Success rate | Avg. reward |
|---|---|---:|---:|
| Q-Learning | 0, 1 | 0.0 | 967.0 |
| SARSA | 0, 1 | 1.0 (9 moves) | 155.0 |

Small and medium boards: both algorithms reached success 1.0 with 3 moves (the BFS optimum).

## The cycle (trace of the Q-Learning seed 0 policy, steps 13-16)
| Step | Dice | Landing square | Event | Reward |
|---:|---:|---:|---|---:|
| 13 | 5 | 99 -> 41 | snake | -20 |
| 14 | 5 | 46 | normal | -1 |
| 15 | 5 | 51 -> 72 | ladder | +20 |
| 16 | 6 | 78 -> 94 | ladder | +20 |

Net reward per cycle: -20 - 1 + 20 + 20 = +19 over 4 steps. From the following
square (94) the policy again moves to 99 and the cycle repeats.

The reward of 967 over 200 steps is consistent with this cycle (about 19/4 per
step, roughly 950, plus the initial approach). This is an approximate check, not
an exact reconstruction.

## Interpretation
- The environment code is not the cause: rewards and transitions follow the specified tables.
- The board has a snake (99 -> 41) that sends the player to just before two
  consecutive ladders (51 -> 72 and 78 -> 94). With the original rewards the
  snake penalty (-20) is smaller than the two ladder rewards (+40).
- A policy that cycles can collect more reward than finishing (+100 once, then
  the episode ends). This is reward exploitation: maximum cumulative reward is
  different from reaching the goal in the minimum number of moves.
- A rough discounted-value estimate for the cycle with gamma = 0.99 is about
  19/4 / (1 - 0.99) = 475, above 100. This is a theoretical estimate, not a measurement.

## What is NOT established yet
- Whether SARSA avoids the cycle in general. Only 2 seeds were run; the result
  must be confirmed across 5 independent seeds before any claim is made.
- Whether the other algorithms (DQN, PPO, A2C) exploit the cycle.
- Whether the cycle appears on the medium board (it did not in the pilot).
- The reason for the SARSA/Q-Learning difference. A possible explanation (SARSA
  accounts for exploration near the snake) is only a hypothesis.

## Decisions
- Primary experiments keep the original large board and the original reward function.
- Advanced experiments change one factor at a time, for all five algorithms:
  1. Original board + original reward (baseline).
  2. Original board + optimized reward function.
  3. Modified board + original reward.
- Related report questions: 3 (reward effect), 7 (snake/ladder placement), 10 (BFS comparison).