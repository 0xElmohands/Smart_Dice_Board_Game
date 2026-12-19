# MDP Formulation: Smart Dice Board Game

## Definition
The game is modeled as a finite, episodic Markov Decision Process (S, A, P, R, gamma).

| Component | Definition |
|---|---|
| State space S | Current square s in {1, ..., N}. Observation is `Discrete(N)`, zero-indexed (obs = s - 1). |
| Action space A | Dice value d in {1, ..., 6}. Action is `Discrete(6)`, d = action + 1. |
| Transition P | Deterministic. If s + d > N the move is invalid and the state is unchanged. Otherwise the player lands on s + d, then a ladder moves it forward or a snake moves it backward. |
| Reward R | Original instructor reward: goal +100, ladder +20, normal -1, snake -20, invalid -10. |
| Terminal state | Square N (termination). |
| Discount gamma | Configurable, initially 0.99. |
| Time limit | Truncation after `max_episode_steps` (default 200) steps. Invalid moves count as steps. |

## Reward precedence
invalid > goal > snake > ladder > normal.

## Why this is an MDP (Report Question 1)
The next state and the reward depend only on the current square and the chosen dice value, not on the history of earlier moves. This is the Markov property. The step counter used for truncation is a time limit applied by the environment and is not part of the state.

## State space vs. action space (Report Question 2)
The state space describes where the agent is (N possible squares). The action space describes what the agent can choose (6 dice values). The agent observes the state, selects an action, and the environment returns the next state and a reward.

## Board validity rules
- Squares 1 and N cannot be part of any snake or ladder.
- Each square is used at most once as a start or an end.
- Ladders go forward, snakes go backward.
- The goal must be reachable (validated with BFS; BFS is never used for training).
