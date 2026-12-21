# Smart Dice Board Game
## Reinforcement learning on deterministic Snakes and Ladders

### Introduction and objectives

Smart Dice turns a game of chance into a sequential decision problem by giving
the player control of the die. The objective is to reach the final square
quickly despite snakes, ladders and overshoot penalties. A finite environment
with an exact shortest-path baseline lets us measure whether reinforcement
learning discovers efficient routes and whether the supplied rewards support
the intended task. The project implements and compares two tabular methods,
three neural methods and two baselines on three fixed layouts.

### Environment and MDP

The underlying MDP is (S, A, P, R, γ). The state is the current square,
represented as a zero-indexed discrete observation. The action takes one of
six values, each mapped to a die value from 1 to 6. The transition model P is
deterministic. A valid die moves the player forward and resolves at most one
snake or ladder. An overshoot leaves the position unchanged. The terminal
state is square N. The 200-move evaluation limit is an external truncation.
For the base MDP the discount factor is γ = 0.99. See the [MDP specification](mdp.md).

| Transition event | Original reward |
|---|---:|
| Goal reached | +100 |
| Ladder | +20 |
| Ordinary move | −1 |
| Snake | −20 |
| Invalid overshoot | −10 |

### Methods and selection

Q-Learning is an off-policy temporal-difference method. Its bootstrap target
uses the maximum next-state action value. SARSA is on-policy and uses the
next action sampled by the behavior policy. Both are natural choices given
the small discrete state-action space. Their shared training loop allows an
empirical comparison of the two update targets. Both use exponential
epsilon-greedy exploration. See references 1 and 2.

DQN replaces the Q-table with a neural estimate and uses experience replay
and a target network. PPO trains an actor and critic and constrains the
policy update with a clipped ratio objective. A2C is the synchronous
advantage actor-critic implementation used here. These methods compare
off-policy neural value learning with on-policy neural actor-critic learning.
See references 3–6.

Random samples each die uniformly and serves as the pre-learning baseline.
BFS computes a minimum-move solution from the transition graph. It provides
a reference for evaluation and board validation.

### Methodology and hyperparameters

The primary experiment used five algorithms, three boards and five
independent training seeds (5–9) per cell. Each CPU run used exactly 100,000
environment steps. A separate environment evaluated greedy policies every
1,000 steps and at training completion. Since each greedy policy is
deterministic, one trajectory gives its evaluation outcome for a fixed board
and checkpoint. The Random baseline used 100 episodes per board.

Hyperparameters were selected on pilot seeds 0–4, then frozen. Both tabular
methods used α = 0.05 and exponential epsilon decay from 1 to 0.05 over
50,000 steps. The DRL studies selected DQN P0 (replay buffer 100,000), PPO P1
(rollout 500, batch size 100) and A2C A1 (rollout 20). The shared neural
architecture used two hidden layers of 64 units. See the [tabular protocol](final_tabular_config.md)
and [DRL protocol](final_drl_config.md).

### Final results

Each cell gives successful seeds, followed by mean moves among those
successes. N/A denotes a mean with zero successful runs.

| Board | BFS moves | Q-Learning | SARSA | DQN | PPO | A2C |
|---|---:|---:|---:|---:|---:|---:|
| Small | 3 | 5/5, 3.0 | 5/5, 3.0 | 5/5, 3.4 | 5/5, 3.0 | 5/5, 3.0 |
| Medium | 3 | 5/5, 3.0 | 5/5, 3.0 | 5/5, 3.0 | 5/5, 3.0 | 5/5, 3.0 |
| Large | 7 | 0/5, N/A | 5/5, 9.0 | 5/5, 10.0 | 3/5, 7.0 | 5/5, 7.4 |

Across 75 final runs, 68 succeeded and 57 matched BFS. The random player
averaged 16.3, 23.5 and 52.9 moves on successful episodes. Its success rates
were 100%, 100% and 99%, respectively. See the [comparison table](../results/comparison_table.csv),
[Random comparison](../results/plots/fig_rl_vs_random.png) and [BFS gap figure](../results/plots/fig_rl_vs_bfs.png).

### Convergence and reward exploitation

The registered standard performance threshold requires a successful greedy
episode within two moves of BFS. Strict convergence requires a BFS-optimal
episode. Either threshold must hold through the end of training for at least
three distinct checkpoints. On Large, standard convergence was 0/5 for
Q-Learning, 5/5 for SARSA, 1/5 for DQN, 3/5 for PPO and 5/5 for A2C.
All five Large Q-Learning runs had a winning checkpoint at step 1,000.
Their first persistent failures occurred between steps 17,000 and 30,000.

All seven failed final policies were replayed. The five Large Q-Learning and
two Large PPO policies collected +19 on each traversal of the same
four-transition reward structure. The snake sent them from 99 to 41.
A normal move then set up the ladder to 72 and the ladder to 94. The normal
landing varied across policies among squares 45, 46 and 47. All seven
episodes reached the 200-step cap. See the [Large learning curves](../results/plots/curves_all_large.png),
[convergence rates](../results/plots/fig_convergence_rate.png) and
[convergence definition](convergence_definition.md).

### Optional reward optimization

The registered extension keeps the board, seed pairing, training budget and
hyperparameters fixed. It assigns −1 to every non-goal move and +100 at the
goal. The known cycle earns −4 per traversal, and every cycle is strictly
negative under the alternative. With the original reward, seven of the 15
paired policies exploited positive cycles. With the alternative, all 15
policies completed the board in seven moves and satisfied both convergence
criteria. Q-Learning improved from 0/5 to 5/5 and PPO from 3/5 to 5/5. A2C
maintained 5/5 success and reduced its mean winning moves from 7.4 to 7.0.
See the [registered protocol and paired results](reward_optimization.md).

### Limitations and future work

Five seeds per cell support descriptive comparisons. The three layouts jointly
vary size and placement, and the deterministic setting measures stability
across trained policies. Hyperparameter selection focused on one layout and
a limited set of configurations. The measured convergence time is restricted
to a 1,000-step grid. Timing reflects the code, machine and CPU load used by
each run. Future work could use more seeds, additional fixed layouts with
controlled placement and exact model-based return analysis.

### Conclusion

All five algorithms reliably solved the two smaller boards. On Large, A2C
combined full success with a mean gap of 0.4 moves, while Q-Learning and PPO
produced failures whose returns exceeded that of the BFS route. These
experiments demonstrate why goal completion and path length should be
reported alongside cumulative reward. The [instructor analysis](analysis.md)
answers all ten questions and distinguishes the recorded outcomes from
theoretical explanations.

### References

1. Sutton, R. S., and Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. [Publisher](https://mitpress.mit.edu/9780262039246/reinforcement-learning/)
2. Watkins, C. J. C. H., and Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292. [Article](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf)
3. Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533. [Article](https://www.nature.com/articles/nature14236)
4. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. (2017). Proximal policy optimization algorithms. [Preprint](https://arxiv.org/abs/1707.06347)
5. Mnih, V., et al. (2016). Asynchronous methods for deep reinforcement learning. *Proceedings of the 33rd International Conference on Machine Learning*, 1928–1937. [Proceedings](https://proceedings.mlr.press/v48/mniha16.html)
6. Raffin, A., et al. (2021). Stable-Baselines3: Reliable reinforcement learning implementations. *Journal of Machine Learning Research*, 22(268), 1–8. [Article](https://jmlr.org/papers/v22/20-1364.html)
