# University demonstration guide

## Preparation

Install dependencies, run `python -m pytest -q` and confirm that final models
are available in `models/tabular` and `models/drl`. Launch the desktop app with
`python -m game`. Set playback to **0.5×** for individual transitions or **4×**
to reach an episode limit quickly.

## Suggested demonstration sequence

| Time | Configuration | Show |
|---|---|---|
| 0:00–1:00 | Small, Human | Start, select a die and point out the starting square, reward display and numbered path. Die 3 from square 1 reaches square 14 via the ladder on square 4. A ladder animation pauses at its entry before continuing to its exit. |
| 1:00–2:00 | Medium, Random, then BFS | Random chooses uniformly and the path varies between episodes. Reset, select BFS and use Step. BFS reaches square 50 in three moves. |
| 2:00–3:00 | Large, BFS, then A2C seed 5 | BFS provides the seven-move reference. A2C plays a deterministic policy loaded from its checkpoint. Use the moves counter to compare the two episodes. |
| 3:00–4:30 | Large, PPO seeds 5 and 8 | Seed 5 reaches the goal in seven moves. Seed 8 repeats the loop. Pause and step through the snake to square 41 and the ladders to 72 and 94. The live loop indicator shows +19 reward per traversal. |
| 4:30–5:30 | Large, Q-Learning and SARSA | Q-Learning repeats a positive cycle. SARSA takes nine moves to win under the frozen configuration. Switch to 4× to show the Q-Learning episode-limit status at 200 moves. |
| 5:30–6:30 | Saved comparison figures | Show BFS gaps, success rates and Large learning curves. Explain why winning moves count only successes and why a strong checkpoint can precede final failure. |

For a single saved-policy trajectory in the terminal:

```powershell
python -m evaluation.audit_final --board large --algo ppo --seed 8
```

## Discussion prompts

- The environment receives the chosen die value as a zero-based action. A
  ladder or snake resolves once per move. Exact landing on the last square
  terminates the episode. Reaching the external time limit truncates it.
- A greedy policy cannot escape a repeated square in this deterministic game.
  The same action leads to the same successor each time.
- The original reward lets a loop repeatedly collect ladder bonuses. The
  alternative penalizes each non-goal move and preserves a terminal bonus.
  Present the paired comparison using success, path length and convergence.
- The three fixed layouts vary in size, number of special squares and
  placement. The project measures performance on these layouts and has no
  independent causal estimate of the effect of board size.
