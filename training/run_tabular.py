"""Train Q-Learning and SARSA on one or more boards with several seeds.

Example (small pilot):
    python -m training.run_tabular --boards small --seeds 2 --steps 20000
Full primary run:
    python -m training.run_tabular
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from algorithms.q_learning import QLearningAgent
from algorithms.sarsa import SarsaAgent
from environments.snakes_ladders_env import BOARD_NAMES, load_board
from training.train_tabular import save_history, train_tabular

ALGORITHMS = {"qlearning": QLearningAgent, "sarsa": SarsaAgent}
ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--boards", nargs="+", default=list(BOARD_NAMES), choices=BOARD_NAMES)
    p.add_argument("--algos", nargs="+", default=list(ALGORITHMS), choices=list(ALGORITHMS))
    p.add_argument("--seeds", type=int, default=5, help="number of seeds (0..n-1)")
    p.add_argument("--seed-start", type=int, default=0, help="first seed (seeds: start..start+n-1)")
    p.add_argument("--steps", type=int, default=100_000, help="environment steps per run")
    p.add_argument("--eval-interval", type=int, default=1_000)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--epsilon-start", type=float, default=1.0)
    p.add_argument("--epsilon-min", type=float, default=0.05)
    p.add_argument("--decay-steps", type=int, default=50_000)
    p.add_argument("--schedule", choices=("exponential", "linear"), default="exponential")
    p.add_argument("--max-episode-steps", type=int, default=200)
    p.add_argument("--tag", default="", help="optional suffix for output folders (pilots)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    suffix = f"_{a.tag}" if a.tag else ""
    model_dir = ROOT / "models" / f"tabular{suffix}"
    log_dir = ROOT / "logs" / f"tabular{suffix}"
    summary: dict[tuple[str, str], list[dict]] = {}

    for board_name in a.boards:
        board = load_board(board_name)
        for algo_name in a.algos:
            for seed in range(a.seed_start, a.seed_start + a.seeds):
                stem = f"{algo_name}_{board_name}_seed{seed}"
                hist_path = log_dir / f"{stem}.json"
                if hist_path.exists() and not a.overwrite:
                    print(f"[skip] {stem} (exists, use --overwrite)")
                    continue
                agent = ALGORITHMS[algo_name](
                    n_states=board.num_squares,
                    alpha=a.alpha,
                    gamma=a.gamma,
                    epsilon_start=a.epsilon_start,
                    epsilon_min=a.epsilon_min,
                    epsilon_decay_steps=a.decay_steps,
                    epsilon_schedule=a.schedule,
                    seed=seed,
                )
                history = train_tabular(
                    agent, board, total_steps=a.steps, eval_interval=a.eval_interval,
                    max_episode_steps=a.max_episode_steps, seed=seed,
                )
                agent.save(model_dir / stem)
                save_history(history, hist_path)
                final = history["evals"][-1]
                summary.setdefault((board_name, algo_name), []).append(
                    {**final, "train_time": history["train_time_seconds"]}
                )
                print(f"[done] {stem} | success {final['success_rate']} | "
                        f"moves {final['avg_moves_success']} | reward {final['avg_reward']:.1f} | "
                        f"time {history['train_time_seconds']:.1f}s")

    if summary:
        print("\nFinal-evaluation summary (mean +- std over the seeds run in this call)")
        for (board_name, algo_name), rows in summary.items():
            def ms(key):
                vals = [r[key] for r in rows if r[key] is not None]
                if not vals:
                    return "n/a"
                return f"{np.mean(vals):.2f} +- {np.std(vals):.2f}"
            print(f"{board_name:<7} {algo_name:<9} n={len(rows)} success {ms('success_rate')} | "
                    f"moves {ms('avg_moves_success')} | reward {ms('avg_reward')} | "
                    f"time {ms('train_time')}s")


if __name__ == "__main__":
    main()
