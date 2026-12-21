"""Replay saved final models and cross-check the original logs, tables and plots."""

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd

from environments.snakes_ladders_env import SnakesLaddersEnv
from evaluation.aggregate_final import ALGOS, ROOT, aggregate, collapse
from evaluation.trace_cycles import find_cycle, trace_policy
from game.policies import discover, load_policy
from visualization.comparison_plots import build_table


def audit():
    historical = ROOT / "results"
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp)
        aggregate(output)
        for name in ("final_all_runs.csv", "final_all_summary.csv", "baselines_summary.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(output / name), pd.read_csv(historical / name))

    runs = pd.read_csv(historical / "final_all_runs.csv")
    pd.testing.assert_frame_equal(build_table(runs), pd.read_csv(historical / "comparison_table.csv"),
                                  check_dtype=False)
    if len(runs) != 75 or not runs.env_steps.eq(100_000).all():
        raise ValueError("Expected 75 complete 100,000-step runs.")

    plot_dir = historical / "plots"
    stems = [f"curves_{group}_{board}" for group in ("all", "tabular", "drl")
             for board in runs.board.unique()]
    stems += ["fig_" + name for name in ("training_time", "convergence_rate", "convergence_steps",
                                        "board_size", "rl_vs_random", "rl_vs_bfs")]
    for stem in stems:
        for suffix, magic in (("png", b"\x89PNG\r\n\x1a\n"), ("pdf", b"%PDF")):
            with (plot_dir / f"{stem}.{suffix}").open("rb") as figure:
                if figure.read(len(magic)) != magic:
                    raise ValueError(f"Invalid figure: {stem}.{suffix}")

    optimal = runs[runs.success.eq(1) & runs.bfs_gap.eq(0)].groupby("board").size()
    print("Minimum-move finishes by board:", optimal.to_dict())
    for seed in range(5, 10):
        path = ROOT / "logs" / "tabular" / f"qlearning_large_seed{seed}.json"
        checkpoints = collapse(json.loads(path.read_text(encoding="utf-8"))["evals"])
        successful = [p for p in checkpoints if p["success_rate"] == 1]
        print(f"Q-Learning large seed {seed}: {len(successful)} winning checkpoints, "
              f"first {successful[0]['step']}, last {successful[-1]['step']}")

    for run in runs.itertuples():
        _, mode = ALGOS[run.algo]
        env = SnakesLaddersEnv(run.board)
        policy = load_policy(mode, env.board, discover(run.board, mode)[run.seed])
        squares, rewards, won = trace_policy(env, policy)
        if (won != bool(run.success) or sum(rewards) != run.reward
                or (won and len(rewards) != run.moves)
                or (not won and len(rewards) != env.max_episode_steps)):
            raise ValueError(f"Replay mismatch for {run.board}, {run.algo}, seed {run.seed}")
        if not won:
            cycle = find_cycle(squares, rewards)
            loop = cycle[0] + cycle[0][:1] if cycle else None
            print(f"{run.algo} {run.board} seed {run.seed}: {loop}, "
                  f"net {cycle[1] if cycle else 'N/A'}, return {sum(rewards):g}, {len(rewards)} moves")
    print("Verified all 75 saved final policies, three source tables, comparison table and 30 figures.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", choices=("small", "medium", "large"))
    parser.add_argument("--algo", choices=[value[1] for value in ALGOS.values()])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.board is None and args.algo is None and args.seed is None:
        audit()
        return
    if args.board is None or args.algo is None or args.seed is None:
        parser.error("--board, --algo and --seed must be supplied together")
    path = discover(args.board, args.algo).get(args.seed)
    if path is None:
        parser.error("No saved model matches the selection.")
    env = SnakesLaddersEnv(args.board)
    squares, rewards, won = trace_policy(env, load_policy(args.algo, env.board, path))
    print(f"{'Goal reached' if won else 'Episode limit reached'} | {len(rewards)} moves | return {sum(rewards):g}")
    print("Trajectory:", " -> ".join(map(str, squares)))
    if not won:
        print("Cycle (squares, net reward):", find_cycle(squares, rewards))


if __name__ == "__main__":
    main()
