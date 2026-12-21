"""Trace the deterministic policy of saved DRL models and detect reward cycles.

Usage:
    python -m evaluation.trace_drl bench            (folder models/drl_bench, seed 0)
    python -m evaluation.trace_drl final 5 6 7 8 9  (folder models/drl, given seeds)
"""

import sys
from pathlib import Path

from evaluation.trace_cycles import find_cycle
from environments.snakes_ladders_env import SnakesLaddersEnv
from training.drl_callback import policy_table
from training.train_drl import ALGOS

ROOT = Path(__file__).resolve().parent.parent


def trace_table(table, board):
    env = SnakesLaddersEnv(board)
    obs, _ = env.reset(seed=0)
    squares, rewards, term, trunc = [1], [], False, False
    while not (term or trunc):
        obs, r, term, trunc, info = env.step(int(table[int(obs)]))
        squares.append(info["position"])
        rewards.append(r)
    return squares, rewards, term


def main(tag, seeds, board="large"):
    folder = "drl" if tag == "final" else f"drl_{tag}"
    n_states = SnakesLaddersEnv(board).board.num_squares
    print(f"{'algo':<6}{'seed':<5}{'success':<8}{'steps':<6}{'total':<8}cycle (squares) / net per loop")
    for algo, cls in ALGOS.items():
        for seed in seeds:
            path = ROOT / "models" / folder / f"{algo}_{board}_seed{seed}.zip"
            if not path.exists():
                print(f"[missing] {path}")
                continue
            model = cls.load(str(path), device="cpu")
            squares, rewards, term = trace_table(policy_table(model, n_states), board)
            cyc = None if term else find_cycle(squares, rewards)
            desc = "-" if cyc is None else f"{cyc[0]} / {cyc[1]:+.0f}"
            print(f"{algo:<6}{seed:<5}{str(term):<8}{len(rewards):<6}{sum(rewards):<8.0f}{desc}")


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "bench"
    seeds = [int(s) for s in sys.argv[2:]] or [0]
    main(tag, seeds)