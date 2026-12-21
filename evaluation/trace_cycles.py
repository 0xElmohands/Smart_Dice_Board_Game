"""Verify suspected reward cycles by tracing the deterministic policy of saved agents.

Usage:
    python -m evaluation.trace_cycles hpD hpA   (pilot folders, seeds 0-4)
    python -m evaluation.trace_cycles final     (final runs, seeds 5-9)
"""

import sys
from pathlib import Path

from algorithms.q_learning import QLearningAgent
from algorithms.sarsa import SarsaAgent
from environments.snakes_ladders_env import SnakesLaddersEnv

ROOT = Path(__file__).resolve().parent.parent
CLASSES = {"qlearning": QLearningAgent, "sarsa": SarsaAgent}


def trace(agent, board="large"):
    return trace_policy(SnakesLaddersEnv(board), agent.act)


def trace_policy(env, act):
    """Replay a deterministic policy through the supplied environment."""
    obs, _ = env.reset(seed=0)
    squares, rewards, term = [int(obs) + 1], [], False
    trunc = False
    while not (term or trunc):
        obs, r, term, trunc, info = env.step(act(int(obs)))
        squares.append(info["position"])
        rewards.append(r)
    return squares, rewards, term


def find_cycle(squares, rewards):
    """Return (cycle_squares, cycle_reward) for the first repeated square, else None."""
    first = {}
    for i, s in enumerate(squares):
        if s in first:
            j = first[s]
            return squares[j:i], sum(rewards[j:i])
        first[s] = i
    return None


def main(tags):
    print(f"{'config':<7}{'algo':<10}{'seed':<5}{'success':<8}{'steps':<6}{'total':<8}cycle (squares) / net per loop")
    for tag in tags:
        folder = "tabular" if tag == "final" else f"tabular_{tag}"
        seeds = range(5, 10) if tag == "final" else range(5)
        for algo, cls in CLASSES.items():
            for seed in seeds:
                path = ROOT / "models" / folder / f"{algo}_large_seed{seed}.npz"
                if not path.exists():
                    print(f"[missing] {path}")
                    continue
                squares, rewards, term = trace(cls.load(path))
                cyc = None if term else find_cycle(squares, rewards)
                desc = "-" if cyc is None else f"{cyc[0]} / {cyc[1]:+.0f}"
                print(f"{tag:<7}{algo:<10}{seed:<5}{str(term):<8}{len(rewards):<6}"
                        f"{sum(rewards):<8.0f}{desc}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["hpD", "hpA"])