"""Shared evaluation function used by every agent and algorithm."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from environments.board_solver import solve_bfs
from environments.snakes_ladders_env import SnakesLaddersEnv


@dataclass
class EvalResult:
    n_episodes: int
    success_rate: float
    avg_moves_success: float  # NaN if no episode succeeded
    avg_episode_length: float  # includes unsuccessful episodes
    avg_reward: float
    bfs_min_moves: int
    bfs_gap: float  # avg_moves_success - bfs_min_moves (NaN if no success)

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_policy(
    env: SnakesLaddersEnv,
    act_fn: Callable[[int], int],
    n_episodes: int = 100,
    deterministic_policy: bool = False,
    seed: int = 0,
) -> EvalResult:
    """Run n_episodes and collect metrics.

    The environment is deterministic, so a deterministic policy gives identical
    episodes. In that case a single episode is run and counted as the result,
    instead of pretending that repeated copies are independent samples.
    """
    episodes = 1 if deterministic_policy else n_episodes
    successes, moves_success, lengths, rewards = 0, [], [], []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total, steps, terminated, truncated = 0.0, 0, False, False
        while not (terminated or truncated):
            obs, reward, terminated, truncated, _ = env.step(act_fn(int(obs)))
            total += reward
            steps += 1
        rewards.append(total)
        lengths.append(steps)
        if terminated:
            successes += 1
            moves_success.append(steps)

    bfs_min = solve_bfs(env.board).min_moves
    avg_moves = float(np.mean(moves_success)) if moves_success else float("nan")
    return EvalResult(
        n_episodes=episodes,
        success_rate=successes / episodes,
        avg_moves_success=avg_moves,
        avg_episode_length=float(np.mean(lengths)),
        avg_reward=float(np.mean(rewards)),
        bfs_min_moves=bfs_min,
        bfs_gap=avg_moves - bfs_min if moves_success else float("nan"),
    )
