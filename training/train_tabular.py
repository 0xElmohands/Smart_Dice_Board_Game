"""Training loop shared by Q-Learning and SARSA.

The budget is measured in environment steps. The same loop is used for both
algorithms; only the agent's bootstrap rule differs.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from algorithms.tabular_agent import TabularAgent
from environments.board import Board
from environments.rewards import ORIGINAL_REWARD, RewardConfig
from environments.snakes_ladders_env import SnakesLaddersEnv, load_board
from evaluation.evaluate import evaluate_policy


def _clean(value: float):
    """Replace NaN by None so the history is valid JSON and comparable."""
    return None if isinstance(value, float) and math.isnan(value) else value


def _evaluate(agent: TabularAgent, eval_env: SnakesLaddersEnv, step: int, episodes: int) -> dict:
    result = evaluate_policy(eval_env, agent.act, deterministic_policy=True)
    return {
        "step": step,
        "episodes": episodes,
        "epsilon": agent.epsilon,
        "success_rate": result.success_rate,
        "avg_moves_success": _clean(result.avg_moves_success),
        "avg_episode_length": result.avg_episode_length,
        "avg_reward": result.avg_reward,
        "bfs_gap": _clean(result.bfs_gap),
    }


def train_tabular(
    agent: TabularAgent,
    board: Board | str,
    total_steps: int = 100_000,
    eval_interval: int = 1_000,
    max_episode_steps: int = 200,
    reward_config: RewardConfig = ORIGINAL_REWARD,
    seed: int = 0,
) -> dict:
    """Train `agent` for `total_steps` environment steps and return the history."""
    board = load_board(board) if isinstance(board, str) else board
    if agent.n_states != board.num_squares:
        raise ValueError(
            f"Agent has {agent.n_states} states but the board has {board.num_squares} squares."
        )
    if total_steps < 1 or eval_interval < 1:
        raise ValueError("total_steps and eval_interval must be at least 1.")

    env = SnakesLaddersEnv(board, reward_config, max_episode_steps)
    eval_env = SnakesLaddersEnv(board, reward_config, max_episode_steps)

    episodes = {"end_step": [], "return": [], "length": [], "success": []}
    evals = [_evaluate(agent, eval_env, 0, 0)]
    eval_time = 0.0
    started = time.perf_counter()

    obs, _ = env.reset(seed=seed)
    obs = int(obs)
    action = agent.select_action(obs)
    ep_return, ep_length = 0.0, 0

    while agent.total_steps < total_steps:
        next_obs, reward, terminated, truncated, _ = env.step(action)
        next_obs = int(next_obs)
        # No next action after a real terminal state. After truncation we still
        # pick one, so that the update can bootstrap from the next state.
        next_action = None if terminated else agent.select_action(next_obs)
        agent.update(obs, action, reward, next_obs, next_action, terminated)
        ep_return += reward
        ep_length += 1

        if terminated or truncated:
            episodes["end_step"].append(agent.total_steps)
            episodes["return"].append(ep_return)
            episodes["length"].append(ep_length)
            episodes["success"].append(bool(terminated))
            obs = int(env.reset()[0])
            action = agent.select_action(obs)
            ep_return, ep_length = 0.0, 0
        else:
            obs, action = next_obs, next_action

        if agent.total_steps % eval_interval == 0:
            t0 = time.perf_counter()
            evals.append(_evaluate(agent, eval_env, agent.total_steps, len(episodes["length"])))
            eval_time += time.perf_counter() - t0

    if evals[-1]["step"] != agent.total_steps:
        t0 = time.perf_counter()
        evals.append(_evaluate(agent, eval_env, agent.total_steps, len(episodes["length"])))
        eval_time += time.perf_counter() - t0

    elapsed = time.perf_counter() - started
    return {
        "algorithm": type(agent).__name__,
        "board": board.name,
        "seed": seed,
        "total_steps": agent.total_steps,
        "eval_interval": eval_interval,
        "max_episode_steps": max_episode_steps,
        "agent_config": agent.config(),
        "train_time_seconds": elapsed - eval_time,
        "eval_time_seconds": eval_time,
        "episodes": episodes,
        "evals": evals,
    }


def save_history(history: dict, path: str | Path) -> Path:
    """Write a training history to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return path
