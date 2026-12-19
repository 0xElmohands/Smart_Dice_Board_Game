"""Tests for baseline agents and the shared evaluation function."""

import math

import pytest

from algorithms.bfs_agent import BFSAgent
from algorithms.random_agent import RandomAgent
from environments.board_solver import solve_bfs
from environments.snakes_ladders_env import BOARD_NAMES, SnakesLaddersEnv, load_board
from evaluation.evaluate import evaluate_policy


@pytest.mark.parametrize("name", BOARD_NAMES)
def test_bfs_agent_is_optimal(name):
    board = load_board(name)
    result = evaluate_policy(
        SnakesLaddersEnv(board), BFSAgent(board).act, deterministic_policy=True
    )
    assert result.success_rate == 1.0
    assert result.avg_moves_success == solve_bfs(board).min_moves
    assert result.bfs_gap == 0.0
    assert result.n_episodes == 1


def test_random_agent_seed_reproducibility():
    env = SnakesLaddersEnv("small")
    a = evaluate_policy(env, RandomAgent(seed=7).act, n_episodes=20)
    b = evaluate_policy(env, RandomAgent(seed=7).act, n_episodes=20)
    assert a.to_dict() == b.to_dict()


def test_random_agent_actions_in_range():
    agent = RandomAgent(seed=0)
    assert all(0 <= agent.act(0) <= 5 for _ in range(200))


def test_evaluate_reports_nan_when_no_success():
    env = SnakesLaddersEnv("large", max_episode_steps=2)
    result = evaluate_policy(env, lambda obs: 0, n_episodes=5)
    assert result.success_rate == 0.0
    assert math.isnan(result.avg_moves_success)
    assert result.avg_episode_length == 2.0
