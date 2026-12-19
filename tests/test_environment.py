"""Tests for the board, rewards and the Gymnasium environment."""

import pytest

from environments.board import Board
from environments.board_solver import solve_bfs
from environments.rewards import ORIGINAL_REWARD, compute_reward
from environments.snakes_ladders_env import BOARD_NAMES, SnakesLaddersEnv, load_board

EXPECTED = {"small": (30, 3, 3), "medium": (50, 5, 5), "large": (100, 8, 8)}


def make_board(n=10, ladders=None, snakes=None):
    return Board(name="t", num_squares=n, ladders=ladders or {}, snakes=snakes or {})


# ------------------------------------------------------------------ board
@pytest.mark.parametrize("name", BOARD_NAMES)
def test_board_sizes_and_counts(name):
    board = load_board(name)
    n, snakes, ladders = EXPECTED[name]
    assert (board.num_squares, len(board.snakes), len(board.ladders)) == (n, snakes, ladders)


@pytest.mark.parametrize("name", BOARD_NAMES)
def test_board_goal_reachable_by_bfs(name):
    assert solve_bfs(load_board(name)).reachable


def test_invalid_board_definitions_rejected():
    with pytest.raises(ValueError):
        make_board(ladders={5: 3})  # ladder going backward
    with pytest.raises(ValueError):
        make_board(snakes={3: 5})  # snake going forward
    with pytest.raises(ValueError):
        make_board(ladders={1: 5})  # touches start square
    with pytest.raises(ValueError):
        make_board(ladders={4: 10})  # touches goal square
    with pytest.raises(ValueError):
        make_board(ladders={3: 6}, snakes={6: 2})  # square reused


# ------------------------------------------------------------------ spaces
@pytest.mark.parametrize("name", BOARD_NAMES)
def test_spaces(name):
    env = SnakesLaddersEnv(name)
    assert env.observation_space.n == EXPECTED[name][0]
    assert env.action_space.n == 6


def test_reset_returns_start_observation():
    env = SnakesLaddersEnv("small")
    obs, info = env.reset(seed=0)
    assert obs == 0 and info["position"] == 1


# ------------------------------------------------------------------ movement
def test_normal_movement():
    env = SnakesLaddersEnv(make_board())
    env.reset()
    obs, reward, term, trunc, info = env.step(1)  # dice 2 -> square 3
    assert (obs, reward, term, trunc) == (2, -1.0, False, False)
    assert info["event"] == "normal" and info["position"] == 3


def test_ladder_transition():
    env = SnakesLaddersEnv(make_board(ladders={3: 8}))
    env.reset()
    obs, reward, _, _, info = env.step(1)  # lands on 3 -> 8
    assert info["position"] == 8 and obs == 7
    assert reward == ORIGINAL_REWARD.ladder and info["event"] == "ladder"


def test_snake_transition():
    env = SnakesLaddersEnv(make_board(snakes={4: 2}))
    env.reset()
    obs, reward, _, _, info = env.step(2)  # lands on 4 -> 2
    assert info["position"] == 2 and obs == 1
    assert reward == ORIGINAL_REWARD.snake and info["event"] == "snake"


# ------------------------------------------------------------------ invalid moves
def test_invalid_move_keeps_position_and_penalizes():
    env = SnakesLaddersEnv(make_board(n=10))
    env.reset()
    for _ in range(2):  # 1 -> 7 -> 13? dice 6 twice: second must be invalid
        obs, reward, term, trunc, info = env.step(5)
    assert info["invalid"] is True
    assert info["position"] == 7 and obs == 6
    assert reward == ORIGINAL_REWARD.invalid
    assert not term


def test_invalid_move_counts_toward_step_limit():
    env = SnakesLaddersEnv(make_board(n=10), max_episode_steps=3)
    env.reset()
    env.step(5)  # valid, square 7
    env.step(5)  # invalid
    _, _, term, trunc, _ = env.step(5)  # invalid, 3rd step
    assert trunc and not term


# ------------------------------------------------------------------ termination
def test_goal_termination_and_reward():
    env = SnakesLaddersEnv(make_board(n=7))
    env.reset()
    obs, reward, term, trunc, _ = env.step(5)  # 1 + 6 = 7 = goal
    assert term and not trunc
    assert reward == ORIGINAL_REWARD.goal and obs == 6


def test_truncation_at_max_steps():
    env = SnakesLaddersEnv(make_board(n=100), max_episode_steps=5)
    env.reset()
    for i in range(5):
        _, _, term, trunc, _ = env.step(0)
        assert not term
    assert trunc


def test_step_after_done_raises():
    env = SnakesLaddersEnv(make_board(n=7))
    env.reset()
    env.step(5)
    with pytest.raises(RuntimeError):
        env.step(0)


def test_invalid_action_value_raises():
    env = SnakesLaddersEnv("small")
    env.reset()
    with pytest.raises(ValueError):
        env.step(6)


# ------------------------------------------------------------------ rewards
def test_reward_precedence():
    r = ORIGINAL_REWARD
    assert compute_reward(r, invalid=True, reached_goal=True, landing_event="snake") == r.invalid
    assert compute_reward(r, invalid=False, reached_goal=True, landing_event="snake") == r.goal
    assert compute_reward(r, invalid=False, reached_goal=False, landing_event="snake") == r.snake
    assert compute_reward(r, invalid=False, reached_goal=False, landing_event="ladder") == r.ladder
    assert compute_reward(r, invalid=False, reached_goal=False, landing_event="normal") == r.normal
