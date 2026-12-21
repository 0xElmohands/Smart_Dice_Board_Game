"""Regression check for the registered alternative reward."""

from environments.snakes_ladders_env import load_board
from training.reward_optimization import validate_rewards


def test_uniform_step_penalty_and_known_loop():
    assert validate_rewards(load_board("large")) == 594
