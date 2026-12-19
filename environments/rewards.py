"""Reward functions.

The original instructor-specified reward is defined here and is used for all
primary experiments. Alternative rewards for the reward-optimization
experiments are added separately (Phase 11) and never modify ORIGINAL_REWARD.

Precedence (highest first): invalid > goal > snake > ladder > normal.
"""

from __future__ import annotations

from dataclasses import dataclass

from environments.board import EVENT_LADDER, EVENT_SNAKE


@dataclass(frozen=True)
class RewardConfig:
    """Reward value for each event."""

    goal: float
    ladder: float
    normal: float
    snake: float
    invalid: float


# Instructor-specified reward function.
ORIGINAL_REWARD = RewardConfig(
    goal=100.0,
    ladder=20.0,
    normal=-1.0,
    snake=-20.0,
    invalid=-10.0,
)

# Registry so experiments can select a reward by name.
REWARD_REGISTRY: dict[str, RewardConfig] = {
    "original": ORIGINAL_REWARD,
}


def compute_reward(
    config: RewardConfig,
    *,
    invalid: bool,
    reached_goal: bool,
    landing_event: str,
) -> float:
    """Return the reward for one step, applying the precedence rules."""
    if invalid:
        return config.invalid
    if reached_goal:
        return config.goal
    if landing_event == EVENT_SNAKE:
        return config.snake
    if landing_event == EVENT_LADDER:
        return config.ladder
    return config.normal
