"""Gymnasium environment for the Smart Dice Board Game (deterministic dice)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from environments.board import EVENT_NORMAL, Board
from environments.rewards import ORIGINAL_REWARD, RewardConfig, compute_reward

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
BOARD_NAMES = ("small", "medium", "large")


def load_board(name: str) -> Board:
    """Load one of the fixed boards by name."""
    if name not in BOARD_NAMES:
        raise ValueError(f"Unknown board '{name}'. Choose from {BOARD_NAMES}.")
    return Board.from_json(CONFIG_DIR / f"board_{name}.json")


class SnakesLaddersEnv(gym.Env):
    """Snakes and Ladders where the agent chooses the dice value (1-6).

    Observation: Discrete(N), zero-indexed (observation = square - 1).
    Action: Discrete(6), dice value = action + 1.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        board: Board | str = "small",
        reward_config: RewardConfig = ORIGINAL_REWARD,
        max_episode_steps: int = 200,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.board = load_board(board) if isinstance(board, str) else board
        self.reward_config = reward_config
        self.max_episode_steps = int(max_episode_steps)
        if self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be at least 1.")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode}")
        self.render_mode = render_mode

        self.observation_space = spaces.Discrete(self.board.num_squares)
        self.action_space = spaces.Discrete(6)

        self._position = self.board.start_square
        self._steps = 0
        self._done = True  # forces reset() before the first step()
        self._last_info: dict[str, Any] = {}

    # ------------------------------------------------------------------ helpers
    def _obs(self) -> np.int64:
        return np.int64(self._position - 1)

    def _info(self, dice: int, event: str, invalid: bool) -> dict[str, Any]:
        return {
            "position": self._position,
            "dice": dice,
            "event": event,
            "invalid": invalid,
            "moves": self._steps,
        }

    # ------------------------------------------------------------------ Gym API
    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.int64, dict[str, Any]]:
        super().reset(seed=seed)  # seeds self.np_random (unused until random dice)
        self._position = self.board.start_square
        self._steps = 0
        self._done = False
        self._last_info = self._info(dice=0, event=EVENT_NORMAL, invalid=False)
        return self._obs(), dict(self._last_info)

    def step(self, action: int) -> tuple[np.int64, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("Episode is over. Call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}; expected an integer in 0..5.")

        dice = int(action) + 1
        self._steps += 1
        invalid = not self.board.is_valid_move(self._position, dice)

        event = EVENT_NORMAL
        reached_goal = False
        if not invalid:
            landing = self._position + dice
            self._position, event = self.board.resolve_landing(landing)
            reached_goal = self._position == self.board.goal_square

        reward = compute_reward(
            self.reward_config,
            invalid=invalid,
            reached_goal=reached_goal,
            landing_event=event,
        )
        terminated = reached_goal
        truncated = (not terminated) and self._steps >= self.max_episode_steps
        self._done = terminated or truncated

        info = self._info(dice, event, invalid)
        self._last_info = info
        if self.render_mode == "ansi":
            self.render()
        return self._obs(), float(reward), terminated, truncated, info

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        n = self.board.num_squares
        return (
            f"Board '{self.board.name}' | square {self._position}/{n} | "
            f"moves {self._steps} | last event: {self._last_info.get('event')}"
        )

    def close(self) -> None:
        pass
