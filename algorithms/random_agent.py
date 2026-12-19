"""Random agent: the pre-learning baseline."""

from __future__ import annotations

import numpy as np


class RandomAgent:
    """Chooses a uniformly random dice value (action) at every step."""

    is_deterministic = False

    def __init__(self, n_actions: int = 6, seed: int | None = None) -> None:
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, obs: int) -> int:
        return int(self.rng.integers(self.n_actions))
