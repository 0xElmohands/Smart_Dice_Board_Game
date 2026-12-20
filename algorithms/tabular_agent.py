"""Base class for tabular agents (Q-Learning and SARSA).

Shared parts: Q-table, epsilon-greedy exploration with an epsilon schedule that
depends on the number of environment steps, TD update with correct
bootstrapping, and saving/loading.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

EPSILON_SCHEDULES = ("exponential", "linear")


class TabularAgent(ABC):
    """Tabular action-value agent with epsilon-greedy exploration.

    Observations are integer states (0..n_states-1) and actions are integers
    (0..n_actions-1). Epsilon decays with the number of environment steps taken
    (total_steps), which is incremented inside update().
    """

    # act() is a deterministic greedy policy (ties broken by lowest index).
    is_deterministic = True

    def __init__(
        self,
        n_states: int,
        n_actions: int = 6,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay_steps: int = 50_000,  # placeholder, validated in the pilot
        epsilon_schedule: str = "exponential",
        initial_q: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if n_states < 1 or n_actions < 1:
            raise ValueError("n_states and n_actions must be at least 1.")
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1].")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1].")
        if not 0.0 <= epsilon_min <= epsilon_start <= 1.0:
            raise ValueError("Require 0 <= epsilon_min <= epsilon_start <= 1.")
        if epsilon_decay_steps < 1:
            raise ValueError("epsilon_decay_steps must be at least 1.")
        if epsilon_schedule not in EPSILON_SCHEDULES:
            raise ValueError(f"epsilon_schedule must be one of {EPSILON_SCHEDULES}.")
        if epsilon_schedule == "exponential" and epsilon_min <= 0.0:
            raise ValueError("The exponential schedule requires epsilon_min > 0.")

        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay_steps = int(epsilon_decay_steps)
        self.epsilon_schedule = epsilon_schedule
        self.initial_q = float(initial_q)
        self.seed = seed

        self.q_table = np.full((self.n_states, self.n_actions), self.initial_q, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.total_steps = 0

    # ------------------------------------------------------------ exploration
    def epsilon_at(self, step: int) -> float:
        """Epsilon after `step` environment steps (constant after decay ends)."""
        frac = min(max(step, 0) / self.epsilon_decay_steps, 1.0)
        if self.epsilon_schedule == "linear":
            return self.epsilon_start + (self.epsilon_min - self.epsilon_start) * frac
        return self.epsilon_start * (self.epsilon_min / self.epsilon_start) ** frac

    @property
    def epsilon(self) -> float:
        return self.epsilon_at(self.total_steps)

    def greedy_action(self, state: int, random_ties: bool = False) -> int:
        """Best action for a state; optionally break ties at random."""
        q_values = self.q_table[state]
        if random_ties:
            best = np.flatnonzero(q_values == q_values.max())
            return int(self.rng.choice(best))
        return int(np.argmax(q_values))

    def select_action(self, state: int) -> int:
        """Epsilon-greedy action used during training."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(state, random_ties=True)

    def act(self, obs: int) -> int:
        """Deterministic greedy action used during evaluation."""
        return self.greedy_action(int(obs), random_ties=False)

    # ----------------------------------------------------------------- learning
    @abstractmethod
    def _bootstrap_value(self, next_state: int, next_action: int | None) -> float:
        """Value of the next state used in the TD target (algorithm specific)."""

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        next_action: int | None,
        terminated: bool,
    ) -> float:
        """One TD update. Returns the TD error.

        terminated=True  -> target = reward (no bootstrapping).
        terminated=False -> target = reward + gamma * bootstrap value. This
        includes truncated episodes, because a time limit is not a real terminal
        state. Callers must therefore pass `terminated`, never
        `terminated or truncated`.
        """
        if terminated:
            target = reward
        else:
            target = reward + self.gamma * self._bootstrap_value(next_state, next_action)
        td_error = target - self.q_table[state, action]
        self.q_table[state, action] += self.alpha * td_error
        self.total_steps += 1
        return float(td_error)

    # --------------------------------------------------------------- persistence
    def config(self) -> dict:
        return {
            "algorithm": type(self).__name__,
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon_start": self.epsilon_start,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay_steps": self.epsilon_decay_steps,
            "epsilon_schedule": self.epsilon_schedule,
            "initial_q": self.initial_q,
            "seed": self.seed,
        }

    def save(self, path: str | Path) -> Path:
        """Save the Q-table, step counter and hyperparameters to a .npz file."""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_name(path.name + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            q_table=self.q_table,
            total_steps=np.int64(self.total_steps),
            config=np.array(json.dumps(self.config())),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "TabularAgent":
        """Load an agent saved with save(). Must be called on the same class."""
        with np.load(Path(path), allow_pickle=False) as data:
            params = json.loads(str(data["config"]))
            q_table = data["q_table"].copy()
            total_steps = int(data["total_steps"])
        algorithm = params.pop("algorithm")
        if algorithm != cls.__name__:
            raise ValueError(f"File contains a {algorithm} agent, not {cls.__name__}.")
        agent = cls(**params)
        agent.q_table = q_table
        agent.total_steps = total_steps
        return agent
