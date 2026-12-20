"""Evaluation callback and helpers shared by the DQN, PPO and A2C runs."""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from environments.snakes_ladders_env import SnakesLaddersEnv
from evaluation.evaluate import evaluate_policy

METRIC_KEYS = ("success_rate", "avg_moves_success", "avg_episode_length", "avg_reward", "bfs_gap")


def _clean(value):
    """Replace NaN by None so the history is valid JSON."""
    return None if isinstance(value, float) and math.isnan(value) else value


def policy_table(model, n_states: int) -> np.ndarray:
    """Greedy (deterministic) action for every state, from one batched predict."""
    actions, _ = model.predict(np.arange(n_states, dtype=np.int64), deterministic=True)
    table = np.asarray(actions, dtype=np.int64).reshape(-1)
    if table.shape != (n_states,):
        raise RuntimeError(f"Unexpected policy table shape {table.shape}.")
    return table


def evaluate_model(model, eval_env: SnakesLaddersEnv, step: int, episodes: int, previous=None):
    """Deterministic evaluation of a model. Returns (record, elapsed_seconds).

    The policy and the environment are deterministic, so the trajectory depends
    only on the greedy action table. If the table is identical to the previous
    evaluation, the previous metrics are reused instead of replaying the same game.
    """
    t0 = time.perf_counter()
    table = policy_table(model, eval_env.board.num_squares)
    digest = hashlib.sha1(table.tobytes()).hexdigest()
    if previous is not None and previous["policy_hash"] == digest:
        metrics = {k: previous[k] for k in METRIC_KEYS}
        reused = True
    else:
        result = evaluate_policy(eval_env, lambda obs: int(table[obs]), deterministic_policy=True)
        metrics = {
            "success_rate": result.success_rate,
            "avg_moves_success": _clean(result.avg_moves_success),
            "avg_episode_length": result.avg_episode_length,
            "avg_reward": result.avg_reward,
            "bfs_gap": _clean(result.bfs_gap),
        }
        reused = False
    record = {"step": step, "episodes": episodes, **metrics, "policy_hash": digest, "reused": reused}
    return record, time.perf_counter() - t0


class DRLEvalCallback(BaseCallback):
    """Evaluates every `eval_interval` training steps and records training episodes.

    Evaluation uses a separate environment, so it never consumes training steps.
    Assumes a single training environment.
    """

    def __init__(self, eval_env, eval_interval, initial_eval, checkpoint_interval=0, checkpoint_dir=None):
        super().__init__(verbose=0)
        self.eval_env = eval_env
        self.eval_interval = int(eval_interval)
        self.checkpoint_interval = int(checkpoint_interval)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.evals = [initial_eval]
        self.eval_time = 0.0
        self.episodes = {"end_step": [], "return": [], "length": [], "success": []}
        self._ret, self._len = 0.0, 0
        self._goal = eval_env.board.goal_square

    def _on_step(self) -> bool:
        reward = float(self.locals["rewards"][0])
        info = self.locals["infos"][0]
        self._ret += reward
        self._len += 1
        if bool(self.locals["dones"][0]):
            self.episodes["end_step"].append(self.num_timesteps)
            self.episodes["return"].append(self._ret)
            self.episodes["length"].append(self._len)
            self.episodes["success"].append(info.get("position") == self._goal)
            self._ret, self._len = 0.0, 0

        if self.num_timesteps % self.eval_interval == 0:
            record, dt = evaluate_model(
                self.model, self.eval_env, self.num_timesteps,
                len(self.episodes["length"]), previous=self.evals[-1],
            )
            self.evals.append(record)
            self.eval_time += dt
        if (
            self.checkpoint_interval > 0
            and self.checkpoint_dir is not None
            and self.num_timesteps % self.checkpoint_interval == 0
        ):
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.model.save(self.checkpoint_dir / f"step_{self.num_timesteps}")
        return True