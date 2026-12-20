"""Train DQN, PPO or A2C (Stable-Baselines3) on the Smart Dice Board Game.

Example:
    python -m training.train_drl --algo ppo --board small --steps 3000 --eval-interval 500 --tag smoke
"""

from __future__ import annotations

import argparse
import ast
import json
import time
from pathlib import Path

import torch
from stable_baselines3 import A2C, DQN, PPO

from environments.board import Board
from environments.rewards import ORIGINAL_REWARD, RewardConfig
from environments.snakes_ladders_env import BOARD_NAMES, SnakesLaddersEnv, load_board
from training.drl_callback import DRLEvalCallback, evaluate_model
from training.train_tabular import save_history

ROOT = Path(__file__).resolve().parent.parent
ALGOS = {"dqn": DQN, "ppo": PPO, "a2c": A2C}

# Preliminary algorithm-specific settings (validated in the pilot, changes are documented).
# buffer_size is changed from the SB3 default to equal the 100k training budget.
ALGO_KWARGS = {
    "dqn": {"train_freq": 4, "buffer_size": 100_000},
    "ppo": {"n_steps": 1000, "batch_size": 100},
    "a2c": {"n_steps": 5},
}

HP_ATTRS = (
    "learning_rate", "gamma", "batch_size", "buffer_size", "learning_starts", "train_freq",
    "gradient_steps", "target_update_interval", "exploration_fraction",
    "exploration_initial_eps", "exploration_final_eps", "n_steps", "n_epochs", "gae_lambda",
    "clip_range", "ent_coef", "vf_coef", "max_grad_norm", "normalize_advantage", "use_rms_prop",
)


def _jsonable(value):
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def read_hyperparameters(model) -> dict:
    """Actual hyperparameter values of the constructed model."""
    out = {}
    for name in HP_ATTRS:
        if hasattr(model, name):
            value = getattr(model, name)
            if callable(value):
                try:
                    value = value(1.0)
                except Exception:
                    value = repr(value)
            out[name] = _jsonable(value)
    return out


def train_drl(
    algo: str,
    board: Board | str,
    total_steps: int = 100_000,
    eval_interval: int = 1_000,
    max_episode_steps: int = 200,
    reward_config: RewardConfig = ORIGINAL_REWARD,
    seed: int = 0,
    gamma: float = 0.99,
    algo_kwargs: dict | None = None,
    model_path: str | Path | None = None,
    checkpoint_interval: int = 0,
    checkpoint_dir: str | Path | None = None,
):
    """Train one model. Returns (history, model)."""
    if algo not in ALGOS:
        raise ValueError(f"Unknown algorithm '{algo}'. Choose from {list(ALGOS)}.")
    if total_steps < 1 or eval_interval < 1:
        raise ValueError("total_steps and eval_interval must be at least 1.")
    board = load_board(board) if isinstance(board, str) else board
    kwargs = {**ALGO_KWARGS[algo], **(algo_kwargs or {})}

    torch.set_num_threads(1)  # tiny networks: one thread is faster and more reproducible
    env = SnakesLaddersEnv(board, reward_config, max_episode_steps)
    eval_env = SnakesLaddersEnv(board, reward_config, max_episode_steps)

    model = ALGOS[algo](
        "MlpPolicy", env, gamma=gamma, seed=seed, device="cpu", verbose=0,
        policy_kwargs={"net_arch": [64, 64]}, **kwargs,
    )

    initial, dt_initial = evaluate_model(model, eval_env, 0, 0)
    callback = DRLEvalCallback(eval_env, eval_interval, initial, checkpoint_interval, checkpoint_dir)

    t0 = time.perf_counter()
    model.learn(total_timesteps=total_steps, callback=callback, progress_bar=False)
    learn_wall = time.perf_counter() - t0

    # Final evaluation AFTER the last model update (periodic evaluations at the
    # last step happen before it for DQN and PPO).
    final, dt_final = evaluate_model(
        model, eval_env, model.num_timesteps, len(callback.episodes["length"]),
        previous=callback.evals[-1],
    )
    final["final"] = True
    evals = callback.evals + [final]

    if model_path is not None:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(model_path)

    history = {
        "algorithm": algo,
        "board": board.name,
        "seed": seed,
        "requested_steps": total_steps,
        "env_steps": int(model.num_timesteps),
        "callback_steps": int(callback.n_calls),
        "eval_interval": eval_interval,
        "max_episode_steps": max_episode_steps,
        "gamma": gamma,
        "algo_kwargs": {k: _jsonable(v) for k, v in kwargs.items()},
        "hyperparameters": read_hyperparameters(model),
        "train_time_seconds": learn_wall - callback.eval_time,
        "eval_time_seconds": dt_initial + callback.eval_time + dt_final,
        "episodes": callback.episodes,
        "evals": evals,
    }
    return history, model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo", choices=list(ALGOS), required=True)
    p.add_argument("--board", choices=BOARD_NAMES, required=True)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--eval-interval", type=int, default=1_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-interval", type=int, default=0)
    p.add_argument("--kw", nargs="*", default=[], help="algorithm overrides, e.g. n_steps=500")
    p.add_argument("--tag", default="")
    a = p.parse_args()

    overrides = {k: ast.literal_eval(v) for k, v in (item.split("=", 1) for item in a.kw)}
    suffix = f"_{a.tag}" if a.tag else ""
    stem = f"{a.algo}_{a.board}_seed{a.seed}"
    history, _ = train_drl(
        a.algo, a.board, total_steps=a.steps, eval_interval=a.eval_interval, seed=a.seed,
        algo_kwargs=overrides, model_path=ROOT / "models" / f"drl{suffix}" / stem,
        checkpoint_interval=a.checkpoint_interval,
        checkpoint_dir=ROOT / "models" / f"drl{suffix}" / f"{stem}_checkpoints",
    )
    save_history(history, ROOT / "logs" / f"drl{suffix}" / f"{stem}.json")

    final = history["evals"][-1]
    reused = sum(e["reused"] for e in history["evals"])
    print(f"{stem} | requested {history['requested_steps']} | actual env steps {history['env_steps']}")
    print(f"  train time {history['train_time_seconds']:.1f}s | eval time {history['eval_time_seconds']:.1f}s"
            f" | evaluations {len(history['evals'])} ({reused} reused)")
    print(f"  final: success {final['success_rate']} | moves {final['avg_moves_success']}"
            f" | reward {final['avg_reward']:.1f} | bfs_gap {final['bfs_gap']}")
    print(f"  hyperparameters: {history['hyperparameters']}")


if __name__ == "__main__":
    main()