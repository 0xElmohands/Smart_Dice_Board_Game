"""Run the 45 final DRL experiments (seeds 5-9) with frozen settings and resume support.

Examples:
    python -m training.run_drl_final --dry-run
    python -m training.run_drl_final --algos a2c
    python -m training.run_drl_final
Completed runs are skipped, so an interrupted experiment can simply be restarted.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from environments.snakes_ladders_env import BOARD_NAMES
from training.train_drl import train_drl
from training.train_tabular import save_history

ROOT = Path(__file__).resolve().parent.parent
STEPS = 100_000
EVAL_INTERVAL = 1_000
SEEDS = range(5, 10)  # final seeds, independent of the pilot seeds 0-4

# Frozen by docs/final_drl_config.md (ALGO_KWARGS defaults + selected overrides).
FROZEN_OVERRIDES = {
    "dqn": {},                  # P0
    "ppo": {"n_steps": 500},    # P1
    "a2c": {"n_steps": 20},     # A1
}


def run_paths(algo: str, board: str, seed: int, tag: str = ""):
    stem = f"{algo}_{board}_seed{seed}"
    folder = f"drl_{tag}" if tag else "drl"
    return stem, ROOT / "models" / folder, ROOT / "logs" / folder


def is_done(algo, board, seed, tag="") -> bool:
    stem, model_dir, log_dir = run_paths(algo, board, seed, tag)
    return (log_dir / f"{stem}.json").exists() and (model_dir / f"{stem}.zip").exists()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algos", nargs="+", default=list(FROZEN_OVERRIDES), choices=list(FROZEN_OVERRIDES))
    p.add_argument("--boards", nargs="+", default=list(BOARD_NAMES), choices=BOARD_NAMES)
    p.add_argument("--tag", default="", help="output-folder suffix for reproduction runs")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.tag and not a.tag.replace("-", "").replace("_", "").isalnum():
        p.error("--tag must use letters, numbers, hyphens or underscores")

    plan = [(algo, board, seed) for board in a.boards for algo in a.algos for seed in SEEDS]
    pending = [r for r in plan if not is_done(*r, a.tag)]
    print(f"{len(plan)} runs | done {len(plan) - len(pending)} | pending {len(pending)}")
    if a.dry_run:
        return

    for algo, board, seed in plan:
        stem, model_dir, log_dir = run_paths(algo, board, seed, a.tag)
        if is_done(algo, board, seed, a.tag):
            print(f"[skip] {stem}")
            continue
        t0 = time.perf_counter()
        history, _ = train_drl(
            algo, board, total_steps=STEPS, eval_interval=EVAL_INTERVAL, seed=seed,
            algo_kwargs=FROZEN_OVERRIDES[algo], model_path=model_dir / stem,
        )
        history["total_time_seconds"] = time.perf_counter() - t0
        history["overrides"] = FROZEN_OVERRIDES[algo]
        save_history(history, log_dir / f"{stem}.json")  # saved immediately
        final = history["evals"][-1]
        warn = "" if history["env_steps"] == STEPS else f" WARNING steps={history['env_steps']}"
        print(f"[done] {stem} | success {final['success_rate']} | moves {final['avg_moves_success']}"
                f" | reward {final['avg_reward']:.1f} | train {history['train_time_seconds']:.0f}s"
                f" | total {history['total_time_seconds']:.0f}s{warn}")


if __name__ == "__main__":
    main()