"""Run the DRL hyperparameter pilot (large board, seeds 0-4) with resume support.

Examples:
    python -m training.run_drl_pilot --dry-run
    python -m training.run_drl_pilot --algos dqn
    python -m training.run_drl_pilot                (all algorithms)
Completed runs are skipped, so an interrupted experiment can simply be restarted.
"""

from __future__ import annotations

import argparse
import shutil
import json
import time
from pathlib import Path

from training.train_drl import ALGO_KWARGS, train_drl
from training.train_tabular import save_history

ROOT = Path(__file__).resolve().parent.parent
BOARD = "large"
STEPS = 100_000
EVAL_INTERVAL = 1_000
SEEDS = range(5)  # pilot seeds only; final seeds 5-9 are never used here

CONFIGS = {
    "dqn": {
        "P0": {},
        "D1": {"target_update_interval": 1000},
        "D2": {"learning_rate": 1e-3},
    },
    "ppo": {"P0": {}, "P1": {"n_steps": 500}},
    "a2c": {"P0": {}, "A1": {"n_steps": 20}},
}


def paths(algo: str, cfg: str, seed: int):
    stem = f"{algo}_{BOARD}_seed{seed}"
    model_dir = ROOT / "models" / "drl_hp" / f"{algo}_{cfg}"
    log_dir = ROOT / "logs" / "drl_hp" / f"{algo}_{cfg}"
    return stem, model_dir, log_dir


def is_done(algo, cfg, seed) -> bool:
    stem, model_dir, log_dir = paths(algo, cfg, seed)
    return (log_dir / f"{stem}.json").exists() and (model_dir / f"{stem}.zip").exists()


def bench_reusable(algo, cfg, seed) -> bool:
    """The seed-0 benchmark run can be reused for P0 if its settings match."""
    if cfg != "P0" or seed != 0:
        return False
    stem = f"{algo}_{BOARD}_seed0"
    log = ROOT / "logs" / "drl_bench" / f"{stem}.json"
    model = ROOT / "models" / "drl_bench" / f"{stem}.zip"
    if not (log.exists() and model.exists()):
        return False
    with open(log, encoding="utf-8") as f:
        h = json.load(f)
    same = (
        h.get("algo_kwargs") == ALGO_KWARGS[algo]
        and h.get("env_steps") == STEPS
        and h.get("eval_interval") == EVAL_INTERVAL
        and h.get("board") == BOARD
    )
    if not same:
        print(f"[warn] benchmark {stem} does not match P0 settings, it will be retrained")
    return same


def reuse_bench(algo, cfg, seed) -> None:
    stem, model_dir, log_dir = paths(algo, cfg, seed)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "models" / "drl_bench" / f"{stem}.zip", model_dir / f"{stem}.zip")
    shutil.copy2(ROOT / "logs" / "drl_bench" / f"{stem}.json", log_dir / f"{stem}.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algos", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--dry-run", action="store_true", help="only print the plan")
    a = p.parse_args()

    plan = []
    for algo in a.algos:
        for cfg, overrides in CONFIGS[algo].items():
            for seed in SEEDS:
                if is_done(algo, cfg, seed):
                    status = "done"
                elif bench_reusable(algo, cfg, seed):
                    status = "reuse"
                else:
                    status = "pending"
                plan.append((algo, cfg, seed, overrides, status))

    for algo in a.algos:
        rows = [r for r in plan if r[0] == algo]
        counts = {s: sum(r[4] == s for r in rows) for s in ("done", "reuse", "pending")}
        print(f"{algo}: {len(rows)} runs | done {counts['done']} | "
              f"reuse from bench {counts['reuse']} | pending {counts['pending']}")
    if a.dry_run:
        return

    for algo, cfg, seed, overrides, status in plan:
        stem, model_dir, log_dir = paths(algo, cfg, seed)
        tag = f"{algo} {cfg} seed{seed}"
        if status == "done":
            print(f"[skip] {tag}")
            continue
        if status == "reuse":
            reuse_bench(algo, cfg, seed)
            print(f"[reuse] {tag} (from benchmark, not retrained)")
            continue

        t0 = time.perf_counter()
        history, _ = train_drl(
            algo, BOARD, total_steps=STEPS, eval_interval=EVAL_INTERVAL, seed=seed,
            algo_kwargs=overrides, model_path=model_dir / stem,
        )
        history["pilot_config"] = cfg
        history["overrides"] = overrides
        history["total_time_seconds"] = time.perf_counter() - t0
        save_history(history, log_dir / f"{stem}.json")  # saved immediately

        final = history["evals"][-1]
        warn = "" if history["env_steps"] == STEPS else f" WARNING steps={history['env_steps']}"
        print(f"[done] {tag} | success {final['success_rate']} | moves {final['avg_moves_success']}"
                f" | reward {final['avg_reward']:.1f} | train {history['train_time_seconds']:.0f}s"
                f" | total {history['total_time_seconds']:.0f}s{warn}")


if __name__ == "__main__":
    main()