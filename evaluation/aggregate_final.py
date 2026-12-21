"""Unified aggregation of the 75 final runs (seeds 5-9) plus Random and BFS baselines.

Convergence follows docs/convergence_definition.md. No training is done here.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.bfs_agent import BFSAgent
from algorithms.random_agent import RandomAgent
from environments.snakes_ladders_env import BOARD_NAMES, SnakesLaddersEnv, load_board
from evaluation.evaluate import evaluate_policy

ROOT = Path(__file__).resolve().parent.parent
SEEDS = range(5, 10)
ALGOS = {  # name -> (log folder, file prefix)
    "Q-Learning": ("tabular", "qlearning"),
    "SARSA": ("tabular", "sarsa"),
    "DQN": ("drl", "dqn"),
    "PPO": ("drl", "ppo"),
    "A2C": ("drl", "a2c"),
}
MIN_CHECKPOINTS = 3
STANDARD_GAP = 2.0


def collapse(evals):
    """Keep the last record for each distinct step count, in step order."""
    by_step = {}
    for e in evals:
        by_step[e["step"]] = e
    return [by_step[s] for s in sorted(by_step)]


def convergence(evals, max_gap):
    """Return (step, episodes) of the first checkpoint of a sustained good suffix, else None."""
    pts = collapse(evals)
    good = [e["success_rate"] == 1.0 and e["bfs_gap"] is not None and e["bfs_gap"] <= max_gap
            for e in pts]
    start = len(pts)
    while start > 0 and good[start - 1]:
        start -= 1
    if len(pts) - start >= MIN_CHECKPOINTS:
        return pts[start]["step"], pts[start]["episodes"]
    return None


def aggregate(out):
    rows, missing = [], 0
    for board in BOARD_NAMES:
        for algo, (folder, prefix) in ALGOS.items():
            for seed in SEEDS:
                path = ROOT / "logs" / folder / f"{prefix}_{board}_seed{seed}.json"
                if not path.exists():
                    print(f"[missing] {path.name}")
                    missing += 1
                    continue
                with open(path, encoding="utf-8") as f:
                    h = json.load(f)
                final = h["evals"][-1]
                steps_key = "total_steps" if folder == "tabular" else "env_steps"
                std_c = convergence(h["evals"], STANDARD_GAP)
                str_c = convergence(h["evals"], 0.0)
                rows.append({
                    "board": board, "algo": algo, "seed": seed,
                    "env_steps": h[steps_key],
                    "success": final["success_rate"],
                    "moves": final["avg_moves_success"],
                    "bfs_gap": final["bfs_gap"],
                    "reward": final["avg_reward"],
                    "train_time": h["train_time_seconds"],
                    "conv_std_steps": std_c[0] if std_c else np.nan,
                    "conv_std_episodes": std_c[1] if std_c else np.nan,
                    "conv_strict_steps": str_c[0] if str_c else np.nan,
                    "conv_strict_episodes": str_c[1] if str_c else np.nan,
                })

    df = pd.DataFrame(rows)
    print(f"Runs found: {len(df)} (expected 75), missing: {missing}")
    print("All runs used exactly 100000 env steps:", bool((df["env_steps"] == 100_000).all()))
    for col in ("moves", "bfs_gap"):
        df[col] = pd.to_numeric(df[col])
    df["conv_std"] = df["conv_std_steps"].notna()
    df["conv_strict"] = df["conv_strict_steps"].notna()

    order = list(ALGOS)
    summary = df.groupby(["board", "algo"], sort=False).agg(
        n=("seed", "count"),
        success_mean=("success", "mean"), success_std=("success", "std"),
        successful_runs=("success", lambda s: int((s == 1.0).sum())),
        moves_mean=("moves", "mean"), gap_mean=("bfs_gap", "mean"),
        reward_mean=("reward", "mean"), reward_std=("reward", "std"),
        time_mean=("train_time", "mean"), time_std=("train_time", "std"),
        conv_std_rate=("conv_std", "mean"),
        conv_std_steps_mean=("conv_std_steps", "mean"),
        conv_std_episodes_mean=("conv_std_episodes", "mean"),
        conv_strict_rate=("conv_strict", "mean"),
        conv_strict_steps_mean=("conv_strict_steps", "mean"),
    ).round(3)
    summary = summary.reindex(pd.MultiIndex.from_product([BOARD_NAMES, order], names=["board", "algo"]))

    # Baselines (not trained, so no convergence)
    base_rows = []
    for board in BOARD_NAMES:
        b = load_board(board)
        env = SnakesLaddersEnv(b)
        r = evaluate_policy(env, RandomAgent(seed=0).act, n_episodes=100)
        o = evaluate_policy(env, BFSAgent(b).act, deterministic_policy=True)
        for name, res in (("Random", r), ("BFS", o)):
            base_rows.append({"board": board, "agent": name, "episodes": res.n_episodes,
                              "success": res.success_rate, "moves": res.avg_moves_success,
                              "avg_len": res.avg_episode_length, "reward": res.avg_reward,
                              "bfs_gap": res.bfs_gap})
    base = pd.DataFrame(base_rows).round(3)

    pd.set_option("display.width", 250)
    print("\n=== Final evaluation and convergence (mean over seeds 5-9; N/A = no successful/converged run) ===")
    print(summary.to_string(na_rep="N/A"))
    print("\n=== Baselines ===")
    print(base.to_string(index=False, na_rep="N/A"))
    print("\n=== Runs with success < 1 ===")
    bad = df[df["success"] < 1.0][["board", "algo", "seed", "success", "reward"]]
    print(bad.to_string(index=False) if len(bad) else "none")

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "final_all_runs.csv", index=False, na_rep="N/A")
    summary.to_csv(out / "final_all_summary.csv", na_rep="N/A")
    base.to_csv(out / "baselines_summary.csv", index=False, na_rep="N/A")
    print(f"\nSaved final_all_runs.csv, final_all_summary.csv and baselines_summary.csv under {out}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    aggregate(parser.parse_args().output)
