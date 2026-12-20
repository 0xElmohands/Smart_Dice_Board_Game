"""Aggregate the 30 final tabular runs (seeds 5-9) from the saved JSON histories."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BOARDS = ("small", "medium", "large")
ALGOS = ("qlearning", "sarsa")
SEEDS = range(5, 10)

rows = []
for board in BOARDS:
    for algo in ALGOS:
        for seed in SEEDS:
            path = ROOT / "logs" / "tabular" / f"{algo}_{board}_seed{seed}.json"
            if not path.exists():
                print(f"[missing] {path.name}")
                continue
            with open(path, encoding="utf-8") as f:
                h = json.load(f)
            final = h["evals"][-1]
            rows.append({
                "board": board, "algo": algo, "seed": seed,
                "success": final["success_rate"],
                "moves": final["avg_moves_success"],
                "bfs_gap": final["bfs_gap"],
                "reward": final["avg_reward"],
                "train_time": h["train_time_seconds"],
                "total_steps": h["total_steps"],
                "episodes": len(h["episodes"]["length"]),
            })

df = pd.DataFrame(rows)
print(f"Runs found: {len(df)} (expected 30)")
summary = df.groupby(["board", "algo"]).agg(
    n=("seed", "count"),
    success_mean=("success", "mean"),
    success_std=("success", "std"),
    moves_mean=("moves", "mean"),
    gap_mean=("bfs_gap", "mean"),
    reward_mean=("reward", "mean"),
    reward_std=("reward", "std"),
    time_mean=("train_time", "mean"),
).round(3)
print(summary.to_string())
print("\nPer-run final results")
print(df[["board", "algo", "seed", "success", "moves", "reward"]].to_string(index=False))

out = ROOT / "results"
out.mkdir(exist_ok=True)
df.to_csv(out / "final_tabular_runs.csv", index=False)
summary.to_csv(out / "final_tabular_summary.csv")
print("\nSaved results/final_tabular_runs.csv and final_tabular_summary.csv")