"""Aggregate the tabular hyperparameter pilot and apply the pre-registered selection rule."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = {
    "A": (0.1, 50_000),
    "B": (0.1, 20_000),
    "C": (0.1, 80_000),
    "D": (0.05, 50_000),
    "E": (0.2, 50_000),
}
ALGOS = ("qlearning", "sarsa")
SEEDS = range(5)

rows = []
for cfg, (alpha, decay) in CONFIGS.items():
    for algo in ALGOS:
        for seed in SEEDS:
            path = ROOT / "logs" / f"tabular_hp{cfg}" / f"{algo}_large_seed{seed}.json"
            if not path.exists():
                print(f"[missing] {path.name} in config {cfg}")
                continue
            with open(path, encoding="utf-8") as f:
                final = json.load(f)["evals"][-1]
            success = final["success_rate"]
            reward = final["avg_reward"]
            rows.append({
                "config": cfg, "alpha": alpha, "decay_steps": decay,
                "algo": algo, "seed": seed, "success": success,
                "moves": final["avg_moves_success"], "reward": reward,
                "possible_cycle": bool(success == 0.0 and reward > 0),
            })

df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("No results found.")

print("\nPer configuration and algorithm (final deterministic evaluation, large board)")
per_algo = df.groupby(["config", "algo"]).agg(
    n=("seed", "count"),
    success_mean=("success", "mean"),
    success_std=("success", lambda s: np.std(s)),
    moves_mean=("moves", "mean"),
    reward_mean=("reward", "mean"),
    possible_cycle_runs=("possible_cycle", "sum"),
).round(3)
print(per_algo.to_string())

print("\nPer configuration (both algorithms together, selection metric)")
per_cfg = df.groupby("config").agg(
    n=("seed", "count"),
    success_mean=("success", "mean"),
    success_std=("success", lambda s: np.std(s)),
    possible_cycle_runs=("possible_cycle", "sum"),
)
print(per_cfg.round(3).to_string())

# Pre-registered rule: highest mean success, then lowest std, then A, then alphabetical.
ranked = sorted(
    per_cfg.index,
    key=lambda c: (-round(per_cfg.loc[c, "success_mean"], 9),
                    round(per_cfg.loc[c, "success_std"], 9),
                    0 if c == "A" else 1,
                    c),
)
print("\nRanking by the pre-registered rule:", " > ".join(ranked))
if (per_cfg["n"] != 10).any():
    print("WARNING: some configurations have fewer than 10 runs. Selection is not valid yet.")
else:
    print("Selected shared configuration:", ranked[0])

out = ROOT / "results"
out.mkdir(exist_ok=True)
df.to_csv(out / "hp_pilot_runs.csv", index=False)
per_algo.to_csv(out / "hp_pilot_per_algo.csv")
per_cfg.to_csv(out / "hp_pilot_per_config.csv")
print("\nSaved CSV files in results/")