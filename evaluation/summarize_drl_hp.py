"""Aggregate the DRL hyperparameter pilot and apply the pre-registered selection rule."""

import json

import numpy as np
import pandas as pd
from stable_baselines3 import A2C, DQN, PPO

from evaluation.trace_cycles import find_cycle
from evaluation.trace_drl import trace_table
from training.drl_callback import policy_table
from training.run_drl_pilot import BOARD, CONFIGS, ROOT, SEEDS, STEPS, paths

CLASSES = {"dqn": DQN, "ppo": PPO, "a2c": A2C}

rows = []
for algo, cfgs in CONFIGS.items():
    for cfg in cfgs:
        for seed in SEEDS:
            stem, model_dir, log_dir = paths(algo, cfg, seed)
            log = log_dir / f"{stem}.json"
            if not log.exists():
                print(f"[missing] {algo} {cfg} seed{seed}")
                continue
            with open(log, encoding="utf-8") as f:
                h = json.load(f)
            final = h["evals"][-1]
            success = final["success_rate"]
            cycle_net = None
            if success < 1.0:  # trace the saved policy of every unsuccessful run
                model = CLASSES[algo].load(str(model_dir / f"{stem}.zip"), device="cpu")
                n_states = len(policy_table(model, 100))
                squares, rewards, term = trace_table(policy_table(model, n_states), BOARD)
                cyc = None if term else find_cycle(squares, rewards)
                cycle_net = None if cyc is None else cyc[1]
            rows.append({
                "algo": algo, "config": cfg, "seed": seed, "success": success,
                "moves": final["avg_moves_success"], "bfs_gap": final["bfs_gap"],
                "reward": final["avg_reward"], "env_steps": h["env_steps"],
                "train_time": h["train_time_seconds"], "eval_time": h["eval_time_seconds"],
                "total_time": h.get("total_time_seconds"),
                "positive_cycle": bool(cycle_net is not None and cycle_net > 0),
                "cycle_net": cycle_net,
            })

df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("No results found.")
expected = sum(len(c) for c in CONFIGS.values()) * len(SEEDS)
print(f"Runs found: {len(df)} (expected {expected})")
print("All runs used exactly", STEPS, "steps:", bool((df["env_steps"] == STEPS).all()))

df["bfs_gap"] = pd.to_numeric(df["bfs_gap"])  # None -> NaN
df["moves"] = pd.to_numeric(df["moves"])
summary = df.groupby(["algo", "config"]).agg(
    n=("seed", "count"),
    success_mean=("success", "mean"),
    success_std=("success", lambda s: s.std(ddof=0)),
    successful_runs=("success", lambda s: int((s == 1.0).sum())),
    moves_mean=("moves", "mean"),
    gap_mean=("bfs_gap", "mean"),
    reward_mean=("reward", "mean"),
    positive_cycle_runs=("positive_cycle", "sum"),
    train_time_mean=("train_time", "mean"),
).round(3)
print("\nPer algorithm and configuration (final deterministic evaluation, large board)")
print("gap_mean/moves_mean are over successful runs only; N/A = no successful run")
print(summary.to_string(na_rep="N/A"))

print("\nPer-run results")
print(df[["algo", "config", "seed", "success", "moves", "bfs_gap", "reward",
            "positive_cycle", "cycle_net"]].to_string(index=False, na_rep="N/A"))

print("\nSelection (pre-registered rule, per algorithm)")
for algo in CONFIGS:
    if algo not in summary.index.get_level_values(0):
        continue
    sub = summary.loc[algo]
    if (sub["n"] != len(SEEDS)).any():
        print(f"{algo}: incomplete runs, selection not valid yet")
        continue
    ranked = sorted(
        sub.index,
        key=lambda c: (
            -round(sub.loc[c, "success_mean"], 9),
            np.inf if np.isnan(sub.loc[c, "gap_mean"]) else round(sub.loc[c, "gap_mean"], 9),
            0 if c == "P0" else 1,
            c,
        ),
    )
    print(f"{algo}: ranking {' > '.join(ranked)} | selected {ranked[0]}")

out = ROOT / "results"
out.mkdir(exist_ok=True)
df.to_csv(out / "drl_hp_runs.csv", index=False, na_rep="N/A")
summary.to_csv(out / "drl_hp_summary.csv", na_rep="N/A")
print("\nSaved results/drl_hp_runs.csv and results/drl_hp_summary.csv")