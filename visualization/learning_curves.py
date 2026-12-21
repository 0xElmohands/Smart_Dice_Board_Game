"""Learning curves from the saved logs of the 75 final runs (no training here).

Output: results/plots/curves_<group>_<board>.png and matching PDF files.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from environments.snakes_ladders_env import BOARD_NAMES

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "plots"
SEEDS = range(5, 10)
ALGOS = {  # name -> (log folder, file prefix)
    "Q-Learning": ("tabular", "qlearning"),
    "SARSA": ("tabular", "sarsa"),
    "DQN": ("drl", "dqn"),
    "PPO": ("drl", "ppo"),
    "A2C": ("drl", "a2c"),
}
from visualization.style import COLORS, apply_style, save_figure
METRICS = {
    "success_rate": "Success rate",
    "avg_moves_success": "Moves per successful game",
    "avg_episode_length": "Episode length (incl. failures)",
    "avg_reward": "Cumulative reward",
}


def collapse(evals):
    by_step = {}
    for e in evals:
        by_step[e["step"]] = e
    return [by_step[s] for s in sorted(by_step)]


def load_curves(board, algo):
    """Return {metric: (steps, array[seeds, points] with NaN for None)}."""
    folder, prefix = ALGOS[algo]
    series = {m: [] for m in METRICS}
    steps = None
    for seed in SEEDS:
        with open(ROOT / "logs" / folder / f"{prefix}_{board}_seed{seed}.json", encoding="utf-8") as f:
            pts = collapse(json.load(f)["evals"])
        s = [p["step"] for p in pts]
        if steps is None:
            steps = s
        assert s == steps, "evaluation steps differ between seeds"
        for m in METRICS:
            series[m].append([np.nan if p[m] is None else p[m] for p in pts])
    return {m: (np.array(steps), np.array(v, dtype=float)) for m, v in series.items()}


LIMITS = {
    "success_rate": (0.0, 1.0),
    "avg_episode_length": (0.0, 200.0),
}


def plot_metric(ax, board, algos, metric):
    lo, hi = LIMITS.get(metric, (-np.inf, np.inf))
    for algo in algos:
        steps, arr = load_curves(board, algo)[metric]
        n_valid = np.sum(~np.isnan(arr), axis=0)
        with np.errstate(all="ignore"):
            mean = np.full(len(steps), np.nan)
            std = np.full(len(steps), np.nan)
            mean[n_valid > 0] = np.nanmean(arr[:, n_valid > 0], axis=0)
            std[n_valid > 1] = np.nanstd(arr[:, n_valid > 1], axis=0, ddof=1)
        std = np.where(n_valid < 2, 0.0, std)  # std undefined for fewer than 2 values
        ax.plot(steps, mean, label=algo, color=COLORS[algo], linewidth=1.6)
        ax.fill_between(steps, np.clip(mean - std, lo, hi), np.clip(mean + std, lo, hi),
                        color=COLORS[algo], alpha=0.15)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel(METRICS[metric])
    ax.set_xscale("symlog", linthresh=1000)
    ax.set_xlim(left=0)
    if metric in LIMITS:
        ax.set_ylim(lo - 0.02 * (hi - lo), hi + 0.02 * (hi - lo))


def figure(board, algos, title, filename):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, metric in zip(axes.ravel(), METRICS):
        plot_metric(ax, board, algos, metric)
    axes[0, 0].legend(loc="best")
    note = ("  (mean +- std over seeds 5-9; moves use successful evaluations only; "
            "on large, cycle runs inflate reward)" if board == "large" else
            "  (mean +- std over seeds 5-9; moves use successful evaluations only)")
    fig.suptitle(f"{title} - {board} board{note}", fontsize=10)
    fig.tight_layout()
    save_figure(fig, filename.replace(".png", ""), OUT)
    plt.close(fig)


def main():
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    groups = {
        "all": (list(ALGOS), "All five algorithms"),
        "tabular": (["Q-Learning", "SARSA"], "Q-Learning vs SARSA"),
        "drl": (["DQN", "PPO", "A2C"], "DQN vs PPO vs A2C"),
    }
    for board in BOARD_NAMES:
        for key, (algos, title) in groups.items():
            figure(board, algos, title, f"curves_{key}_{board}.png")
            print("saved", f"curves_{key}_{board}.png")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    OUT = parser.parse_args().output
    main()
