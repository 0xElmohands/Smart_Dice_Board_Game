"""Comparison figures from the recorded results of the 75 final runs (no training here).

Inputs : results/final_all_runs.csv, results/baselines_summary.csv
Outputs: results/plots/*.png (300 DPI) and *.pdf, results/comparison_table.csv,
         results/plots/captions.md
"""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from visualization.style import ALGOS, BOARD_SIZES, BOARDS, COLORS, apply_style, save_figure

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "plots"
N_SEEDS = 5
WIDTH = 0.15
RED = "#B91C1C"
INK = "#111827"
BOARD_LABELS = [f"{b.capitalize()}\n({BOARD_SIZES[b]} squares)" for b in BOARDS]
CONV = [
    ("conv_std_steps", "conv_std_episodes", "Standard convergence (success = 1.0, BFS gap <= 2 moves)"),
    ("conv_strict_steps", "conv_strict_episodes", "Strict convergence (success = 1.0, BFS gap = 0)"),
]
CAPTIONS = {}


# ------------------------------------------------------------------ helpers
def stats(values):
    """(n, mean, sample std) over the non-missing values. std is NaN when n < 2."""
    v = pd.Series(values).dropna().to_numpy(dtype=float)
    n = len(v)
    if n == 0:
        return 0, np.nan, np.nan
    return n, float(v.mean()), (float(v.std(ddof=1)) if n > 1 else np.nan)


def offset(i):
    return (i - (len(ALGOS) - 1) / 2) * WIDTH


def yerr(m, s, log=False, floor=None):
    """Asymmetric error bar [[lower], [upper]]; the lower part can be clipped."""
    s0 = 0.0 if np.isnan(s) else s
    low = s0
    if log:
        low = min(s0, 0.99 * m)
    if floor is not None:
        low = min(low, max(m - floor, 0.0))
    return [[low], [s0]]


def cell(runs, board, algo, col):
    return runs[(runs.board == board) & (runs.algo == algo)][col]


def algo_legend(ax, **kw):
    handles = [Patch(facecolor=COLORS[a], label=a) for a in ALGOS]
    ax.legend(handles=handles, ncol=len(handles), frameon=False, fontsize=8.5, **kw)


def none_label(ax, x, text):
    """Red note for a missing value (no successful / converged run): NOT a zero."""
    ax.text(x, 0.02, text, transform=ax.get_xaxis_transform(), rotation=90,
            ha="center", va="bottom", fontsize=7.5, color=RED)


def finish(fig, name, title, caption, top=0.93):
    w, h = fig.get_size_inches()
    wrapped = textwrap.fill(caption, width=int(w * 15))
    lines = wrapped.count("\n") + 1
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, (0.2 + 0.16 * lines) / h, 1, top])
    fig.text(0.01, 0.01, wrapped, ha="left", va="bottom", fontsize=8.5, color="#374151")
    save_figure(fig, name, OUT)
    plt.close(fig)
    CAPTIONS[name] = f"**{title}**\n\n{caption}"
    print("saved", name, "(.png + .pdf)")


def load():
    runs = pd.read_csv(RES / "final_all_runs.csv", na_values=["N/A"])
    base = pd.read_csv(RES / "baselines_summary.csv", na_values=["N/A"])
    if len(runs) != 75:
        raise SystemExit(f"Expected 75 runs, found {len(runs)}.")
    return runs, base


# ------------------------------------------------------------------ figures
def fig_training_time(runs):
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for i, algo in enumerate(ALGOS):
        for j, board in enumerate(BOARDS):
            n, m, s = stats(cell(runs, board, algo, "train_time"))
            x = j + offset(i)
            ax.bar(x, m, WIDTH * 0.92, color=COLORS[algo], yerr=yerr(m, s, log=True),
                   error_kw=dict(ecolor=INK, elinewidth=1, capsize=3))
            ax.text(x, m + (0 if np.isnan(s) else s), f"{m:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(2, 300)
    ax.set_xticks(range(len(BOARDS)), BOARD_LABELS)
    ax.set_ylabel("Training time per run (seconds, log scale)")
    algo_legend(ax, loc="upper left")
    finish(fig, "fig_training_time", "Training time per run (100,000 environment steps)",
           "Wall-clock training time, mean +- sample std over seeds 5-9 (n = 5 per bar); evaluation time is "
           "excluded. The y axis is logarithmic. Limitations: tabular agents are a NumPy loop while DQN, PPO "
           "and A2C use Stable-Baselines3 with PyTorch on CPU, so the gap reflects implementations and not "
           "algorithmic cost. Times come from one laptop and may be affected by background load.")


def fig_convergence_rate(runs):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), sharey=True)
    for ax, (col, _, title) in zip(axes, CONV):
        for i, algo in enumerate(ALGOS):
            for j, board in enumerate(BOARDS):
                k = int(cell(runs, board, algo, col).notna().sum())
                x = j + offset(i)
                ax.bar(x, k / N_SEEDS, WIDTH * 0.92, color=COLORS[algo])
                ax.text(x, k / N_SEEDS + 0.02, f"{k}/{N_SEEDS}", ha="center", va="bottom", fontsize=8,
                        color=RED if k == 0 else INK, fontweight="bold" if k == 0 else "normal")
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks(range(len(BOARDS)), BOARD_LABELS)
        ax.set_ylim(0, 1.3)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylabel("Convergence rate (converged runs / 5 seeds)")
    algo_legend(axes[0], loc="upper left")
    finish(fig, "fig_convergence_rate", "Convergence rate by algorithm and board",
           "Share of the 5 independent seeds (labelled k/5) whose greedy policy reached empirical performance "
           "convergence: the condition holds at 3 or more distinct evaluation checkpoints and stays true until "
           "the end of training (docs/convergence_definition.md). A red 0/5 means that no run converged; it is "
           "not a measured score of zero. Limitations: 5 seeds per cell, evaluation every 1,000 steps, and "
           "this is empirical performance convergence, not theoretical policy convergence.")


def fig_convergence_steps(runs):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)
    for ax, (col, _, title) in zip(axes, CONV):
        for i, algo in enumerate(ALGOS):
            for j, board in enumerate(BOARDS):
                n, m, s = stats(cell(runs, board, algo, col))
                x = j + offset(i)
                if n == 0:
                    none_label(ax, x, "none converged (0/5)")
                    continue
                ax.bar(x, m, WIDTH * 0.92, color=COLORS[algo], yerr=yerr(m, s, log=True, floor=1000),
                       error_kw=dict(ecolor=INK, elinewidth=1, capsize=3))
                ax.text(x, m + (0 if np.isnan(s) else s) * 1.15, f"{m:,.0f}\n(n={n})", ha="center",
                        va="bottom", fontsize=6.5, rotation=90)
        ax.axhline(1000, color="#6B7280", linestyle=":", linewidth=1)
        ax.set_yscale("log")
        ax.set_ylim(500, 4e5)
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks(range(len(BOARDS)), BOARD_LABELS)
        ax.set_ylabel("Environment steps at convergence (log scale)")
    algo_legend(axes[0], loc="upper left")
    finish(fig, "fig_convergence_steps", "Environment steps needed to converge (converged runs only)",
           "Training step of the first checkpoint of the sustained good suffix: mean +- sample std among the "
           "converged runs only, with n converged runs of 5 printed on each bar. Red text marks cells with no "
           "converged run. No error bar is drawn when n = 1. The dotted line is the first evaluation "
           "checkpoint (1,000 steps): runs converging there are bounded by evaluation granularity, so their "
           "true convergence step may be lower. The y axis is logarithmic. Mean completed training episodes at "
           "convergence are in results/comparison_table.csv.")


def fig_board_size(runs):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    sizes = [BOARD_SIZES[b] for b in BOARDS]
    missing = []
    for i, algo in enumerate(ALGOS):
        dx = (i - 2) * 1.3
        xs = [s + dx for s in sizes]
        sm, ss, gm, gs = [], [], [], []
        for board, x in zip(BOARDS, xs):
            sub = cell(runs, board, algo, "success")
            n_all, m, s = stats(sub)
            sm.append(m)
            ss.append(0.0 if np.isnan(s) else s)
            k = int((sub == 1.0).sum())
            if k < N_SEEDS:
                axes[0].text(x + 1.0, m, f"{k}/{N_SEEDS}", fontsize=8, color=COLORS[algo], va="center")
            n, gmean, gstd = stats(cell(runs, board, algo, "bfs_gap"))
            gm.append(gmean)
            gs.append(0.0 if np.isnan(gstd) else gstd)
            if n == 0:
                missing.append(f"{algo} ({board}): no successful run, gap undefined")
            elif n < N_SEEDS:
                axes[1].text(x + 1.0, gmean, f"n={n}", fontsize=8, color=COLORS[algo], va="center")
        for ax, y, e in ((axes[0], sm, ss), (axes[1], gm, gs)):
            ax.errorbar(xs, y, yerr=e, color=COLORS[algo], marker="o", markersize=5, linewidth=1.4,
                        capsize=3, label=algo)
    axes[0].set_ylim(-0.05, 1.12)
    axes[0].set_ylabel("Success rate (final evaluation, mean over 5 seeds)")
    axes[1].set_ylim(bottom=-0.3)
    axes[1].axhline(0, color=COLORS["BFS"], linestyle="--", linewidth=1)
    axes[1].set_ylabel("BFS gap (moves - BFS optimum), successful runs only")
    axes[1].text(0.02, 0.97, "\n".join(missing), transform=axes[1].transAxes, va="top",
                 fontsize=8, color=RED)
    for ax in axes:
        ax.set_xticks(sizes, [f"{n}\n({b})" for n, b in zip(sizes, BOARDS)])
        ax.set_xlim(20, 112)
        ax.set_xlabel("Board size (number of squares)")
    axes[0].legend(loc="lower left", frameon=False, fontsize=8.5)
    finish(fig, "fig_board_size", "Performance across board sizes",
           "Left: fraction of successful final evaluations; labels show k/5 where fewer than 5 seeds succeeded. "
           "Right: BFS gap (agent moves minus the BFS minimum) averaged over successful runs only, with n "
           "labelled when n < 5; the dashed line is the BFS optimum (gap 0). Error bars are sample std over "
           "seeds (the std of a 0/1 success indicator is only a rough spread). Points are slightly shifted "
           "horizontally to avoid overlap. Limitation: only 3 board sizes and fixed layouts, so size and "
           "snake/ladder placement are not separated.")


def fig_vs_random(runs, base):
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2))
    labels = ["Random"] + ALGOS
    for j, board in enumerate(BOARDS):
        b = base[base.board == board]
        rnd = b[b.agent == "Random"].iloc[0]
        bfs = b[b.agent == "BFS"].iloc[0]
        top, bot = axes[0, j], axes[1, j]
        top.bar(0, rnd.moves, 0.7, color=COLORS["Random Agent"])
        top.text(0, rnd.moves, f"{rnd.moves:.1f}\n(100 ep.)", ha="center", va="bottom", fontsize=8)
        bot.bar(0, rnd.success, 0.7, color=COLORS["Random Agent"])
        bot.text(0, rnd.success + 0.02, f"{rnd.success:.2f}\n(100 ep.)", ha="center", va="bottom", fontsize=8)
        ymax = rnd.moves
        for i, algo in enumerate(ALGOS, start=1):
            n, m, s = stats(cell(runs, board, algo, "moves"))
            if n == 0:
                top.text(i, 0.55, "no successful\nruns (0/5)", transform=top.get_xaxis_transform(),
                         ha="center", va="center", fontsize=7.5, color=RED)
            else:
                s0 = 0.0 if np.isnan(s) else s
                top.bar(i, m, 0.7, color=COLORS[algo], yerr=[[s0], [s0]],
                        error_kw=dict(ecolor=INK, elinewidth=1, capsize=3))
                top.text(i, m + s0, f"{m:.1f}\n(n={n}/5)", ha="center", va="bottom", fontsize=8)
                ymax = max(ymax, m + s0)
            _, sm, ss = stats(cell(runs, board, algo, "success"))
            k = int((cell(runs, board, algo, "success") == 1.0).sum())
            ss0 = 0.0 if np.isnan(ss) else ss
            bot.bar(i, sm, 0.7, color=COLORS[algo], yerr=[[ss0], [ss0]],
                    error_kw=dict(ecolor=INK, elinewidth=1, capsize=3))
            bot.text(i, min(sm + ss0, 1.0) + 0.02, f"{k}/{N_SEEDS}", ha="center", va="bottom", fontsize=8,
                     color=RED if k == 0 else INK, fontweight="bold" if k == 0 else "normal")
        top.axhline(bfs.moves, color=COLORS["BFS"], linestyle="--", linewidth=1.2)
        top.legend(handles=[Line2D([0], [0], color=COLORS["BFS"], linestyle="--",
                                   label=f"BFS optimum = {int(bfs.moves)} moves")],
                   loc="upper right", frameon=False, fontsize=8.5)
        top.set_ylim(0, ymax * 1.4)
        bot.set_ylim(0, 1.25)
        bot.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        top.set_title(BOARD_LABELS[j].replace("\n", " "), fontsize=11)
        top.set_ylabel("Moves per successful game")
        bot.set_ylabel("Success rate (final evaluation)")
        for ax in (top, bot):
            ax.set_xticks(range(len(labels)), labels, rotation=30)
    finish(fig, "fig_rl_vs_random", "Learned policies versus the Random Agent",
           "Top: moves per successful game (algorithms: mean +- sample std over successful runs among seeds "
           "5-9, with n labelled; Random Agent: mean over 100 episodes with a fixed seed, std not recorded). "
           "Bottom: success rate (algorithms: k/5 successful seeds; Random: 100 episodes). Red text marks "
           "cells without any successful run (not a zero). Each top panel has its own y scale. "
           "Limitations: the Random Agent is not trained and its 100 episodes are independent only because "
           "its actions are random; the environment is deterministic.", top=0.97)


def fig_vs_bfs(runs):
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    rng = np.random.default_rng(0)
    ymax = 1.0
    for i, algo in enumerate(ALGOS):
        for j, board in enumerate(BOARDS):
            sub = cell(runs, board, algo, "bfs_gap")
            n, m, s = stats(sub)
            x = j + offset(i)
            if n == 0:
                none_label(ax, x, "no successful\nruns (0/5)")
                continue
            s0 = 0.0 if np.isnan(s) else s
            ax.bar(x, m, WIDTH * 0.92, color=COLORS[algo], yerr=[[s0], [s0]],
                   error_kw=dict(ecolor=INK, elinewidth=1, capsize=3))
            pts = sub.dropna().to_numpy(dtype=float)
            ax.scatter(x + rng.uniform(-0.03, 0.03, len(pts)), pts, s=9, color=INK, alpha=0.6, zorder=3)
            ax.text(x, m + s0 + 0.12, f"{m:.1f}\n(n={n}/5)", ha="center", va="bottom", fontsize=7.5)
            ymax = max(ymax, m + s0)
    ax.axhline(0, color=COLORS["BFS"], linestyle="--", linewidth=1.2)
    ax.set_ylim(-0.3, ymax * 1.5)
    ax.set_xticks(range(len(BOARDS)), BOARD_LABELS)
    ax.set_ylabel("BFS gap (moves - BFS optimum), successful runs only")
    ax.legend(handles=[Patch(facecolor=COLORS[a], label=a) for a in ALGOS]
              + [Line2D([0], [0], color=COLORS["BFS"], linestyle="--", label="BFS optimum (gap 0)")],
              ncol=6, frameon=False, fontsize=8.5, loc="upper left")
    finish(fig, "fig_rl_vs_bfs", "Distance of learned policies from the BFS minimum-move solution",
           "BFS gap = moves of the final greedy policy minus the BFS minimum (3, 3 and 7 moves). Bars show the "
           "mean +- sample std over successful runs only, n of 5 printed on each bar; black dots are the "
           "individual seeds. Red text marks cells with no successful run, where the gap is undefined (not "
           "zero). BFS minimises the number of moves, not cumulative reward; BFS was never used for training.")


# ------------------------------------------------------------------ table
def build_table(runs):
    rows = []
    for board in BOARDS:
        for algo in ALGOS:
            g = lambda c: cell(runs, board, algo, c)
            _, mm, ms = stats(g("moves"))
            n_gap, gm, gs = stats(g("bfs_gap"))
            _, tm, ts = stats(g("train_time"))
            row = {"board": board, "algo": algo, "successful_runs": int((g("success") == 1.0).sum()),
                   "moves_mean": mm, "moves_std": ms, "gap_mean": gm, "gap_std": gs,
                   "train_time_mean": tm, "train_time_std": ts}
            for tag, (steps_col, ep_col, _) in zip(("std", "strict"), CONV):
                n, sm, ss = stats(g(steps_col))
                _, em, _ = stats(g(ep_col))
                row.update({f"conv_{tag}_runs": n, f"conv_{tag}_steps_mean": sm,
                            f"conv_{tag}_steps_std": ss, f"conv_{tag}_episodes_mean": em})
            rows.append(row)
    return pd.DataFrame(rows).round(3)


def main():
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    runs, base = load()
    fig_training_time(runs)
    fig_convergence_rate(runs)
    fig_convergence_steps(runs)
    fig_board_size(runs)
    fig_vs_random(runs, base)
    fig_vs_bfs(runs)
    table = build_table(runs)
    table.to_csv(OUT.parent / "comparison_table.csv", index=False, na_rep="N/A")
    with open(OUT / "captions.md", "w", encoding="utf-8") as f:
        f.write("\n\n".join(CAPTIONS.values()) + "\n")
    print(f"\nSaved {OUT.parent / 'comparison_table.csv'} and {OUT / 'captions.md'}")
    pd.set_option("display.width", 250)
    print(table.to_string(index=False, na_rep="N/A"))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    OUT = parser.parse_args().output
    main()
