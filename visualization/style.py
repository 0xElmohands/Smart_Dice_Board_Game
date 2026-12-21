"""Shared figure style for the whole project (colors, ordering, saving)."""

from pathlib import Path

import seaborn as sns

ALGOS = ["Q-Learning", "SARSA", "DQN", "PPO", "A2C"]
BOARDS = ["small", "medium", "large"]
BOARD_SIZES = {"small": 30, "medium": 50, "large": 100}

COLORS = {
    "Q-Learning": "#2563EB",
    "SARSA": "#0D9488",
    "DQN": "#7C3AED",
    "PPO": "#EA580C",
    "A2C": "#16A34A",
    "BFS": "#334155",
    "Random Agent": "#94A3B8",
}


def apply_style() -> None:
    """White background, subtle gridlines, readable font sizes."""
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.7,
            "axes.edgecolor": "#9CA3AF",
            "axes.labelsize": 10.5,
            "axes.titlesize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
        },
    )


def save_figure(fig, name: str, out_dir: Path) -> None:
    """Save a figure as PNG (300 DPI) and vector PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(out_dir / f"{name}.pdf", facecolor="white")