"""Discover and load the final policies used by the desktop demo and evaluation."""

from pathlib import Path
import re
from typing import Callable

from algorithms.bfs_agent import BFSAgent
from algorithms.q_learning import QLearningAgent
from algorithms.random_agent import RandomAgent
from algorithms.sarsa import SarsaAgent
from environments.board import Board

MODEL_ROOT = Path(__file__).resolve().parents[1] / "models"
TABULAR = {"qlearning": QLearningAgent, "sarsa": SarsaAgent}
MODES = {
    "human": "Human", "random": "Random", "bfs": "BFS",
    "qlearning": "Q-Learning", "sarsa": "SARSA", "dqn": "DQN",
    "ppo": "PPO", "a2c": "A2C",
}
TRAINED = tuple(MODES)[3:]


def discover(board: str, mode: str, root: Path = MODEL_ROOT) -> dict[int, Path]:
    if mode not in TRAINED:
        return {}
    folder, suffix = ("tabular", "npz") if mode in TABULAR else ("drl", "zip")
    pattern = re.compile(rf"{mode}_{board}_seed(\d+)\.{suffix}")
    paths = {}
    for path in sorted((root / folder).glob(f"{mode}_{board}_seed*.{suffix}")):
        match = pattern.fullmatch(path.name)
        if match and path.is_file():
            paths[int(match[1])] = path
    return dict(sorted(paths.items()))


def load_policy(mode: str, board: Board, path: Path | None = None) -> Callable[[int], int]:
    if mode == "random":
        return RandomAgent().act
    if mode == "bfs":
        return BFSAgent(board).act
    if path is None:
        raise FileNotFoundError("No saved model for the selected board and algorithm.")
    if mode in TABULAR:
        agent = TABULAR[mode].load(path)
        if (agent.n_states, agent.n_actions) != (board.num_squares, 6):
            raise ValueError("Model spaces do not match the board.")
        return agent.act

    from training.drl_callback import policy_table
    from training.train_drl import ALGOS

    model = ALGOS[mode].load(path, device="cpu")
    if (model.observation_space.n, model.action_space.n) != (board.num_squares, 6):
        raise ValueError("Model spaces do not match the board.")
    table = policy_table(model, board.num_squares)
    return lambda obs: int(table[obs])
