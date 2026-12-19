"""BFS agent: follows the minimum-move optimal path (baseline only, never for training)."""

from __future__ import annotations

from environments.board import Board
from environments.board_solver import solve_bfs


class BFSAgent:
    """Chooses the optimal dice value for every square on the BFS shortest path.

    For squares that are not on the optimal path it falls back to the largest
    valid dice value, so it can still act if the episode is perturbed.
    """

    is_deterministic = True

    def __init__(self, board: Board) -> None:
        self.board = board
        solution = solve_bfs(board)
        if not solution.reachable:
            raise ValueError("Goal is not reachable; BFS agent cannot be built.")
        self.solution = solution
        # square -> dice value on the optimal path
        self.policy = {
            square: dice
            for square, dice in zip(solution.path[:-1], solution.dice_sequence)
        }

    def act(self, obs: int) -> int:
        square = int(obs) + 1
        if square in self.policy:
            return self.policy[square] - 1
        for dice in range(6, 0, -1):
            if self.board.is_valid_move(square, dice):
                return dice - 1
        return 0
