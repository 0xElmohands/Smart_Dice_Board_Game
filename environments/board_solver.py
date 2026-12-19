"""Breadth-First Search solver for the deterministic board.

Used ONLY for (1) validating that the goal is reachable and (2) as an optimal
minimum-move baseline. It is never used to train the RL agents.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from environments.board import DICE_MAX, DICE_MIN, Board


@dataclass(frozen=True)
class BFSSolution:
    """Result of a BFS search from the start square to the goal."""

    reachable: bool
    min_moves: int | None
    path: list[int]  # squares visited after each move, starting with the start square
    dice_sequence: list[int]  # dice value chosen at each move


def solve_bfs(board: Board) -> BFSSolution:
    """Find the minimum number of moves from start to goal using the env rules."""
    start, goal = board.start_square, board.goal_square
    # parent[square] = (previous_square, dice_used)
    parent: dict[int, tuple[int, int] | None] = {start: None}
    queue: deque[int] = deque([start])

    while queue:
        square = queue.popleft()
        if square == goal:
            break
        for dice in range(DICE_MIN, DICE_MAX + 1):
            if not board.is_valid_move(square, dice):
                continue
            nxt, _ = board.resolve_landing(square + dice)
            if nxt not in parent:
                parent[nxt] = (square, dice)
                queue.append(nxt)

    if goal not in parent:
        return BFSSolution(reachable=False, min_moves=None, path=[], dice_sequence=[])

    path = [goal]
    dice_seq: list[int] = []
    node = goal
    while parent[node] is not None:
        prev, dice = parent[node]
        path.append(prev)
        dice_seq.append(dice)
        node = prev
    path.reverse()
    dice_seq.reverse()
    return BFSSolution(
        reachable=True,
        min_moves=len(dice_seq),
        path=path,
        dice_sequence=dice_seq,
    )


def is_goal_reachable(board: Board) -> bool:
    """Return True if the goal square can be reached from the start square."""
    return solve_bfs(board).reachable
