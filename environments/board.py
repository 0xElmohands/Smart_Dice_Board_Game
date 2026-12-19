"""Board definition, loading, validation and landing resolution."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# Landing events returned by Board.resolve_landing.
EVENT_NORMAL = "normal"
EVENT_LADDER = "ladder"
EVENT_SNAKE = "snake"

DICE_MIN = 1
DICE_MAX = 6


@dataclass(frozen=True)
class Board:
    """A fixed Snakes and Ladders board.

    Squares are numbered 1..num_squares. The player starts at square 1
    and the goal is square num_squares.
    """

    name: str
    num_squares: int
    ladders: dict[int, int]  # start -> end (end > start)
    snakes: dict[int, int]  # head -> tail (tail < head)

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_dict(cls, data: dict) -> "Board":
        try:
            ladders = {int(x["start"]): int(x["end"]) for x in data["ladders"]}
            snakes = {int(x["start"]): int(x["end"]) for x in data["snakes"]}
            if len(ladders) != len(data["ladders"]):
                raise ValueError("Duplicate ladder start square.")
            if len(snakes) != len(data["snakes"]):
                raise ValueError("Duplicate snake start square.")
            return cls(
                name=str(data["name"]),
                num_squares=int(data["num_squares"]),
                ladders=ladders,
                snakes=snakes,
            )
        except KeyError as exc:
            raise ValueError(f"Board config is missing field: {exc}") from exc

    @classmethod
    def from_json(cls, path: str | Path) -> "Board":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "num_squares": self.num_squares,
            "ladders": [{"start": s, "end": e} for s, e in sorted(self.ladders.items())],
            "snakes": [{"start": s, "end": e} for s, e in sorted(self.snakes.items())],
        }

    # --------------------------------------------------------------- validation
    def validate(self) -> None:
        n = self.num_squares
        if n < 2:
            raise ValueError("num_squares must be at least 2.")

        for start, end in self.ladders.items():
            if not (1 <= start <= n and 1 <= end <= n):
                raise ValueError(f"Ladder {start}->{end} is outside the board.")
            if end <= start:
                raise ValueError(f"Ladder {start}->{end} must go forward.")
        for start, end in self.snakes.items():
            if not (1 <= start <= n and 1 <= end <= n):
                raise ValueError(f"Snake {start}->{end} is outside the board.")
            if end >= start:
                raise ValueError(f"Snake {start}->{end} must go backward.")

        # Every square may be used at most once, as a start or an end.
        used_all = list(self.ladders.keys()) + list(self.ladders.values())
        used_all += list(self.snakes.keys()) + list(self.snakes.values())
        if len(used_all) != len(set(used_all)):
            raise ValueError(
                "Each square can be used only once as a snake/ladder start or end."
            )

        # The start and goal squares must be free.
        if 1 in used_all:
            raise ValueError("Square 1 (start) cannot be part of a snake or ladder.")
        if n in used_all:
            raise ValueError("The final square cannot be part of a snake or ladder.")

    # ---------------------------------------------------------------- mechanics
    def resolve_landing(self, square: int) -> tuple[int, str]:
        """Apply snake/ladder rules to a square the player just landed on.

        Returns (final_square, event) where event is one of
        EVENT_NORMAL, EVENT_LADDER, EVENT_SNAKE.
        """
        if square in self.ladders:
            return self.ladders[square], EVENT_LADDER
        if square in self.snakes:
            return self.snakes[square], EVENT_SNAKE
        return square, EVENT_NORMAL

    def is_valid_move(self, square: int, dice: int) -> bool:
        """A move is valid if the dice value is 1..6 and does not pass the goal."""
        return DICE_MIN <= dice <= DICE_MAX and square + dice <= self.num_squares

    @property
    def start_square(self) -> int:
        return 1

    @property
    def goal_square(self) -> int:
        return self.num_squares
