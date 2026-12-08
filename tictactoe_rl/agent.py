"""Q-learning agent. It starts knowing only the rules and learns what a good move is by playing."""

import json
import random
from typing import Dict, List, Optional

from .game import Board, legal_moves


class QAgent:
    """Keeps a table: for every position, a score for each of the 9 cells (how good is playing there).

    The position is always seen from the point of view of the player who moves ("my" marks = 1,
    the opponent's = -1). So the same table serves both X and O, and every game teaches it twice.
    """

    def __init__(self, alpha: float = 0.2, rng: Optional[random.Random] = None):
        self.alpha = alpha                       # learning rate: how much a new experience changes what it knew
        self.rng = rng or random.Random()
        self.table: Dict[str, List[float]] = {}

    @staticmethod
    def key(board: Board, player: int) -> str:
        return "".join("." if c == 0 else "M" if c == player else "o" for c in board)

    def values(self, board: Board, player: int) -> List[float]:
        return self.table.setdefault(self.key(board, player), [0.0] * 9)

    def best_value(self, board: Board, player: int) -> float:
        values = self.values(board, player)
        return max(values[c] for c in legal_moves(board))

    def choose(self, board: Board, player: int, epsilon: float = 0.0) -> int:
        """With probability `epsilon` try a random move (exploration), otherwise the best known one (ties at random)."""
        moves = legal_moves(board)
        if self.rng.random() < epsilon:
            return self.rng.choice(moves)
        values = self.values(board, player)
        top = max(values[c] for c in moves)
        return self.rng.choice([c for c in moves if values[c] == top])

    def update(self, board: Board, player: int, cell: int, target: float) -> None:
        """Move the score of (position, move) a little towards `target`."""
        values = self.values(board, player)
        values[cell] += self.alpha * (target - values[cell])

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({k: [round(v, 4) for v in values] for k, values in sorted(self.table.items())}, f, separators=(",", ":"))

    @classmethod
    def load(cls, path, **kwargs) -> "QAgent":
        agent = cls(**kwargs)
        with open(path, encoding="utf-8") as f:
            agent.table = json.load(f)
        return agent
