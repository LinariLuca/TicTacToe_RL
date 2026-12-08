"""Opponents used to judge the agent: a random one and a perfect one."""

import random
from functools import lru_cache
from typing import Callable

from .game import Board, legal_moves, place, result

Player = Callable[[Board, int, random.Random], int]  # (board, who moves, random generator) -> chosen cell


def random_player(board: Board, player: int, rng: random.Random) -> int:
    return rng.choice(legal_moves(board))


@lru_cache(maxsize=None)
def minimax_value(board: Board, player: int) -> int:
    """Best result the player to move can force with perfect play: 1 win, 0 draw, -1 loss.

    Negamax: what is good for me is exactly as bad for the opponent. The whole game has
    only a few thousand positions, so every answer is simply remembered (lru_cache).
    """
    outcome = result(board)
    if outcome is not None:
        return outcome * player  # seen from the player to move
    return max(-minimax_value(place(board, cell, player), -player) for cell in legal_moves(board))


def minimax_player(board: Board, player: int, rng: random.Random) -> int:
    """Perfect player: picks (at random) among the moves that keep the best possible result."""
    values = {cell: -minimax_value(place(board, cell, player), -player) for cell in legal_moves(board)}
    best = max(values.values())
    return rng.choice([cell for cell, value in values.items() if value == best])
