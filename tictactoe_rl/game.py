"""
Rules of Tic Tac Toe (adapted from my TrisGame project, without any graphics).

A board is a tuple of 9 numbers, row by row: 0 = empty, 1 = X, -1 = O.
A player is 1 or -1 as well, so "the other player" is simply `-player`.
"""

from typing import List, Optional, Tuple

Board = Tuple[int, ...]
EMPTY_BOARD: Board = (0,) * 9
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def legal_moves(board: Board) -> List[int]:
    return [i for i, cell in enumerate(board) if cell == 0]


def place(board: Board, cell: int, player: int) -> Board:
    """A NEW board with the move played (boards are never modified, so they can be dictionary keys)."""
    if board[cell] != 0:
        raise ValueError(f"Cell {cell} is already taken")
    return board[:cell] + (player,) + board[cell + 1:]


def result(board: Board) -> Optional[int]:
    """1 or -1 if that player has won, 0 for a draw, None if the game is still going on."""
    for a, b, c in LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    return 0 if all(board) else None


def show(board: Board) -> str:
    symbols = {0: ".", 1: "X", -1: "O"}
    return "\n".join(" ".join(symbols[board[r * 3 + c]] for c in range(3)) for r in range(3))
