"""Play against the trained agent in a window (Tkinter)."""

import random
import tkinter as tk
from pathlib import Path

from .agent import QAgent
from .game import EMPTY_BOARD, legal_moves, place, result

MODEL = Path(__file__).resolve().parent.parent / "models" / "q_table.json"
SYMBOL = {1: "X", -1: "O"}


class PlayApp:
    def __init__(self, window, agent: QAgent):
        self.window, self.agent = window, agent
        self.human = 1                      # the human is X (moves first); Restart swaps the sides
        self.score = {"you": 0, "agent": 0, "draws": 0}
        window.title("Play against the agent")
        self.label = tk.Label(window, font=("Verdana", 28))
        self.label.pack()
        row = tk.Frame(window)
        row.pack()
        tk.Button(row, text="New game (swap sides)", command=self.new_game).pack(side="left")
        self.show_thoughts = tk.BooleanVar(value=False)
        tk.Checkbutton(row, text="Show what the agent thinks", variable=self.show_thoughts, command=self.refresh).pack(side="left")
        self.score_label = tk.Label(window, font=("Verdana", 16))
        self.score_label.pack()
        frame = tk.Frame(window)
        frame.pack()
        self.buttons = [tk.Button(frame, font=("Verdana", 28), width=5, height=2, command=lambda c=c: self.click(c)) for c in range(9)]
        for cell, button in enumerate(self.buttons):
            button.grid(row=cell // 3, column=cell % 3)
        self.new_game(swap=False)

    def new_game(self, swap=True):
        if swap:
            self.human = -self.human
        self.board, self.player = EMPTY_BOARD, 1
        self.counted = None  # the finished game of the score is counted once: forget the previous one
        self.refresh()
        if self.player != self.human:
            self.agent_move()

    def click(self, cell):
        if result(self.board) is None and self.player == self.human and self.board[cell] == 0:
            self.board, self.player = place(self.board, cell, self.player), -self.player
            self.refresh()
            if result(self.board) is None:
                self.window.after(250, self.agent_move)  # a short pause, so the agent does not look instantaneous

    def agent_move(self):
        if result(self.board) is not None or self.player == self.human:
            return
        cell = self.agent.choose(self.board, self.player)  # always its best move: no exploration when playing for real
        self.board, self.player = place(self.board, cell, self.player), -self.player
        self.refresh()

    def refresh(self):
        outcome = result(self.board)
        if outcome is not None and self.counted != self.board:
            self.counted = self.board
            self.score["draws" if outcome == 0 else "you" if outcome == self.human else "agent"] += 1
        thoughts = self.agent.values(self.board, self.player) if self.show_thoughts.get() and outcome is None and self.player != self.human else None
        for cell, button in enumerate(self.buttons):
            mark = SYMBOL.get(self.board[cell], "")
            if not mark and thoughts is not None:
                mark = f"{thoughts[cell]:+.1f}"  # how good the agent thinks this cell would be for itself
            button.config(text=mark, fg="gray" if self.board[cell] == 0 else "black")
        if outcome is None:
            self.label.config(text="Your turn" if self.player == self.human else "Agent is thinking…")
        else:
            self.label.config(text="Draw!" if outcome == 0 else "You win! 🎉" if outcome == self.human else "The agent wins")
        self.score_label.config(text=f"You {self.score['you']}   Agent {self.score['agent']}   Draws {self.score['draws']}   (you are {SYMBOL[self.human]})")


def main():
    if not MODEL.exists():
        raise SystemExit("No trained model found: run  python -m tictactoe_rl train")
    root = tk.Tk()
    PlayApp(root, QAgent.load(MODEL, rng=random.Random()))
    root.mainloop()
