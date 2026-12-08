"""Self-play training and evaluation."""

import random
from typing import Dict, List

from .agent import QAgent
from .game import EMPTY_BOARD, place, result
from .players import Player, minimax_player, random_player


def play_training_game(agent: QAgent, epsilon: float) -> None:
    """One game of the agent against itself, learning after every move."""
    board, player = EMPTY_BOARD, 1
    while True:
        cell = agent.choose(board, player, epsilon)
        after = place(board, cell, player)
        outcome = result(after)
        if outcome is not None:
            # The game is over: +1 if this move won, 0 for a draw.
            agent.update(board, player, cell, 1.0 if outcome != 0 else 0.0)
            return
        # Not over: this move is as good as the opponent's best reply is bad (negamax).
        agent.update(board, player, cell, -agent.best_value(after, -player))
        board, player = after, -player


def evaluate(agent: QAgent, opponent: Player, games: int, rng: random.Random) -> Dict[str, float]:
    """The agent plays its best moves (no exploration) against `opponent`, starting first in half of the games."""
    wins = draws = losses = 0
    for game in range(games):
        board, player = EMPTY_BOARD, 1
        agent_side = 1 if game % 2 == 0 else -1
        while result(board) is None:
            cell = agent.choose(board, player) if player == agent_side else opponent(board, player, rng)
            board, player = place(board, cell, player), -player
        outcome = result(board) * agent_side
        wins, draws, losses = wins + (outcome == 1), draws + (outcome == 0), losses + (outcome == -1)
    return {"win": wins / games, "draw": draws / games, "loss": losses / games}


def train(episodes: int = 50_000, seed: int = 0, eval_every: int = 1_000, eval_games: int = 200,
          epsilon_start: float = 1.0, epsilon_end: float = 0.05) -> "tuple[QAgent, List[dict]]":
    """Train by self-play. The exploration rate falls linearly from epsilon_start to epsilon_end in the
    first 80% of the games: first it tries everything, then it plays more and more what it has learned.

    Every `eval_every` games the agent is tested against a random player and a perfect player: that is the learning curve.
    """
    rng = random.Random(seed)
    agent = QAgent(rng=random.Random(seed + 1))
    history = []
    for episode in range(1, episodes + 1):
        progress = min(1.0, episode / (0.8 * episodes))
        play_training_game(agent, epsilon_start + (epsilon_end - epsilon_start) * progress)
        if episode % eval_every == 0 or episode == 1:
            history.append({"episode": episode,
                            "vs_random": evaluate(agent, random_player, eval_games, rng),
                            "vs_perfect": evaluate(agent, minimax_player, eval_games, rng)})
    return agent, history
