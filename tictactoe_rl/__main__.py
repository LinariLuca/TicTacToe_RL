"""python -m tictactoe_rl train | evaluate | play"""

import argparse
import json
import random
from pathlib import Path

from .agent import QAgent
from .plot import plot_history
from .players import minimax_player, random_player
from .train import evaluate, train

ROOT = Path(__file__).resolve().parent.parent
MODEL, HISTORY, CURVE = ROOT / "models" / "q_table.json", ROOT / "docs" / "history.json", ROOT / "docs" / "learning_curve.png"


def main():
    parser = argparse.ArgumentParser(prog="tictactoe_rl")
    parser.add_argument("command", choices=["train", "evaluate", "play"])
    parser.add_argument("--episodes", type=int, default=50_000, help="training games (train)")
    parser.add_argument("--seed", type=int, default=0, help="random seed, for repeatable results")
    args = parser.parse_args()

    if args.command == "train":
        agent, history = train(args.episodes, seed=args.seed)
        agent.save(MODEL)
        HISTORY.write_text(json.dumps(history))
        plot_history(history, CURVE)
        last = history[-1]
        print(f"Trained on {args.episodes} games, {len(agent.table)} positions learned.")
        print("vs random :", {k: f"{v:.0%}" for k, v in last["vs_random"].items()})
        print("vs perfect:", {k: f"{v:.0%}" for k, v in last["vs_perfect"].items()})
        print(f"Saved: {MODEL.relative_to(ROOT)}, {CURVE.relative_to(ROOT)}")
    elif args.command == "evaluate":
        agent, rng = QAgent.load(MODEL), random.Random(args.seed)
        for name, opponent in (("random", random_player), ("perfect", minimax_player)):
            print(f"vs {name:7}:", {k: f"{v:.0%}" for k, v in evaluate(agent, opponent, 1000, rng).items()})
    else:
        from .gui import main as play
        play()


if __name__ == "__main__":
    main()
