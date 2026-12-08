# 🎮 Tic Tac Toe that learns by itself (Reinforcement Learning)

An agent that starts knowing **only the rules** of Tic Tac Toe and becomes an unbeatable player by **playing against itself** (Q-learning). Then you can play against it in a window.

![Learning curve](docs/learning_curve.png)

---

## 📊 Results

After **50,000 self-play games** (about 3 seconds on a laptop), always playing its best move:

| Opponent | Agent wins | Draws | Agent loses |
|---|---|---|---|
| Random player | 88% | 12% | **0%** |
| Perfect player (minimax) | 0% | **100%** | **0%** |

Against a perfect opponent a draw is the best result possible, so the agent has learned optimal play. At the start of training it lost 87% of the games against the perfect player.

---

## 🧠 How it works (in short)

- **The table.** For every position the agent keeps a score for each of the 9 cells: "how good is it to play here?". It starts with all zeros.
- **Learning by playing.** After every move the score is moved a little towards what happened: the game was won (+1), drawn (0), or the opponent's best answer was strong (the move was bad).
- **Exploration.** At first the agent plays many random moves to discover things; little by little it plays more and more what it has learned (*ε-greedy*, ε falls from 100% to 5%).
- **One brain for X and O.** Each position is always seen from the point of view of the player who moves, so the same table serves both sides and every game teaches it twice.
- **The exam.** Every 1,000 games it plays 200 games against a random player and 200 against a perfect player (computed with *minimax*): that is the learning curve above.

---

## 📂 Project Structure

- **tictactoe_rl/game.py** – Rules (board, legal moves, winner)
- **tictactoe_rl/agent.py** – The Q-learning agent and its table
- **tictactoe_rl/train.py** – Self-play training and evaluation
- **tictactoe_rl/players.py** – Random and perfect (minimax) opponents
- **tictactoe_rl/gui.py** – Window to play against the agent (Tkinter)
- **tictactoe_rl/plot.py** – Draws the learning curve
- **models/q_table.json** – The trained agent (4,520 positions)
- **docs/** – Learning curve (image and data)
- **tests/** – 20 automated tests

---

## ⚙️ Requirements

- Python 3.9+ with Tkinter (to play) – the training itself uses only the standard library
- `matplotlib` only to draw the learning curve: `pip install matplotlib`

---

## 💡 How to Run

```bash
git clone <this repository>
cd TicTacToe_RL
python3 -m venv .venv && source .venv/bin/activate
pip install matplotlib

python -m tictactoe_rl play        # play against the trained agent
python -m tictactoe_rl evaluate    # test the saved agent on 1000 games per opponent
python -m tictactoe_rl train       # train again from zero (also redraws the curve)
python -m unittest discover -s tests -v
```

In the window, tick **"Show what the agent thinks"** to see, on each empty cell, how good the agent believes that move is for itself.

---

## ⚠️ Limits

- Tic Tac Toe is tiny (about 5,000 positions), so a plain table is enough. Bigger games need a neural network to generalise (*Deep Q-Learning*).
- The "perfect player" is exact, but the agent is only tested against it and against random moves, not against other kinds of players.
- Results come from one training run (seed 0); with other seeds the curve changes a little.

---

## 📌 Possible next steps

1. Compare with other algorithms (SARSA, Monte Carlo) on the same learning curve
2. Same idea on a larger game (Connect Four) with a neural network
3. Let the human train the agent by playing against it

---

## 📬 Contact & Collaboration

For questions, suggestions, or collaborations on this or **other larger projects**, feel free to reach out:

📧 **luca.linari@gmail.com**
