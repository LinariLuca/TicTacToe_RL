import random
import tempfile
import unittest
from pathlib import Path

from tictactoe_rl.agent import QAgent
from tictactoe_rl.game import EMPTY_BOARD, LINES, legal_moves, place, result
from tictactoe_rl.gui import MODEL
from tictactoe_rl.players import minimax_player, minimax_value, random_player
from tictactoe_rl.train import evaluate, train


def board_from(text):
    """'XO.|...|...' -> board tuple"""
    return tuple({"X": 1, "O": -1, ".": 0}[c] for c in text.replace("|", ""))


class GameTest(unittest.TestCase):
    def test_every_line_wins_for_either_player(self):
        for line in LINES:
            for player in (1, -1):
                board = EMPTY_BOARD
                for cell in line:
                    board = place(board, cell, player)
                self.assertEqual(result(board), player, line)

    def test_draw_and_ongoing(self):
        self.assertEqual(result(board_from("XOX|XOO|OXX")), 0)
        self.assertIsNone(result(board_from("XO.|...|...")))

    def test_place_does_not_change_the_old_board_and_refuses_taken_cells(self):
        board = place(EMPTY_BOARD, 4, 1)
        self.assertEqual(EMPTY_BOARD, (0,) * 9)
        with self.assertRaises(ValueError):
            place(board, 4, -1)


class PerfectPlayerTest(unittest.TestCase):
    def test_empty_board_is_a_draw_with_perfect_play(self):
        self.assertEqual(minimax_value(EMPTY_BOARD, 1), 0)

    def test_takes_a_win_and_blocks_a_loss(self):
        rng = random.Random(0)
        self.assertEqual(minimax_player(board_from("XX.|OO.|..."), 1, rng), 2)   # X completes the top row (wins)
        self.assertEqual(minimax_player(board_from("OO.|.X.|..."), 1, rng), 2)   # X must block O's top row

    def test_perfect_never_loses_to_random(self):
        outcome = evaluate_with(minimax_player, random_player, 300)
        self.assertEqual(outcome["loss"], 0)

    def test_perfect_against_perfect_always_draws(self):
        outcome = evaluate_with(minimax_player, minimax_player, 100)
        self.assertEqual(outcome["draw"], 1.0)


def evaluate_with(first, second, games):
    """Results of `first` against `second`, for two arbitrary players (not only the agent)."""
    rng = random.Random(1)
    first_wins = draws = losses = 0
    for game in range(games):
        side = 1 if game % 2 == 0 else -1
        board, player = EMPTY_BOARD, 1
        while result(board) is None:
            cell = (first if player == side else second)(board, player, rng)
            board, player = place(board, cell, player), -player
        outcome = result(board) * side
        first_wins, draws, losses = first_wins + (outcome == 1), draws + (outcome == 0), losses + (outcome == -1)
    return {"win": first_wins / games, "draw": draws / games, "loss": losses / games}


class AgentTest(unittest.TestCase):
    def test_x_and_o_share_the_same_knowledge(self):
        # The same position seen by X, or with the marks swapped and seen by O, is ONE entry of the table.
        board = board_from("XO.|.X.|...")
        swapped = tuple(-c for c in board)
        self.assertEqual(QAgent.key(board, 1), QAgent.key(swapped, -1))

    def test_update_moves_the_value_towards_the_target(self):
        agent = QAgent(alpha=0.5)
        agent.update(EMPTY_BOARD, 1, 4, 1.0)
        agent.update(EMPTY_BOARD, 1, 4, 1.0)
        self.assertAlmostEqual(agent.values(EMPTY_BOARD, 1)[4], 0.75)

    def test_without_exploration_it_picks_the_best_legal_move(self):
        agent = QAgent(rng=random.Random(0))
        board = place(EMPTY_BOARD, 0, 1)
        agent.values(board, -1)[0] = 99.0  # a huge value on a cell that is already taken must be ignored
        agent.values(board, -1)[5] = 1.0
        self.assertEqual(agent.choose(board, -1), 5)

    def test_save_and_load(self):
        agent = QAgent()
        agent.update(EMPTY_BOARD, 1, 4, 1.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "q.json"
            agent.save(path)
            self.assertEqual(QAgent.load(path).table, {k: [round(v, 4) for v in values] for k, values in agent.table.items()})


class TrainingTest(unittest.TestCase):
    def test_training_makes_the_agent_much_better_than_an_untrained_one(self):
        rng = random.Random(5)
        untrained = evaluate(QAgent(rng=random.Random(0)), minimax_player, 200, rng)
        trained, _ = train(episodes=50_000, seed=0, eval_every=50_000, eval_games=10)  # same settings as the published model
        self.assertGreater(untrained["loss"], 0.5)
        self.assertEqual(evaluate(trained, minimax_player, 200, rng)["loss"], 0)

    def test_same_seed_gives_the_same_agent(self):
        a, _ = train(episodes=2_000, seed=7, eval_every=2_000, eval_games=4)
        b, _ = train(episodes=2_000, seed=7, eval_every=2_000, eval_games=4)
        self.assertEqual(a.table, b.table)


class ShippedModelTest(unittest.TestCase):
    def test_the_published_model_never_loses(self):
        agent, rng = QAgent.load(MODEL), random.Random(11)
        self.assertEqual(evaluate(agent, minimax_player, 500, rng)["loss"], 0)
        self.assertEqual(evaluate(agent, random_player, 500, rng)["loss"], 0)

    def test_it_wins_when_it_can_and_blocks_when_it_must(self):
        agent = QAgent.load(MODEL)
        self.assertEqual(agent.choose(board_from("XX.|OO.|..."), 1), 2)
        self.assertEqual(agent.choose(board_from("OO.|.X.|..."), 1), 2)


class PlayWindowTest(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        try:
            self.root = tk.Tk()
        except tk.TclError:
            self.skipTest("no display available")
        self.root.withdraw()
        from tictactoe_rl.gui import PlayApp
        self.app = PlayApp(self.root, QAgent.load(MODEL, rng=random.Random(0)))

    def tearDown(self):
        self.root.destroy()

    def test_the_human_moves_then_the_agent_answers(self):
        self.app.buttons[4].invoke()
        self.assertEqual(self.app.buttons[4].cget("text"), "X")
        self.app.agent_move()
        self.assertEqual(sum(1 for c in self.app.board if c == -1), 1)
        self.assertEqual(self.app.label.cget("text"), "Your turn")

    def test_a_whole_game_ends_with_a_result_and_never_with_a_human_win_against_the_agent(self):
        rng = random.Random(2)
        for _ in range(20):
            self.app.new_game()
            while result(self.app.board) is None:
                if self.app.player == self.app.human:
                    self.app.buttons[rng.choice(legal_moves(self.app.board))].invoke()
                else:
                    self.app.agent_move()
        self.assertEqual(self.app.score["you"], 0)  # the agent does not lose against random clicks
        self.assertEqual(sum(self.app.score.values()), 20)  # every game was counted exactly once

    def test_two_identical_finished_games_are_both_counted(self):
        self.app.human = 1
        for _ in range(2):
            self.app.board, self.app.player, self.app.counted = board_from("XXX|OO.|..."), -1, None
            self.app.refresh()
            self.app.refresh()  # refreshing again (for example toggling the thoughts) must not count it twice
        self.assertEqual(self.app.score["you"], 2)

    def test_new_game_swaps_sides_and_the_agent_opens(self):
        self.app.new_game()  # now the human is O, so X (the agent) must already have moved
        self.assertEqual(self.app.human, -1)
        self.assertEqual(sum(1 for c in self.app.board if c == 1), 1)

    def test_thoughts_are_shown_only_when_asked(self):
        self.app.new_game()
        empty_texts = [b.cget("text") for b in self.app.buttons if b.cget("text") == ""]
        self.assertTrue(empty_texts)  # hidden by default
        self.app.show_thoughts.set(True)
        self.app.board, self.app.player = EMPTY_BOARD, -self.app.human
        self.app.refresh()
        self.assertTrue(all(b.cget("text").startswith(("+", "-")) for b in self.app.buttons))


if __name__ == "__main__":
    unittest.main()
