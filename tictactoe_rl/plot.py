"""Draw the learning curve: how the results change while the agent trains."""

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt


def plot_history(history, path) -> None:
    episodes = [h["episode"] for h in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, key, title in ((axes[0], "vs_random", "Against a random player"), (axes[1], "vs_perfect", "Against a perfect player")):
        for outcome, color in (("win", "#2e7d32"), ("draw", "#9e9e9e"), ("loss", "#c62828")):
            axis.plot(episodes, [100 * h[key][outcome] for h in history], color=color, label=outcome)
        axis.set_title(title)
        axis.set_xlabel("training games")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("% of games")
    axes[1].legend(loc="center right")
    figure.suptitle("What the agent achieves while it learns (it always plays its best move)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
