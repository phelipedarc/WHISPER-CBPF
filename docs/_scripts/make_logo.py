"""Draw the WHISPER logo: a transient light curve (fast rise, slow decline) and the wordmark.

Writes docs/_static/whisper_logo_{light,dark}.svg/.png and favicon.png. Run from anywhere:
    python docs/_scripts/make_logo.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parents[1] / "_static"
CMAP = LinearSegmentedColormap.from_list("w", ["#1d4f9c", "#1b9e5a", "#eb6834", "#b3261e"])


def curve(t):
    """A Bazin shape (fast rise, slow decline), peak normalised to 1."""
    def f(x):
        return np.exp(-(x - 1.0) / 1.1) / (1.0 + np.exp(-(x - 1.0) / 0.16))
    grid = np.linspace(0.0, 5.0, 2001)
    return f(t) / f(grid).max()


def draw_icon(ax, ink):
    t = np.linspace(0.15, 5.0, 400)
    y = curve(t)
    seg = np.stack([np.column_stack([t[:-1], y[:-1]]), np.column_stack([t[1:], y[1:]])], axis=1)
    ax.add_collection(LineCollection(seg, colors=CMAP(np.linspace(0, 1, len(seg))), linewidths=5,
                                     capstyle="round"))
    tp = np.array([0.5, 0.75, 1.0, 1.3, 1.7, 2.15, 2.7, 3.3, 4.0, 4.7])
    rng = np.random.default_rng(3)
    yp = curve(tp) + rng.normal(0, 0.02, tp.size)
    ax.errorbar(tp, yp, yerr=0.07, fmt="none", ecolor=ink, elinewidth=1.6, capsize=0, zorder=3)
    ax.scatter(tp, yp, s=70, c=[CMAP(x) for x in (tp - 0.15) / 4.85], edgecolors=ink,
               linewidths=1.5, zorder=4)
    ax.set_xlim(0, 5.2)
    ax.set_ylim(-0.12, 1.22)
    ax.axis("off")


def logo(ink, name):
    fig = plt.figure(figsize=(6.4, 1.9))
    ax = fig.add_axes([0.0, 0.04, 0.33, 0.92])
    draw_icon(ax, ink)
    fig.text(0.355, 0.50, "WHISPER", fontsize=50, fontweight="bold", color=ink,
             family="DejaVu Serif", va="center")
    fig.text(0.362, 0.14, "transient light curves, CPU or GPU", fontsize=12.5, color=ink,
             family="DejaVu Sans", va="center", alpha=0.8)
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, transparent=True)
    plt.close(fig)


logo("#1a1a1a", "whisper_logo_light")
logo("#f2f2f2", "whisper_logo_dark")
fig = plt.figure(figsize=(1.0, 1.0))
draw_icon(fig.add_axes([0.02, 0.02, 0.96, 0.96]), "#1a1a1a")
fig.savefig(OUT / "favicon.png", dpi=64, transparent=True)
plt.close(fig)
print("written to", OUT)
