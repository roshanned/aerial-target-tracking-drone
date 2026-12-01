"""
Make the figures used in the README and report from results/*_trace.csv.

    python scripts/plot_results.py

Writes:
    results/separation_vs_time.png
    results/trajectory_topdown.png
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

# Categorical palette, fixed order (validated for colour-vision deficiency).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

# Obstacle layout copied from DroneChaseSim.reset() (identical in v1 and v2).
BUILDINGS = [(2.0, 3.5, .40, .35), (-3.0, -2.0, .50, .40), (5.5, -3.0, .45, .45),
             (-2.0, 5.0, .35, .50), (7.0, 2.0, .55, .35), (-5.0, 0.0, .40, .40),
             (0.0, -5.5, .45, .30)]
TREES = [(1.0, -2.5, .55), (3.5, 1.0, .50), (-1.5, 2.5, .60), (6.0, -1.0, .45),
         (-4.0, 3.0, .50), (4.5, 4.5, .55), (-3.0, -5.0, .45), (0.5, 6.0, .60),
         (-6.0, -2.5, .40), (7.5, -4.0, .50)]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def load(name):
    with open(os.path.join(RES, f"{name}_trace.csv")) as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows]
            for k in ("t", "sep", "cx", "cy", "tx", "ty")}


def separation_plot():
    # (trace, label, colour, vertical label offset in points)
    series = [("v1_red", "v1: HSV (mid-eval)", BLUE, 7),
              ("v2_submitted_red", "v2 as submitted", ORANGE, -7),
              ("v2_red", "v2 + fixes (final)", AQUA, 0)]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for name, label, col, dy in series:
        d = load(name)
        ax.plot(d["t"], d["sep"], color=col, lw=1.6, label=label)
        ax.annotate(label, (d["t"][-1], d["sep"][-1]), xytext=(6, dy),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.axhline(2.0, color=INK2, lw=1, ls="--")
    ax.text(90, 1.75, "desired 2 m", ha="right", va="top", fontsize=8, color=INK2)
    ax.set_xlabel("simulated time (s)")
    ax.set_ylabel("chaser–target distance (m, log scale)")
    # Log scale: the runaway runs reach hundreds of metres; the final
    # version stays within a few metres and would be flat on a linear axis.
    ax.set_yscale("log")
    ax.set_ylim(0.5, 1500)
    ax.set_yticks([1, 2, 5, 10, 100, 1000])
    ax.set_yticklabels(["1", "2", "5", "10", "100", "1000"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3,
              bbox_to_anchor=(0, 1.0))
    ax.set_title("Separation over time (lower is better)", loc="left",
                 fontsize=11, color=INK)
    fig.savefig(os.path.join(RES, "separation_vs_time.png"))
    plt.close(fig)


def trajectory_plot():
    d = load("v2_red")
    fig, ax = plt.subplots(figsize=(6, 5.4))
    for x, y, hw, hd in BUILDINGS:
        ax.add_patch(Rectangle((x - hw, y - hd), 2 * hw, 2 * hd,
                               color="#9a9a9a", zorder=1))
    for x, y, r in TREES:
        ax.add_patch(Circle((x, y), r, color="#cfd8cf", zorder=1))
    ax.plot(d["tx"], d["ty"], color=ORANGE, lw=1.6, label="target (scripted)", zorder=2)
    ax.plot(d["cx"], d["cy"], color=BLUE, lw=1.4, label="chaser (v2 + fixes)", zorder=3)
    # Dot = chaser at the start of the measured window (after warm-up).
    ax.plot(d["cx"][0], d["cy"][0], "o", ms=8, color=BLUE, mec="white", mew=2, zorder=4)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("Top-down paths, 90 s run (grey = buildings, pale = trees)",
                 loc="left", fontsize=10.5, color=INK)
    fig.savefig(os.path.join(RES, "trajectory_topdown.png"))
    plt.close(fig)


if __name__ == "__main__":
    separation_plot()
    trajectory_plot()
    print("figures written to", RES)
