"""Common depth for three loss functions, using certified risk bounds."""
import csv
from math import comb, sqrt
from pathlib import Path
import matplotlib as mpl
from figure_style import TEXT, PALETTE, figure_grid, use_style, save

use_style()
mpl.rcParams["svg.hashsalt"] = "ranking"
base = Path(__file__).resolve().parent
L, K, G = 8, 16, 4800


def lookup(file, column):
    with (base / "data" / file).open() as handle:
        return {int(row["d"]): 100 * float(row[column])
                for row in csv.DictReader(handle) if row["tag"] == "depth"}


def unbiased(d):
    norm = sum(abs(comb(j - 1, K - 1) / comb(d, K) -
                   comb(j - 1, L - 1) / comb(d, L)) for j in range(1, d + 1))
    return 50 * norm / sqrt(G // d)


x = range(K, 35)
cases = [
    ("(a)  Unbiased SD", {d: unbiased(d) for d in x}, 24, "blue"),
    ("(b)  5% decision margin", lookup("common_depth.csv", "upper"), 25, "red"),
    ("(c)  Affine RMSE", lookup("affine.csv", "hi"), 26, "green"),
]
fig, axes = figure_grid(1, 3, TEXT, ratio=.305)
for panel, (title, values, best, colour) in zip(axes, cases):
    color = PALETTE[colour]
    assert min(values, key=values.get) == best
    y = [values[d] for d in x]
    dist = max(y) - min(y)
    panel.set_title(title, loc="left", pad=5, fontsize=9, fontweight="bold")
    panel.set_xlim(15.4, 34.6)
    panel.set_ylim(min(y) - .27 * dist, max(y) + .10 * dist)
    panel.plot(x, y, lw=1.1, marker="o", markersize=2.7, color=color)
    panel.plot(best, values[best], marker="D", color=color, markersize=5,
               markeredgecolor="white", markeredgewidth=.6)
    panel.annotate(f"$d={best}$", (best, values[best]), (best, min(y) + .54 * dist),
                   va="bottom", ha="center", color="#202020", fontsize=9,
                   arrowprops=dict(arrowstyle="-", color="#545454", lw=.8,
                                   shrinkA=3, shrinkB=5))
    panel.set_xticks([16, 20, 24, 28, 32])
    panel.set_xlabel("Slate depth")
    panel.set_ylabel("Percentage points")
save(fig, str(base / "objectives"))
