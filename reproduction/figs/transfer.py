"""Integrated MSE of prespecified one-label procedures on 135 finite laws."""
from pathlib import Path
from statistics import fmean
import csv
import matplotlib as mpl
from matplotlib.lines import Line2D
from figure_style import TEXT, PALETTE, figure_grid, use_style, save

base = Path(__file__).resolve().parent
use_style()
mpl.rcParams["svg.hashsalt"] = "ranking"


def read(name):
    with (base / "data" / (name+".csv")).open(newline="") as f:
        return {(a["domain"],a["panel"],a["score"]): a for a in csv.DictReader(f)}


rank = read("mixed_transfer")
seen = read("top")
assert rank.keys() == seen.keys() and len(seen) == 135
methods = ("affine26", "two", "eight", "shrunk")
names = ["Common 26", "Two depths", "Eight depths", "Adjusted 15/24"]
domains = [("choice", "(a)  Multiple choice", [20, 30, 40, 50]),
           ("code", "(b)  Code", [4, 8, 16, 32, 64]),
           ("fresh", "(c)  Categorical", [1, 2, 4, 8, 16, 32, 64])]
fig, axes = figure_grid(1, 3, TEXT, ratio=.347, sharey=True)
c0, c1, c2 = PALETTE["blue"], PALETTE["red"], PALETTE["green"]
for ax, (domain, title, ticks) in zip(axes, domains):
    keys = [k for k in seen if k[0] == domain]
    def mse(data, col):
        return fmean(float(data[k][col]) for k in keys)*1e5
    ax.set_title(title, loc="left", fontsize=9, pad=6, fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_ylim(-.6, 4.47)
    ax.set_yticks([4, 3, 2, 1, 0], labels=[*names, "Always zero"])
    ax.set_xticks(ticks, labels=ticks)
    ax.set_xlim((ticks[0]*.94 if domain=="choice" else ticks[0]*.92),ticks[-1]*1.06)
    ax.set_xlabel(r"Mean MSE  ($\times 10^{-5}$)")
    ax.grid(False)
    for i, name in enumerate(methods):
        j = 4-i
        actual = mse(seen, name)
        if name != "shrunk":
            blind = mse(rank, name+"_mse")
            ax.plot([actual, blind], [j, j], lw=1.35, color="#acb1b4", zorder=1)
            ax.plot(blind, j, "o", color=c0, mfc="white", ms=6.7, mew=1.05, zorder=2)
            ax.plot(actual, j, "o", color=c1, ms=3.95, zorder=3)
        else:
            ax.plot(actual, j, "D", color=c2, ms=4.7)
            ax.annotate(f"{actual:.2f}", (actual, j), (6, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=8.6)
    zero = mse(seen, "zero")
    ax.plot(zero, 0, "s", color="#55595b", ms=4.5)
    ax.annotate(f"{zero:.2f}", (zero, 0), (6, 0), textcoords="offset points",
                ha="left", va="center", fontsize=8.6)
    ax.axhline(1.5, ls=":", color="0.68", lw=.72)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", pad=3)
    ax.set_axisbelow(True)
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
axes[0].set_ylabel('One-label estimator', labelpad=5)
artists = [Line2D([], [], marker=m, color=c, markerfacecolor=("white" if i==0 else c),
                  ms=5, mew=1, lw=0, label=l)
           for i,(m,c,l) in enumerate([("o", c0, "Ranks only"), ("o", c1, "Merge ties"),
                                       ("D", c2, "Adjust transfer"), ("s", "#55595b", "Zero")])]
fig.legend(handles=artists, loc="outside lower center", frameon=False, ncols=4,
           fontsize=8.5, handletextpad=.12, columnspacing=1.3, borderaxespad=0)
save(fig, str(base / "transfer"))
