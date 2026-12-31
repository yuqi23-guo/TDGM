#!/usr/bin/env python3
"""Temporal contrasts for the TDGM manuscript.

Supplementary Figure 1 examines the temporal gate by pairing uniform- and late-projected
guidance within each protein group. 
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
OUT = ROOT / "figures"

UNIFORM = "#7F7F7F"
LATE = "#0072B2"
RAW = "#D55E00"
PROJ = "#0072B2"
NEUTRAL = "#3F3F3F"
ZERO = "#9A9A9A"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.2,
    "axes.labelsize": 7.2,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.9,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.015,
})


def read_csv(path: Path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def values(rows, arm, metric):
    return np.array([float(r[metric]) for r in rows if r["arm"] == arm])


def by_pocket(rows, arm, metric):
    return {r["pocket"]: float(r[metric]) for r in rows if r["arm"] == arm}


def boot_ci(x, n=10000, seed=20261215):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def jitter(n, width=0.06, seed=3):
    return np.random.default_rng(seed).uniform(-width, width, n)


def panel_letter(ax, letter):
    ax.text(-0.17, 1.055, letter, transform=ax.transAxes, fontsize=9.6,
            fontweight="bold", va="bottom", ha="left")


def mean_ci(ax, x, vals, color, marker="s", ms=4.1, lw=0.8):
    vals = np.asarray(vals, float)
    m = float(vals.mean())
    lo, hi = boot_ci(vals)
    ax.errorbar([x], [m], yerr=[[m - lo], [hi - m]], fmt=marker, ms=ms,
                color=color, ecolor=color, elinewidth=lw, capsize=1.6,
                capthick=lw, markeredgecolor="white", markeredgewidth=0.45,
                zorder=6)


f_rows = read_csv(DATA / "factorial_group_metrics_20261208.csv")
t_rows = read_csv(DATA / "telemetry_group_metrics_20261208.csv")
pockets = sorted({r["pocket"] for r in f_rows})
assert len(pockets) == 24


# ---------------------------------------------------------------------------
# Figure 2: temporal gate, paired within protein group
# ---------------------------------------------------------------------------
endpoints = [
    ("steric", "Steric yield", (-0.06, 0.93), "blue", "A", "+0.074 [0.042, 0.109]"),
    ("minpl", "minPL (Å)", (0.98, 2.80), "blue", "B", "+0.162 [0.137, 0.187]"),
    ("clash", "Clash25", (-0.032, 0.80), "blue", "C", "−0.030 [−0.038, −0.023]"),
    ("joint", "Joint-feasible yield", (-0.055, 0.82), "grey", "D", "−0.014 [−0.044, 0.016]"),
    ("bond", "Bond error (Å)", (0.038, 0.35), "orange", "E", "+0.011 [0.003, 0.020]"),
    ("valid", "Attempt validity", (0.395, 1.05), "grey", "F", "0.000 [−0.030, 0.028]"),
]
fig2, axes2 = plt.subplots(2, 3, figsize=(7.0, 3.44))
fig2.subplots_adjust(left=0.078, right=0.988, top=0.916, bottom=0.094,
                     wspace=0.43, hspace=0.58)

for ax, (key, label, ylim, accent, letter, ann) in zip(axes2.flat, endpoints):
    uni = by_pocket(f_rows, "T1_eq", key)
    late = by_pocket(f_rows, "T4_late", key)
    u = np.array([uni[p] for p in pockets])
    l = np.array([late[p] for p in pockets])
    assert len(u)==len(l)==24
    assert min(min(u),min(l)) > ylim[0] and max(max(u),max(l)) < ylim[1]
    x1 = jitter(len(u), 0.045, 11)
    x2 = 1 + jitter(len(l), 0.045, 21)
    for k in range(len(pockets)):
        ax.plot([x1[k], x2[k]], [u[k], l[k]], color=NEUTRAL, lw=0.34,
                alpha=0.27, zorder=1)
    ax.scatter(0 + jitter(len(u), 0.045, 11), u, s=8.5, color=UNIFORM,
               alpha=0.45, linewidths=0, zorder=2, clip_on=True)
    ax.scatter(1 + jitter(len(l), 0.045, 21), l, s=8.5, color=LATE,
               alpha=0.45, linewidths=0, zorder=2, clip_on=True)
    mean_ci(ax, 0, u, UNIFORM, marker="s")
    mean_ci(ax, 1, l, LATE, marker="s")
    ax.set_xlim(-0.34, 1.34)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 1], ["Uniform", "Late"])
    ax.set_ylabel(label)
    color = {"blue": LATE, "orange": RAW, "grey": NEUTRAL}[accent]
    ax.set_title(r"$\Delta$ " + ann, loc="right", fontsize=6.8,
                 color=color, pad=2.5)
    panel_letter(ax, letter)

fig2.add_artist(Rectangle((0, 0), 1, 1, transform=fig2.transFigure, facecolor="white", edgecolor="none", zorder=-100))
fig2.savefig(OUT / "figS1_temporal.pdf")
plt.close(fig2)
