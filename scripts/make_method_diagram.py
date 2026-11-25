"""Methodology overview diagram for the paper (paper/figures/fig_method.pdf).

Pure drawing: no data are read. Run with the project environment:
    .venv/Scripts/python.exe scripts/make_method_diagram.py [--png PATH]
Coordinates are in inches; the figure is sized for an IEEE full-width float (7.1 in).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "paper" / "figures" / "fig_method.pdf"
W, H = 7.1, 3.45
LH = 0.138          # line height (in) for 7 pt text
FS = 7

plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "mathtext.fontset": "dejavusans"})

INK, MUTED, EDGE, ACCENT = "#1f2933", "#52606d", "#7b8794", "#c2410c"
C_TRAIN, C_TARGET, C_MODEL, C_EVAL = "#e4ecf7", "#fdf0dc", "#e3f2e8", "#efe7f6"


def rbox(ax, x, y0, w, y1, fc, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y0), w, y1 - y0, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=EDGE, lw=0.8, ls=ls))


def lines(ax, x, y, items, title=None, w=None):
    """Write a title (centred in width w) and left-aligned lines from top y downwards."""
    if title:
        ax.text(x + w / 2, y, title, ha="center", va="top", fontsize=FS + 0.8,
                fontweight="bold", color=INK)
        y -= LH * 1.45
    for it in items:
        if it is None:          # blank half line
            y -= LH * 0.5
            continue
        text, kw = (it, {}) if isinstance(it, str) else it
        ax.text(x + 0.08, y, text, ha="left", va="top", fontsize=kw.get("fs", FS),
                color=kw.get("color", INK), fontweight=kw.get("weight", "normal"))
        y -= LH
    return y


def arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, color=INK,
                                 lw=1.0, shrinkA=0, shrinkB=0))


def main(png: str | None) -> None:
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    top, bot = 3.12, 0.80
    c1, w1 = 0.05, 1.45
    c2, w2 = 1.70, 1.62
    c3, w3 = 3.52, 1.83
    c4, w4 = 5.55, 1.50

    for x, w, t in [(c1, w1, "1  Learn from past years"), (c2, w2, "2  Known for target year $t$"),
                    (c3, w3, "3  Predict weekly shares"), (c4, w4, "4  Allocate and score")]:
        ax.text(x + w / 2, H - 0.07, t, ha="center", va="top", fontsize=7.6,
                fontweight="bold", color=MUTED)

    # 1. Training years
    rbox(ax, c1, bot, w1, top, C_TRAIN)
    lines(ax, c1, top - 0.08, [
        "Weekly cases $y_{m\\tau s}$, $\\tau<t$",
        ("(design A; all other years", {"color": MUTED}),
        (" in design C)", {"color": MUTED}),
        None,
        ("Fitted in-fold only:", {"weight": "bold"}),
        "• seasonal offset $h_{ms}$",
        "• centring of $\\log N$",
        "• weather climatology",
        "• ONI scaling",
        "• search climatology",
    ], title="Training years", w=w1)

    # 2. Target-year inputs
    nb = top - 0.50
    rbox(ax, c2, nb, w2, top, C_TARGET)
    lines(ax, c2, top - 0.10, [("Annual total $N_{mt}$ (known)", {"weight": "bold", "fs": 7.3}),
                               ("weekly counts $y_{mt}$ hidden", {"color": MUTED})])
    rbox(ax, c2, bot, w2, nb - 0.12, C_TARGET)
    lines(ax, c2, nb - 0.20, [
        ("(no case counts of year $t$)", {"color": MUTED}),
        None,
        ("Weather + ONI anomalies", {"weight": "bold"}),
        "  lags 0–20 wk  → M1",
        None,
        ("Google Trends “dengue”", {"weight": "bold", "color": ACCENT}),
        ("  anomaly, lags 0–3 wk", {"color": ACCENT}),
        ("  → S2 (proposed)", {"weight": "bold", "color": ACCENT}),
        None,
        ("Neighbours' curve, year $t$", {"weight": "bold"}),
        "  → S1 (upper bound only)",
    ], title="Same-year covariates", w=w2)

    # 3. Share model
    rbox(ax, c3, bot, w3, top, C_MODEL)
    lines(ax, c3, top - 0.08, [
        ("Dirichlet-multinomial", {"weight": "bold"}),
        ("B4 → B4s → B4s + covariates", {"color": MUTED}),
        None,
        "$\\eta_{mts}= h_{ms}+g_s+r_{R(m)s}+c_{ms}$",
        "$\\quad +\\ \\gamma^{\\top} Z_{mts}(N_{mt})$   size",
        "$\\quad +\\ \\theta^{\\top} X_{mts}$   covariates",
        None,
        "$\\hat\\pi_{mt}=\\mathrm{softmax}_s(\\eta_{mts})$",
        None, None,
        ("Alternative: scaled INLA", {"weight": "bold"}),
        "(base study's final model)",
        "+ the same covariates",
    ], title="Share model", w=w3)

    # 4. Allocation + evaluation
    ab = top - 0.78
    rbox(ax, c4, ab, w4, top, C_EVAL)
    lines(ax, c4, top - 0.08, ["$N_{mt}\\,\\hat\\pi_{mt}$, rounded by",
                               "largest remainder, so",
                               "$\\sum_s \\hat y_{mts}=N_{mt}$ exactly"],
          title="Exact allocation", w=w4)
    eb_top = ab - 0.15
    rbox(ax, c4, bot, w4, eb_top, C_EVAL)
    lines(ax, c4, eb_top - 0.08, [
        "• JSD of weekly shares",
        "• peak-week, onset error",
        "• coverage, CRPS",
        "• paired bootstrap over",
        "   places and test years",
        "• designs A, B, C",
        ("• locked 2024 test", {"weight": "bold"}),
    ], title="Score vs hidden truth", w=w4)

    # Arrows
    arrow(ax, (c2 + w2, top - 0.25), (c3, top - 0.25))                 # N -> model
    arrow(ax, (c2 + w2, (bot + nb - 0.12) / 2), (c3, (bot + nb - 0.12) / 2))  # covariates -> model
    arrow(ax, (c3 + w3, top - 0.35), (c4, top - 0.35))                 # model -> allocation
    arrow(ax, (c4 + w4 / 2, ab), (c4 + w4 / 2, eb_top))                # allocation -> evaluation
    # training -> model, routed below the target column
    ych = 0.64
    xs, xe = c1 + w1 / 2, c3 + 0.35
    ax.plot([xs, xs, xe], [bot, ych, ych], color=INK, lw=1.0, solid_capstyle="butt")
    arrow(ax, (xe, ych), (xe, bot))
    ax.text((xs + xe) / 2, ych + 0.03, "in-fold offsets, centring, climatologies",
            ha="center", va="bottom", fontsize=6.3, color=MUTED, style="italic")

    # Bottom band: data and leakage control
    rbox(ax, 0.05, 0.05, W - 0.10, 0.54, "white", ls=(0, (3, 2)))
    y = lines(ax, 0.10, 0.47, [
        "Brazil: 300 municipalities in 27 states, 2010–2023 (+ locked 2024); "
        "InfoDengue cases, NASA POWER weather, state-level Google Trends.",
        "Mexico: 32 states, 2017–2023 (+ locked 2024); OpenDengue / DGE cases, "
        "weather at state capitals, state-level Google Trends.",
        ("Leakage audit in every fold: all non-training years are replaced by random numbers, "
         "and nothing learned may change.", {"weight": "bold"}),
    ])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    if png:
        fig.savefig(png, dpi=220)
    print("wrote", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default=None, help="optional PNG preview path")
    main(ap.parse_args().png)
