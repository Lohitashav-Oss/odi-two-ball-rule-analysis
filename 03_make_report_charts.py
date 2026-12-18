#!/usr/bin/env python3
"""
03_make_report_charts.py
Presentation-ready charts (16:9, 300 DPI, dark theme) built ONLY from outputs/tables/*.csv.

Inputs  (written by 02_analyze_and_plot.py):
  outputs/tables/phase_comparison.csv
  outputs/tables/era_delta.csv
  outputs/tables/death_wickets.csv
  outputs/tables/finisher_entry_sr.csv

Outputs (4000 x 2250 px each):
  outputs/report_figures/01_phase_rpo.png
  outputs/report_figures/02_did_acceleration.png
  outputs/report_figures/03_finisher_entry_gap.png
  outputs/report_figures/04_death_dismissals.png

Every number, subtitle and sample-size caption is read from the CSVs (nothing is hard-coded).
Charts use only mapped/All rows; no Unknown-style charts are produced.
All rendered text is plain ASCII, so no font can show a missing-glyph box.

Usage:
  python 03_make_report_charts.py
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
TABLE_DIR = ROOT / "outputs" / "tables"
OUT_DIR = ROOT / "outputs" / "report_figures"

ERAS = ["Pre-Rule", "Post-Rule"]
PHASES = ["Powerplay", "Middle", "Death"]
PHASE_TICKS = {
    "Powerplay": "Powerplay\n(overs 1-10)",
    "Middle": "Middle\n(overs 11-34)",
    "Death": "Death\n(overs 35-50)",
}
MODES = ["caught", "bowled", "lbw", "run out", "stumped", "other"]

FIN_DEF = "new_batter_entry_first_10_innings_balls"
FIN_NEW = "Innings balls 1-10 (new batter)"
FIN_SET = "Innings balls 11+ (set batter)"

BG = "#0e1117"
PANEL = "#161B22"
COLORS = {"Pre-Rule": "#7C8BA1", "Post-Rule": "#F2994A"}  # muted slate / warm amber
INK = "#E6E9EE"      # primary light-gray text
MUTED = "#A3ADBA"    # secondary text
SUBTLE = "#76818F"   # captions
GRID = "#212833"
EDGE = "#3A4452"

W, H = 13.333, 7.5  # 16:9
DPI = 300
LEFT = 0.07

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": INK,
        "axes.edgecolor": EDGE,
        "axes.labelcolor": MUTED,
        "xtick.color": INK,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load(name: str, cols: list[str]) -> pd.DataFrame:
    path = TABLE_DIR / name
    if not path.exists():
        sys.exit(f"Missing {path}. Run 02_analyze_and_plot.py first.")
    df = pd.read_csv(path)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        sys.exit(f"{name} is missing columns: {missing}")
    return df


def row(df: pd.DataFrame, **conds) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for k, v in conds.items():
        mask &= df[k] == v
    sub = df[mask]
    if len(sub) != 1:
        sys.exit(f"Expected exactly one row for {conds}, found {len(sub)}.")
    return sub.iloc[0]


def sgn(v: float, nd: int = 2) -> str:
    return f"{v:+.{nd}f}"


def fnum(v: float, nd: int = 2) -> str:
    return "n/a" if pd.isna(v) else f"{v:.{nd}f}"


def new_slide(title: str, subtitle: str, caption: str) -> plt.Figure:
    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor(BG)
    fig.text(LEFT, 0.950, title, fontsize=26, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(LEFT, 0.880, "\n".join(textwrap.wrap(subtitle, 108)), fontsize=15, color=MUTED,
             ha="left", va="top", linespacing=1.3)
    fig.text(LEFT, 0.028, "\n".join(textwrap.wrap(caption, 150)), fontsize=10.5, color=SUBTLE,
             ha="left", va="bottom", linespacing=1.35)
    return fig


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.9)
    ax.tick_params(axis="x", length=0, labelsize=14)
    ax.tick_params(axis="y", labelsize=12)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(EDGE)


def legend_above(ax: plt.Axes) -> None:
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.015), ncol=2, frameon=False,
              fontsize=14, borderaxespad=0, handlelength=1.2, columnspacing=2.0,
              labelcolor=INK)


def check_glyphs(fig: plt.Figure, name: str) -> None:
    """Warn if any rendered text contains a non-ASCII character (risk of a missing-glyph box)."""
    for t in fig.findobj(matplotlib.text.Text):
        txt = t.get_text()
        if any(ord(ch) > 126 for ch in txt):
            print(f"[warn] {name}: non-ASCII text may not render: {txt!r}")


def save(fig: plt.Figure, name: str) -> None:
    check_glyphs(fig, name)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=DPI, facecolor=BG)  # no tight bbox: keeps exact 16:9 canvas
    plt.close(fig)
    print(f"[saved] {path}")


def n_fmt(v: float) -> str:
    return f"{int(round(v)):,}"


# --------------------------------------------------------------------------- #
# 1. Phase RPO
# --------------------------------------------------------------------------- #
def chart_phase_rpo(pc: pd.DataFrame) -> None:
    vals = {e: [row(pc, era=e, phase=p)["rpo"] for p in PHASES] for e in ERAS}
    deltas = [vals["Post-Rule"][i] - vals["Pre-Rule"][i] for i in range(len(PHASES))]
    d_pp, d_mid, d_dth = deltas

    subtitle = (
        f"Death overs: {fnum(vals['Pre-Rule'][2])} -> {fnum(vals['Post-Rule'][2])} RPO "
        f"({sgn(d_dth)}). Powerplay {sgn(d_pp)}, Middle {sgn(d_mid)} (Post-Rule vs Pre-Rule)."
    )
    cap_parts = []
    for e in ERAS:
        sub = pc[pc["era"] == e]
        cap_parts.append(
            f"{e}: {n_fmt(sub['innings_count'].max())} innings, {n_fmt(sub['legal_balls'].sum())} legal balls"
        )
    death_parts = [f"{e} {n_fmt(row(pc, era=e, phase='Death')['legal_balls'])}" for e in ERAS]
    caption = ("Sample: " + "  |  ".join(cap_parts) +
               "  |  Overs 35-50 legal balls: " + ", ".join(death_parts) +
               ".  RPO = runs per over (legal balls).")

    fig = new_slide("Run rate by phase", subtitle, caption)
    ax = fig.add_axes([LEFT, 0.20, 0.89, 0.51])
    style_axes(ax)

    x = np.arange(len(PHASES))
    width = 0.36
    ymax = max(max(v) for v in vals.values())
    for i, e in enumerate(ERAS):
        bars = ax.bar(x + (i - 0.5) * width, vals[e], width, color=COLORS[e], label=e, zorder=3)
        ax.bar_label(bars, labels=[fnum(v) for v in vals[e]], padding=5, fontsize=15,
                     fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([PHASE_TICKS[p] for p in PHASES])
    ax.set_ylim(0, ymax * 1.16)
    ax.set_ylabel("Runs per over", fontsize=13)
    legend_above(ax)
    save(fig, "01_phase_rpo.png")


# --------------------------------------------------------------------------- #
# 2. DiD acceleration
# --------------------------------------------------------------------------- #
def _nudged_offsets(values: list[float], span: float) -> list[int]:
    """Vertical label offsets (points) so two close values do not collide."""
    if abs(values[0] - values[1]) < 0.16 * span:
        return [9, -9] if values[0] >= values[1] else [-9, 9]
    return [0, 0]


def chart_did(ed: pd.DataFrame) -> None:
    mid = row(ed, quantity="middle_rpo")
    dth = row(ed, quantity="death_rpo")
    gap = row(ed, quantity="death_minus_middle_rpo")

    did, lo, hi = gap["post_minus_pre"], gap["ci95_low"], gap["ci95_high"]
    straddles = pd.notna(lo) and pd.notna(hi) and lo <= 0 <= hi
    subtitle = (
        f"Difference-in-differences: the Death-Middle run-rate gap moved {sgn(did, 3)} RPO "
        f"(Post-Rule vs Pre-Rule; 95% CI [{sgn(lo, 3)}, {sgn(hi, 3)}]"
        f"{'; interval includes zero' if straddles else ''})."
    )
    caption = (
        f"Sample (Overs 11-34 + 35-50): Pre-Rule: {n_fmt(gap['pre_innings'])} innings, "
        f"{n_fmt(gap['pre_legal_balls'])} legal balls, {n_fmt(gap['n_matches_pre'])} matches  |  "
        f"Post-Rule: {n_fmt(gap['post_innings'])} innings, {n_fmt(gap['post_legal_balls'])} legal balls, "
        f"{n_fmt(gap['n_matches_post'])} matches.  CI: match-level bootstrap; descriptive, not causal."
    )

    fig = new_slide("Death-over acceleration: Pre-Rule vs Post-Rule", subtitle, caption)
    ax1 = fig.add_axes([LEFT, 0.21, 0.50, 0.47])
    ax2 = fig.add_axes([0.68, 0.21, 0.28, 0.47])
    style_axes(ax1)
    style_axes(ax2)

    # Left: slope chart Middle -> Death
    series = {
        "Pre-Rule": [mid["pre_rule"], dth["pre_rule"]],
        "Post-Rule": [mid["post_rule"], dth["post_rule"]],
    }
    allv = series["Pre-Rule"] + series["Post-Rule"]
    lo_y, hi_y = min(allv), max(allv)
    span = max(hi_y - lo_y, 0.5)
    for e in ERAS:
        ax1.plot([0, 1], series[e], color=COLORS[e], lw=3.2, marker="o", ms=11,
                 markeredgecolor=BG, markeredgewidth=2, zorder=3)
    for j, ha, dx in ((0, "right", -12), (1, "left", 12)):
        vs = [series["Pre-Rule"][j], series["Post-Rule"][j]]
        offs = _nudged_offsets(vs, span)
        for e, v, off in zip(ERAS, vs, offs):
            label = fnum(v) if j == 0 else f"{fnum(v)}  {e}"
            ax1.annotate(label, (j, v), textcoords="offset points", xytext=(dx, off),
                         ha=ha, va="center", fontsize=14, fontweight="bold", color=COLORS[e])
    ax1.set_xlim(-0.45, 1.75)
    ax1.set_ylim(lo_y - 0.35 * span, hi_y + 0.35 * span)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Middle\n(overs 11-34)", "Death\n(overs 35-50)"])
    ax1.set_ylabel("Runs per over", fontsize=13)
    ax1.set_title("RPO by phase", fontsize=15, fontweight="bold", color=INK, loc="left", pad=12)

    # Right: acceleration bars (Death - Middle)
    gaps = [gap["pre_rule"], gap["post_rule"]]
    bars = ax2.bar([0, 1], gaps, width=0.55, color=[COLORS[e] for e in ERAS], zorder=3)
    ax2.axhline(0, color="#5A6676", lw=1.2, zorder=2)
    gmax, gmin = max(gaps + [0]), min(gaps + [0])
    pad = max(gmax - gmin, 0.2)
    ax2.set_ylim(gmin - 0.25 * pad if gmin < 0 else 0, gmax + 0.55 * pad)
    for rect, v in zip(bars, gaps):
        ax2.annotate(sgn(v), (rect.get_x() + rect.get_width() / 2, v),
                     xytext=(0, 6 if v >= 0 else -6), textcoords="offset points",
                     ha="center", va="bottom" if v >= 0 else "top",
                     fontsize=15, fontweight="bold", color=INK)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(ERAS)
    ax2.set_ylabel("Death RPO - Middle RPO", fontsize=13)
    ax2.set_title("Acceleration into the death", fontsize=15, fontweight="bold", color=INK,
                  loc="left", pad=12)
    ax2.text(0.5, 0.97, f"DiD {sgn(did, 3)} RPO", transform=ax2.transAxes, ha="center", va="top",
             fontsize=14, fontweight="bold", color=INK,
             bbox={"boxstyle": "round,pad=0.35", "fc": PANEL, "ec": EDGE})
    save(fig, "02_did_acceleration.png")


# --------------------------------------------------------------------------- #
# 3. Finisher entry gap (innings-ball definition)
# --------------------------------------------------------------------------- #
def chart_finisher(fin: pd.DataFrame) -> None:
    d = fin[fin["definition"] == FIN_DEF]
    if d.empty:
        sys.exit(f"finisher_entry_sr.csv has no rows for definition '{FIN_DEF}'.")
    buckets = [FIN_NEW, FIN_SET]
    tick_labels = ["New batter\n(innings balls 1-10)", "Set batter\n(innings balls 11+)"]

    sr = {e: [row(d, era=e, bucket=b)["strike_rate"] for b in buckets] for e in ERAS}
    nb = {e: [row(d, era=e, bucket=b)["balls_faced"] for b in buckets] for e in ERAS}
    gaps = {e: sr[e][0] - sr[e][1] for e in ERAS}

    subtitle = (
        f"New-batter strike rate minus set-batter strike rate: Pre-Rule {sgn(gaps['Pre-Rule'], 1)}, "
        f"Post-Rule {sgn(gaps['Post-Rule'], 1)} runs per 100 balls (Overs 35-50 only)."
    )
    cap_parts = []
    for e in ERAS:
        sub = d[d["era"] == e]
        cap_parts.append(
            f"{e}: {n_fmt(sub['innings_count'].max())} innings, {n_fmt(sub['balls_faced'].sum())} batter balls "
            f"(new batter {n_fmt(nb[e][0])}, set {n_fmt(nb[e][1])})"
        )
    small = any(v < 200 for e in ERAS for v in nb[e])
    caption = ("Sample: " + "  |  ".join(cap_parts) +
               ".  Batter balls exclude wides. New batter = batter's innings balls 1-10, counted over the "
               "whole innings, restricted to balls bowled in Overs 35-50."
               + ("  * Fewer than 200 balls: interpret with caution." if small else ""))

    fig = new_slide("Strike rate in Overs 35-50: new batters vs set batters", subtitle, caption)
    ax = fig.add_axes([LEFT, 0.20, 0.89, 0.51])
    style_axes(ax)

    x = np.arange(len(buckets))
    width = 0.36
    ymax = np.nanmax([v for e in ERAS for v in sr[e]])
    for i, e in enumerate(ERAS):
        heights = [0 if pd.isna(v) else v for v in sr[e]]
        bars = ax.bar(x + (i - 0.5) * width, heights, width, color=COLORS[e], label=e, zorder=3)
        short = [(0 if pd.isna(v) else v) < 0.2 * ymax for v in sr[e]]  # too short to hold an inside label
        labels = [
            fnum(v, 1) + ("*" if n < 200 else "") + (f"\nn={n_fmt(n)}" if sh else "")
            for v, n, sh in zip(sr[e], nb[e], short)
        ]
        ax.bar_label(bars, labels=labels, padding=5, fontsize=15, fontweight="bold", color=INK)
        for rect, n, sh in zip(bars, nb[e], short):
            if sh:
                continue
            ax.text(rect.get_x() + rect.get_width() / 2, ymax * 0.03, f"n={n_fmt(n)}",
                    ha="center", va="bottom", fontsize=12, color=BG, fontweight="bold", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels)
    ax.set_ylim(0, ymax * 1.16)
    ax.set_ylabel("Strike rate (runs per 100 balls)", fontsize=13)
    legend_above(ax)
    save(fig, "03_finisher_entry_gap.png")


# --------------------------------------------------------------------------- #
# 4. Death dismissals
# --------------------------------------------------------------------------- #
def chart_dismissals(dw: pd.DataFrame) -> None:
    allrows = dw[dw["bowling_style"] == "All"]
    cols = {m: f"{m.replace(' ', '_')}_pct" for m in MODES}
    pct = {e: [row(allrows, era=e)[cols[m]] for m in MODES] for e in ERAS}
    meta = {e: row(allrows, era=e) for e in ERAS}

    shifts = [
        (m, pct["Post-Rule"][i] - pct["Pre-Rule"][i], pct["Pre-Rule"][i], pct["Post-Rule"][i])
        for i, m in enumerate(MODES)
        if pd.notna(pct["Post-Rule"][i]) and pd.notna(pct["Pre-Rule"][i])
    ]
    if shifts:
        m, dlt, a, b = max(shifts, key=lambda t: abs(t[1]))
        subtitle = (f"Largest change in share (Post-Rule vs Pre-Rule): {m} {sgn(dlt, 1)} percentage points "
                    f"({a:.1f}% -> {b:.1f}%).")
    else:
        subtitle = "Share of Overs 35-50 dismissals by mode, Pre-Rule vs Post-Rule."

    caption = "Sample (Overs 35-50): " + "  |  ".join(
        f"{e}: {n_fmt(meta[e]['innings_count'])} innings, {n_fmt(meta[e]['legal_balls'])} legal balls, "
        f"{n_fmt(meta[e]['dismissals'])} dismissals" for e in ERAS
    ) + ".  Includes run outs; excludes retired hurt. Caught includes caught-and-bowled."

    fig = new_slide("How wickets fall in Overs 35-50", subtitle, caption)
    ax = fig.add_axes([0.13, 0.20, 0.83, 0.51])
    style_axes(ax, grid_axis="x")
    ax.tick_params(axis="y", labelsize=15, colors=INK)
    ax.tick_params(axis="x", labelsize=12)

    y = np.arange(len(MODES))
    h = 0.36
    allv = [v for e in ERAS for v in pct[e] if pd.notna(v)]
    xmax = max(allv) if allv else 1
    for i, e in enumerate(ERAS):
        vals = [0 if pd.isna(v) else v for v in pct[e]]
        bars = ax.barh(y + (i - 0.5) * h, vals, h, color=COLORS[e], zorder=3,
                       label=f"{e} (n={n_fmt(meta[e]['dismissals'])} dismissals)")
        ax.bar_label(bars, labels=[("n/a" if pd.isna(v) else f"{v:.1f}%") for v in pct[e]],
                     padding=6, fontsize=13, fontweight="bold", color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(MODES)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.15)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Share of Overs 35-50 dismissals", fontsize=13)
    legend_above(ax)
    save(fig, "04_death_dismissals.png")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    pc = load("phase_comparison.csv", ["era", "phase", "innings_count", "legal_balls", "rpo"])
    ed = load("era_delta.csv", ["quantity", "pre_rule", "post_rule", "post_minus_pre", "ci95_low",
                                "ci95_high", "pre_innings", "post_innings", "pre_legal_balls",
                                "post_legal_balls", "n_matches_pre", "n_matches_post"])
    dw = load("death_wickets.csv", ["era", "bowling_style", "innings_count", "legal_balls", "dismissals"]
              + [f"{m.replace(' ', '_')}_pct" for m in MODES])
    fin = load("finisher_entry_sr.csv", ["definition", "era", "bucket", "innings_count", "balls_faced",
                                         "strike_rate"])

    chart_phase_rpo(pc)
    chart_did(ed)
    chart_finisher(fin)
    chart_dismissals(dw)

    did = row(ed, quantity="death_minus_middle_rpo")["post_minus_pre"]
    print(f"\nDiD (Death-Middle gap, Post - Pre) read from era_delta.csv: {sgn(did, 3)} RPO")


if __name__ == "__main__":
    main()