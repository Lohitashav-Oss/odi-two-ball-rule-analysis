#!/usr/bin/env python3
"""
05_death_pressure_and_wickets.py
Overs 35-50 scoring by wickets lost entering the death and by 2nd-innings chase pressure.

Reads  : data/processed/odi_balls.parquet   (written by 01_fetch_and_parse.py; no re-fetch)
Writes : outputs/tables/death_wickets_and_chase_pressure.csv
         outputs/report_figures/06_death_pressure_wickets_3.png   (dark theme, ASCII-only text)

Scope: full 50-over, non-DLS Men's ODIs (is_full_50 and not is_dls). Only innings that faced at
least one legal ball in Overs 35-50 are included (innings that ended earlier have no death overs).

Entry state (at the start of Over 35, i.e. 34.1; both innings pooled)
  * wickets lost = dismissals in Overs 1-34 (every dismissal incl. run outs, except retired hurt /
    retired not out).
  * "Wickets in Hand (0-3 wickets lost by Over 34)" vs "Exposed Lower-Middle Order (4+ wickets lost
    by Over 34)".

Chase pressure (2nd innings only)
  * target = 1st-innings total (all runs incl. extras) + 1; runs needed at 34.1 = target - score after
    Over 34; RRR = runs needed / 16 overs (full 50-over matches).
  * "Manageable Chase (RRR <= 7.5 at Over 34)" vs "High-Pressure Chase (RRR > 7.5 at Over 34)"
    (change the cut-off with --rrr-threshold).
  * Chase win % = chases won / chases with a decided result (ties and no-results are excluded and
    reported in the console).

Metrics are for Overs 35-50 and follow 02_analyze_and_plot.py: RPO = all runs / legal balls * 6;
boundary % and dot % over legal balls; dismissals per 100 legal balls.
CIs are 95% percentile bootstraps over matches, resampled within each era.

Usage:
  python 05_death_pressure_and_wickets.py
  python 05_death_pressure_and_wickets.py --rrr-threshold 8 --n-boot 5000 --seed 7
"""
from __future__ import annotations

import argparse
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
PARQUET_PATH = ROOT / "data" / "processed" / "odi_balls.parquet"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "report_figures"
TABLE_PATH = TABLE_DIR / "death_wickets_and_chase_pressure.csv"
FIG_NAME = "06_death_pressure_wickets_3.png"

ERAS = ["Pre-Rule", "Post-Rule"]
NOT_DISMISSALS = {"retired hurt", "retired not out"}
DEATH_START = 35          # first death over (1-indexed)
OVERS_REMAINING = 16.0    # overs 35-50 in a full 50-over innings

WIH = "Wickets in Hand (0-3 wickets lost by Over 34)"
EXP = "Exposed Lower-Middle Order (4+ wickets lost by Over 34)"

# ---- dark theme (matches 03/04) ----
W, H = 13.333, 7.5
DPI = 300
LEFT = 0.07
BG = "#0e1117"
PANEL = "#161B22"
COLORS = {"Pre-Rule": "#7C8BA1", "Post-Rule": "#F2994A"}
INK = "#E6E9EE"
MUTED = "#A3ADBA"
SUBTLE = "#76818F"
GRID = "#212833"
EDGE = "#3A4452"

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

REQUIRED = [
    "match_id", "innings_no", "over_number", "is_legal", "runs_total", "is_four", "is_six",
    "dismissal_kind", "era", "is_full_50", "is_dls", "batting_team", "outcome_winner",
]


# --------------------------------------------------------------------------- #
# Loading + innings states
# --------------------------------------------------------------------------- #
def load_data() -> pd.DataFrame:
    if not PARQUET_PATH.exists():
        sys.exit(f"Missing {PARQUET_PATH}. Run 01_fetch_and_parse.py first.")
    df = pd.read_parquet(PARQUET_PATH)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"Parquet is missing required columns: {missing}")
    for c in ["era", "dismissal_kind", "batting_team", "outcome_winner"]:
        df[c] = df[c].astype(object)

    n_all = df["match_id"].nunique()
    keep = df["is_full_50"].fillna(False).astype(bool) & ~df["is_dls"].fillna(False).astype(bool)
    dropped = df.loc[~keep, "match_id"].nunique()
    df = df[keep].copy()
    print(f"[load] Excluded {dropped} reduced-overs/DLS matches (of {n_all}); "
          f"{df['match_id'].nunique()} full 50-over non-DLS matches kept.")
    if df.empty:
        sys.exit("No deliveries left after filtering.")

    df["legal"] = df["is_legal"].astype(int)
    legal_b = df["is_legal"].astype(bool)
    df["dot_legal"] = (legal_b & (df["runs_total"] == 0)).astype(int)
    df["bdry_legal"] = (legal_b & (df["is_four"].astype(bool) | df["is_six"].astype(bool))).astype(int)
    df["is_dismissal"] = (
        df["dismissal_kind"].notna() & ~df["dismissal_kind"].isin(NOT_DISMISSALS)
    ).astype(int)
    df["inn_key"] = df["match_id"].astype(str) + "_" + df["innings_no"].astype(str)
    return df


def innings_states(df: pd.DataFrame, rrr_threshold: float) -> pd.DataFrame:
    """One row per innings with entry-state and chase-pressure labels (NaN where not applicable)."""
    keys = ["match_id", "innings_no"]
    base = df.groupby(keys).agg(
        era=("era", "first"),
        batting_team=("batting_team", "first"),
        outcome_winner=("outcome_winner", "first"),
        total=("runs_total", "sum"),
    )
    early = df[df["over_number"] < DEATH_START].groupby(keys).agg(
        score_34=("runs_total", "sum"), wkts_34=("is_dismissal", "sum")
    )
    death_legal = df[(df["over_number"] >= DEATH_START) & (df["legal"] == 1)]
    reached = death_legal.groupby(keys).size().rename("death_legal_balls")

    inn = base.join(early).join(reached)
    inn[["score_34", "wkts_34"]] = inn[["score_34", "wkts_34"]].fillna(0)
    inn["reached_death"] = inn["death_legal_balls"].fillna(0) > 0

    inn["entry_group"] = np.where(inn["wkts_34"] <= 3, WIH, EXP)

    first_total = inn.xs(1, level="innings_no")["total"]
    inn = inn.reset_index()
    inn["target"] = np.where(inn["innings_no"] == 2, inn["match_id"].map(first_total) + 1, np.nan)
    inn["required"] = inn["target"] - inn["score_34"]
    inn["rrr_34"] = inn["required"] / OVERS_REMAINING

    man = f"Manageable Chase (RRR <= {rrr_threshold:g} at Over 34)"
    high = f"High-Pressure Chase (RRR > {rrr_threshold:g} at Over 34)"
    is_chase = (inn["innings_no"] == 2) & inn["rrr_34"].notna()
    inn["chase_group"] = np.where(is_chase, np.where(inn["rrr_34"] <= rrr_threshold, man, high), None)

    inn["chase_decided"] = inn["outcome_winner"].notna()
    inn["chase_won"] = inn["chase_decided"] & (inn["batting_team"] == inn["outcome_winner"])
    inn.attrs["labels"] = (man, high)
    return inn


# --------------------------------------------------------------------------- #
# Metrics + bootstrap
# --------------------------------------------------------------------------- #
def metrics(e: pd.DataFrame, chase: bool) -> dict:
    legal = int(e["legal"].sum())
    runs = int(e["runs_total"].sum())
    dis = int(e["is_dismissal"].sum())
    nan = np.nan
    out = {
        "innings_count": int(e.loc[e["legal"] == 1, "inn_key"].nunique()),
        "legal_balls": legal,
        "runs": runs,
        "rpo": runs / legal * 6 if legal else nan,
        "boundary_pct": e["bdry_legal"].sum() / legal * 100 if legal else nan,
        "dot_pct": e["dot_legal"].sum() / legal * 100 if legal else nan,
        "dismissals": dis,
        "dismissals_per_100_balls": dis / legal * 100 if legal else nan,
        "chase_wins": nan,
        "chase_decided": nan,
        "chase_win_pct": nan,
    }
    if chase:
        ik = e.drop_duplicates("inn_key")
        decided = int(ik["chase_decided"].sum())
        wins = int((ik["chase_won"] & ik["chase_decided"]).sum())
        out["chase_wins"] = wins
        out["chase_decided"] = decided
        out["chase_win_pct"] = wins / decided * 100 if decided else nan
    return out


def bootstrap_ci(frame: pd.DataFrame, chase: bool, n_boot: int, rng: np.random.Generator) -> dict:
    """95% bootstrap CIs (resampling matches within era) for delta RPO and delta chase win %."""
    res = {"rpo": {}, "win": {}}
    for era in ERAS:
        e = frame[frame["era"] == era]
        g = e.groupby("match_id").agg(runs=("runs_total", "sum"), balls=("legal", "sum"))
        if chase:
            ik = e.drop_duplicates("inn_key").set_index("match_id")
            g["decided"] = ik["chase_decided"].astype(float).reindex(g.index).fillna(0)
            g["wins"] = (ik["chase_won"] & ik["chase_decided"]).astype(float).reindex(g.index).fillna(0)
        arr = g.to_numpy(dtype=float)
        if len(arr) == 0:
            return {"rpo": (np.nan, np.nan), "win": (np.nan, np.nan)}
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        s = arr[idx].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            res["rpo"][era] = 6 * s[:, 0] / s[:, 1]
            if chase:
                res["win"][era] = 100 * s[:, 3] / s[:, 2]

    def pct(d: np.ndarray) -> tuple[float, float]:
        d = d[np.isfinite(d)]
        if len(d) < 0.5 * n_boot:
            return np.nan, np.nan
        return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

    out = {"rpo": pct(res["rpo"]["Post-Rule"] - res["rpo"]["Pre-Rule"]), "win": (np.nan, np.nan)}
    if chase:
        out["win"] = pct(res["win"]["Post-Rule"] - res["win"]["Pre-Rule"])
    return out


def make_row(section: str, group: str, innings: str, frame: pd.DataFrame, chase: bool,
             n_boot: int, rng: np.random.Generator) -> dict:
    pre = metrics(frame[frame["era"] == "Pre-Rule"], chase)
    post = metrics(frame[frame["era"] == "Post-Rule"], chase)
    row = {"section": section, "group": group, "innings": innings}
    for k, v in pre.items():
        row[f"pre_{k}"] = v
    for k, v in post.items():
        row[f"post_{k}"] = v
    for k in ["rpo", "boundary_pct", "dot_pct", "dismissals_per_100_balls", "chase_win_pct"]:
        row[f"delta_{k}"] = post[k] - pre[k]
    ci = bootstrap_ci(frame, chase, n_boot, rng)
    row["delta_rpo_ci95_low"], row["delta_rpo_ci95_high"] = ci["rpo"]
    row["delta_chase_win_pct_ci95_low"], row["delta_chase_win_pct_ci95_high"] = ci["win"]
    return row


def build_table(death: pd.DataFrame, labels: tuple[str, str], n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    man, high = labels
    rows = []
    for g in (WIH, EXP):
        rows.append(make_row("entry_state", g, "All Innings", death[death["entry_group"] == g],
                             False, n_boot, rng))
    chase_frame = death[death["innings_no"] == 2]
    for g in (man, high):
        rows.append(make_row("chase_pressure", g, "2nd Innings", chase_frame[chase_frame["chase_group"] == g],
                             True, n_boot, rng))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figure helpers
# --------------------------------------------------------------------------- #
def sgn(v: float, nd: int = 2) -> str:
    return "n/a" if pd.isna(v) else f"{v:+.{nd}f}"


def fnum(v: float, nd: int = 2) -> str:
    return "n/a" if pd.isna(v) else f"{v:.{nd}f}"


def n_fmt(v: float) -> str:
    return "n/a" if pd.isna(v) else f"{int(round(v)):,}"


def pick(tbl: pd.DataFrame, **conds) -> pd.Series:
    m = pd.Series(True, index=tbl.index)
    for k, v in conds.items():
        m &= tbl[k] == v
    sub = tbl[m]
    if len(sub) != 1:
        sys.exit(f"Expected one row for {conds}, found {len(sub)}.")
    return sub.iloc[0]


def check_glyphs(fig: plt.Figure) -> None:
    for t in fig.findobj(matplotlib.text.Text):
        if any(ord(ch) > 126 for ch in t.get_text()):
            print(f"[warn] non-ASCII text may not render: {t.get_text()!r}")


def style_axes(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.tick_params(axis="x", length=0, labelsize=13)
    ax.tick_params(axis="y", labelsize=12)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(EDGE)


def grouped_rpo(ax: plt.Axes, rows: list[pd.Series], ticks: list[str], top_pad: float,
                delta_boxes: bool) -> None:
    x = np.arange(len(rows))
    width = 0.36
    vals = {
        "Pre-Rule": [r["pre_rpo"] for r in rows],
        "Post-Rule": [r["post_rpo"] for r in rows],
    }
    finite = [v for era in ERAS for v in vals[era] if pd.notna(v)]
    ymax = max(finite) if finite else 1.0
    for i, era in enumerate(ERAS):
        heights = [0 if pd.isna(v) else v for v in vals[era]]
        bars = ax.bar(x + (i - 0.5) * width, heights, width, color=COLORS[era], label=era, zorder=3)
        ax.bar_label(bars, labels=[fnum(v) for v in vals[era]], padding=5, fontsize=15,
                     fontweight="bold", color=INK)
    if delta_boxes:
        for xi, r in zip(x, rows):
            tops = [v for v in (r["pre_rpo"], r["post_rpo"]) if pd.notna(v)]
            y0 = (max(tops) if tops else 0) + 0.075 * ymax + 0.02 * ymax
            ax.text(xi, y0 + 0.07 * ymax, f"Post - Pre: {sgn(r['delta_rpo'])} RPO", ha="center", va="bottom",
                    fontsize=13, fontweight="bold", color=INK, zorder=5,
                    bbox={"boxstyle": "round,pad=0.35", "fc": PANEL, "ec": EDGE})
    ax.set_xticks(x)
    ax.set_xticklabels(ticks)
    ax.set_ylim(0, ymax * top_pad)
    ax.set_ylabel("Runs per over (Overs 35-50)", fontsize=13)


def make_figure(tbl: pd.DataFrame, labels: tuple[str, str], thr: float) -> None:
    man, high = labels
    wih = pick(tbl, section="entry_state", group=WIH)
    exp = pick(tbl, section="entry_state", group=EXP)
    c_man = pick(tbl, section="chase_pressure", group=man)
    c_high = pick(tbl, section="chase_pressure", group=high)

    subtitle = (
        f"Overs 35-50 RPO, 0-3 wickets lost: {fnum(wih['pre_rpo'])} -> {fnum(wih['post_rpo'])}; "
        f"4+ lost: {fnum(exp['pre_rpo'])} -> {fnum(exp['post_rpo'])}. "
        f"2nd innings, manageable chase: {fnum(c_man['pre_rpo'])} -> {fnum(c_man['post_rpo'])} "
        f"({sgn(c_man['delta_rpo'])}); high-pressure: {fnum(c_high['pre_rpo'])} -> "
        f"{fnum(c_high['post_rpo'])} ({sgn(c_high['delta_rpo'])})."
    )

    def cell(r: pd.Series) -> str:
        return (f"Pre {n_fmt(r['pre_innings_count'])} inn / {n_fmt(r['pre_legal_balls'])} balls, "
                f"Post {n_fmt(r['post_innings_count'])} inn / {n_fmt(r['post_legal_balls'])} balls")

    def win(r: pd.Series) -> str:
        return (f"Pre {fnum(r['pre_chase_win_pct'], 1)}% ({n_fmt(r['pre_chase_wins'])}/{n_fmt(r['pre_chase_decided'])}), "
                f"Post {fnum(r['post_chase_win_pct'], 1)}% ({n_fmt(r['post_chase_wins'])}/{n_fmt(r['post_chase_decided'])})")

    caption = (
        "Sample (full 50-over, non-DLS ODIs; innings that reached Over 35; Overs 35-50). "
        f"0-3 wickets lost: {cell(wih)}.  4+ wickets lost: {cell(exp)}.  "
        f"Manageable chase: {cell(c_man)}.  High-pressure chase: {cell(c_high)}.  "
        f"Chase win % (decided results) - manageable: {win(c_man)}; high-pressure: {win(c_high)}.  "
        "RRR = (target - score after Over 34) / 16 overs."
    )

    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor(BG)
    fig.text(LEFT, 0.950, "Death overs: wickets lost and chase pressure", fontsize=26,
             fontweight="bold", color=INK, ha="left", va="top")
    fig.text(LEFT, 0.880, "\n".join(textwrap.wrap(subtitle, 108)), fontsize=15, color=MUTED,
             ha="left", va="top", linespacing=1.3)
    fig.text(LEFT, 0.028, "\n".join(textwrap.wrap(caption, 160)), fontsize=10.5, color=SUBTLE,
             ha="left", va="bottom", linespacing=1.35)

    # Left: RPO by wickets lost entering Over 35
    ax1 = fig.add_axes([LEFT, 0.26, 0.40, 0.45])
    style_axes(ax1)
    grouped_rpo(ax1, [wih, exp],
                ["0-3 wickets lost\n(wickets in hand)", "4+ wickets lost\n(exposed lower-middle)"],
                top_pad=1.30, delta_boxes=False)
    ax1.set_title("RPO by wickets lost entering Over 35", fontsize=15, fontweight="bold", color=INK,
                  loc="left", pad=12)
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=14, handlelength=1.2,
               columnspacing=2.0, labelcolor=INK, borderaxespad=0.2)

    # Right: 2nd-innings RPO and change by chase pressure
    ax2 = fig.add_axes([0.57, 0.26, 0.39, 0.45])
    style_axes(ax2)
    grouped_rpo(ax2, [c_man, c_high],
                [f"Manageable chase\n(RRR <= {thr:g})", f"High-pressure chase\n(RRR > {thr:g})"],
                top_pad=1.50, delta_boxes=True)
    ax2.set_title("2nd innings, Overs 35-50: RPO and change", fontsize=15, fontweight="bold", color=INK,
                  loc="left", pad=12)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    check_glyphs(fig)
    path = FIG_DIR / FIG_NAME
    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    print(f"[saved] {path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Death-over wickets and chase-pressure analysis.")
    ap.add_argument("--rrr-threshold", type=float, default=7.5, help="RRR cut-off at Over 34 (default 7.5)")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for delta CIs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    inn = innings_states(df, args.rrr_threshold)
    labels = inn.attrs["labels"]

    # Console diagnostics on innings coverage
    n_inn = len(inn)
    n_reach = int(inn["reached_death"].sum())
    chases = inn[(inn["innings_no"] == 2) & inn["reached_death"]]
    undecided = int((~chases["chase_decided"]).sum())
    print(f"[innings] {n_inn} innings, {n_reach} reached Over 35 ({n_inn - n_reach} ended earlier, excluded).")
    print(f"[chases] {len(chases)} chases reached Over 35; {undecided} had no decided result "
          f"(ties / no result; excluded from win %).")

    attrs = inn.loc[inn["reached_death"],
                    ["match_id", "innings_no", "entry_group", "chase_group", "chase_won", "chase_decided"]]
    death = df[df["over_number"] >= DEATH_START].merge(attrs, on=["match_id", "innings_no"], how="inner")

    tbl = build_table(death, labels, args.n_boot, args.seed)
    tbl.round(4).to_csv(TABLE_PATH, index=False)
    print(f"[table] {TABLE_PATH} ({len(tbl)} rows)")

    make_figure(tbl, labels, args.rrr_threshold)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    show = tbl[["section", "group", "pre_innings_count", "post_innings_count", "pre_legal_balls",
                "post_legal_balls", "pre_rpo", "post_rpo", "delta_rpo", "delta_rpo_ci95_low",
                "delta_rpo_ci95_high", "pre_chase_win_pct", "post_chase_win_pct"]].copy()
    show["group"] = show["group"].str.slice(0, 26)
    print("\n=== death_wickets_and_chase_pressure (summary) ===")
    print(show.round(3).to_string(index=False))
    small = tbl[(tbl["pre_innings_count"] < 30) | (tbl["post_innings_count"] < 30)]
    if len(small):
        print("\nWARNING: some groups have fewer than 30 innings in an era; read their deltas as indicative only.")
    print("\nNote: groups are observational (wickets lost and chase difficulty are not randomised); "
          "deltas are descriptive, not causal.")


if __name__ == "__main__":
    main()