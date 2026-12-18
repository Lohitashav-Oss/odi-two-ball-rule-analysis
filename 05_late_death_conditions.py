#!/usr/bin/env python3
"""
04_late_death_conditions.py
Late-death scoring by sub-phase, venue region and innings (Pre-Rule vs Post-Rule).

Reads  : data/processed/odi_balls.parquet   (written by 01_fetch_and_parse.py; no re-fetch)
Optional: data/processed/venue_regions_override.csv   columns: venue,region
          (region = "Subcontinent" or "Rest of World"; overrides the keyword classifier)
Writes : outputs/tables/death_subphase_and_conditions.csv
         outputs/tables/venue_region_map.csv            (audit of every venue's region)
         outputs/report_figures/05_late_death_conditions_3.png   (dark theme, ASCII-only text)

Scope: full 50-over, non-DLS Men's ODIs (is_full_50 and not is_dls).

Definitions (same as 02_analyze_and_plot.py)
  * RPO = all runs (incl. extras) / legal balls * 6; legal ball = no wide and no no-ball.
  * Boundary % / dot % = legal balls hit for 4 or 6 off the bat / with 0 total runs, over legal balls.
  * Dismissals = every dismissal (incl. run outs) except retired hurt / retired not out.
  * Overs are 1-indexed here: Early Death = Overs 35-41, Late Old-Ball Death = Overs 42-50.
  * Innings = innings_no 1 or 2 (super overs were skipped in 01).
  * Delta CIs: 95% percentile bootstrap over matches (resampled within each era).

Venue region: Subcontinent = India, Sri Lanka, Pakistan, Bangladesh, UAE, detected from keywords in
the venue and city text (Cricsheet has no country field). Everything else is Rest of World. Check
outputs/tables/venue_region_map.csv and fix any venue via the override file.

Usage:
  python 04_late_death_conditions.py
  python 04_late_death_conditions.py --n-boot 5000 --seed 7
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
OVERRIDE_PATH = ROOT / "data" / "processed" / "venue_regions_override.csv"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "report_figures"
TABLE_PATH = TABLE_DIR / "death_subphase_and_conditions.csv"
VENUE_MAP_PATH = TABLE_DIR / "venue_region_map.csv"
FIG_NAME = "05_late_death_conditions_3.png"

ERAS = ["Pre-Rule", "Post-Rule"]
NOT_DISMISSALS = {"retired hurt", "retired not out"}

EARLY = "Early Death (Overs 35-41)"
LATE = "Late Old-Ball Death (Overs 42-50)"
SC = "Subcontinent (India, Sri Lanka, Pakistan, Bangladesh, UAE)"
ROW = "Rest of World"
INN_LABELS = {1: "1st Innings", 2: "2nd Innings", 0: "Both Innings"}

SUBCONTINENT_KEYWORDS = [
    # India
    "mumbai", "wankhede", "brabourne", "dr dy patil", "dy patil", "delhi", "kotla", "arun jaitley",
    "kolkata", "eden gardens", "chennai", "chepauk", "chidambaram", "bengaluru", "bangalore",
    "chinnaswamy", "hyderabad", "rajiv gandhi international", "ahmedabad", "motera", "narendra modi",
    "pune", "gahunje", "maharashtra cricket association", "lucknow", "ekana", "dharamsala",
    "dharamshala", "himachal pradesh cricket", "visakhapatnam", "vizag", "rajiv gandhi", "rajkot",
    "saurashtra cricket", "indore", "holkar", "nagpur", "vidarbha", "jamtha", "guwahati", "barsapara",
    "thiruvananthapuram", "trivandrum", "greenfield", "kanpur", "green park", "mohali", "mullanpur",
    "chandigarh", "punjab cricket association", "ranchi", "jsca", "cuttack", "barabati", "jaipur",
    "sawai mansingh", "raipur", "shaheed veer narayan", "kochi", "kerala", "vadodara", "surat",
    "dharmasala", "india",
    # Sri Lanka
    "colombo", "premadasa", "sinhalese sports club", "nondescripts", "sara oval", "p sara",
    "kandy", "pallekele", "galle", "hambantota", "mahinda rajapaksa", "dambulla", "rangiri",
    "sri lanka",
    # Pakistan
    "karachi", "lahore", "gaddafi", "rawalpindi", "pindi", "multan", "faisalabad", "iqbal stadium",
    "peshawar", "arbab niaz", "pakistan",
    # Bangladesh
    "dhaka", "mirpur", "shere bangla", "chattogram", "chittagong", "zohur ahmed", "sylhet",
    "khulna", "sheikh abu naser", "bangabandhu", "bangladesh",
    # UAE
    "dubai", "abu dhabi", "sharjah", "sheikh zayed", "zayed cricket", "icc academy", "tolerance oval",
    "dubai sports city", "uae", "united arab emirates",
]

# ---- dark theme (matches 03_make_report_charts.py) ----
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


# --------------------------------------------------------------------------- #
# Loading + venue regions
# --------------------------------------------------------------------------- #
REQUIRED = [
    "match_id", "innings_no", "over_number", "is_legal", "runs_total", "is_four", "is_six",
    "dismissal_kind", "era", "venue", "city", "is_full_50", "is_dls",
]


def load_data() -> pd.DataFrame:
    if not PARQUET_PATH.exists():
        sys.exit(f"Missing {PARQUET_PATH}. Run 01_fetch_and_parse.py first.")
    df = pd.read_parquet(PARQUET_PATH)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"Parquet is missing required columns: {missing}")

    for c in ["era", "venue", "city", "dismissal_kind"]:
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


def classify_venues(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (venue, city) with region, source and the keyword that matched."""
    pairs = df[["venue", "city"]].fillna("").astype(str).drop_duplicates().reset_index(drop=True)
    text = (pairs["venue"] + " " + pairs["city"]).str.lower()

    def first_hit(t: str) -> str | None:
        return next((k for k in SUBCONTINENT_KEYWORDS if k in t), None)

    hits = text.apply(first_hit)
    pairs["matched_keyword"] = hits.fillna("")
    pairs["region"] = np.where(hits.notna(), SC, ROW)
    pairs["source"] = np.where(hits.notna(), "keyword", "default_rest_of_world")

    if OVERRIDE_PATH.exists():
        ov = pd.read_csv(OVERRIDE_PATH, dtype=str).fillna("")
        if not {"venue", "region"}.issubset(ov.columns):
            sys.exit(f"{OVERRIDE_PATH} needs columns: venue,region")
        n_applied = 0
        for _, r in ov.iterrows():
            reg = r["region"].strip().lower()
            if reg.startswith("sub"):
                region = SC
            elif reg.startswith("rest"):
                region = ROW
            else:
                print(f"[venues] Ignoring override with unknown region {r['region']!r} for {r['venue']!r}")
                continue
            m = pairs["venue"].str.strip() == r["venue"].strip()
            pairs.loc[m, ["region", "source"]] = [region, "override"]
            n_applied += int(m.sum())
        print(f"[venues] Applied {n_applied} override rows from {OVERRIDE_PATH.name}")
    return pairs


def attach_region(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    key = df[["venue", "city"]].fillna("").astype(str)
    lookup = pairs.set_index(["venue", "city"])["region"]
    idx = pd.MultiIndex.from_frame(key)
    df["region"] = lookup.reindex(idx).to_numpy()
    return df


def write_venue_map(df: pd.DataFrame, pairs: pd.DataFrame) -> None:
    key = df[["venue", "city"]].fillna("").astype(str)
    base = df.assign(v=key["venue"].to_numpy(), c=key["city"].to_numpy())
    stats = base.groupby(["v", "c"]).agg(matches=("match_id", "nunique"))
    late = base[base["over_number"] >= 42].groupby(["v", "c"]).agg(legal_balls_overs_42_50=("legal", "sum"))
    stats = stats.join(late).fillna(0).astype({"legal_balls_overs_42_50": int}).reset_index()
    stats = stats.rename(columns={"v": "venue", "c": "city"})
    out = pairs.merge(stats, on=["venue", "city"], how="left")
    out = out.sort_values(["region", "matches"], ascending=[True, False])
    out.to_csv(VENUE_MAP_PATH, index=False)
    n_sc = int((out["region"] == SC).sum())
    print(f"[venues] {len(out)} venues: {n_sc} Subcontinent, {len(out) - n_sc} Rest of World -> {VENUE_MAP_PATH}")
    row_top = out[out["region"] == ROW].head(12)
    print("[venues] Largest Rest-of-World venues (check none are really Subcontinent):")
    for _, r in row_top.iterrows():
        print(f"    {r['venue']} | {r['city']} | {int(r['matches'])} matches")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def metrics(e: pd.DataFrame) -> dict:
    legal = int(e["legal"].sum())
    runs = int(e["runs_total"].sum())
    dis = int(e["is_dismissal"].sum())
    nan = np.nan
    return {
        "innings_count": int(e.loc[e["legal"] == 1, "inn_key"].nunique()),
        "legal_balls": legal,
        "runs": runs,
        "rpo": runs / legal * 6 if legal else nan,
        "boundary_pct": e["bdry_legal"].sum() / legal * 100 if legal else nan,
        "dot_pct": e["dot_legal"].sum() / legal * 100 if legal else nan,
        "dismissals": dis,
        "dismissals_per_100_balls": dis / legal * 100 if legal else nan,
    }


def bootstrap_rpo_delta(frame: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    draws = {}
    for era in ERAS:
        g = frame[frame["era"] == era].groupby("match_id").agg(runs=("runs_total", "sum"), balls=("legal", "sum"))
        arr = g.to_numpy(dtype=float)
        if len(arr) == 0:
            return np.nan, np.nan
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        s = arr[idx].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            draws[era] = 6 * s[:, 0] / s[:, 1]
    d = draws["Post-Rule"] - draws["Pre-Rule"]
    d = d[np.isfinite(d)]
    if len(d) < 0.5 * n_boot:
        return np.nan, np.nan
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def make_row(section: str, sub_phase: str, region: str, innings: str, frame: pd.DataFrame,
             n_boot: int, rng: np.random.Generator) -> dict:
    pre = metrics(frame[frame["era"] == "Pre-Rule"])
    post = metrics(frame[frame["era"] == "Post-Rule"])
    row = {"section": section, "sub_phase": sub_phase, "region": region, "innings": innings}
    for k, v in pre.items():
        row[f"pre_{k}"] = v
    for k, v in post.items():
        row[f"post_{k}"] = v
    for k in ["rpo", "boundary_pct", "dot_pct", "dismissals_per_100_balls"]:
        row[f"delta_{k}"] = post[k] - pre[k]
    lo, hi = bootstrap_rpo_delta(frame, n_boot, rng)
    row["delta_rpo_ci95_low"], row["delta_rpo_ci95_high"] = lo, hi
    return row


def build_table(df: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for label, lo, hi in ((EARLY, 35, 41), (LATE, 42, 50)):
        frame = df[(df["over_number"] >= lo) & (df["over_number"] <= hi)]
        rows.append(make_row("subphase", label, "All venues", INN_LABELS[0], frame, n_boot, rng))

    late = df[df["over_number"] >= 42]
    for region in (SC, ROW):
        for inn in (1, 2, 0):
            frame = late[late["region"] == region]
            if inn:
                frame = frame[frame["innings_no"] == inn]
            rows.append(make_row("venue_innings", LATE, region, INN_LABELS[inn], frame, n_boot, rng))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def sgn(v: float, nd: int = 2) -> str:
    return "n/a" if pd.isna(v) else f"{v:+.{nd}f}"


def fnum(v: float, nd: int = 2) -> str:
    return "n/a" if pd.isna(v) else f"{v:.{nd}f}"


def n_fmt(v: float) -> str:
    return f"{int(round(v)):,}"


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
    ax.tick_params(axis="x", length=0, labelsize=14)
    ax.tick_params(axis="y", labelsize=12)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(EDGE)


def make_figure(tbl: pd.DataFrame) -> None:
    sub_e = pick(tbl, section="subphase", sub_phase=EARLY)
    sub_l = pick(tbl, section="subphase", sub_phase=LATE)
    g_sc1 = pick(tbl, section="venue_innings", region=SC, innings=INN_LABELS[1])
    g_sc2 = pick(tbl, section="venue_innings", region=SC, innings=INN_LABELS[2])
    g_row = pick(tbl, section="venue_innings", region=ROW, innings=INN_LABELS[0])

    subtitle = (
        f"Overs 42-50 RPO: {fnum(sub_l['pre_rpo'])} -> {fnum(sub_l['post_rpo'])} ({sgn(sub_l['delta_rpo'])}); "
        f"Overs 35-41: {fnum(sub_e['pre_rpo'])} -> {fnum(sub_e['post_rpo'])} ({sgn(sub_e['delta_rpo'])}). "
        f"Overs 42-50 change by venue: Subcontinent 1st {sgn(g_sc1['delta_rpo'])}, "
        f"2nd {sgn(g_sc2['delta_rpo'])}, Rest of World {sgn(g_row['delta_rpo'])} RPO."
    )

    def era_txt(r: pd.Series) -> str:
        return " | ".join(
            f"{e}: {n_fmt(r[f'{p}_innings_count'])} innings, {n_fmt(r[f'{p}_legal_balls'])} legal balls"
            for e, p in zip(ERAS, ("pre", "post"))
        )

    def pp(r: pd.Series) -> str:
        return f"{n_fmt(r['pre_legal_balls'])} / {n_fmt(r['post_legal_balls'])}"

    caption = (
        "Sample (full 50-over, non-DLS ODIs). "
        f"Overs 35-41 - {era_txt(sub_e)}.  Overs 42-50 - {era_txt(sub_l)}.  "
        f"Overs 42-50 legal balls (Pre / Post): Subcontinent 1st {pp(g_sc1)}; Subcontinent 2nd {pp(g_sc2)}; "
        f"Rest of World {pp(g_row)}.  Whiskers: 95% match-level bootstrap CI (descriptive, not causal). "
        "Venue region is keyword-based; see venue_region_map.csv."
    )

    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor(BG)
    fig.text(LEFT, 0.950, "Late-death scoring: sub-phases and conditions", fontsize=26,
             fontweight="bold", color=INK, ha="left", va="top")
    fig.text(LEFT, 0.880, "\n".join(textwrap.wrap(subtitle, 108)), fontsize=15, color=MUTED,
             ha="left", va="top", linespacing=1.3)
    fig.text(LEFT, 0.028, "\n".join(textwrap.wrap(caption, 160)), fontsize=10.5, color=SUBTLE,
             ha="left", va="bottom", linespacing=1.35)

    # ---------------- left panel: RPO by sub-phase ----------------
    ax1 = fig.add_axes([LEFT, 0.23, 0.40, 0.48])
    style_axes(ax1)
    x = np.arange(2)
    width = 0.36
    vals = {
        "Pre-Rule": [sub_e["pre_rpo"], sub_l["pre_rpo"]],
        "Post-Rule": [sub_e["post_rpo"], sub_l["post_rpo"]],
    }
    ymax = np.nanmax([v for era in ERAS for v in vals[era]])
    for i, era in enumerate(ERAS):
        heights = [0 if pd.isna(v) else v for v in vals[era]]
        bars = ax1.bar(x + (i - 0.5) * width, heights, width, color=COLORS[era], label=era, zorder=3)
        ax1.bar_label(bars, labels=[fnum(v) for v in vals[era]], padding=5, fontsize=15,
                      fontweight="bold", color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Overs 35-41\n(early death)", "Overs 42-50\n(late death)"])
    ax1.set_ylim(0, ymax * 1.16)
    ax1.set_ylabel("Runs per over", fontsize=13)
    ax1.set_title("RPO by sub-phase", fontsize=15, fontweight="bold", color=INK, loc="left", pad=12)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.47, 0.722), ncol=2, borderaxespad=0, frameon=False,
               fontsize=14, handlelength=1.2, columnspacing=2.0, labelcolor=INK)

    # ---------------- right panel: Overs 42-50 delta by condition ----------------
    ax2 = fig.add_axes([0.57, 0.23, 0.39, 0.48])
    style_axes(ax2)
    groups = [
        ("Subcontinent\n1st innings", g_sc1),
        ("Subcontinent\n2nd innings", g_sc2),
        ("Rest of World\n(both innings)", g_row),
    ]
    deltas = [g["delta_rpo"] for _, g in groups]
    los = [g["delta_rpo_ci95_low"] for _, g in groups]
    his = [g["delta_rpo_ci95_high"] for _, g in groups]
    xs = np.arange(len(groups))
    ax2.bar(xs, [0 if pd.isna(d) else d for d in deltas], width=0.55, color=COLORS["Post-Rule"], zorder=3)
    ax2.axhline(0, color="#5A6676", lw=1.2, zorder=2)
    for xi, d, lo, hi in zip(xs, deltas, los, his):
        if pd.notna(d) and pd.notna(lo) and pd.notna(hi):
            ax2.errorbar(xi, d, yerr=[[max(d - lo, 0)], [max(hi - d, 0)]], fmt="none", ecolor=INK,
                         elinewidth=1.6, capsize=6, capthick=1.6, alpha=0.85, zorder=4)
    tops = [max(d, hi) if pd.notna(hi) else d for d, hi in zip(deltas, his)]
    bots = [min(d, lo) if pd.notna(lo) else d for d, lo in zip(deltas, los)]
    lo_y = min([0] + [b for b in bots if pd.notna(b)])
    hi_y = max([0] + [t for t in tops if pd.notna(t)])
    span = max(hi_y - lo_y, 0.3)
    ax2.set_ylim(lo_y - 0.12 * span if lo_y < 0 else 0, hi_y + 0.22 * span)
    for xi, d, t in zip(xs, deltas, tops):
        if pd.isna(d):
            ax2.text(xi, 0, "n/a", ha="center", va="bottom", fontsize=14, color=INK)
            continue
        ax2.annotate(sgn(d), (xi, t), xytext=(0, 7), textcoords="offset points", ha="center",
                     va="bottom", fontsize=15, fontweight="bold", color=INK)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.tick_params(axis="x", labelsize=13)
    ax2.set_ylabel("RPO change (Post-Rule minus Pre-Rule)", fontsize=12)
    ax2.set_title("Overs 42-50: Post minus Pre RPO", fontsize=15, fontweight="bold", color=INK,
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
    ap = argparse.ArgumentParser(description="Late-death sub-phase and venue/innings analysis.")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for RPO delta CIs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    pairs = classify_venues(df)
    df = attach_region(df, pairs)
    write_venue_map(df, pairs)

    tbl = build_table(df, args.n_boot, args.seed)
    tbl.round(4).to_csv(TABLE_PATH, index=False)
    print(f"[table] {TABLE_PATH} ({len(tbl)} rows)")

    make_figure(tbl)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    show = tbl[["section", "sub_phase", "region", "innings", "pre_innings_count", "post_innings_count",
                "pre_legal_balls", "post_legal_balls", "pre_rpo", "post_rpo", "delta_rpo",
                "delta_rpo_ci95_low", "delta_rpo_ci95_high"]].copy()
    show["sub_phase"] = show["sub_phase"].str.slice(0, 28)
    show["region"] = show["region"].str.slice(0, 14)
    print("\n=== death_subphase_and_conditions (RPO view) ===")
    print(show.round(3).to_string(index=False))
    print("\nNote: venue/innings cells can be small; check the CIs and ball counts before interpreting.")


if __name__ == "__main__":
    main()