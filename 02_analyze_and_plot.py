#!/usr/bin/env python3
"""
02_analyze_and_plot.py
ODI Two-Ball Rule Analytics: Pre-Rule (2022-01-01..2025-06-30) vs Post-Rule (>= 2025-07-01).

Inputs  (from 01_fetch_and_parse.py):
  data/processed/odi_balls.parquet
  data/processed/player_styles.csv      (unmapped / invalid values are treated as "Unknown")

Outputs:
  outputs/tables/phase_comparison.csv
  outputs/tables/era_delta.csv
  outputs/tables/death_wickets.csv
  outputs/tables/finisher_entry_sr.csv
  outputs/tables/over_by_over_rpo.csv          (supporting table for the over-by-over chart)
  outputs/tables/style_coverage.csv            (mapped vs Unknown share of Overs 35-50 balls/wickets)
  outputs/figures/*.png

Metric definitions
  * Legal ball: no wide, no no-ball (is_legal).
  * RPO = all runs scored (incl. extras) / legal balls * 6.
  * Dot-ball % = legal balls with 0 total runs / legal balls.
  * Boundary % = legal balls hit for 4 or 6 off the bat / legal balls. Sixes/over likewise.
  * Balls per bowler wicket = legal balls / bowler wickets (run outs, retirements and
    obstructing excluded upstream; stumpings off wides still count as bowler wickets).
  * Phases (1-indexed overs): Powerplay 1-10, Middle 11-34, Death 35-50.
  * Dismissal breakdown counts every dismissal (incl. run outs) except retired hurt / retired not out;
    "caught and bowled" is counted as caught.
  * Finisher entry (batter balls faced = non-wides; no-balls count), two separate definitions:
      1) first_10_balls_in_overs_35_50: balls numbered from the batter's first ball INSIDE Overs 35-50
         (mixes batters already set at Over 35 with fresh arrivals).
      2) new_batter_entry_first_10_innings_balls: batter_balls_faced_in_innings 1-10 vs 11+, counted
         over the whole innings, restricted to balls bowled in Overs 35-50 (isolates fresh hitters).
  * Style coverage: Overs 35-50 legal balls / dismissals / bowler wickets by mapped vs Unknown
    bowling_style, and legal balls / dismissed batters by batting_hand. Unmapped players = Unknown.

By default, matches that are not full 50-over fixtures or were decided by DLS are excluded, because
the Over 35-50 phase is not comparable in shortened games. Use --include-reduced to keep them.

Usage:
  python 02_analyze_and_plot.py
  python 02_analyze_and_plot.py --include-reduced --n-boot 5000 --seed 7
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
PARQUET_PATH = ROOT / "data" / "processed" / "odi_balls.parquet"
STYLES_PATH = ROOT / "data" / "processed" / "player_styles.csv"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"

ERAS = ["Pre-Rule", "Post-Rule"]
PHASES = ["Powerplay", "Middle", "Death"]
PHASE_LABELS = {
    "Powerplay": "Powerplay (1-10)",
    "Middle": "Middle (11-34)",
    "Death": "Death (35-50)",
}
COLORS = {"Pre-Rule": "#5B7C99", "Post-Rule": "#E4572E"}

MODES = ["bowled", "lbw", "caught", "stumped", "run out", "other"]
NOT_DISMISSALS = {"retired hurt", "retired not out"}
MODE_MAP = {
    "bowled": "bowled",
    "lbw": "lbw",
    "caught": "caught",
    "caught and bowled": "caught",
    "stumped": "stumped",
    "run out": "run out",
}
VALID_HAND = {"Right", "Left", "Unknown"}
VALID_BOWL = {"Pace", "Spin", "Unknown"}

REQUIRED_COLS = [
    "match_id", "date", "innings_no", "over_idx", "over_number", "delivery_seq",
    "is_legal", "is_batter_ball", "batter", "batter_id", "bowler", "bowler_id",
    "runs_batter", "runs_total", "is_four", "is_six", "bowler_wickets",
    "dismissal_kind", "era", "is_full_50", "is_dls", "player_out", "non_striker", "non_striker_id",
]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_styles() -> pd.DataFrame:
    """Return player_styles with clean Unknown handling (indexed by player_id)."""
    if not STYLES_PATH.exists():
        print(f"[styles] {STYLES_PATH} not found; every player treated as Unknown.")
        return pd.DataFrame(columns=["batting_hand", "bowling_style"]).rename_axis("player_id")
    s = pd.read_csv(STYLES_PATH, dtype=str, keep_default_na=False)
    for col, valid in (("batting_hand", VALID_HAND), ("bowling_style", VALID_BOWL)):
        if col not in s.columns:
            s[col] = "Unknown"
        s[col] = s[col].astype(str).str.strip().str.title()
        s.loc[~s[col].isin(valid), col] = "Unknown"
    s = s.drop_duplicates("player_id").set_index("player_id")
    return s[["batting_hand", "bowling_style"]]


def load_data(include_reduced: bool) -> pd.DataFrame:
    if not PARQUET_PATH.exists():
        sys.exit(f"Missing {PARQUET_PATH}. Run 01_fetch_and_parse.py first.")
    df = pd.read_parquet(PARQUET_PATH)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        sys.exit(f"Parquet is missing required columns: {missing}")

    for c in ["era", "batter", "bowler", "dismissal_kind", "batter_id", "bowler_id",
              "player_out", "non_striker", "non_striker_id"]:
        df[c] = df[c].astype(object)

    n_matches_all = df["match_id"].nunique()
    if not include_reduced:
        keep = df["is_full_50"].fillna(False).astype(bool) & ~df["is_dls"].fillna(False).astype(bool)
        dropped = df.loc[~keep, "match_id"].nunique()
        df = df[keep].copy()
        print(f"[load] Excluded {dropped} reduced-overs/DLS matches (of {n_matches_all}). "
              f"Use --include-reduced to keep them.")
    else:
        print(f"[load] Keeping all {n_matches_all} matches (--include-reduced).")

    if df.empty:
        sys.exit("No deliveries left after filtering.")

    df = df.sort_values(["match_id", "innings_no", "over_idx", "delivery_seq"], kind="mergesort")
    df = df.reset_index(drop=True)

    df["legal"] = df["is_legal"].astype(int)
    df["inn_key"] = df["match_id"].astype(str) + "_" + df["innings_no"].astype(str)
    df["phase"] = np.select(
        [df["over_idx"] <= 9, df["over_idx"] <= 33], ["Powerplay", "Middle"], default="Death"
    )
    legal_b = df["is_legal"].astype(bool)
    df["dot_legal"] = (legal_b & (df["runs_total"] == 0)).astype(int)
    df["four_legal"] = (legal_b & df["is_four"].astype(bool)).astype(int)
    df["six_legal"] = (legal_b & df["is_six"].astype(bool)).astype(int)
    df["bdry_legal"] = df["four_legal"] + df["six_legal"]

    # Join player mapping (Unknown by default)
    styles = load_styles()
    bkey = df["bowler_id"].where(df["bowler_id"].notna(), "NOID:" + df["bowler"].astype(str))
    hkey = df["batter_id"].where(df["batter_id"].notna(), "NOID:" + df["batter"].astype(str))
    df["bowling_style"] = bkey.map(styles["bowling_style"]).fillna("Unknown")
    df["batting_hand"] = hkey.map(styles["batting_hand"]).fillna("Unknown")

    # Batter key + running count of balls faced by each batter in the innings (non-wides only)
    df["bkey"] = hkey
    bb = df["is_batter_ball"].astype(bool)
    cum = df[bb].groupby(["match_id", "innings_no", "bkey"]).cumcount() + 1
    df["batter_balls_faced_in_innings"] = cum.reindex(df.index).astype("Int64")

    # Batting hand of whoever was dismissed (striker or non-striker); Unknown if unmapped
    nskey = df["non_striker_id"].where(df["non_striker_id"].notna(), "NOID:" + df["non_striker"].astype(str))
    ns_hand = nskey.map(styles["batting_hand"]).fillna("Unknown")
    hand = np.where(
        df["player_out"] == df["batter"], df["batting_hand"],
        np.where(df["player_out"] == df["non_striker"], ns_hand, "Unknown"),
    )
    df["dismissed_batting_hand"] = pd.Series(hand, index=df.index).where(df["player_out"].notna())
    return df


def sizes(frame: pd.DataFrame) -> dict[str, tuple[int, int]]:
    out = {}
    for era in ERAS:
        s = frame[(frame["era"] == era) & (frame["legal"] == 1)]
        out[era] = (s["inn_key"].nunique(), len(s))
    return out


def sizes_text(frame: pd.DataFrame) -> str:
    sz = sizes(frame)
    return "  |  ".join(f"{e}: {sz[e][0]:,} innings, {sz[e][1]:,} legal balls" for e in ERAS)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def phase_comparison(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby(["era", "phase"]).agg(
        runs=("runs_total", "sum"),
        legal_balls=("legal", "sum"),
        dots=("dot_legal", "sum"),
        boundaries=("bdry_legal", "sum"),
        sixes=("six_legal", "sum"),
        bowler_wickets=("bowler_wickets", "sum"),
    )
    inn = df[df["legal"] == 1].groupby(["era", "phase"])["inn_key"].nunique().rename("innings_count")
    out = agg.join(inn)
    out = out.reindex(pd.MultiIndex.from_product([ERAS, PHASES], names=["era", "phase"]))
    out["innings_count"] = out["innings_count"].fillna(0).astype(int)
    out[["runs", "legal_balls", "dots", "boundaries", "sixes", "bowler_wickets"]] = (
        out[["runs", "legal_balls", "dots", "boundaries", "sixes", "bowler_wickets"]].fillna(0).astype(int)
    )
    lb = out["legal_balls"].where(out["legal_balls"] > 0)
    out["rpo"] = out["runs"] / lb * 6
    out["dot_ball_pct"] = out["dots"] / lb * 100
    out["boundary_pct"] = out["boundaries"] / lb * 100
    out["sixes_per_over"] = out["sixes"] / lb * 6
    out["balls_per_bowler_wicket"] = out["legal_balls"] / out["bowler_wickets"].where(out["bowler_wickets"] > 0)
    out = out.reset_index()
    cols = ["era", "phase", "innings_count", "legal_balls", "runs", "rpo", "dot_ball_pct",
            "boundary_pct", "sixes_per_over", "bowler_wickets", "balls_per_bowler_wicket"]
    return out[cols].round(3)


def over_by_over(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["era", "over_number"]).agg(runs=("runs_total", "sum"), legal_balls=("legal", "sum"))
    inn = df[df["legal"] == 1].groupby(["era", "over_number"])["inn_key"].nunique().rename("innings_count")
    out = g.join(inn).reset_index()
    out["innings_count"] = out["innings_count"].fillna(0).astype(int)
    out["rpo"] = out["runs"] / out["legal_balls"].where(out["legal_balls"] > 0) * 6
    return out.round(3)


def era_delta(df: pd.DataFrame, pc: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Difference-in-differences on (Death RPO - Middle RPO), cluster-bootstrapped by match."""
    sub = df[df["phase"].isin(["Middle", "Death"])]
    pm = sub.groupby(["era", "match_id", "phase"]).agg(runs=("runs_total", "sum"), balls=("legal", "sum"))
    wide = pm.reset_index().pivot_table(
        index=["era", "match_id"], columns="phase", values=["runs", "balls"], aggfunc="sum", fill_value=0
    )
    wide.columns = [f"{ph}_{m}" for m, ph in wide.columns]
    cols = ["Middle_runs", "Middle_balls", "Death_runs", "Death_balls"]
    wide = wide.reindex(columns=cols, fill_value=0).reset_index()

    rng = np.random.default_rng(seed)
    boot = {}
    for era in ERAS:
        arr = wide.loc[wide["era"] == era, cols].to_numpy(dtype=float)
        if len(arr) == 0:
            sys.exit(f"No matches for era {era}; cannot bootstrap.")
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        s = arr[idx].sum(axis=1)
        mid = 6 * s[:, 0] / s[:, 1]
        dth = 6 * s[:, 2] / s[:, 3]
        boot[era] = {"middle": mid, "death": dth, "gap": dth - mid}

    def pt(era: str, phase: str, col: str = "rpo") -> float:
        return float(pc.loc[(pc["era"] == era) & (pc["phase"] == phase), col].iloc[0])

    def ci(vals: np.ndarray) -> tuple[float, float]:
        return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

    rows = []
    specs = [
        ("middle_rpo", "middle", ["Middle"], lambda e: pt(e, "Middle")),
        ("death_rpo", "death", ["Death"], lambda e: pt(e, "Death")),
        ("death_minus_middle_rpo", "gap", ["Middle", "Death"], lambda e: pt(e, "Death") - pt(e, "Middle")),
    ]
    for name, key, phases, fn in specs:
        pre, post = fn("Pre-Rule"), fn("Post-Rule")
        lo, hi = ci(boot["Post-Rule"][key] - boot["Pre-Rule"][key])
        rows.append(
            {
                "quantity": name,
                "pre_rule": pre,
                "post_rule": post,
                "post_minus_pre": post - pre,
                "ci95_low": lo,
                "ci95_high": hi,
                "pre_innings": int(pt("Pre-Rule", phases[-1], "innings_count")),
                "post_innings": int(pt("Post-Rule", phases[-1], "innings_count")),
                "pre_legal_balls": int(sum(pt("Pre-Rule", p, "legal_balls") for p in phases)),
                "post_legal_balls": int(sum(pt("Post-Rule", p, "legal_balls") for p in phases)),
                "n_matches_pre": int((wide["era"] == "Pre-Rule").sum()),
                "n_matches_post": int((wide["era"] == "Post-Rule").sum()),
                "note": ("DiD = (Post Death-Middle) - (Pre Death-Middle); CI = percentile bootstrap "
                         f"over matches ({n_boot} resamples); descriptive, not causal"
                         if key == "gap" else "post_minus_pre with match-level bootstrap CI"),
            }
        )
    return pd.DataFrame(rows).round(3)


def _mode_row(w: pd.DataFrame, d_legal: pd.DataFrame, era: str, style: str) -> dict:
    counts = w["mode"].value_counts().reindex(MODES, fill_value=0)
    total = int(counts.sum())
    row = {
        "era": era,
        "bowling_style": style,
        "innings_count": int(d_legal["inn_key"].nunique()),
        "legal_balls": int(len(d_legal)),
        "dismissals": total,
    }
    for m in MODES:
        row[m] = int(counts[m])
    for m in MODES:
        row[f"{m.replace(' ', '_')}_pct"] = round(counts[m] / total * 100, 2) if total else np.nan
    row["dismissals_per_100_balls"] = round(total / len(d_legal) * 100, 3) if len(d_legal) else np.nan
    return row


def death_wickets(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["phase"] == "Death"]
    w = d[d["dismissal_kind"].notna() & ~d["dismissal_kind"].isin(NOT_DISMISSALS)].copy()
    w["mode"] = w["dismissal_kind"].map(MODE_MAP).fillna("other")
    d_legal = d[d["legal"] == 1]

    rows = []
    for era in ERAS:
        rows.append(_mode_row(w[w["era"] == era], d_legal[d_legal["era"] == era], era, "All"))
        for style in ["Pace", "Spin", "Unknown"]:
            rows.append(
                _mode_row(
                    w[(w["era"] == era) & (w["bowling_style"] == style)],
                    d_legal[(d_legal["era"] == era) & (d_legal["bowling_style"] == style)],
                    era,
                    style,
                )
            )
    out = pd.DataFrame(rows)
    tot = out[out["bowling_style"] == "All"].set_index("era")
    out["share_of_era_legal_balls_pct"] = (
        out["legal_balls"] / out["era"].map(tot["legal_balls"]) * 100
    ).round(2)
    out["share_of_era_dismissals_pct"] = (
        out["dismissals"] / out["era"].map(tot["dismissals"]).where(lambda x: x > 0) * 100
    ).round(2)
    return out


FIN_PHASE = "first_10_balls_in_overs_35_50"
FIN_INN = "new_batter_entry_first_10_innings_balls"
FIN_BUCKETS = {
    FIN_PHASE: ("Phase balls 1-10", "Phase balls 11+"),
    FIN_INN: ("Innings balls 1-10 (new batter)", "Innings balls 11+ (set batter)"),
}


def _death_batter_balls(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df["phase"] == "Death") & df["is_batter_ball"].astype(bool)].copy()
    # df is sorted in play order, so cumcount follows ball order within the phase
    d["phase_ball_no"] = d.groupby(["match_id", "innings_no", "bkey"]).cumcount() + 1
    d["innings_ball_no"] = d["batter_balls_faced_in_innings"].astype(int)
    return d


def finisher_entry_sr(df: pd.DataFrame) -> pd.DataFrame:
    d = _death_batter_balls(df)
    d["bdry"] = (d["is_four"].astype(bool) | d["is_six"].astype(bool)).astype(int)
    d["dot"] = (d["runs_batter"] == 0).astype(int)
    d["batter_inn"] = d["inn_key"] + "_" + d["bkey"].astype(str)

    frames = []
    for definition, col in ((FIN_PHASE, "phase_ball_no"), (FIN_INN, "innings_ball_no")):
        lo, hi = FIN_BUCKETS[definition]
        d["bucket"] = np.where(d[col] <= 10, lo, hi)
        g = d.groupby(["era", "bucket"]).agg(
            innings_count=("inn_key", "nunique"),
            batter_innings=("batter_inn", "nunique"),
            balls_faced=("runs_batter", "size"),
            runs=("runs_batter", "sum"),
            boundaries=("bdry", "sum"),
            dots=("dot", "sum"),
        )
        g = g.reindex(pd.MultiIndex.from_product([ERAS, [lo, hi]], names=["era", "bucket"]))
        g = g.fillna(0).astype(int)
        bf = g["balls_faced"].where(g["balls_faced"] > 0)
        g["strike_rate"] = g["runs"] / bf * 100
        g["boundary_pct"] = g["boundaries"] / bf * 100
        g["dot_ball_pct"] = g["dots"] / bf * 100
        g = g.reset_index()
        g.insert(0, "definition", definition)
        frames.append(g)
    return pd.concat(frames, ignore_index=True).round(2)


def finisher_mix_check(df: pd.DataFrame) -> pd.DataFrame:
    """How many of the 'first 10 balls inside Overs 35-50' were faced by batters already set?"""
    d = _death_batter_balls(df)
    first10 = d[d["phase_ball_no"] <= 10]
    rows = []
    for era in ERAS:
        e = first10[first10["era"] == era]
        n_set = int((e["innings_ball_no"] > 10).sum())
        rows.append(
            {
                "era": era,
                "phase_first10_balls": len(e),
                "of_which_faced_by_set_batters": n_set,
                "pct_set_batters": round(n_set / len(e) * 100, 2) if len(e) else np.nan,
            }
        )
    return pd.DataFrame(rows)


BOWL_VALS = ["Pace", "Spin", "Unknown"]
HAND_VALS = ["Right", "Left", "Unknown"]


def style_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Mapped vs Unknown share of Overs 35-50 legal balls and dismissals (and bowler wickets)."""
    d = df[df["phase"] == "Death"].copy()
    d["is_dismissal"] = (
        d["dismissal_kind"].notna() & ~d["dismissal_kind"].isin(NOT_DISMISSALS)
    ).astype(int)

    def pct(n: float, t: float) -> float:
        return round(n / t * 100, 2) if (t is not None and not pd.isna(t) and t > 0) else np.nan

    rows = []
    for era_label, e in [("All", d)] + [(x, d[d["era"] == x]) for x in ERAS]:
        legal = e[e["legal"] == 1]
        dis = e[e["is_dismissal"] == 1]
        for dim, vals, ball_col, dis_col in (
            ("bowling_style", BOWL_VALS, "bowling_style", "bowling_style"),
            ("batting_hand", HAND_VALS, "batting_hand", "dismissed_batting_hand"),
        ):
            is_bowl = dim == "bowling_style"
            counts = {}
            for v in vals:
                counts[v] = (
                    int((legal[ball_col] == v).sum()),
                    int((dis[dis_col] == v).sum()),
                    int(e.loc[e[ball_col] == v, "bowler_wickets"].sum()) if is_bowl else np.nan,
                )
            mapped = tuple(
                (sum(counts[v][i] for v in vals if v != "Unknown") if (i < 2 or is_bowl) else np.nan)
                for i in range(3)
            )
            total = (len(legal), len(dis), int(e["bowler_wickets"].sum()) if is_bowl else np.nan)
            table = {**counts, "Mapped (any)": mapped, "Total": total}
            for cat, (nb, nd, nw) in table.items():
                rows.append(
                    {
                        "era": era_label,
                        "dimension": dim,
                        "category": cat,
                        "legal_balls": nb,
                        "legal_balls_pct": pct(nb, total[0]),
                        "dismissals": nd,
                        "dismissals_pct": pct(nd, total[1]),
                        "bowler_wickets": nw,
                        "bowler_wickets_pct": pct(nw, total[2]),
                    }
                )
    return pd.DataFrame(rows)


def print_style_coverage(cov: pd.DataFrame) -> None:
    print("\n=== Style mapping coverage, Overs 35-50 (mapped vs Unknown) ===")
    for era in ["All"] + ERAS:
        for dim in ("bowling_style", "batting_hand"):
            c = cov[(cov["era"] == era) & (cov["dimension"] == dim)].set_index("category")
            t, m, u = c.loc["Total"], c.loc["Mapped (any)"], c.loc["Unknown"]
            msg = (
                f"[{era:<9}] {dim:<13} legal balls: mapped {m['legal_balls_pct']:.2f}% "
                f"({int(m['legal_balls']):,}/{int(t['legal_balls']):,}) vs Unknown {u['legal_balls_pct']:.2f}% | "
                f"dismissals: mapped {m['dismissals_pct']:.2f}% ({int(m['dismissals'])}/{int(t['dismissals'])}) "
                f"vs Unknown {u['dismissals_pct']:.2f}%"
            )
            if dim == "bowling_style":
                msg += (
                    f" | bowler wickets: mapped {m['bowler_wickets_pct']:.2f}% "
                    f"({int(m['bowler_wickets'])}/{int(t['bowler_wickets'])}) vs Unknown {u['bowler_wickets_pct']:.2f}%"
                )
            print(msg)
            if pd.notna(u["legal_balls_pct"]) and u["legal_balls_pct"] > 50:
                print(f"    WARNING: >50% of Overs 35-50 balls have Unknown {dim}; "
                      "treat splits by this column as indicative only.")
    print("(Fill batting_hand / bowling_style in data/processed/player_styles.csv to raise coverage.)")


def coverage_title(cov: pd.DataFrame, dim: str = "bowling_style") -> str:
    lines = []
    for era in ERAS:
        c = cov[(cov["era"] == era) & (cov["dimension"] == dim)].set_index("category")
        t, m = c.loc["Total"], c.loc["Mapped (any)"]
        lines.append(
            f"{dim} mapped, {era}: {int(m['legal_balls']):,}/{int(t['legal_balls']):,} legal balls "
            f"({m['legal_balls_pct']:.1f}%), {int(m['dismissals'])}/{int(t['dismissals'])} dismissals "
            f"({m['dismissals_pct']:.1f}%)"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path}")


def plot_over_by_over(obo: pd.DataFrame, frame: pd.DataFrame, scope: str) -> None:
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08}
    )
    for lo, hi, col in [(0.5, 10.5, "#f1f1f1"), (10.5, 34.5, "#ffffff"), (34.5, 50.5, "#f1f1f1")]:
        ax.axvspan(lo, hi, color=col, zorder=0)
        ax2.axvspan(lo, hi, color=col, zorder=0)
    for era in ERAS:
        s = obo[obo["era"] == era].sort_values("over_number")
        ax.plot(s["over_number"], s["rpo"], marker="o", ms=3.5, lw=1.8, color=COLORS[era], label=era)
    for x, lab in [(5.5, "Powerplay"), (22.5, "Middle"), (42.5, "Death")]:
        ax.text(x, 0.97, lab, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=10, color="#555555")
    ax.set_ylabel("Runs per over")
    ax.legend(loc="lower left", ncol=2, frameon=False)
    ax.set_title(f"Over-by-over run rate, Men's ODIs ({scope})\n{sizes_text(frame)}", fontsize=11)

    w = 0.4
    for i, era in enumerate(ERAS):
        s = obo[obo["era"] == era].sort_values("over_number")
        ax2.bar(s["over_number"] + (i - 0.5) * w, s["innings_count"], width=w, color=COLORS[era])
    ax2.set_ylabel("Innings\nreaching over")
    ax2.set_xlabel("Over")
    ax2.set_xlim(0.3, 50.7)
    ax2.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    _save(fig, "over_by_over_rpo.png")


def plot_phase_shifts(pc: pd.DataFrame, frame: pd.DataFrame, scope: str) -> None:
    metrics = [
        ("rpo", "Runs per over", "{:.2f}"),
        ("dot_ball_pct", "Dot-ball %", "{:.1f}"),
        ("boundary_pct", "Boundary % (4s + 6s)", "{:.1f}"),
        ("sixes_per_over", "Sixes per over", "{:.2f}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    x = np.arange(len(PHASES))
    w = 0.38
    for ax, (col, lab, fmt) in zip(axes.ravel(), metrics):
        for i, era in enumerate(ERAS):
            vals = [pc[(pc["era"] == era) & (pc["phase"] == p)][col].iloc[0] for p in PHASES]
            bars = ax.bar(x + (i - 0.5) * w, vals, w, color=COLORS[era], label=era)
            ax.bar_label(bars, labels=[fmt.format(v) if pd.notna(v) else "" for v in vals],
                         fontsize=8, padding=2)
        ax.set_xticks(x)
        ax.set_xticklabels([PHASE_LABELS[p] for p in PHASES])
        ax.set_title(lab, fontsize=11)
        ax.margins(y=0.15)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"Phase comparison, Men's ODIs ({scope})\n{sizes_text(frame)}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, "phase_comparison.png")


def plot_did(pc: pd.DataFrame, ed: pd.DataFrame, frame: pd.DataFrame, scope: str) -> None:
    md = frame[frame["phase"].isin(["Middle", "Death"])]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for era in ERAS:
        vals = [pc[(pc["era"] == era) & (pc["phase"] == p)]["rpo"].iloc[0] for p in ["Middle", "Death"]]
        ax.plot([0, 1], vals, marker="o", lw=2.2, color=COLORS[era], label=era)
        for xi, v in zip([0, 1], vals):
            ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=9, color=COLORS[era])
    g = ed[ed["quantity"] == "death_minus_middle_rpo"].iloc[0]
    ax.text(0.5, 0.04,
            f"DiD (Death-Middle gap, Post - Pre) = {g['post_minus_pre']:+.2f} RPO\n"
            f"95% bootstrap CI [{g['ci95_low']:+.2f}, {g['ci95_high']:+.2f}]",
            transform=ax.transAxes, ha="center", fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([PHASE_LABELS["Middle"], PHASE_LABELS["Death"]])
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel("Runs per over")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"Death vs Middle run rate by era ({scope})\n{sizes_text(md)}", fontsize=10)
    _save(fig, "did_death_vs_middle.png")


def plot_death_dismissals(dw: pd.DataFrame, frame: pd.DataFrame, scope: str) -> None:
    death = frame[frame["phase"] == "Death"]
    allrows = dw[dw["bowling_style"] == "All"]
    x = np.arange(len(MODES))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for i, era in enumerate(ERAS):
        r = allrows[allrows["era"] == era].iloc[0]
        shares = [r[f"{m.replace(' ', '_')}_pct"] for m in MODES]
        per100 = [r[m] / r["legal_balls"] * 100 if r["legal_balls"] else np.nan for m in MODES]
        lab = f"{era} (n={int(r['dismissals']):,} dismissals)"
        b1 = axes[0].bar(x + (i - 0.5) * w, shares, w, color=COLORS[era], label=lab)
        axes[0].bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
        b2 = axes[1].bar(x + (i - 0.5) * w, per100, w, color=COLORS[era], label=era)
        axes[1].bar_label(b2, fmt="%.2f", fontsize=8, padding=2)
    for ax, t in zip(axes, ["Share of dismissals (%)", "Dismissals per 100 legal balls"]):
        ax.set_xticks(x)
        ax.set_xticklabels(MODES)
        ax.set_title(t, fontsize=11)
        ax.margins(y=0.15)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Overs 35-50 dismissal modes, Men's ODIs ({scope})\n{sizes_text(death)}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, "death_dismissal_modes.png")


def plot_finisher(fin: pd.DataFrame, frame: pd.DataFrame, scope: str) -> None:
    death = frame[frame["phase"] == "Death"]
    panels = [
        (FIN_PHASE, "First 10 balls inside Overs 35-50\n(includes batters already set at Over 35)"),
        (FIN_INN, "New-batter entry: batter's first 10 innings balls vs ball 11+\n(balls bowled in Overs 35-50)"),
    ]
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, (definition, title) in zip(axes, panels):
        buckets = list(FIN_BUCKETS[definition])
        x = np.arange(len(buckets))
        for i, era in enumerate(ERAS):
            s_ = fin[(fin["definition"] == definition) & (fin["era"] == era)].set_index("bucket").reindex(buckets)
            bars = ax.bar(x + (i - 0.5) * w, s_["strike_rate"], w, color=COLORS[era], label=era)
            ax.bar_label(
                bars,
                labels=[f"{sr:.1f}\n(n={int(n):,})" if pd.notna(sr) else "" for sr, n in
                        zip(s_["strike_rate"], s_["balls_faced"])],
                fontsize=8, padding=2,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([b.replace(" (", "\n(") for b in buckets])
        ax.set_title(title, fontsize=10)
        ax.margins(y=0.2)
    axes[0].set_ylabel("Strike rate")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle(
        f"Batter strike rate in Overs 35-50, two entry definitions ({scope})\n{sizes_text(death)}\n"
        "(n = batter balls faced)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _save(fig, "finisher_entry_sr.png")


def plot_dismissals_by_style(dw: pd.DataFrame, frame: pd.DataFrame, cov: pd.DataFrame, scope: str) -> None:
    death = frame[frame["phase"] == "Death"]
    x = np.arange(len(MODES))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, style in zip(axes, ["Pace", "Spin"]):
        for i, era in enumerate(ERAS):
            r = dw[(dw["era"] == era) & (dw["bowling_style"] == style)].iloc[0]
            shares = [r[f"{m.replace(' ', '_')}_pct"] for m in MODES]
            vals = [0 if pd.isna(v) else v for v in shares]
            lab = f"{era} (n={int(r['dismissals'])} dismissals, {int(r['legal_balls']):,} legal balls)"
            bars = ax.bar(x + (i - 0.5) * w, vals, w, color=COLORS[era], label=lab)
            if r["dismissals"] > 0:
                ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        ax.set_xticks(x)
        ax.set_xticklabels(MODES)
        ax.set_title(f"{style} bowlers (mapped only)", fontsize=11)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.margins(y=0.2)
    axes[0].set_ylabel("Share of dismissals (%)")
    fig.suptitle(
        f"Overs 35-50 dismissal modes by bowling style ({scope})\n{sizes_text(death)}\n"
        f"{coverage_title(cov, 'bowling_style')}\nUnknown-style bowlers are excluded from these panels.",
        fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save(fig, "death_dismissals_by_style.png")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze ODI two-ball rule effects.")
    ap.add_argument("--include-reduced", action="store_true",
                    help="keep reduced-overs / DLS matches (default: full 50-over, non-DLS only)")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for era_delta")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sns.set_theme(style="whitegrid", context="notebook")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    scope = "all matches" if args.include_reduced else "full 50-over, non-DLS matches"

    df = load_data(args.include_reduced)
    print(f"[sample] {sizes_text(df)}")

    pc = phase_comparison(df)
    pc.to_csv(TABLE_DIR / "phase_comparison.csv", index=False)

    obo = over_by_over(df)
    obo.to_csv(TABLE_DIR / "over_by_over_rpo.csv", index=False)

    ed = era_delta(df, pc, args.n_boot, args.seed)
    ed.to_csv(TABLE_DIR / "era_delta.csv", index=False)

    dw = death_wickets(df)
    dw.to_csv(TABLE_DIR / "death_wickets.csv", index=False)

    fin = finisher_entry_sr(df)
    fin.to_csv(TABLE_DIR / "finisher_entry_sr.csv", index=False)

    cov = style_coverage(df)
    cov.to_csv(TABLE_DIR / "style_coverage.csv", index=False)
    print(f"[tables] written to {TABLE_DIR}")

    plot_over_by_over(obo, df, scope)
    plot_phase_shifts(pc, df, scope)
    plot_did(pc, ed, df, scope)
    plot_death_dismissals(dw, df, scope)
    plot_dismissals_by_style(dw, df, cov, scope)
    plot_finisher(fin, df, scope)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n=== phase_comparison ===")
    print(pc.to_string(index=False))
    print("\n=== era_delta ===")
    print(ed.drop(columns=["note"]).to_string(index=False))

    print("\n=== finisher_entry_sr, definition 1: first 10 balls INSIDE Overs 35-50 "
          "(set + new batters mixed) ===")
    print(fin[fin["definition"] == FIN_PHASE].drop(columns="definition").to_string(index=False))
    print("\n=== finisher_entry_sr, definition 2: NEW BATTER ENTRY "
          "(batter_balls_faced_in_innings 1-10 vs 11+, balls bowled in Overs 35-50) ===")
    print(fin[fin["definition"] == FIN_INN].drop(columns="definition").to_string(index=False))
    print("\n--- Mix check: who faced the 'first 10 balls inside Overs 35-50'? ---")
    print(finisher_mix_check(df).to_string(index=False))

    print_style_coverage(cov)
    print("\nNote: Post-Rule samples are small; treat deltas as descriptive, and check the CI in era_delta.csv.")


if __name__ == "__main__":
    main()