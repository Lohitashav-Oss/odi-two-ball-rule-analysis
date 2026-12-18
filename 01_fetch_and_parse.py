#!/usr/bin/env python3
"""
01_fetch_and_parse.py
ODI Two-Ball Rule Analytics: download + parse Cricsheet Men's ODI ball-by-ball data.

Outputs (paths relative to this script's folder):
  data/raw/odis_male_json.zip          raw Cricsheet archive
  data/processed/odi_balls.parquet     one row per delivery (matches from 2022-01-01 onward)
  data/processed/player_styles.csv     player mapping TEMPLATE (never guessed; default = Unknown)

Conventions (Project Instructions)
  * Cricsheet overs are 0-indexed: 0-9 Powerplay (overs 1-10), 10-33 Middle (11-34),
    34-49 Death (35-50).
  * Legal ball  = wides absent/0 AND noballs absent/0.
  * Batter ball faced = not a wide (no-balls DO count as faced).
  * Bowler runs conceded = runs off bat + wides + noballs
    (byes, leg-byes and penalty runs excluded).
  * Bowler wicket = dismissal kind NOT in {run out, retired hurt, retired out,
    retired not out, obstructing the field}.
  * Era by match start date: Pre-Rule 2022-01-01..2025-06-30, Post-Rule >= 2025-07-01.

Usage:
  python 01_fetch_and_parse.py                  # download (if missing) + parse
  python 01_fetch_and_parse.py --force          # re-download the archive
  python 01_fetch_and_parse.py --skip-download  # use existing zip only
"""
from __future__ import annotations

import argparse
import json
import ssl
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
URL = "https://cricsheet.org/downloads/odis_male_json.zip"
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
ZIP_PATH = RAW_DIR / "odis_male_json.zip"
PARQUET_PATH = PROC_DIR / "odi_balls.parquet"
STYLES_PATH = PROC_DIR / "player_styles.csv"

START_DATE = pd.Timestamp("2022-01-01")
RULE_DATE = pd.Timestamp("2025-07-01")
PRE_LABEL = "Pre-Rule"
POST_LABEL = "Post-Rule"

NON_BOWLER_DISMISSALS = {
    "run out",
    "retired hurt",
    "retired out",
    "retired not out",
    "obstructing the field",
}

VALID_HAND = {"Right", "Left", "Unknown"}
VALID_BOWL = {"Pace", "Spin", "Unknown"}


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def _ssl_context() -> ssl.SSLContext:
    """Use certifi's CA bundle when available (helps python.org builds on macOS)."""
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def download_archive(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists() and not force:
        if zipfile.is_zipfile(ZIP_PATH):
            print(f"[download] Using existing archive: {ZIP_PATH}")
            return
        print("[download] Existing file is not a valid zip; re-downloading.")

    tmp_path = ZIP_PATH.with_suffix(".zip.part")
    print(f"[download] GET {URL}")
    req = urllib.request.Request(URL, headers={"User-Agent": "odi-two-ball-analytics/1.0"})
    try:
        with urllib.request.urlopen(req, context=_ssl_context(), timeout=120) as resp, open(
            tmp_path, "wb"
        ) as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r[download] {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="")
            print()
    except Exception as exc:  # noqa: BLE001
        if tmp_path.exists():
            tmp_path.unlink()
        sys.exit(f"[download] FAILED: {exc}")

    if not zipfile.is_zipfile(tmp_path):
        tmp_path.unlink()
        sys.exit("[download] Downloaded file is not a valid zip archive.")
    tmp_path.replace(ZIP_PATH)
    print(f"[download] Saved {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)")


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _parse_match(match_id: str, data: dict, stats: Counter) -> list[dict]:
    info = data.get("info", {})
    dates = info.get("dates") or []
    if not dates:
        stats["skipped_no_date"] += 1
        return []
    match_date = pd.Timestamp(dates[0])

    teams = info.get("teams") or []
    registry = (info.get("registry") or {}).get("people", {})
    outcome = info.get("outcome") or {}
    scheduled_overs = info.get("overs")
    toss = info.get("toss") or {}

    match_meta = {
        "match_id": match_id,
        "date": match_date,
        "season": str(info.get("season", "")),
        "event": (info.get("event") or {}).get("name"),
        "venue": info.get("venue"),
        "city": info.get("city"),
        "scheduled_overs": scheduled_overs,
        "is_full_50": scheduled_overs == 50,
        "outcome_winner": outcome.get("winner"),
        "outcome_result": outcome.get("result"),
        "is_dls": "method" in outcome,
        "toss_winner": toss.get("winner"),
        "toss_decision": toss.get("decision"),
    }

    rows: list[dict] = []
    innings_no = 0
    for inn in data.get("innings", []):
        if inn.get("super_over"):
            stats["super_over_innings_skipped"] += 1
            continue
        innings_no += 1
        bat_team = inn.get("team")
        bowl_team = next((t for t in teams if t != bat_team), None)
        legal_cum = 0

        for ov in inn.get("overs", []):
            over_idx = int(ov["over"])
            for seq, d in enumerate(ov.get("deliveries", []), start=1):
                runs = d.get("runs", {})
                extras = d.get("extras") or {}
                wides = int(extras.get("wides", 0) or 0)
                noballs = int(extras.get("noballs", 0) or 0)
                byes = int(extras.get("byes", 0) or 0)
                legbyes = int(extras.get("legbyes", 0) or 0)
                penalty = int(extras.get("penalty", 0) or 0)
                runs_batter = int(runs.get("batter", 0) or 0)
                runs_extras = int(runs.get("extras", 0) or 0)
                runs_total = int(runs.get("total", 0) or 0)
                non_boundary = bool(runs.get("non_boundary", False))

                is_legal = (wides == 0) and (noballs == 0)
                if is_legal:
                    legal_cum += 1

                wk = d.get("wickets") or []
                bowler_wk = sum(1 for w in wk if w.get("kind") not in NON_BOWLER_DISMISSALS)

                batter = d.get("batter")
                bowler = d.get("bowler")
                non_striker = d.get("non_striker")

                rows.append(
                    {
                        **match_meta,
                        "innings_no": innings_no,
                        "batting_team": bat_team,
                        "bowling_team": bowl_team,
                        "over_idx": over_idx,
                        "over_number": over_idx + 1,
                        "delivery_seq": seq,
                        "is_legal": is_legal,
                        "legal_ball_in_innings": legal_cum,
                        "batter": batter,
                        "batter_id": registry.get(batter),
                        "bowler": bowler,
                        "bowler_id": registry.get(bowler),
                        "non_striker": non_striker,
                        "non_striker_id": registry.get(non_striker),
                        "runs_batter": runs_batter,
                        "runs_extras": runs_extras,
                        "runs_total": runs_total,
                        "wides": wides,
                        "noballs": noballs,
                        "byes": byes,
                        "legbyes": legbyes,
                        "penalty": penalty,
                        "is_batter_ball": wides == 0,
                        "bowler_runs": runs_batter + wides + noballs,
                        "is_four": runs_batter == 4 and not non_boundary,
                        "is_six": runs_batter == 6 and not non_boundary,
                        "wickets_total": len(wk),
                        "bowler_wickets": bowler_wk,
                        "player_out": wk[0].get("player_out") if wk else None,
                        "dismissal_kind": wk[0].get("kind") if wk else None,
                    }
                )
    return rows


def parse_archive() -> pd.DataFrame:
    if not ZIP_PATH.exists():
        sys.exit(f"[parse] Archive not found: {ZIP_PATH}")

    stats: Counter = Counter()
    match_types: Counter = Counter()
    all_rows: list[dict] = []

    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".json")]
        print(f"[parse] {len(names)} JSON files in archive")
        for i, name in enumerate(names, start=1):
            try:
                data = json.loads(zf.read(name))
            except json.JSONDecodeError:
                stats["skipped_bad_json"] += 1
                continue

            info = data.get("info", {})
            dates = info.get("dates") or []
            if not dates or pd.Timestamp(dates[0]) < START_DATE:
                stats["skipped_before_start"] += 1
                continue

            match_types[info.get("match_type", "?")] += 1
            if info.get("match_type") != "ODI":
                stats["skipped_non_ODI"] += 1
                continue
            if info.get("gender", "male") != "male":
                stats["skipped_non_male"] += 1
                continue

            match_id = Path(name).stem
            all_rows.extend(_parse_match(match_id, data, stats))
            stats["matches_parsed"] += 1
            if i % 500 == 0:
                print(f"[parse] ...{i}/{len(names)} files")

    print(f"[parse] match_type counts (>= {START_DATE.date()}): {dict(match_types)}")
    print(f"[parse] stats: {dict(stats)}")
    if not all_rows:
        sys.exit("[parse] No deliveries parsed. Check the archive and date filter.")

    df = pd.DataFrame(all_rows)
    df["date"] = pd.to_datetime(df["date"])
    df["era"] = np.where(df["date"] >= RULE_DATE, POST_LABEL, PRE_LABEL)
    df["phase"] = np.select(
        [df["over_idx"] <= 9, df["over_idx"] <= 33],
        ["Powerplay", "Middle"],
        default="Death",
    )

    for col in [
        "era", "phase", "batting_team", "bowling_team", "venue", "city", "event",
        "dismissal_kind", "toss_decision", "outcome_result", "season",
    ]:
        df[col] = df[col].astype("category")

    df = df.sort_values(
        ["date", "match_id", "innings_no", "over_idx", "delivery_seq"], kind="mergesort"
    ).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Player mapping template (never guessed)
# --------------------------------------------------------------------------- #
def export_player_styles(df: pd.DataFrame) -> pd.DataFrame:
    """Write a template; preserve any values the user has already filled in."""
    pairs = pd.concat(
        [
            df[["batter_id", "batter"]].set_axis(["player_id", "player_name"], axis=1),
            df[["bowler_id", "bowler"]].set_axis(["player_id", "player_name"], axis=1),
            df[["non_striker_id", "non_striker"]].set_axis(["player_id", "player_name"], axis=1),
        ],
        ignore_index=True,
    ).dropna(subset=["player_name"])
    pairs["player_id"] = pairs["player_id"].where(
        pairs["player_id"].notna(), "NOID:" + pairs["player_name"].astype(str)
    )

    names = (
        pairs.groupby("player_id")["player_name"]
        .agg(lambda s: s.value_counts().idxmax())
        .rename("player_name")
    )

    faced = df[df["is_batter_ball"]].groupby(
        df["batter_id"].fillna("NOID:" + df["batter"].astype(str))
    ).size()
    bowled = df[df["is_legal"]].groupby(
        df["bowler_id"].fillna("NOID:" + df["bowler"].astype(str))
    ).size()

    tpl = names.to_frame()
    tpl["batting_hand"] = "Unknown"      # allowed: Right | Left | Unknown
    tpl["bowling_style"] = "Unknown"     # allowed: Pace | Spin | Unknown
    tpl["notes"] = ""
    tpl["balls_faced"] = faced.reindex(tpl.index).fillna(0).astype(int)
    tpl["balls_bowled"] = bowled.reindex(tpl.index).fillna(0).astype(int)
    tpl = tpl.reset_index()

    if STYLES_PATH.exists():
        old = pd.read_csv(STYLES_PATH, dtype=str).fillna("")
        keep = old.set_index("player_id")[["batting_hand", "bowling_style", "notes"]]
        for col in ["batting_hand", "bowling_style", "notes"]:
            mapped = tpl["player_id"].map(keep[col])
            has_val = mapped.notna() & (mapped != "")
            tpl.loc[has_val, col] = mapped[has_val]
        print(f"[styles] Preserved existing entries from {STYLES_PATH.name}")

    bad_hand = ~tpl["batting_hand"].isin(VALID_HAND)
    bad_bowl = ~tpl["bowling_style"].isin(VALID_BOWL)
    if bad_hand.any() or bad_bowl.any():
        print(
            f"[styles] WARNING: {int(bad_hand.sum())} invalid batting_hand and "
            f"{int(bad_bowl.sum())} invalid bowling_style values (allowed: "
            f"{sorted(VALID_HAND)} / {sorted(VALID_BOWL)}). Treat as Unknown downstream."
        )

    tpl = tpl.sort_values(
        ["balls_faced", "balls_bowled"], ascending=False, kind="mergesort"
    )
    tpl = tpl[
        ["player_id", "player_name", "batting_hand", "bowling_style",
         "balls_faced", "balls_bowled", "notes"]
    ]
    tpl.to_csv(STYLES_PATH, index=False)
    n_unknown = int(((tpl["batting_hand"] == "Unknown") & (tpl["bowling_style"] == "Unknown")).sum())
    print(f"[styles] Wrote {STYLES_PATH} ({len(tpl)} players; {n_unknown} fully Unknown)")
    return tpl


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def verification_table(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for era in [PRE_LABEL, POST_LABEL]:
        sub = df[df["era"] == era]
        death = sub[(sub["over_number"] >= 35) & sub["is_legal"]]
        out.append(
            {
                "Era": era,
                "First match": sub["date"].min().date() if len(sub) else None,
                "Last match": sub["date"].max().date() if len(sub) else None,
                "Matches": sub["match_id"].nunique(),
                "Full 50-over matches": sub.loc[sub["is_full_50"], "match_id"].nunique(),
                "Innings": len(sub[["match_id", "innings_no"]].drop_duplicates()),
                "Innings reaching Over 35": len(death[["match_id", "innings_no"]].drop_duplicates()),
                "Legal balls (all)": int(sub["is_legal"].sum()),
                "Legal balls Overs 35-50": len(death),
            }
        )
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch and parse Cricsheet Men's ODI data.")
    ap.add_argument("--force", action="store_true", help="re-download the archive")
    ap.add_argument("--skip-download", action="store_true", help="use existing zip only")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        download_archive(force=args.force)

    df = parse_archive()
    df.to_parquet(PARQUET_PATH, engine="pyarrow", index=False, compression="snappy")
    print(f"[save] {PARQUET_PATH} ({len(df):,} deliveries, {PARQUET_PATH.stat().st_size / 1e6:.1f} MB)")

    export_player_styles(df)

    print("\n=== Verification: Pre-Rule vs Post-Rule ===")
    table = verification_table(df)
    print(table.to_string(index=False))
    if table.loc[table["Era"] == POST_LABEL, "Matches"].iloc[0] == 0:
        print("\nWARNING: no Post-Rule matches found. Re-run with --force to refresh the archive.")
    print(
        "\nNote: reduced-overs (DLS) matches are kept and flagged via is_full_50 / is_dls; "
        "filter on them in analysis if you need strictly 50-over innings."
    )


if __name__ == "__main__":
    main()