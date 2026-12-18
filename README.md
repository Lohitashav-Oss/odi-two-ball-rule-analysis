# ICC Men's ODI Two-Ball Rule Analysis

Evaluating the impact of the ICC Men's ODI playing condition change (two new balls for Overs 1–34, one chosen ball for Overs 35–50) effective July 2, 2025, using ball-by-ball Cricsheet data.

## Dataset
- **629 full 50-over, non-DLS Men's ODIs** (458 Pre-Rule vs. 171 Post-Rule)
- Parsed from raw Cricsheet JSONs into parquet (`01_fetch_and_parse.py`)

## Key Findings
- **Macro Death Overs (35–50):** Minimal overall RPO shift (6.58 to 6.52; DiD shift -0.082 with 95% CI spanning zero).
- **New vs. Set Batters:** New batters entering in Overs 35–50 strike around ~80–82 SR vs. ~112–113 SR for set batters.

## Project Structure
- `01_fetch_and_parse.py` — Downloads and parses Cricsheet ODI data
- `02_analyze_and_plot.py` — Computes summary tables (`outputs/tables/`) and raw figures
- `03_make_report_charts.py` — Generates presentation-grade dark-theme charts (`outputs/report_figures/`)
- `04_death_dismissals.py` - Analyzes death-over dismissals (`04_death_dismissals.png`)
- `05_late_death_conditions.py` - Splits Overs 35-41 vs. 42-50 and condition effects (`05_late_death_conditions_3.png`)
```[cite: 1]
