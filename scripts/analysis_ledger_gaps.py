"""Share of possessions with tracking gaps in the possession ledger (journal version, 2026-11-27).

Every team-level analysis takes points allowed from the ledger without the possessions flagged
``data_gap`` (analysis_team_validity.py, analysis_team_game_panel.py, analysis_help_threshold.py).
This records how many possessions that removes and their points per possession.

Output: reports/analysis/ledger_gaps.json

Usage:
    uv run python scripts/analysis_ledger_gaps.py
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from ghost import data as D


def main() -> None:
    cfg = D.DataConfig.load(game_set="all")
    led = D.L.ledger(cfg.version)

    def part(e: pl.Expr) -> dict:
        d = led.filter(e)
        return {"n": d.height, "points_per_possession": float(d["points"].mean())}

    kept = part(pl.col("data_gap") == False)  # noqa: E712  (what ~data_gap keeps)
    rep = {
        "n_possessions": led.height,
        "n_games": led["game_id"].n_unique(),
        "share_left_out": 1 - kept["n"] / led.height,
        "kept_no_gap": kept,
        "data_gap": part(pl.col("data_gap") == True),  # noqa: E712
        "flag_missing": part(pl.col("data_gap").is_null()),
        "note": "team-level points allowed use the possessions with data_gap false; the filter "
        "~data_gap also drops the few with a missing flag",
    }
    out = Path("reports/analysis/ledger_gaps.json")
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
