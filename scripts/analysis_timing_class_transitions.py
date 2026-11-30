"""Screens that change timing class under the ghost filter (journal version, check B;
docs/journal_v34_checks_definitions.md; 2026-11-30).

A screen's class is set by its first third-defender help onset within 3 s of contact (early
<= 1 s, late (1, 3] s, none). Raw: all definition-B help events; filtered: those kept by the ghost
filter (analysis_ghost_help.py). Over the screens of the Table 4 panel (team-games with ledger
points): the 3 x 3 table of raw x filtered class, and per team-game the share of its screens in
each cell. Then the raw and filtered within-team panels refitted without the screens that move
from early to late (dyadic 95 % intervals, team FE and team + opponent FE; no wild bootstrap),
next to the full-panel fits of analysis_ghost_help_dyadic.py.

Output: reports/analysis/timing_class_transitions.json

Usage:
    uv run python scripts/analysis_timing_class_transitions.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_ghost_help_dyadic as GD  # noqa: E402
import analysis_help_strict_sensitivity as HS  # noqa: E402
import analysis_help_threshold as AH  # noqa: E402
import analysis_panel_dyadic as PD  # noqa: E402
from ghost import data as D  # noqa: E402

OUT = Path("reports/analysis/timing_class_transitions.json")
CLASSES = ("early", "late", "none")


def classify(S0: pl.DataFrame, H: pl.DataFrame, name: str) -> pl.DataFrame:
    d = pl.col("help_delay_s")
    return HS.first_help(S0, H).select(
        "screen_group",
        pl.when(d <= 1.0).then(pl.lit("early")).when(d <= AH.HELP_WINDOW_S).then(pl.lit("late"))
        .otherwise(pl.lit("none")).alias(name),
    )  # fmt: skip


def fits(P: pl.DataFrame) -> dict:
    y, w = P["pts_per_poss"].to_numpy(), P["n_poss"].to_numpy().astype(float)
    gd, go = P["defense_team_id"].to_numpy(), P["offense_team_id"].to_numpy()
    out: dict = {"n_team_games": P.height}
    for spec, fe in PD.SPECS.items():
        out[spec] = {}
        for name, (xs, j) in GD.ROWS.items():
            b, V = PD.vcov_dyadic(PD.design(P, xs, fe), y, w, gd, go)
            out[spec][name] = PD.cell(b, V, j)
    return out


def main() -> None:
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    Ed = pl.read_parquet(base / "analysis" / "ghost_help_events.parquet")
    H0 = pl.read_parquet(base / "events" / "help.parquet").filter(pl.col("definition") == "B")
    Hk = H0.join(Ed.filter(pl.col("keep")).select(GD.KEY), on=GD.KEY, how="semi")
    S0 = AH.screens(cfg)
    pts = AH.points(cfg, drop_garbage=False)
    # screens of the panel: team-games with ledger points (the inner join of GD.panel)
    S = S0.join(pts.select("game_id", "defense_team_id"), on=["game_id", "defense_team_id"],
                how="semi")  # fmt: skip
    C = S.select("screen_group", "game_id", "defense_team_id").join(
        classify(S, H0, "raw"), on="screen_group").join(classify(S, Hk, "filtered"), on="screen_group")  # fmt: skip
    n = C.height
    tab = {r: {f: int(C.filter((pl.col("raw") == r) & (pl.col("filtered") == f)).height)
               for f in CLASSES} for r in CLASSES}  # fmt: skip
    rep: dict = {"definitions": "docs/journal_v34_checks_definitions.md", "n_screens": n,
                 "n_team_games": int(C.select("game_id", "defense_team_id").n_unique()),
                 "counts_raw_x_filtered": tab,
                 "shares_raw_x_filtered": {r: {f: v / n for f, v in row.items()}
                                           for r, row in tab.items()}}  # fmt: skip
    # per team-game shares of each transition
    cells = [(r, f) for r in CLASSES for f in CLASSES]
    TG = C.group_by("game_id", "defense_team_id").agg(
        pl.len().alias("n"),
        *[((pl.col("raw") == r) & (pl.col("filtered") == f)).mean().alias(f"{r}->{f}")
          for r, f in cells],
    )  # fmt: skip
    rep["per_team_game_share"] = {
        f"{r}->{f}": {"mean": float(TG[f"{r}->{f}"].mean()),
                      "quantiles_10_50_90": [float(TG[f"{r}->{f}"].quantile(q)) for q in (0.1, 0.5, 0.9)],
                      "share_team_games_with_any": float((TG[f"{r}->{f}"] > 0).mean())}
        for r, f in cells
    }  # fmt: skip
    # does it explain the late coefficient? full panels and panels without early -> late screens
    drop = C.filter((pl.col("raw") == "early") & (pl.col("filtered") == "late"))["screen_group"]
    S_ex = S0.filter(~pl.col("screen_group").is_in(drop.implode()))
    rep["panel_full"] = {
        "raw": fits(GD.panel(S0, H0, pts)),
        "filtered": fits(GD.panel(S0, Hk, pts)),
    }
    rep["panel_without_early_to_late"] = {
        "n_screens_removed": int(drop.len()),
        "raw": fits(GD.panel(S_ex, H0, pts)),
        "filtered": fits(GD.panel(S_ex, Hk, pts)),
    }
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("n_screens", "counts_raw_x_filtered")}, indent=1))
    for k in ("panel_full", "panel_without_early_to_late"):
        for v in ("raw", "filtered"):
            t = rep[k][v]["team_fe"]
            print(k, v, {r: (round(t[r]["coef"], 2), [round(x, 2) for x in t[r]["ci95"]])
                         for r in GD.ROWS})  # fmt: skip


if __name__ == "__main__":
    main()
