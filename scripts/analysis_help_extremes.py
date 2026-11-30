"""Extremes check of the within-team early-help association (journal Figure S6; 2026-11-27).

Each defence's team-games, early help and points allowed both centred on the team's own season
mean (the SSAC Figure 3a / journal Figure S6 construction). Reports
  * the team-demeaned slope (points per 100 possessions per 10 pp of early help), unweighted OLS
    through the demeaned points, with a team bootstrap (resample the 30 defences);
  * the same slope without the top and bottom eighths of demeaned early help;
  * the within-team Spearman correlation of the demeaned values with its p-value;
  * the eighth means (as plotted).
The 11-02 numbers (-1.37, -2.13 to -0.63; -0.62, -2.07 to 0.80; -0.068, p = 0.015) were computed
ad hoc; this script makes them reproducible.

Input: reports/analysis/team_game_early_help.csv (rates and points per team-game, written by
ssac_figures.fig_help_timing_team from the panel of analysis_team_game_panel.py).
Output: reports/analysis/help_extremes.json

Usage:
    uv run python scripts/analysis_help_extremes.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports/analysis/team_game_early_help.csv"
OUT = ROOT / "reports/analysis/help_extremes.json"
B, SEED = 2000, 20261102


def demeaned(P: pl.DataFrame) -> pl.DataFrame:
    return P.with_columns(
        (100 * (pl.col("early_help_rate") - pl.col("early_help_rate").mean().over("defense_team_id")))
        .alias("dx"),
        (100 * (pl.col("pts_per_poss") - pl.col("pts_per_poss").mean().over("defense_team_id")))
        .alias("dy"),
    )  # fmt: skip


def slope(x: np.ndarray, y: np.ndarray) -> float:
    """Per 10 pp (x in pp, y in points per 100 possessions)."""
    return float(10 * np.polyfit(x, y, 1)[0])


def eighths(x: np.ndarray) -> np.ndarray:
    edges = np.quantile(x, np.linspace(0, 1, 9))
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 7)


def stats_of(P: pl.DataFrame) -> tuple[float, float]:
    """Slope over all team-games and without the extreme eighths (fixed on the full sample)."""
    x, y, mid = P["dx"].to_numpy(), P["dy"].to_numpy(), P["mid"].to_numpy()
    return slope(x, y), slope(x[mid], y[mid])


def main() -> None:
    P = demeaned(pl.read_csv(SRC, schema_overrides={"game_id": pl.String}))
    x, y = P["dx"].to_numpy(), P["dy"].to_numpy()
    k = eighths(x)
    P = P.with_columns(pl.Series("mid", (k > 0) & (k < 7)))
    full, mid = stats_of(P)
    rho, p = stats.spearmanr(x, y)
    # team bootstrap: resample defences (demeaning within team is unchanged by the resampling;
    # the eighths stay those of the full sample)
    rng = np.random.default_rng(SEED)
    teams = P["defense_team_id"].unique().sort().to_list()
    parts = {t: P.filter(pl.col("defense_team_id") == t) for t in teams}
    draws = []
    for _ in range(B):
        pick = rng.choice(len(teams), len(teams), replace=True)
        Q = pl.concat([parts[teams[i]] for i in pick])
        draws.append(stats_of(Q))
    d = np.array(draws)
    rep = {
        "units": "points allowed per 100 possessions per 10 pp of early help (both demeaned "
        "within defence team)",
        "n_team_games": P.height,
        "n_per_eighth": np.bincount(k, minlength=8).tolist(),
        "slope_all": full,
        "slope_all_ci95_team_bootstrap": np.quantile(d[:, 0], [0.025, 0.975]).tolist(),
        "slope_without_extreme_eighths": mid,
        "slope_without_extreme_eighths_ci95_team_bootstrap": np.quantile(
            d[:, 1], [0.025, 0.975]
        ).tolist(),
        "spearman_within_team": float(rho),
        "spearman_p": float(p),
        "eighth_means": [
            {
                "dx_pp": float(x[k == i].mean()),
                "dy_pts": float(y[k == i].mean()),
                "se_dy": float(y[k == i].std(ddof=1) / np.sqrt((k == i).sum())),
            }
            for i in range(8)
        ],  # fmt: skip
        "sd_single_games_dy": float(y.std()),
        "bootstrap": {"draws": B, "seed": SEED, "unit": "defence team"},
    }
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "eighth_means"}, indent=1))


if __name__ == "__main__":
    main()
