"""Agreement between independently trained ghosts on the test games (D-039, in place
of extra seeds; 2026-11-27).

Two models of the same configuration, both out of sample for the 126 test games:
  final   trained on the training games (date split)
  cf      the cross-fitted fold model of each game's fold (trained on the other four folds)
Per defender-step: NLL of the individual and the team ghost from each (learned_ghost/
gpu_d128_lr1e-3_final_test and learned_ghost/cf_gpu_d128_lr1e-3); entropy and HPD PIT from
analysis_conditional_calibration.py (final) and phase4_learned_ghost_spread.py (cf).
Reported: mean NLL of each; per-step correlation; coverage at 50 / 80 / 90 / 95 % of each; and
player-mean departure, excess and PIT on the test games (players with >= 50 test possessions),
Pearson and Spearman correlation between the two models. This mixes data and optimisation
variability: it is agreement between independently trained models, not a seed-only comparison.

Output: reports/phase3/v1.6_all_model_agreement.json

Usage:
    uv run python scripts/analysis_model_agreement.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from ghost import data as D

LEVELS = (0.5, 0.8, 0.9, 0.95)
KEYS = ["game_id", "possession_id", "def_id", "step"]
MIN_POSS = 50


def main() -> None:
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    lg = base / "learned_ghost"
    fin = pl.concat([pl.read_parquet(f, columns=[*KEYS, "nll_ind", "nll_team"])
                     for f in sorted((lg / "gpu_d128_lr1e-3_final_test").glob("*.parquet"))])  # fmt: skip
    games = fin["game_id"].unique().to_list()
    cf = pl.concat([pl.read_parquet(lg / "cf_gpu_d128_lr1e-3" / f"{g}.parquet",
                                    columns=[*KEYS, "nll_ind", "nll_team"]) for g in games])  # fmt: skip
    sp = pl.concat([pl.read_parquet(lg / "cf_gpu_d128_lr1e-3_spread" / f"{g}.parquet",
                                    columns=[*KEYS, "entropy", "pit"]) for g in games])  # fmt: skip
    cf = cf.join(sp, on=KEYS, how="left")
    J = fin.join(cf, on=KEYS, how="inner", suffix="_cf")
    rep: dict = {"n_games": len(games), "n_defender_steps": J.height,
                 "mean_nll_ind": {"final": float(J["nll_ind"].mean()), "cf": float(J["nll_ind_cf"].mean())},
                 "mean_nll_team": {"final": float(J["nll_team"].mean()), "cf": float(J["nll_team_cf"].mean())},
                 "step_corr_nll_ind": float(np.corrcoef(J["nll_ind"], J["nll_ind_cf"])[0, 1]),
                 "step_corr_nll_team": float(np.corrcoef(J["nll_team"], J["nll_team_cf"])[0, 1]),
                 "coverage_cf": {str(L): float((J["pit"] <= L).mean()) for L in LEVELS}}  # fmt: skip
    # final model's entropy and PIT (conditional calibration steps), if available
    cc = base / "analysis" / "conditional_calibration_steps_gpu_d128_lr1e-3_final.parquet"
    if cc.exists():
        K = pl.read_parquet(base / "ghost_arrays" / "test" / "keys.parquet").select(
            ["row", "possession_id"]
        )
        C = (pl.read_parquet(cc, columns=["row", "def_id", "step", "game_id", "entropy", "pit", "nll"])
             .join(K.with_columns(pl.col("row").cast(pl.Int64)), on="row", how="left")
             .with_columns(pl.col("step").cast(J["step"].dtype),
                           pl.col("possession_id").cast(J["possession_id"].dtype))
             .rename({"entropy": "entropy_fin", "pit": "pit_fin", "nll": "nll_fin_cc"}))  # fmt: skip
        J = J.join(C.select([*KEYS, "entropy_fin", "pit_fin", "nll_fin_cc"]), on=KEYS, how="left")
        ok = J["pit_fin"].is_not_null()
        rep["coverage_final"] = {
            str(L): float((J.filter(ok)["pit_fin"] <= L).mean()) for L in LEVELS
        }
        rep["check_nll_final_vs_cc_max_abs"] = float(
            (J.filter(ok)["nll_ind"] - J.filter(ok)["nll_fin_cc"]).abs().max()
        )
        J = J.with_columns((pl.col("nll_ind") - pl.col("entropy_fin")).alias("excess_fin"),
                           (pl.col("nll_ind_cf") - pl.col("entropy")).alias("excess_cf"))  # fmt: skip
        rep["step_corr_excess"] = float(
            np.corrcoef(J.filter(ok)["excess_fin"], J.filter(ok)["excess_cf"])[0, 1]
        )
    # player means on the test games
    nposs = J.select(["game_id", "possession_id", "def_id"]).unique().group_by("def_id").len()
    players = nposs.filter(pl.col("len") >= MIN_POSS)["def_id"].to_list()
    P = J.filter(pl.col("def_id").is_in(players))
    cols = [
        ("departure", "nll_ind", "nll_ind_cf"),
        ("team_ghost_departure", "nll_team", "nll_team_cf"),
    ]
    if "excess_fin" in P.columns:
        cols += [("excess", "excess_fin", "excess_cf"), ("pit", "pit_fin", "pit")]
    pm = P.group_by("def_id").agg([pl.col(c).mean() for _, a, b in cols for c in (a, b)])
    rep["player_means"] = {"n_players": pm.height, "min_test_possessions": MIN_POSS}
    for name, a, b in cols:
        x, y = pm[a].to_numpy(), pm[b].to_numpy()
        m = np.isfinite(x) & np.isfinite(y)
        rep["player_means"][name] = {"pearson": float(np.corrcoef(x[m], y[m])[0, 1]),
                                     "spearman": float(stats.spearmanr(x[m], y[m])[0])}  # fmt: skip
    out = Path("reports/phase3/v1.6_all_model_agreement.json")
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
