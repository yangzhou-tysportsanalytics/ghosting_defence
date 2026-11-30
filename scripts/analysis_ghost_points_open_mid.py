"""Sensitivity of the shot-value results (journal Section 5.8) to the xFG over-prediction of
wide-open mid-range jumpers (2026-11-27).

xfg_open_calibration.py shows that the shooter-aware xFG over-predicts mid-range shots with the
nearest defender >= 10 ft away (0.9 % of test shots; 0.51 predicted, 0.37 observed); other
shots are calibrated. Section 5.8 compares xFG at the real and at the ghost positions. This
re-summarises the saved per-shot results (no model is rerun) with
  drop_open_mid   mid-range shots with the real nearest defender >= 10 ft removed
  drop_mid        all mid-range shots removed (a stronger check: a ghost may open a contested
                  mid-range shot, which the first filter cannot see)
and reports, as in Section 5.8, the rule ghost (league xFG real / ghost, dEP, team range and
split-half, team dEP vs points allowed) and the learned individual ghost (league xFG real /
ghost, dEP per defender-shot, player split-half with >= 100 defender-shots per half, SD of
player means with >= 200).

Inputs: <processed>/all/analysis/{ghost_points, learned_ghost_points_cf_gpu_d128_lr1e-3,
shots}.parquet; reports/analysis/team_points_allowed.csv.
Output: reports/analysis/ghost_points_open_mid.json

Usage:
    uv run python scripts/analysis_ghost_points_open_mid.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from ghost import data as D

GHOST = "cf_gpu_d128_lr1e-3"
OPEN_FT = 10.0
OUT = Path("reports/analysis/ghost_points_open_mid.json")


def split_half(d: pl.DataFrame, key: str, col: str, min_n: int) -> tuple[float, int]:
    pm = (
        d.group_by([key, "parity"]).agg(pl.col(col).mean(), pl.len()).filter(pl.col("len") >= min_n)
    )
    w = pm.pivot(on="parity", index=key, values=col).drop_nulls()
    return float(np.corrcoef(w["0"], w["1"])[0, 1]), w.height


def rule_summary(G: pl.DataFrame, pts: pl.DataFrame) -> dict:
    team = G.group_by("defense_team_id").agg(pl.col("dEP_team").mean().alias("dEP"))
    r_t, _ = split_half(G, "defense_team_id", "dEP_team", 1)
    J = team.join(pts, on="defense_team_id")
    r, p = stats.pearsonr(J["dEP"], J["pts_allowed_per_poss"])
    return {
        "n_shots": G.height,
        "mean_xfg_real": float(G["xfg_real"].mean()),
        "mean_xfg_team_ghost": float(G["xfg_team_ghost"].mean()),
        "mean_dEP_team_per_shot": float(G["dEP_team"].mean()),
        "team_dEP_range": [float(team["dEP"].min()), float(team["dEP"].max())],
        "team_split_half_r": r_t,
        "team_dEP_vs_pts_allowed_r": float(r),
        "team_dEP_vs_pts_allowed_p": float(p),
    }


def learned_summary(g: pl.DataFrame) -> dict:
    shots = g.unique(subset=["game_id", "event_uid"])
    r_p, n_p = split_half(g, "def_id", "dEP_ind", 100)
    pm = g.group_by("def_id").agg(pl.col("dEP_ind").mean(), pl.len()).filter(pl.col("len") >= 200)
    return {
        "n_shots": shots.height,
        "mean_xfg_real": float(shots["xfg_real"].mean()),
        "mean_xfg_individual_ghost": float(g["xfg_ind_ghost"].mean()),
        "mean_dEP_individual_per_defender_shot": float(g["dEP_ind"].mean()),
        "player_split_half_r": r_p,
        "player_n_ge_100_per_half": n_p,
        "player_sd_ge_200": float(pm["dEP_ind"].std()),
    }


def main() -> None:
    cfg = D.DataConfig.load(game_set="all")
    a = cfg.processed_dir / "all" / "analysis"
    S = pl.read_parquet(a / "shots.parquet").select(
        ["game_id", "event_uid", "possession_id", "t_release_ms", "zone", "def1_ft"])  # fmt: skip
    G = pl.read_parquet(a / "ghost_points.parquet")
    g = pl.read_parquet(a / f"learned_ghost_points_{GHOST}.parquet")
    pts = pl.read_csv("reports/analysis/team_points_allowed.csv").select(
        pl.col("team_id").alias("defense_team_id"), "pts_allowed_per_poss")  # fmt: skip
    # rule ghost rows: one per shot, keyed by game, possession and release time
    Gs = G.join(S.select(["game_id", "possession_id", "t_release_ms", "zone"]),
                on=["game_id", "possession_id", "t_release_ms"], how="left")  # fmt: skip
    gs = g.join(S.select(["game_id", "event_uid", "zone", "def1_ft"]), on=["game_id", "event_uid"],
                how="left")  # fmt: skip
    open_rule = (pl.col("zone") == "mid") & (pl.col("def1_real") >= OPEN_FT)
    open_learn = (pl.col("zone") == "mid") & (pl.col("def1_ft") >= OPEN_FT)
    rep = {
        "open_ft": OPEN_FT,
        "rule_zone_matched": float(Gs["zone"].is_not_null().mean()),
        "learned_zone_matched": float(gs["zone"].is_not_null().mean()),
        "rule_share_open_mid": float(Gs.select(open_rule.fill_null(False).mean()).item()),
        "learned_share_open_mid_shots": float(
            gs.unique(subset=["game_id", "event_uid"]).select(open_learn.fill_null(False).mean()).item()),
        "rule": {
            "all": rule_summary(Gs, pts),
            "drop_open_mid": rule_summary(Gs.filter(~open_rule.fill_null(False)), pts),
            "drop_mid": rule_summary(Gs.filter(pl.col("zone") != "mid"), pts),
        },
        "learned": {
            "all": learned_summary(gs),
            "drop_open_mid": learned_summary(gs.filter(~open_learn.fill_null(False))),
            "drop_mid": learned_summary(gs.filter(pl.col("zone") != "mid")),
        },
    }  # fmt: skip
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
