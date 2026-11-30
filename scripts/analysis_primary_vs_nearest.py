"""Primary defender vs nearest defender at the release (journal version, check D;
docs/journal_v34_checks_definitions.md; 2026-11-30).

Shots are attributed to the primary defender (stable matchup with the shooter for most of the
last 2 s; phase5_predictive_validity.py), while xFG uses the nearest defender at the release
(distance; M3D / M3H also his height). Reported:
  * share of attributed shots whose primary defender is the nearest defender (def1_id of
    shots_def1.parquet), overall and by two flags over the 2 s before the release, any defender
    of the possession: a matchup change (switch event of any class) and a help onset
    (definition B);
  * on the agreeing shots only: the player-level cross-half Spearman of sag and of the excess
    with xFG allowed (M3), pooled and within listed position, both directions, and for sag also
    with M3H (height credited); outcome means re-aggregated from the same per-shot residuals,
    >= 30 shots in the outcome half, traits unchanged (>= 150 possessions). The same on all
    attributed shots for reference.

Inputs: pv_players/rows_ophases.parquet and rows_ophases_m3h.parquet (phase5_predictive_validity.py
--context offense_phases [--xfg-variant m3h] --save-rows), the trait tables of Table 3.
Output: reports/analysis/primary_vs_nearest.json

Usage:
    uv run python scripts/analysis_primary_vs_nearest.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ghost import data as D  # noqa: E402
from phase4_reliability import listed_positions  # noqa: E402

CF = "cf_gpu_d128_lr1e-3"
TRAITS = {"sag": "traits_ophases", "excess": f"traits_ophases_learned_{CF}_excess"}
MIN_TRAIT, MIN_SHOTS, WIN_MS = 150, 30, 2000
OUT = Path("reports/analysis/primary_vs_nearest.json")


def center(v: np.ndarray, grp: np.ndarray) -> np.ndarray:
    out = v.astype(float).copy()
    for g in np.unique(grp):
        m = grp == g
        out[m] -= out[m].mean()
    return out


def player_level(tr: pl.DataFrame, rows: pl.DataFrame, col: str, pos: dict) -> dict:
    oc = (rows.group_by("primary_def_id", "parity")
          .agg(pl.col(col).mean().alias("y"), pl.len().alias("n_shots"))
          .filter(pl.col("n_shots") >= MIN_SHOTS).rename({"primary_def_id": "def_id"}))  # fmt: skip
    t = tr.filter(pl.col("n_poss") >= MIN_TRAIT)
    out: dict = {}
    for a, b in ((0, 1), (1, 0)):
        J = (t.filter(pl.col("parity") == a).select("def_id", "trait")
             .join(oc.filter(pl.col("parity") == b).select("def_id", "y"), on="def_id")
             .filter(pl.col("def_id").is_in(list(pos))).sort("def_id"))  # fmt: skip
        g = np.array([pos[p] for p in J["def_id"].to_list()])
        x, y = J["trait"].to_numpy(), J["y"].to_numpy()
        out[f"trait{a}_outcome{b}"] = {
            "n_players": J.height,
            "pooled": float(stats.spearmanr(x, y)[0]),
            "within_position": float(stats.spearmanr(center(x, g), center(y, g))[0]),
        }
    return out


def main() -> None:
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    pdir = base / "analysis" / "pv_players"
    pos = listed_positions(cfg)
    R = pl.read_parquet(pdir / "rows_ophases.parquet")
    Rh = pl.read_parquet(pdir / "rows_ophases_m3h.parquet").select(
        "game_id", "event_uid", "xfg_m3d_cf_resid"
    )
    shots = pl.read_parquet(base / "analysis" / "shots.parquet").select(
        "game_id", "event_uid", "t_release_ms"
    ).unique(subset=["game_id", "event_uid"])  # fmt: skip
    d1 = pl.read_parquet(base / "analysis" / "shots_def1.parquet").select(
        "game_id", "event_uid", "def1_id"
    )
    R = R.join(shots, on=["game_id", "event_uid"], how="left").join(
        d1, on=["game_id", "event_uid"], how="left"
    )
    # flags over the last 2 s before the release, any defender of the possession
    SW = pl.read_parquet(base / "events" / "switches.parquet").select(
        "game_id", "possession_id", pl.col("t_ms").alias("t")
    )
    HE = (pl.read_parquet(base / "events" / "help.parquet").filter(pl.col("definition") == "B")
          .select("game_id", "possession_id", pl.col("t_start_ms").alias("t")))  # fmt: skip

    def flag(E: pl.DataFrame, name: str) -> pl.DataFrame:
        j = R.select("game_id", "event_uid", "possession_id", "t_release_ms").join(
            E, on=["game_id", "possession_id"], how="inner"
        )
        j = j.filter((pl.col("t") >= pl.col("t_release_ms") - WIN_MS)
                     & (pl.col("t") <= pl.col("t_release_ms")))  # fmt: skip
        return j.select("game_id", "event_uid").unique().with_columns(pl.lit(True).alias(name))

    for E, name in ((SW, "switch_2s"), (HE, "help_2s")):
        R = R.join(flag(E, name), on=["game_id", "event_uid"], how="left").with_columns(
            pl.col(name).fill_null(False)
        )
    R = R.with_columns((pl.col("primary_def_id") == pl.col("def1_id")).alias("agree"))
    n_missing_def1 = int(R["def1_id"].is_null().sum())
    rep: dict = {"definitions": "docs/journal_v34_checks_definitions.md",
                 "n_attributed_shots": R.height, "n_without_nearest_defender": n_missing_def1,
                 "share_agree": float(R["agree"].fill_null(False).mean())}  # fmt: skip
    by = {}
    for sw in (False, True):
        for he in (False, True):
            m = R.filter((pl.col("switch_2s") == sw) & (pl.col("help_2s") == he))
            by[f"switch_{int(sw)}_help_{int(he)}"] = {
                "n": m.height, "share_of_shots": m.height / R.height,
                "share_agree": float(m["agree"].fill_null(False).mean()) if m.height else None}  # fmt: skip
    rep["by_flags"] = by
    rep["share_agree_any_switch"] = float(
        R.filter(pl.col("switch_2s"))["agree"].fill_null(False).mean()
    )
    rep["share_agree_any_help"] = float(
        R.filter(pl.col("help_2s"))["agree"].fill_null(False).mean()
    )
    rep["share_agree_neither"] = by["switch_0_help_0"]["share_agree"]
    Rh = R.join(Rh, on=["game_id", "event_uid"], how="left")
    A = Rh.filter(pl.col("agree").fill_null(False))
    rep["n_agreeing_shots"] = A.height
    rep["player_level"] = {}
    for k, f in TRAITS.items():
        tr = pl.read_parquet(pdir / f"{f}.parquet")
        rep["player_level"][k] = {
            "xfg_m3_all_shots": player_level(tr, Rh, "xfg_m3_cf_resid", pos),
            "xfg_m3_agreeing_shots": player_level(tr, A, "xfg_m3_cf_resid", pos),
        }
        if k == "sag":
            rep["player_level"][k]["xfg_m3h_all_shots"] = player_level(tr, Rh.drop_nulls("xfg_m3d_cf_resid"), "xfg_m3d_cf_resid", pos)  # fmt: skip
            rep["player_level"][k]["xfg_m3h_agreeing_shots"] = player_level(tr, A.drop_nulls("xfg_m3d_cf_resid"), "xfg_m3d_cf_resid", pos)  # fmt: skip
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
