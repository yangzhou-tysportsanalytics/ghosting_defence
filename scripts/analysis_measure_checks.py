"""Paired and pooled checks of the player measures (journal version;
2026-11-27). Offense-phase specification (D-038).

Inputs: the per-player tables written by phase5_predictive_validity.py
(<processed>/all/analysis/pv_players/traits<sfx>.parquet: trait mean per player and game parity;
outcomes<sfx>.parquet: mean location-adjusted outcome residuals of the shots a player allowed as
primary defender, per parity), and the per-step entropy files of phase4_learned_ghost_spread.py.

  * Outcome reliability: split-half correlation (odd vs even games) of a player's mean
    shooter-aware xFG residual allowed (>= 30 shots in each half), Pearson and Spearman.
  * Prediction, pooled over the two directions: mean of the two Spearman correlations (trait in
    one half, outcome in the other), with a player bootstrap that resamples players and recomputes
    both directions; also within listed position; disattenuated by sqrt(trait split-half r x
    outcome split-half r) (Spearman on both sides).
  * Repeatability (split-half Spearman of the trait halves, all players and within position).
  * Paired bootstrap differences (same resampled players): excess - departure, PIT - departure,
    excess - sag, for repeatability, prediction pooled and prediction within position.
  * Entropy and excess across players: correlation of player-mean entropy and excess (all
    defender-steps, unadjusted), and the share of the variance of mean entropy explained by role
    (listed position, height, guarded threat).
Players: >= 150 defensive possessions in each half for the trait, >= 30 shots for the outcome,
as in phase5_predictive_validity.py.

Output: reports/analysis/measure_checks.json

Checks of 2026-11-30 ( docs/journal_v33_checks_definitions.md):
  --set nohelp     the learned measures without the HMM help-state steps (check 2), with sag;
                   reports/analysis/measure_checks_nohelp.json
  --set datesplit  halves by date instead of game parity (check 3): "parity" 0 = before
                   2015-12-09, 1 = from it on; direction 0 -> 1 is the forward prediction;
                   reports/analysis/measure_checks_datesplit.json
Each direction is also reported on its own (pred_fwd = trait half 0 -> outcome half 1).

Usage:
    uv run python scripts/analysis_measure_checks.py [--set main|nohelp|datesplit]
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
MEASURES = {
    "excess": f"_ophases_learned_{CF}_excess",
    "departure": f"_ophases_learned_{CF}",
    "pit": f"_ophases_learned_{CF}_pit",
    "departure_winsorised": f"_ophases_learned_{CF}_wins",
    "team_ghost_departure": f"_ophases_learned_{CF}_team",
    "sag": "_ophases",
    "deviation": "_ophases_dev",
}
PAIRS = (("excess", "departure"), ("pit", "departure"), ("excess", "sag"))
DIFF_KEYS = ("rep", "pred", "pred_pos", "pred_fwd", "pred_pos_fwd", "pred_rev", "pred_pos_rev")
SETS = {
    "main": (MEASURES, "", "measure_checks.json"),
    "nohelp": ({"excess": f"_ophases_learned_{CF}_excess_nohelp",
                "departure": f"_ophases_learned_{CF}_nohelp",
                "pit": f"_ophases_learned_{CF}_pit_nohelp", "sag": "_ophases"},
               "", "measure_checks_nohelp.json"),
    "datesplit": ({"excess": f"_ophases_learned_{CF}_excess_datesplit",
                   "departure": f"_ophases_learned_{CF}_datesplit",
                   "pit": f"_ophases_learned_{CF}_pit_datesplit", "sag": "_ophases_datesplit"},
                  "_datesplit", "measure_checks_datesplit.json"),
    # check C of 2026-11-30 (docs/journal_v34_checks_definitions.md): offense-timing shares
    "otiming": ({k: v.replace("_ophases", "_otiming") for k, v in MEASURES.items()
                 if k != "departure_winsorised"}, "_otiming", "measure_checks_otiming.json"),
}  # fmt: skip
OUTCOME = "xfg_m3_cf_resid"
MIN_TRAIT, MIN_SHOTS, B = 150, 30, 2000
OUT = Path("reports/analysis/measure_checks.json")


def center(v: np.ndarray, grp: np.ndarray) -> np.ndarray:
    out = v.astype(float).copy()
    for g in np.unique(grp):
        m = grp == g
        out[m] -= out[m].mean()
    return out


def wide(base: Path, sfx: str) -> pl.DataFrame:
    tr = pl.read_parquet(base / "analysis" / "pv_players" / f"traits{sfx}.parquet")
    tr = tr.filter(pl.col("n_poss") >= MIN_TRAIT).pivot(on="parity", index="def_id", values="trait")
    return tr.rename({"0": "t0", "1": "t1"})


def checks(T: np.ndarray, Y: np.ndarray, pos: np.ndarray, okp: np.ndarray, oko: np.ndarray) -> dict:
    """T, Y: (n, 2) trait and outcome by parity (nan = missing); returns the statistics."""
    out = {}
    m = okp
    out["rep"] = stats.spearmanr(T[m, 0], T[m, 1])[0]
    out["rep_pos"] = stats.spearmanr(center(T[m, 0], pos[m]), center(T[m, 1], pos[m]))[0]
    r = []
    rp = []
    for a, b in ((0, 1), (1, 0)):
        mm = ~np.isnan(T[:, a]) & ~np.isnan(Y[:, b])
        r.append(stats.spearmanr(T[mm, a], Y[mm, b])[0])
        rp.append(stats.spearmanr(center(T[mm, a], pos[mm]), center(Y[mm, b], pos[mm]))[0])
    out["pred"] = float(np.mean(r))
    out["pred_dirs"] = r
    out["pred_pos"] = float(np.mean(rp))
    out["pred_fwd"], out["pred_rev"] = float(r[0]), float(r[1])
    out["pred_pos_fwd"], out["pred_pos_rev"] = float(rp[0]), float(rp[1])
    mo = oko
    out["out_rel"] = stats.spearmanr(Y[mo, 0], Y[mo, 1])[0]
    out["pred_disatt"] = out["pred"] / np.sqrt(max(out["rep"], 1e-9) * max(out["out_rel"], 1e-9))
    out["pred_fwd_disatt"] = out["pred_fwd"] / np.sqrt(
        max(out["rep"], 1e-9) * max(out["out_rel"], 1e-9)
    )
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="main", choices=list(SETS))
    which = ap.parse_args().set
    measures, _, out_name = SETS[which]
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    oc = pl.read_parquet(base / "analysis" / "pv_players" / f"outcomes{measures['sag']}.parquet")
    oc = oc.filter(pl.col("n_shots") >= MIN_SHOTS).pivot(
        on="parity", index="def_id", values=OUTCOME
    )
    oc = oc.rename({"0": "o0", "1": "o1"})
    pos = listed_positions(cfg)
    tabs = {k: wide(base, s) for k, s in measures.items()}
    ids = sorted(set.union(*[set(t["def_id"].to_list()) for t in tabs.values()])
                 | set(oc["def_id"].to_list()))  # fmt: skip
    ids = [i for i in ids if i in pos]
    idx = pl.DataFrame({"def_id": ids})
    Y = idx.join(oc, on="def_id", how="left").select(["o0", "o1"]).to_numpy().astype(float)
    P = np.array([pos[i] for i in ids])
    Ts = {k: idx.join(t, on="def_id", how="left").select(["t0", "t1"]).to_numpy().astype(float)
          for k, t in tabs.items()}  # fmt: skip
    oko = ~np.isnan(Y).any(1)
    rep: dict = {"spec": "offense_phases", "set": which,
                 "outcome": "shooter-aware xFG residual allowed (M3)",
                 "n_players_outcome_both_halves": int(oko.sum()), "measures": {}}  # fmt: skip
    rng = np.random.default_rng(20261127)
    boots = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]
    stat_b: dict = {}
    for k, T in Ts.items():
        okp = ~np.isnan(T).any(1)
        est = checks(T, Y, P, okp, oko)
        bs = [checks(T[i], Y[i], P[i], okp[i], oko[i]) for i in boots]
        stat_b[k] = bs
        q = lambda key: [float(np.nanquantile([b[key] for b in bs], x)) for x in (0.025, 0.975)]  # noqa: E731,B023
        rep["measures"][k] = {
            "n_players_trait_both_halves": int(okp.sum()),
            "repeatability_spearman": float(est["rep"]), "repeatability_ci95": q("rep"),
            "repeatability_within_position": float(est["rep_pos"]), "repeatability_within_position_ci95": q("rep_pos"),
            "prediction_pooled": est["pred"], "prediction_pooled_ci95": q("pred"),
            "prediction_directions": [float(x) for x in est["pred_dirs"]],
            "prediction_within_position": est["pred_pos"], "prediction_within_position_ci95": q("pred_pos"),
            "prediction_disattenuated": float(est["pred_disatt"]), "prediction_disattenuated_ci95": q("pred_disatt"),
            **{f"prediction_{d}": est[f"pred_{d}"] for d in ("fwd", "rev", "pos_fwd", "pos_rev")},
            **{f"prediction_{d}_ci95": q(f"pred_{d}") for d in ("fwd", "rev", "pos_fwd", "pos_rev")},
            "prediction_fwd_disattenuated": float(est["pred_fwd_disatt"]),
            "prediction_fwd_disattenuated_ci95": q("pred_fwd_disatt"),
            "n_players_fwd": int((~np.isnan(T[:, 0]) & ~np.isnan(Y[:, 1])).sum()),
            "n_players_rev": int((~np.isnan(T[:, 1]) & ~np.isnan(Y[:, 0])).sum()),
        }  # fmt: skip
    rep["outcome_split_half_spearman"] = float(stats.spearmanr(Y[oko, 0], Y[oko, 1])[0])
    rep["outcome_split_half_pearson"] = float(np.corrcoef(Y[oko, 0], Y[oko, 1])[0, 1])
    rep["outcome_split_half_ci95"] = [float(np.nanquantile([b["out_rel"] for b in stat_b["sag"]], x))
                                      for x in (0.025, 0.975)]  # fmt: skip
    rep["paired_differences"] = {}
    for a, b in PAIRS:
        d = {}
        for key in DIFF_KEYS:
            diffs = np.array([x[key] - y[key] for x, y in zip(stat_b[a], stat_b[b], strict=True)])
            pa = rep["measures"][a]
            pb = rep["measures"][b]
            point = {"rep": pa["repeatability_spearman"] - pb["repeatability_spearman"],
                     "pred": pa["prediction_pooled"] - pb["prediction_pooled"],
                     "pred_pos": pa["prediction_within_position"] - pb["prediction_within_position"],
                     **{f"pred_{d}": pa[f"prediction_{d}"] - pb[f"prediction_{d}"]
                        for d in ("fwd", "rev", "pos_fwd", "pos_rev")}}[key]  # fmt: skip
            d[key] = {"difference": float(point),
                      "ci95": [float(np.nanquantile(diffs, 0.025)), float(np.nanquantile(diffs, 0.975))]}  # fmt: skip
        rep["paired_differences"][f"{a}_minus_{b}"] = d
    if which != "main":  # the entropy part does not depend on the set
        rep["bootstrap"] = {"draws": B, "unit": "player"}
        Path("reports/analysis", out_name).write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
        return
    # entropy and excess across players (all defender-steps, unadjusted)
    files = sorted((base / "learned_ghost" / f"{CF}_spread").glob("*.parquet"))
    st = pl.concat([pl.read_parquet(f, columns=["game_id", "possession_id", "def_id", "nll", "entropy"])
                    for f in files])  # fmt: skip
    pm = (st.group_by("def_id").agg(pl.col("entropy").mean().alias("H"),
                                    (pl.col("nll") - pl.col("entropy")).mean().alias("e"),
                                    pl.struct(["game_id", "possession_id"]).n_unique().alias("n"))
          .filter(pl.col("n") >= 300))  # players with >= 300 defensive possessions  # fmt: skip
    bio = D.L.player_bio(cfg.version).select(
        pl.col("player_id").cast(pl.Int64).alias("def_id"), "height_cm"
    )
    gs = (pl.read_parquet(base / "analysis" / "guarded_skill.parquet").group_by("def_id")
          .agg(pl.col("g_three_pct").mean(), pl.col("g_three_rate").mean()))  # fmt: skip
    pm = pm.join(bio, on="def_id", how="left").join(gs, on="def_id", how="left").filter(
        pl.col("def_id").is_in(list(pos))).drop_nulls()  # fmt: skip
    pp = np.array([pos[i] for i in pm["def_id"].to_list()])
    X = np.column_stack([np.ones(pm.height), (pp == "G").astype(float), (pp == "C").astype(float),
                         pm["height_cm"].to_numpy(), pm["g_three_pct"].to_numpy(), pm["g_three_rate"].to_numpy()])  # fmt: skip
    H = pm["H"].to_numpy()
    r = H - X @ np.linalg.lstsq(X, H, rcond=None)[0]
    rep["entropy_excess_players"] = {
        "n_players": pm.height,
        "corr_mean_entropy_mean_excess": float(np.corrcoef(H, pm["e"].to_numpy())[0, 1]),
        "spearman": float(stats.spearmanr(H, pm["e"].to_numpy())[0]),
        "r2_mean_entropy_on_role": float(1 - (r**2).sum() / ((H - H.mean()) ** 2).sum()),
        "role_covariates": "listed position, height, guarded shooters' 3P% and 3PA rate",
    }
    rep["bootstrap"] = {"draws": B, "unit": "player"}
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
