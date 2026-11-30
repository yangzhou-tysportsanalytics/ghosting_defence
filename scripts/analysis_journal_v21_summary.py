"""Player-measure numbers of the journal text under the offense-phase specification, next to the
earlier (all-phases) values (journal version, D-038; 2026-11-27). Collects from result files
only: one list of changed numbers with their sources.

Output: reports/analysis/journal_v21_measures_summary.json

Usage:
    uv run python scripts/analysis_journal_v21_summary.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl
from scipy import stats

R4, R5, A = (
    Path("reports/phase4/v1.6_all"),
    Path("reports/phase5/v1.6_all"),
    Path("reports/analysis"),
)
CF = "cf_gpu_d128_lr1e-3"
D2 = ("trait_parity0_outcome_parity1", "trait_parity1_outcome_parity0")


def L(p: Path):
    return json.loads(p.read_text())


def rule(spec: str) -> dict:
    sx = f"_{spec}"  # phases, ophases, otiming (check C of 2026-11-30)
    mm = L(A / ("meta_metrics.json" if spec == "phases" else f"meta_metrics{sx}.json"))["metrics"]
    rel, pos = (
        L(R4 / f"reliability{sx}.json")["metrics"],
        L(R4 / f"reliability_within_position{sx}.json"),
    )
    out = {}
    for k, pvf, m3h in (("sag_ft", f"predictive_validity{sx}.json", f"predictive_validity{sx}_m3h.json"),
                        ("dev_ft", f"predictive_validity{sx}_dev.json", f"predictive_validity{sx}_m3h_dev.json")):  # fmt: skip
        pv = L(R5 / pvf)["player_level"]
        h = L(R4 / f"hier{sx}_gclust.json")["metrics"][k]
        ts = h["prior_sensitivity"]["1.0"]["team_share"]
        d = {
            "rep_within_team": rel[k]["split_half_r_player_within_team"],
            "rep_within_team_spearman_brown": rel[k]["spearman_brown_player_within_team"],
            "rep_within_position": pos[k]["split_half_r_within_position"],
            "share_explained_by_position": pos[k]["share_player_variance_explained_by_position"],
            "independence": mm[f"{k}_within_team"]["independence"]["position_height_guarded_threat"]["independence"],
            "stability_date": mm[f"{k}_within_team"]["stability_date"]["stability"],
            "discrimination": mm[f"{k}_within_team"]["discrimination"],
            "pred_xfg": [pv[d_]["xfg_m3_cf"]["rho"] for d_ in D2],
            "pred_xfg_within_position": [pv[d_]["xfg_m3_cf__within_position"]["rho"] for d_ in D2],
            "pred_space": [pv[d_]["def1_ft"]["rho"] for d_ in D2],
            "pred_space_within_position": [pv[d_]["def1_ft__within_position"]["rho"] for d_ in D2],
            "team_share_descriptive": rel[k]["variance_shares_adjusted"]["share_team_of_systematic"],
            "hier_team_share": [ts["mean"], ts["lo95"], ts["hi95"]],
            "hier_tau_team": h["prior_sensitivity"]["1.0"]["tau_team"]["mean"],
            "hier_tau_player": h["prior_sensitivity"]["1.0"]["tau_player"]["mean"],
            "hier_player_intervals_excl_zero": h["share_player_intervals_excluding_zero"],
        }  # fmt: skip
        if (R5 / m3h).exists():
            pm = L(R5 / m3h)["player_level"]
            d["pred_xfg_height_within_position"] = [
                pm[d_]["xfg_m3d_cf__within_position"]["rho"] for d_ in D2
            ]
        if spec != "phases":
            d["independence_ci95"] = mm[f"{k}_within_team"]["independence_ci95_player_bootstrap"][
                "position_height_guarded_threat"
            ]
        out[k] = d
    return out


def learned(spec: str) -> dict:
    sx = f"_{spec}"
    out = {}
    for name, v, met, pvs in (("excess", "_excess", "nll_ind", "_excess"), ("departure", "", "nll_ind", ""),
                              ("pit", "_pit", "nll_ind", "_pit"), ("team_ghost", "", "nll_team", "_team")):  # fmt: skip
        rel = L(R4 / f"reliability_learned_{CF}{v}{sx}.json")["metrics"][met]
        pos = L(R4 / f"reliability_within_position_learned_{CF}{v}{sx}.json")[met]
        mmf = A / (
            f"meta_metrics_learned_{CF}{v}.json"
            if spec == "phases"
            else f"meta_metrics_learned_{CF}{v}{sx}.json"
        )
        mm = L(mmf)["metrics"][f"{met}_within_team"]
        pvf = R5 / f"predictive_validity{sx}_learned_{CF}{pvs}.json"
        d = {
            "rep_within_team": rel["split_half_r_player_within_team"],
            "rep_within_position": pos["split_half_r_within_position"],
            "independence": mm["independence"]["position_height_guarded_threat"]["independence"],
            "stability_date": mm["stability_date"]["stability"],
            "team_share_descriptive": rel["variance_shares_adjusted"]["share_team_of_systematic"],
        }  # fmt: skip
        if pvf.exists():
            pv = L(pvf)["player_level"]
            d["pred_xfg"] = [pv[d_]["xfg_m3_cf"]["rho"] for d_ in D2]
            d["pred_xfg_within_position"] = [
                pv[d_]["xfg_m3_cf__within_position"]["rho"] for d_ in D2
            ]
        hf = R4 / f"hier_learned_{CF}{v}{sx}_gclust.json"
        if hf.exists():
            h = L(hf)["metrics"][met]
            ts = h["prior_sensitivity"]["1.0"]["team_share"]
            d["hier_team_share"] = [ts["mean"], ts["lo95"], ts["hi95"]]
            d["hier_player_intervals_excl_zero"] = h["share_player_intervals_excluding_zero"]
        if spec != "phases":
            d["independence_ci95"] = mm["independence_ci95_player_bootstrap"][
                "position_height_guarded_threat"
            ]
            m3h = R5 / f"predictive_validity{sx}_m3h_learned_{CF}{pvs}.json"
            if m3h.exists():
                pm = L(m3h)["player_level"]
                d["pred_xfg_height_within_position"] = [
                    pm[d_]["xfg_m3d_cf__within_position"]["rho"] for d_ in D2
                ]
        out[name] = d
    return out


def rank_corr(spec_sfx: str) -> dict:
    """Rank correlation of hierarchical player effects: excess and PIT vs departure."""

    def eff(v):
        f = R4 / f"hier_players_nll_ind_learned_{CF}{v}{spec_sfx}.csv"
        return (pl.read_csv(f).group_by("player_id")
                .agg((pl.col("effect_mean") * pl.col("n_poss")).sum() / pl.col("n_poss").sum()))  # fmt: skip

    base = eff("")
    out = {}
    for v in ("_excess", "_pit"):
        J = eff(v).join(base, on="player_id", suffix="_dep")
        out[v.strip("_")] = float(stats.spearmanr(J["effect_mean"], J["effect_mean_dep"])[0])
    return out


def main() -> None:
    if "--otiming" in sys.argv:  # check C of 2026-11-30: offense-timing shares, separate file
        rep = {
            "offense_timing": {
                "rule": rule("otiming"),
                "learned": learned("otiming"),
                "rank_corr_effects_vs_departure": rank_corr("_otiming_gclust"),
            }
        }
        Path(A / "journal_v21_measures_summary_otiming.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1, default=float)[:4000])
        return
    rep = {"offense_phases": {"rule": rule("ophases"), "learned": learned("ophases"),
                              "rank_corr_effects_vs_departure": rank_corr("_ophases_gclust")},
           "phases": {"rule": rule("phases"), "learned": learned("phases"),
                      "rank_corr_effects_vs_departure": rank_corr("_phases_gclust")},
           "player_validity_journal": L(A / "player_validity_journal.json")["all_defense"],
           "note": "split-half values are uncorrected (Spearman-Brown in rep_within_team_spearman_brown)"}  # fmt: skip
    Path(A / "journal_v21_measures_summary.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
