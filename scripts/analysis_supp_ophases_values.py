"""Supplement E.4-E.6 values under both context specifications (journal version, 2026-11-30).

The journal's main specification adjusts for the offense-determined phases only (D-038). The
supplement's Tables S12-S17 and Figures S6-S8 and the text around them were written with the
all-phases specification (D-021). This collects every value of Sections E.4-E.6 that depends on
the specification, side by side, from the result files (nothing is recomputed here):
``phases`` = all phases, ``ophases`` = offense phases. The tables and figures themselves are
written by make_figures.py / make_journal_tables.py (*_ophases.tex / *_ophases.png).

Output: reports/analysis/supp_ophases_values.json

Usage:
    uv run python scripts/analysis_supp_ophases_values.py
"""

from __future__ import annotations

import json
from pathlib import Path

R4, R5, A = (
    Path("reports/phase4/v1.6_all"),
    Path("reports/phase5/v1.6_all"),
    Path("reports/analysis"),
)
L = "cf_gpu_d128_lr1e-3"
DIRS = ("trait_parity0_outcome_parity1", "trait_parity1_outcome_parity0")


def _j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def files(spec: str) -> dict:
    o = spec == "ophases"
    s = "_ophases" if o else "_phases"
    return {
        "rel": _j(R4 / f"reliability{s}.json"),
        "pos": _j(R4 / f"reliability_within_position{s}.json"),
        "hier_g": _j(R4 / f"hier{s}_gclust.json"),
        "hier_i": _j(R4 / f"hier{s}.json"),
        "mm": _j(A / ("meta_metrics_ophases.json" if o else "meta_metrics.json")),
        "rel_l": _j(R4 / f"reliability_learned_{L}{s}.json"),
        "hier_l": _j(R4 / f"hier_learned_{L}{s}_gclust.json"),
        "hier_l_i": _j(R4 / f"hier_learned_{L}{s}.json"),
        "mm_l": _j(A / f"meta_metrics_learned_{L}{'_ophases' if o else ''}.json"),
        "lvr": _j(R4 / f"learned_vs_rule_players_{L}{'_ophases' if o else ''}.json"),
        "opp": _j(R4 / f"opponent_skill{'_ophases' if o else ''}.json"),
        "ctx": _j(R4 / f"context_time_robustness{'_ophases' if o else ''}.json"),
        "pv": _j(R5 / f"predictive_validity{s}.json"),
        "pv_nodef": _j(R5 / f"predictive_validity{s}_nodef.json"),
        # xFG variants (names carry the specification): m3d height + closing speed, m3h height,
        # m3c closing speed; each file stores the variant in the column xfg_m3d_cf
        **{f"pv_{v}": _j(R5 / f"predictive_validity{s}_{v}.json") for v in ("m3d", "m3h", "m3c")},
        "pv_l": _j(R5 / f"predictive_validity{s}_learned_{L}.json"),
        "spread": _j(A / f"departure_spread{'_ophases' if o else ''}.json"),
        "validity": _j(A / ("player_validity_journal.json" if o else "player_validity.json")),
    }


def _ci(d: dict) -> list:
    return [d["mean"], d["lo95"], d["hi95"]]


def _pl(pv: dict, y: str) -> list:
    """Spearman rho (and 95 % CI) in the two parity directions."""
    out = []
    for d in DIRS:
        v = pv["player_level"][d].get(y)
        out.append(None if v is None else {"rho": v["rho"], "ci95": v.get("ci95")})
    return out


def values(spec: str) -> dict:
    f = files(spec)
    out: dict = {"missing": sorted(k for k, v in f.items() if v is None)}
    rel, pos = f["rel"], f["pos"]
    if rel and pos:
        m = rel["metrics"]
        out["S12_and_text_reliability"] = {
            k: {"adjusted": m[k]["split_half_r_adjusted"],
                "within_team": m[k]["split_half_r_player_within_team"],
                "within_position": pos[k]["split_half_r_within_position"],
                "share_variance_explained_by_position": pos[k]["share_player_variance_explained_by_position"],
                "by_position": pos[k]["by_position"],
                "descriptive_team_share": m[k]["variance_shares_adjusted"]["share_team_of_systematic"]}
            for k in ("sag_ft", "dev_ft")}  # fmt: skip
        out["S17_stability_curves"] = {
            k: {c: {n: v["r"] for n, v in m[k][c].items()}
                for c in ("stability_curve_adjusted", "stability_curve_within_position")}
            for k in ("sag_ft", "dev_ft")}  # fmt: skip
    if f["ctx"]:
        out["date_split"] = {k: {x: f["ctx"]["metrics"][k]["split_by_date"][x] for x in
                                 ("split_half_r_adjusted", "split_half_r_within_position")}
                             for k in ("sag_ft", "dev_ft")}  # fmt: skip
        out["date_split"]["cutoff"] = f["ctx"]["date_cutoff"]
    if f["opp"]:
        mm = f["opp"]["metrics"]
        key = spec
        out["opponent_skill"] = {
            k: {lab: {x: mm[k][key][lab][x] for x in ("split_half_r_within_position",
                     "split_half_r_player_within_team", "team_share_of_systematic")}
                for lab in ("without_skill", "with_skill")}
            | {"corr_player_means_without_vs_with_skill": mm[k][key]["corr_player_means_without_vs_with_skill"]}
            for k in ("sag_ft", "dev_ft")}  # fmt: skip
        out["opponent_skill"]["sag_player_level"] = mm["sag_ft"]["player_level_main_spec"]
    if f["mm"]:
        out["S13_meta_metrics"] = {}
        for k in ("sag_ft_within_team", "dev_ft_within_team", "help_b_rate"):
            v = f["mm"]["metrics"][k]
            out["S13_meta_metrics"][k] = {
                "discrimination": v["discrimination"],
                "stability_parity": v["stability_parity"]["stability"],
                "stability_date": v["stability_date"]["stability"],
                **{f"independence_{s}": v["independence"][s]["independence"] for s in
                   ("position", "position_height", "position_height_guarded_threat")},
                **{f"{e}_{c}": v["external_correlations"][e][c] for e in ("raptor_defense", "dbpm")
                   for c in ("pearson", "spearman")}}  # fmt: skip
    if f["hier_g"]:
        h = f["hier_g"]["metrics"]
        out["hier_rule_gclust"] = {
            k: {"team_share": _ci(h[k]["prior_sensitivity"]["1.0"]["team_share"]),
                "team_share_by_prior": {s: h[k]["prior_sensitivity"][s]["team_share"]["mean"]
                                        for s in ("0.5", "1.0", "2.0")},
                "tau_team": _ci(h[k]["prior_sensitivity"]["1.0"]["tau_team"]),
                "tau_player": _ci(h[k]["prior_sensitivity"]["1.0"]["tau_player"]),
                "share_player_intervals_excluding_zero": h[k]["share_player_intervals_excluding_zero"],
                "n_player_cells_ge300": h[k]["n_player_cells_ge300"]}
            for k in ("sag_ft", "dev_ft")}  # fmt: skip
    if f["hier_i"]:
        h = f["hier_i"]["metrics"]
        out["hier_rule_independent_cells"] = {
            k: {"team_share": _ci(h[k]["prior_sensitivity"]["1.0"]["team_share"]),
                "share_player_intervals_excluding_zero": h[k]["share_player_intervals_excluding_zero"]}
            for k in ("sag_ft", "dev_ft")}  # fmt: skip
    if f["rel_l"] and f["hier_l"]:
        m, h = f["rel_l"]["metrics"], f["hier_l"]["metrics"]
        out["S14_learned"] = {
            k: {"within_team": m[k]["split_half_r_player_within_team"],
                "within_position": m[k]["within_position"]["split_half_r_within_position"],
                "descriptive_team_share": m[k]["variance_shares_adjusted"]["share_team_of_systematic"],
                "hier_team_share": _ci(h[k]["prior_sensitivity"]["1.0"]["team_share"]),
                "share_player_intervals_excluding_zero": h[k]["share_player_intervals_excluding_zero"]}
            for k in ("nll_ind", "nll_team", "d_mean")}  # fmt: skip
    if f["hier_l_i"]:
        h = f["hier_l_i"]["metrics"]
        out["S14_learned_independent_cells"] = {
            k: h[k]["share_player_intervals_excluding_zero"] for k in ("nll_ind", "nll_team", "d_mean")}  # fmt: skip
    if f["mm_l"]:
        v = f["mm_l"]["metrics"]
        out["learned_meta_metrics"] = {
            k: {"discrimination": v[k]["discrimination"],
                "stability_date": v[k]["stability_date"]["stability"],
                "independence": v[k]["independence"]["position_height_guarded_threat"]["independence"],
                **{f"{e}_{c}": v[k]["external_correlations"][e][c] for e in ("raptor_defense", "dbpm")
                   for c in ("pearson", "spearman")}}
            for k in ("nll_ind_within_team", "nll_team_within_team", "d_mean_within_team",
                      "sag_ft_within_team", "dev_ft_within_team")}  # fmt: skip
    if f["lvr"]:
        c = f["lvr"]["correlations"]
        out["learned_vs_rule"] = {
            sp: {k: c[sp][k]["pearson"] for k in ("nll_ind__dev_ft", "nll_team__dev_ft",
                                                    "nll_ind__sag_ft", "nll_team__sag_ft")}
            for sp in ("raw", "main")}  # fmt: skip
    if f["spread"]:
        out["S15_departure"] = f["spread"]["versions"]
        out["S15_spread"] = f["spread"]["spread"]
    if f["pv"]:
        out["S16_player_level"] = {y: _pl(f["pv"], y) for y in (
            "def1_ft", "def1_ft__within_position", "xfg_m3_cf", "xfg_m3_cf__within_position",
            "def1_ft__within_team", "xfg_m3_cf__within_team")}  # fmt: skip
        out["S16_n_players"] = [f["pv"]["player_level"][d].get("n_players") for d in DIRS]
    if f["pv_nodef"]:
        out["S16_defender_free_xfg"] = {y: _pl(f["pv_nodef"], y) for y in
                                        ("xfg_nodef_cf", "xfg_nodef_cf__within_position")}  # fmt: skip
    for v in ("m3d", "m3h", "m3c"):
        if f[f"pv_{v}"]:
            out[f"S16_xfg_{v}"] = {y: _pl(f[f"pv_{v}"], y) for y in
                                   ("xfg_m3d_cf", "xfg_m3d_cf__within_position")}  # fmt: skip
    if f["pv_l"]:
        out["learned_player_level_xfg"] = {y: _pl(f["pv_l"], y) for y in
                                           ("xfg_m3_cf", "xfg_m3_cf__within_position")}  # fmt: skip
    if f["validity"]:
        v = f["validity"]
        out["face_validity"] = {
            "spearman": {k: v["spearman"][k] for k in v["spearman"]
                         if k.split("__")[1] in ("raptor_defense", "dbpm", "predator_defense")},
            "all_defense_p_mannwhitney": {k: x["p_mannwhitney"] for k, x in v["all_defense"].items()}}  # fmt: skip
    return out


def main() -> None:
    rep = {"note": "phases = all-phases context adjustment (D-021); ophases = offense-determined "
           "phases only (D-038, the journal's main specification). Values copied from the "
           "result files named in scripts/analysis_supp_ophases_values.py.",
           "phases": values("phases"), "ophases": values("ophases")}  # fmt: skip
    out = A / "supp_ophases_values.json"
    out.write_text(json.dumps(rep, indent=1))
    print("missing:", rep["phases"]["missing"], rep["ophases"]["missing"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
