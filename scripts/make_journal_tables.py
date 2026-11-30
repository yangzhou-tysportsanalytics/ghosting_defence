"""Tables and figures added for the journal version (AoAS; 2026-11-27).

Writes .tex tables to paper/tables/ and figures to paper/figures/ (journal only; the SSAC
version lives in paper/ssac27/ and reports/ssac27/ and is not touched). Every number comes from
a result file under reports/; nothing is computed here except unit changes.

Tables
  team_game_panel_twoway.tex   Table 9: single-rate models, joint model and 5 / 5 contrast,
                               two-way (defence team x opponent) intervals
  help_strict.tex              Table S9: stricter help events, per within-team SD and per 10 pp
  help_robustness.tex          threshold curve with the simultaneous band, censoring, garbage
                               time, extremes, screen / no-screen
  help_threshold_band.tex      the threshold curve: pointwise and simultaneous 95 % intervals,
                               unadjusted and selection-adjusted p-values
  sharpness_area.tex           Table S5b: area at equal coverage (80 % level)
  departure_decomposition.tex  departure vs map entropy; NLL / excess / PIT on the three checks
  quick_check.tex              video check: matchups (both analysts) and events (consensus and
                               per analyst)
  xfg_open_calibration.tex     xFG calibration of wide-open shots by zone (test games)
  release_density_final.tex    Table S5: NLL at the release, final model, like for like
  help_panel_dyadic.tex        Table S23: raw help, dyadic intervals, WCR p (9,999 draws)
  help_ghost_filtered.tex      Table 4: ghost-filtered vs raw help, dyadic, WCR p
Figures
  help_threshold_band.png      Figure S5: threshold curve with pointwise and simultaneous bands
  help_extremes.png            Figure S6: within-team eighths (journal version, no team names)
  release_density_baseline_final.png   Figure S4 from the final-model comparison

Usage:
    uv run python scripts/make_journal_tables.py
"""

from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "paper/tables"
FIG = ROOT / "paper/figures"
A = ROOT / "reports/analysis"
P3 = ROOT / "reports/phase3"
SPECS = (("team_fe", "within team"), ("team_and_opponent_fe", "team + opponent FE"))


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _n(x: float, d: int = 2, sign: bool = True) -> str:
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def _ci(lo: float, hi: float, d: int = 2) -> str:
    return f"({_n(lo, d, False)} to {_n(hi, d, False)})"


def _cell(e: dict, key: str = "ci95_twoway", d: int = 2) -> str:
    return f"{_n(e['coef'], d)} {_ci(*e[key], d)}"


def _tex(name: str, cols: str, header: str, rows: list[str], note: str = "") -> str:
    body = "\n".join(r + r" \\" for r in rows)
    out = (f"\\begin{{tabular}}{{{cols}}}\n\\hline\n{header} \\\\\n\\hline\n{body}\n\\hline\n"
           f"\\end{{tabular}}\n")  # fmt: skip
    if note:
        out += f"\n{{\\footnotesize {note}}}\n"
    (TAB / name).write_text(out, encoding="utf-8")
    return name


# ---------------------------------------------------------------- tables
def tab_team_game_panel_twoway() -> str:
    p, th = _load(A / "team_game_panel.json"), _load(A / "help_threshold.json")
    if p is None or th is None or "pooled_1s" not in th:
        return "skip Table 9 (run analysis_team_game_panel.py and analysis_help_threshold.py)"
    rows = []
    labs = {"early_help_rate": r"early help ($\leq$ 1 s), alone", "help_rate_3s":
            "help within 3 s, alone", "switch_rate": "switch rate, alone"}  # fmt: skip
    for k, lab in labs.items():
        m = p["models"][k]
        rows.append(" & ".join([lab] + [_cell(m[s], "ci95_twoway_team_opponent")
                                        for s in ("pooled", "team_fe", "team_and_opponent_fe")]))  # fmt: skip
    j = {"pooled": th["pooled_1s"]["joint"]} | {
        s: th["threshold_curve"]["1.0"][s]["joint"] for s, _ in SPECS}  # fmt: skip
    for key, lab in (("early", "joint model: early help"), ("late", "joint model: late help (1--3 s)"),
                     ("difference", r"joint model: early $-$ late")):  # fmt: skip
        rows.append(" & ".join([lab] + [_cell(j[s][key]) for s in ("pooled", "team_fe",
                                                                     "team_and_opponent_fe")]))  # fmt: skip
    # early +5 pp and late -5 pp = half of the early - late contrast per 10 pp
    half = [{"coef": j[s]["difference"]["coef"] / 2,
             "ci95_twoway": [v / 2 for v in j[s]["difference"]["ci95_twoway"]]}
            for s in ("pooled", "team_fe", "team_and_opponent_fe")]  # fmt: skip
    rows.append(" & ".join(["early +5 pp and late $-$5 pp", *[_cell(h) for h in half]]))
    return _tex("team_game_panel_twoway.tex", "lccc",
                "rate & pooled & team fixed effects & team + opponent fixed effects", rows,
                note=f"{p['n_team_games']:,} team-games in {p['n_games']} games. Points allowed "
                "per 100 possessions per 10 percentage points of the rate (per on-ball screen); "
                "95\\% intervals clustered two-way by defending team and opponent "
                "(Cameron--Gelbach--Miller). The last row is half the early $-$ late contrast.")  # fmt: skip


def tab_help_strict() -> str:
    s = _load(A / "help_strict_sensitivity.json")
    if s is None:
        return "skip Table S9"
    labs = {"base": "all detected events", "near_handler": r"within 8 ft of the handler",
            "far_from_man": r"$\geq$ 12 ft from own man", "strict": "both"}  # fmt: skip
    rows = []
    for k, lab in labs.items():
        r = s["results"][k]
        sd = r["within_team_sd_early_pp"] / 10  # per within-team SD = per 10 pp x SD / 10 pp
        qc = s["quick_check_precision_in_sample"][k]
        cells = [lab, f"{qc['confirmed']}/{qc['kept']}", f"{100 * r['share_screens_early']:.1f}\\%",
                 f"{r['within_team_sd_early_pp']:.1f}"]  # fmt: skip
        for spec, _ in SPECS:
            e = r["main"][spec]["single"]["early"]
            cells.append(f"{_n(e['coef'] * sd)} {_ci(*(v * sd for v in e['ci95_twoway']))}")
        for spec, _ in SPECS:
            cells.append(_cell(r["main"][spec]["single"]["early"]))
        for spec, _ in SPECS:
            cells.append(_cell(r["main"][spec]["joint"]["difference"]))
        rows.append(" & ".join(cells))
    return _tex("help_strict.tex", "lccc" + "cc" * 3,
                r"help events kept & confirmed / kept & screens with early help & within-team SD "
                r"(pp) & per SD, within team & per SD, + opponent FE & per 10 pp, within team & "
                r"per 10 pp, + opponent FE & early $-$ late, within team & early $-$ late, + "
                r"opponent FE", rows,
                note="Single-rate model unless stated; early $-$ late from the joint model, per "
                "10 pp. 95\\% two-way intervals. Confirmation counts are from the 48 reviewed help "
                "clips from which the thresholds were read (descriptive only).")  # fmt: skip


def tab_help_threshold_band() -> str:
    b = _load(A / "help_threshold_band.json")
    if b is None:
        return "skip threshold band table (run analysis_help_threshold_band.py)"
    rows = []
    for spec, slab in SPECS:
        a = b[spec]["analytic_cgm"]
        for fam, flab in (("single", "early help alone"), ("diff", r"early $-$ late")):
            c = a[fam]["critical_value_maxt"]
            for tau, e in a[fam]["curve"].items():
                rows.append(" & ".join([slab, flab, tau, _n(e["coef"]),
                                        _ci(*e["ci95_pointwise"]), _ci(*e["band95_simultaneous"]),
                                        f"{e['p_unadjusted']:.3f}", f"{e['p_adjusted_maxt']:.3f}",
                                        f"{c:.2f}"]))  # fmt: skip
    return _tex("help_threshold_band.tex", "llccccccc",
                r"specification & coefficient & threshold (s) & estimate & pointwise 95\% & "
                r"simultaneous 95\% & $p$ & $p$ adjusted & critical value", rows,
                note="Points allowed per 100 possessions per 10 pp. Two-way (defending team, "
                "opponent) CGM covariance across all thresholds; simultaneous band and adjusted "
                "$p$ from the maximum $|t|$ over the threshold grid (multivariate normal). A "
                "two-way pigeonhole bootstrap gives wider intervals (help\\_threshold\\_band.json).")  # fmt: skip


def tab_help_robustness() -> str:
    th, ex = _load(A / "help_threshold.json"), _load(A / "help_extremes.json")
    p, b = _load(A / "team_game_panel.json"), _load(A / "help_threshold_band.json")
    if None in (th, ex, p, b):
        return "skip robustness table"
    rows = []

    def two(r):  # r = {"team_fe": {...}, "team_and_opponent_fe": {...}} at 1 s
        return [_cell(r[s]["single"]["early"]) for s, _ in SPECS] + [
            _cell(r[s]["joint"]["difference"]) for s, _ in SPECS]  # fmt: skip

    rows.append(" & ".join(["main (1 s, all screens)", *two(th["threshold_curve"]["1.0"])]))
    for k, lab in (("censoring_left_ge_3s", r"screens with $\geq$ 3 s left"),
                   ("censoring_left_ge_1s", r"screens with $\geq$ 1 s left"),
                   ("no_garbage_time", "without garbage time"),
                   ("no_garbage_left_ge_3s", r"without garbage time, $\geq$ 3 s left")):  # fmt: skip
        rows.append(" & ".join([lab, *two(th[k]["1.0"])]))
    bs = p["by_screen_possessions"]
    for k, lab in (("noscreen_all", "possessions without an on-ball screen"),
                   ("screen", "possessions with an on-ball screen")):  # fmt: skip
        rows.append(" & ".join([lab] + [_cell(bs[k][s], "ci95_twoway_team_opponent")
                                        for s, _ in SPECS] + ["", ""]))  # fmt: skip
    rows.append(" & ".join([r"team-demeaned slope, all (team bootstrap)",
                            f"{_n(ex['slope_all'])} {_ci(*ex['slope_all_ci95_team_bootstrap'])}",
                            "", "", ""]))  # fmt: skip
    rows.append(" & ".join([r"team-demeaned slope, without extreme eighths",
                            f"{_n(ex['slope_without_extreme_eighths'])} "
                            f"{_ci(*ex['slope_without_extreme_eighths_ci95_team_bootstrap'])}",
                            "", "", ""]))  # fmt: skip
    a = b["team_fe"]["analytic_cgm"]
    rows.append(" & ".join([r"selection-adjusted $p$ at 1 s (max-$|t|$ over 0.4--3 s)",
                            f"{a['single']['curve']['1.0']['p_adjusted_maxt']:.2f}",
                            f"{b['team_and_opponent_fe']['analytic_cgm']['single']['curve']['1.0']['p_adjusted_maxt']:.2f}",
                            f"{a['diff']['curve']['1.0']['p_adjusted_maxt']:.2f}",
                            f"{b['team_and_opponent_fe']['analytic_cgm']['diff']['curve']['1.0']['p_adjusted_maxt']:.2f}"]))  # fmt: skip
    return _tex("help_robustness.tex", "lcccc",
                r"check & early help, within team & early help, + opponent FE & early $-$ late, "
                r"within team & early $-$ late, + opponent FE", rows,
                note="Points allowed per 100 possessions per 10 pp; 95\\% two-way intervals "
                "unless stated. Garbage time: fourth-period margin $\\geq$ 25 with 12--9 min "
                f"left, $\\geq$ 20 with 9--6, $\\geq$ 10 with 6 or less. Within-team Spearman "
                f"correlation of demeaned early help and points: {_n(ex['spearman_within_team'], 3)} "
                f"($p$ = {ex['spearman_p']:.3f}).")  # fmt: skip


def tab_sharpness_area() -> str:
    s = _load(P3 / "v1.6_all_gpu_d128_lr1e-3_final_lookahead_sharpness.json")
    r = _load(P3 / "v1.6_all_rule_area_actual_coverage.json")
    if s is None or r is None:
        return "skip sharpness table"
    sh = s["sharpness"]
    la = sh["learned_area_sqft"]
    rows = [f"learned individual ghost, 80\\% region & {la['mean']:.0f} (median {la['median']:.0f}; "
            f"10--90\\%: {la['p10_p90'][0]:.0f}--{la['p10_p90'][1]:.0f}) & "
            f"{100 * sh['learned_coverage']:.1f}\\%",
            f"rule ghost, region with actual 80\\% coverage & {r['rule_area_at_actual_level_sqft']:.0f}"
            f" (radius {r['rule_radius_at_actual_level_ft']:.1f} ft) & 80.0\\%",
            f"rule ghost, nominal 80\\% region & {sh['rule_area_sqft']:.0f} "
            f"(radius {sh['rule_equivalent_radius_ft']:.1f} ft) & {100 * sh['rule_coverage']:.1f}\\%"]  # fmt: skip
    return _tex("sharpness_area.tex", "lcc", r"region & area (sq ft) & actual coverage", rows,
                note=f"{sh['n_possessions']:,} test possessions, {sh['n_defender_steps']:,} "
                "defender-steps. Learned area: highest-density region of the individual ghost's "
                "mixture at each step (mean over steps); rule ghost: isotropic Gaussian with "
                f"$\\sigma$ = {sh['rule_sigma_ft']:.2f} ft.")  # fmt: skip


def tab_departure_decomposition(sfx: str = "") -> str:
    """Table S15; sfx "" = all-phases specification, "_ophases" = offense phases (D-038)."""
    d = _load(A / f"departure_spread{sfx}.json")
    if d is None:
        return "skip departure decomposition"
    sp = d["spread"]
    rows = []
    for k, lab in (("departure", "departure (NLL)"), ("excess", r"excess (NLL $-$ entropy)"),
                   ("pit", "PIT version")):  # fmt: skip
        v = d["versions"][k]
        pr = v["predictive_rho_xfg_m3"]
        cells = [
            lab,
            f"{v['split_half_r_within_team']:.2f}",
            f"{v['share_unexplained_by_role']:.2f}",
        ]
        for dd in ("trait_parity0_outcome_parity1", "trait_parity1_outcome_parity0"):
            cells.append(f"{pr[dd]['rho']:.2f} {_ci(*pr[dd]['ci95'])}")
        cells.append("1" if k == "departure" else f"{v['rank_corr_with_departure_effects']:.2f}")
        rows.append(" & ".join(cells))
    return _tex(f"departure_decomposition{sfx}.tex", "lccccc",
                r"measure & split-half $r$ within team & share not explained by role & $\rho$ "
                r"with xFG allowed (odd $\to$ even) & (even $\to$ odd) & rank corr. of player "
                r"effects with departure", rows,
                note=f"League means per defender-step: map entropy {sp['defender_step']['entropy_mean']:.3f},"
                f" NLL {sp['defender_step']['nll_mean']:.3f}; step-level correlation of NLL and "
                f"entropy {sp['defender_step']['r']:.2f}. Mean entropy explains "
                f"{100 * sp['player_level']['r2_mean_departure_on_mean_entropy']:.0f}\\% of the "
                f"between-player variance of mean departure "
                f"({100 * sp['player_level']['r2_within_team']:.0f}\\% within team); "
                f"{sp['player_level']['n_players']} players.")  # fmt: skip


def tab_quick_check() -> str:
    q = _load(ROOT / "reports/phase2/quick_check_eval.json")
    if q is None:
        return "skip quick check"
    rows = []
    for key, lab in (("hmm_pool_weighted", "HMM (weighted)"),
                     ("min_residual_pool_weighted", "best per-frame rule (weighted)"),
                     ("franks_fixed_pool_weighted", "published Franks weights, per frame (weighted)"),
                     ("nearest_defender_pool_weighted", "nearest attacker (weighted)"),
                     ("hmm_steps_with_man", "HMM, moments with a named man (unweighted)"),
                     ("hmm_minus_best_baseline", r"HMM $-$ best per-frame rule")):  # fmt: skip
        cells = [lab]
        for a in ("A1", "A2"):
            m = q["by_annotator"][a]["matchups"][key]
            cells.append(f"{m['estimate']:.3f} {_ci(*m['ci95'], 3)}")
        rows.append(" & ".join(cells))
    ag = q["agreement"]["matchups"]
    rows.append(f"analysts agree (defender-moments) & \\multicolumn{{2}}{{c}}{{{100 * ag['agreement']:.0f}\\% "
                f"($\\kappa$ = {ag['kappa']:.2f}, n = {ag['n']})}}")  # fmt: skip
    t1 = _tex("quick_check_matchups.tex", "lcc", "matchup accuracy & analyst 1 & analyst 2", rows,
              note="40 possessions of test games, two random moments each; weighted by play-type "
                   "shares; 95\\% possession-bootstrap intervals.")  # fmt: skip
    rows = []
    c = q["consensus"]["events"]
    for k, lab in (("switch", "screen switch"), ("help_early", r"help, early ($\leq$ 1 s)"),
                   ("help_late", "help, late (1--3 s)"), ("help_corner", "help, strong-side corner"),
                   ("help_detected", "help, all detected"), ("decoy_help", "undetected: help decoys"),
                   ("decoy_switch", "undetected: switch decoys")):  # fmt: skip
        e = c[k]
        cells = [
            lab,
            f"{e['confirmed']}/{e['decided']} ({e['share_confirmed']:.2f}; "
            f"{e['wilson95'][0]:.2f}--{e['wilson95'][1]:.2f})",
        ]
        cells.append(
            f"{e['share_confirmed_lenient']:.2f}" if "share_confirmed_lenient" in e else ""
        )
        for a in ("A1", "A2"):
            ea = q["by_annotator"][a]["events"][k]
            cells.append(f"{ea['confirmed']}/{ea['decided']}")
        rows.append(" & ".join(cells))
    t2 = _tex("quick_check_events.tex", "lcccc",
              r"detected event & consensus confirmed (share; Wilson 95\%) & incl. ``already in a "
              r"help spot'' & analyst 1 & analyst 2", rows,
              note="90 clips of test games; consensus = agreed answers, joint review where the "
                   "analysts differed; can't-tell answers left out. Help = full help or a stunt.")  # fmt: skip
    return f"{t1}, {t2}"


def tab_xfg_open() -> str:
    x = _load(A / "xfg_open_calibration.json")
    if x is None:
        return "skip xFG open table"
    zl = {"rim": "rim", "paint": "paint (non-rim)", "mid": "mid-range", "corner3": "corner three",
          "above3": "above-the-break three"}  # fmt: skip
    rows = []
    for z, e in x["open_by_zone"].items():
        if e["n"] == 0:
            continue
        ci = _ci(e["obs_lo"], e["obs_hi"], 3) if e["n"] >= 100 else ""
        rows.append(f"{zl.get(z, z)}, open & {e['n']:,} & {e['pred']:.3f} & {e['obs']:.3f} {ci}")
    m = x["mid_not_open"]
    rows.append(f"mid-range, not open & {m['n']:,} & {m['pred']:.3f} & {m['obs']:.3f} "
                f"{_ci(m['obs_lo'], m['obs_hi'], 3)}")  # fmt: skip
    return _tex("xfg_open_calibration.tex", "lccc",
                r"shots (test games) & n & mean predicted xFG & observed (95\%)", rows,
                note=f"Open: nearest defender at the release $\\geq$ {x['open_ft']:.0f} ft "
                f"({100 * x['share_open']:.1f}\\% of {x['n_test']:,} test shots). Shooter-aware "
                "model (M3). Normal-approximation intervals, shown for n $\\geq$ 100.")  # fmt: skip


def tab_release_density_final() -> str:
    r = _load(P3 / "v1.6_all_release_density_baseline_gpu_d128_lr1e-3_final_test.json")
    if r is None:
        return "skip release density (final)"
    m = r["models"]
    ind, team = m["ind_snapshot"], m["team_snapshot"]
    few = m["team_shot_features"]
    rows = [f"individual & {ind['test_nll']['learned_ghost']:.3f} & {ind['test_nll']['mdn_snapshot']:.3f} "
            f"& --- & {ind['test_nll']['rule_ghost']:.3f} & "
            f"{_n(ind['test_nll']['learned_ghost'] - ind['test_nll']['mdn_snapshot'])} "
            f"{_ci(*ind['difference_learned_minus_mdn_ci95'])}",
            f"team & {team['test_nll']['learned_ghost']:.3f} & {team['test_nll']['mdn_snapshot']:.3f} "
            f"& {few['test_nll']['mdn_snapshot']:.3f} & {team['test_nll']['rule_ghost']:.3f} & "
            f"{_n(team['test_nll']['learned_ghost'] - team['test_nll']['mdn_snapshot'])} "
            f"{_ci(*team['difference_learned_minus_mdn_ci95'])}"]  # fmt: skip
    return _tex("release_density_final.tex", "lccccc",
                f"task ({r['n_test_shots']:,} test shots) & learned ghost (final model) & "
                r"single-moment network & few-features network & rule ghost & learned $-$ "
                r"single-moment (95\%)", rows,
                note="NLL at the release. All networks trained on the same training games. The "
                "difference is an overall gap between two models (no velocity input and "
                "release-only training for the single-moment network), not the value of history.")  # fmt: skip


def tab_matchup_temporal() -> str:
    """Stability of the matchup lanes on the test games and at the analysts' two moments."""
    r = _load(ROOT / "reports/phase2/matchup_temporal.json")
    if r is None:
        return "skip matchup temporal (run analysis_matchup_temporal.py)"
    a, b = r["A_stability_test_games"], r["B_two_moments"]
    labs = {"hmm_stable": "HMM, stable path (paper)", "hmm_raw": "HMM, before the 1 s hold",
            "franks_fixed": "published Franks HMM (fixed weights)",
            "rule_hold": "per-frame rule + 1 s hold", "min_residual": "per-frame rule",
            "nearest": "nearest attacker"}  # fmt: skip
    rows = []
    for k, lab in labs.items():
        la = a["lanes"][k]
        cells = [
            lab,
            f"{la['changes_per_defender_possession']:.2f}",
            f"{100 * la['share_defender_possessions_with_change']:.0f}\\%",
        ]
        for who in ("A1", "A2"):
            v = b[who]["lanes"][k]
            cells.append(f"{v['agree_changed']:.2f}")
            cells.append(f"{v['mean_lane_changes_when_unchanged']:.2f}")
        rows.append(" & ".join(cells))
    n1, n2 = b["A1"], b["A2"]
    return _tex("matchup_temporal.tex", "lcccccc",
                r"lane & changes per defender-possession & with any change & analyst 1: "
                r"``changed?'' agreement & analyst 1: changes when unchanged & analyst 2: "
                r"agreement & analyst 2: changes when unchanged", rows,
                note=f"Columns 2--3: {a['n_possessions']:,} half-court possessions of the test "
                f"games ({a['mean_steps'] / 5:.1f} s on average). Columns 4--7: defenders named "
                f"with a man at both quick-check moments ({n1['n_defender_pairs']} and "
                f"{n2['n_defender_pairs']}; {n1['mean_seconds_between_moments']:.1f} s apart; the "
                f"analysts saw a change for {n1['n_analyst_changed']} and "
                f"{n2['n_analyst_changed']}): share of defenders for which the lane's "
                "``changed or not'' matches the analyst's, and the mean number of lane changes "
                "between the moments when the analyst saw no change.")  # fmt: skip


def tab_help_misclassification() -> str:
    """The early-help coefficient under misclassification."""
    m = _load(A / "help_misclassification.json")
    if m is None:
        return "skip misclassification (run analysis_help_misclassification.py)"
    c = m["gamma0_correction"]
    rows = []
    for spec, slab in SPECS:
        s1, j = c[spec]["single_early"], c[spec]["joint"]
        rows.append(f"{slab} & {_n(s1['beta_R'])} & {_n(s1['beta_T'])} "
                    f"{_ci(*s1['ci95'])} & {_n(j['difference'])} {_ci(*j['difference_ci95'])} & "
                    f"{_n(s1['breakdown_gamma'])}")  # fmt: skip
    t1 = _tex("help_misclassification.tex", "lcccc",
              r"specification & measured early help (per 10 pp) & real early help, if false "
              r"detections are unrelated to points & early $-$ late, real help & false-detection "
              r"association that would reverse the sign", rows,
              note=f"Clip precision {m['clips']['confirmed']}/{m['clips']['n']} (early "
              f"{c['team_fe']['joint']['pi_early']:.2f}, late {c['team_fe']['joint']['pi_late']:.2f}"
              "). Intervals: two-way normal approximation of the measured coefficient combined "
              "with a bootstrap of the reviewed clips; the corrected estimate has the sign and the "
              "evidence of the measured one.")  # fmt: skip
    t = m["two_measure"]
    bt = t["bootstrap"]
    rows = [f"real help ($\\beta_T$) & {_n(t['beta_T_two_measure'])} {_ci(*bt['beta_T_ci95'])}",
            f"false detections ($\\gamma$) & {_n(t['gamma_two_measure'])} {_ci(*bt['gamma_ci95'])}",
            f"difference $\\beta_T - \\gamma$ & {_n(t['beta_T_minus_gamma'])} "
            f"{_ci(*bt['beta_T_minus_gamma_ci95'])}"]  # fmt: skip
    t2 = _tex("help_two_measure.tex", "lc", r"quantity (within team, per 10 pp) & estimate (95\%)",
              rows, note=f"Broad and strict detections (clip precision {m['clips']['pi']:.2f} and "
              f"{m['clips']['pi_strict']:.2f}, in sample); joint bootstrap of the "
              f"{m['clips']['n']} clips and the 30 defending teams. Model check: within-team "
              f"variance of the strict rate beyond the broad one {t['var_resid_within_pp2']:.1f} "
              f"pp$^2$, predicted {t['var_resid_predicted_pp2']:.1f}.")  # fmt: skip
    return f"{t1}, {t2}"


# ---------------------------------------------------------------- WCR p-values (Table 4, S23)
HELP_ROWS = (("early_alone", r"early help ($\leq$ 1 s), alone"),
             ("joint_early", "joint model: early help"),
             ("joint_late", "joint model: late help (1--3 s)"),
             ("early_minus_late", r"joint model: early $-$ late"))  # fmt: skip


def _wcr_source(stem: str):
    """The 9,999-draw file if present, else the 1,999-draw one."""
    for name in (f"{stem}_b9999.json", f"{stem}.json"):
        d = _load(A / name)
        if d is not None:
            return d, d["bootstrap"]["draws"]
    return None, 0


def _p(x: float) -> str:
    """Three decimals below 0.1, else two; half up (a WCR p is a multiple of 1 / (B + 1))."""
    q = Decimal("0.001") if x < 0.1 else Decimal("0.01")
    return str(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def _wcr_cell(c: dict) -> str:
    return (f"{_n(c['dyadic']['coef'])} {_ci(*c['dyadic']['ci95'])}; $p$ "
            f"{_p(c['wcr_p_defence_clusters'])} / {_p(c['wcr_p_opponent_clusters'])}")  # fmt: skip


def tab_help_panel_dyadic() -> str:
    """Table S23: raw help, dyadic intervals, WCR p (defending-team / opponent clusters) and the
    selection-adjusted p of the dyadic band (from panel_dyadic.json)."""
    w, B = _wcr_source("panel_dyadic")
    base = _load(A / "panel_dyadic.json")
    if w is None or base is None:
        return "skip Table S23 (run analysis_panel_dyadic.py)"
    rows = []
    for key, lab in HELP_ROWS:
        cells = []
        for spec, _ in SPECS:
            c = _wcr_cell(w["rows"][spec][key])
            fam = {"early_alone": "single", "early_minus_late": "diff"}.get(key)
            if fam:
                adj = base["rows"][spec]["band_dyadic"][fam]["curve"]["1.0"]["p_adjusted_maxt"]
                c += f"; adj.\\ $p$ {_p(adj)}"
            cells.append(c)
        rows.append(" & ".join([lab, *cells]))
    half = []
    for spec, _ in SPECS:
        d = w["rows"][spec]["early_minus_late"]["dyadic"]
        half.append(f"{_n(d['coef'] / 2)} {_ci(*[v / 2 for v in d['ci95']])}")
    rows.append(" & ".join(["early +5 pp and late $-$5 pp", *half]))
    return _tex("help_panel_dyadic.tex", "lcc",
                "quantity & team fixed effects & + opponent fixed effects", rows,
                note=f"{w['n_team_games']:,} team-games. Points allowed per 100 possessions per 10 "
                "percentage points of the rate per on-ball screen; dyadic-robust 95\\% intervals. "
                "$p$: wild cluster restricted bootstrap (Webb weights, two-way $t$) with clusters by "
                f"defending team / by opponent, {B:,} draws. Adjusted $p$: maximum $|t|$ over the "
                "threshold grid under the dyadic covariance (11 thresholds; 10 for the contrast). "
                "The last row is half the early $-$ late row.")  # fmt: skip


def tab_help_ghost_filtered() -> str:
    """Table 4: ghost-filtered against raw help on the same screens, dyadic intervals, WCR p."""
    w, B = _wcr_source("ghost_help_dyadic")
    r, Br = _wcr_source("panel_dyadic")  # raw columns as Table S23, so both print the same p
    g = _load(A / "ghost_help.json")
    if w is None or r is None or Br != B:
        return "skip Table 4 (run analysis_ghost_help_dyadic.py and analysis_panel_dyadic.py)"
    rows = []
    if g is not None:
        b = g["b_ghost_filtered"]
        sh = [b["panel"]["share_of_screens"], b["panel_raw_same_screens"]["share_of_screens"]]
        rows.append(" & ".join(["screens with early help", *[f"{100 * x:.1f}\\%" for x in sh],
                                "", ""]))  # fmt: skip
    for key, lab in HELP_ROWS:
        cells = []
        for spec, _ in SPECS:
            raw = r["rows"][spec][key]
            same = w["raw_same_screens"][spec][key]["dyadic"]["coef"]
            assert abs(raw["dyadic"]["coef"] - same) < 1e-9, "raw help differs from Table S23"
            cells += [_wcr_cell(w["ghost_filtered"][spec][key]), _wcr_cell(raw)]
        rows.append(" & ".join([lab, *cells]))
    return _tex("help_ghost_filtered.tex", "lcccc",
                "& filtered, within team & raw, within team & filtered, + opponent FE & raw, + "
                "opponent FE", rows,
                note=f"{w['ghost_filtered']['n_team_games']:,} team-games. Points allowed per 100 "
                "possessions per 10 percentage points of the rate per on-ball screen; dyadic-robust "
                "95\\% intervals. $p$: wild cluster restricted bootstrap (Webb weights, two-way $t$) "
                f"with clusters by defending team / by opponent, {B:,} draws.")  # fmt: skip


# ---------------------------------------------------------------- figures
def fig_threshold_band() -> str:
    """Figure 4: one panel per curve and specification. Points and bars: estimate
    and pointwise 95 % interval under the dyadic-robust variance; shading: the simultaneous 95 %
    dyadic band (max-|t| over thresholds); dashed outline: the conservative two-way pigeonhole
    bootstrap band. Falls back to the CGM band if panel_dyadic.json is missing."""
    b = _load(A / "help_threshold_band.json")
    dy = _load(A / "panel_dyadic.json")
    if b is None:
        return "skip threshold band figure"
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex="col", sharey="row")
    for c, (fam, title) in enumerate((("single", "early help alone"),
                                      ("diff", "early $-$ late, joint model"))):  # fmt: skip
        for r, (spec, lab) in enumerate(SPECS):
            ax = axs[r, c]
            if dy is not None:
                cur = dy["rows"][spec]["band_dyadic"][fam]["curve"]
                band_key, pt_key = "band95", "ci95_pointwise"
            else:
                cur = b[spec]["analytic_cgm"][fam]["curve"]
                band_key, pt_key = "band95_simultaneous", "ci95_pointwise"
            t = [float(k) for k in cur]
            e = list(cur.values())
            ax.fill_between(t, [v[band_key][0] for v in e], [v[band_key][1] for v in e],
                            color="#1f4e79", alpha=0.15, lw=0, label="simultaneous 95% band")  # fmt: skip
            pg = b[spec]["pigeonhole_bootstrap"][fam]["curve"]
            tp = [float(k) for k in pg]
            for side in (0, 1):
                ax.plot(tp, [v["band95_simultaneous"][side] for v in pg.values()], color="0.35",
                        lw=0.8, ls="--", label="conservative band (bootstrap)" if side == 0 else None)  # fmt: skip
            ax.errorbar(t, [v["coef"] for v in e],
                        yerr=[[v["coef"] - v[pt_key][0] for v in e], [v[pt_key][1] - v["coef"] for v in e]],
                        fmt="o-", color="#1f4e79", ms=3, lw=1, capsize=2, label="estimate, 95% interval")  # fmt: skip
            ax.axhline(0, color="0.5", lw=0.7)
            ax.axvline(1.0, color="0.5", lw=0.7, ls=":")
            ax.set_title(f"({'abcd'[2 * r + c]}) {title}, {lab}", fontsize=8, loc="left")
            if r == 1:
                ax.set_xlabel("threshold for early help (s)")
            if c == 0:
                ax.set_ylabel("points per 100 poss.\nper +10 pp")
    axs[0, 0].legend(frameon=False, fontsize=6, loc="lower right")
    var = "dyadic-robust" if dy is not None else "two-way"
    fig.text(0.01, -0.02, f"Bars: pointwise 95% intervals ({var}); shading: simultaneous 95% band "
             "(max-|t| over the thresholds); dashed: conservative pigeonhole-bootstrap band. The "
             "early $-$ late curves end at 2.4 s (no late help is left at 3 s). Dotted: 1 s.",
             fontsize=6, color="0.35", wrap=True)  # fmt: skip
    fig.tight_layout()
    fig.savefig(FIG / "help_threshold_band.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return "help_threshold_band.png"


def fig_extremes() -> str:
    ex = _load(A / "help_extremes.json")
    if ex is None:
        return "skip extremes figure"
    e = ex["eighth_means"]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.errorbar([v["dx_pp"] for v in e], [v["dy_pts"] for v in e],
                yerr=[1.96 * v["se_dy"] for v in e], fmt="-o", color="#1f4e79", ms=4, lw=1.2,
                capsize=2)  # fmt: skip
    xs = [e[0]["dx_pp"], e[-1]["dx_pp"]]
    ax.plot(xs, [ex["slope_all"] / 10 * v for v in xs], color="0.4", lw=0.8, ls="--")
    ax.axhline(0, color="0.5", lw=0.5)
    ax.axvline(0, color="0.5", lw=0.5)
    n = ex["n_per_eighth"]
    ax.text(0.03, 0.04, f"each point: {min(n)}–{max(n)} team-games (one eighth)\n"
            f"single games: SD {ex['sd_single_games_dy']:.0f} points", transform=ax.transAxes,
            fontsize=6.5, color="0.35")  # fmt: skip
    ax.set_xlabel("early help vs the team's own season mean (pp)")
    ax.set_ylabel("points allowed per 100 poss.\nvs the team's own season mean")
    fig.tight_layout()
    fig.savefig(FIG / "help_extremes.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return "help_extremes.png"


def fig_release_final() -> str:
    r = _load(P3 / "v1.6_all_release_density_baseline_gpu_d128_lr1e-3_final_test.json")
    if r is None:
        return "skip release figure (final)"
    m = r["models"]
    rows = [("individual task", [m["ind_snapshot"]["test_nll"]["learned_ghost"],
                                 m["ind_snapshot"]["test_nll"]["mdn_snapshot"], None,
                                 m["ind_snapshot"]["test_nll"]["rule_ghost"]]),
            ("team task", [m["team_snapshot"]["test_nll"]["learned_ghost"],
                           m["team_snapshot"]["test_nll"]["mdn_snapshot"],
                           m["team_shot_features"]["test_nll"]["mdn_snapshot"],
                           m["team_snapshot"]["test_nll"]["rule_ghost"]])]  # fmt: skip
    labs = ["learned ghost\n(final model)", "single-moment\nnetwork", "few shot\nfeatures",
            "rule ghost"]  # fmt: skip
    cols = ["#1f4e79", "#6b8fb3", "#a9bfd6", "0.55"]
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.1))
    for ax, (title, vals) in zip(axs, rows, strict=True):
        xs = [i for i, v in enumerate(vals) if v is not None]
        ax.scatter(xs, [vals[i] for i in xs], s=40, color=[cols[i] for i in xs], zorder=3)
        lo, hi = min(vals[i] for i in xs), max(vals[i] for i in xs)
        for i in xs:
            ax.text(i, vals[i] + 0.05 * (hi - lo), f"{vals[i]:.2f}", ha="center", fontsize=7)
        ax.set_xticks(range(4), labs, fontsize=7)
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.15 * (hi - lo))
        ax.set_title(title, fontsize=9)
    axs[0].set_ylabel("test NLL at the release")
    fig.suptitle(f"shot release, {r['n_test_shots']:,} test shots; all models trained on the "
                 "same games", fontsize=9)  # fmt: skip
    fig.savefig(FIG / "release_density_baseline_final.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return "release_density_baseline_final.png"


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    import journal_v2_items as J2

    for f in (tab_team_game_panel_twoway, tab_help_strict, tab_help_threshold_band,
              tab_help_robustness, tab_sharpness_area, tab_departure_decomposition,
              tab_quick_check, tab_xfg_open, tab_release_density_final, fig_threshold_band,
              tab_matchup_temporal, tab_help_misclassification, tab_help_panel_dyadic,
              tab_help_ghost_filtered, fig_extremes,
              fig_release_final):  # fmt: skip
        print(f.__name__, "->", f())
    print("tab_departure_decomposition_ophases ->", tab_departure_decomposition("_ophases"))
    for f in (J2.fig_calibration_sharpness, J2.fig_measure_guide_journal, J2.tab_measures_summary,
              J2.tab_team_panel_compact, J2.tab_review_queue_example):  # fmt: skip
        print(f.__name__, "->", f())


if __name__ == "__main__":
    main()
