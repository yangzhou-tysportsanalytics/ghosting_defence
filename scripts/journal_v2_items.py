"""Journal-version items (2026-11-27): main-text Figures 2-3, Tables 2-3,
and the review-queue example table of the Supplement. Called from make_journal_tables.py; reads
result files only (no names: defenders and men by home / away and listed position).

  fig_calibration_sharpness   paper/figures/ghost_calibration_sharpness.png   (Figure 2)
  fig_measure_guide_journal   paper/figures/measure_guide_journal.png         (Figure 3)
  tab_measures_summary        paper/tables/measures_summary.tex               (Table 2)
  tab_team_panel_compact      paper/tables/team_panel_compact.tex             (Table 3)
  tab_review_queue_example    paper/tables/review_queue_example.tex           (Supplement)
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "paper/tables", ROOT / "paper/figures"
A, P3 = ROOT / "reports/analysis", ROOT / "reports/phase3"
R4, R5 = ROOT / "reports/phase4/v1.6_all", ROOT / "reports/phase5/v1.6_all"
CF = "cf_gpu_d128_lr1e-3"
RUN = "v1.6_all_gpu_d128_lr1e-3_final"
DIRS = ("trait_parity0_outcome_parity1", "trait_parity1_outcome_parity0")
BLUE, GREY = "#1f4e79", "0.45"


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _n(x: float, d: int = 2, sign: bool = True) -> str:
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def _ci(lo: float, hi: float, d: int = 2) -> str:
    return f"({_n(lo, d, False)} to {_n(hi, d, False)})"


def _tex(name: str, cols: str, header: str, rows: list[str], note: str = "") -> str:
    body = "\n".join(r + r" \\" for r in rows)
    out = f"\\begin{{tabular}}{{{cols}}}\n\\hline\n{header} \\\\\n\\hline\n{body}\n\\hline\n\\end{{tabular}}\n"
    if note:
        out += f"\n{{\\footnotesize {note}}}\n"
    (TAB / name).write_text(out, encoding="utf-8")
    return name


# ------------------------------------------------------------------ the five measures
def measures() -> list[dict] | None:
    """One dict per measure, offense-phase specification (D-038): repeatability (within team,
    within position), independence with its player-bootstrap interval, prediction (pooled and
    within position, both directions, with 95 % intervals), team share. Rows: excess (primary),
    departure, PIT version, team-ghost departure, sag, deviation."""

    def one(key, lab, rel, pos, mm, pv, met):
        m = rel["metrics"][met]
        ind = mm["metrics"][f"{met}_within_team"]
        return {
            "key": key, "label": lab,
            "rep_team": m["split_half_r_player_within_team"], "n_team": m["n_players"],
            "rep_pos": pos[met]["split_half_r_within_position"], "n_pos": pos[met]["n_players"],
            "indep": ind["independence"]["position_height_guarded_threat"]["independence"],
            "indep_ci": ind.get("independence_ci95_player_bootstrap", {}).get(
                "position_height_guarded_threat"),
            "pred": pv["player_level"],
            "team_share": m["variance_shares_adjusted"]["share_team_of_systematic"],
        }  # fmt: skip

    out = []
    for sfx, lab, met, psfx in (("_excess", "excess (departure $-$ entropy)", "nll_ind", "_excess"),
                                ("", "departure (individual ghost)", "nll_ind", ""),
                                ("_pit", "PIT version", "nll_ind", "_pit"),
                                ("", "departure from the team ghost", "nll_team", "_team")):  # fmt: skip
        rel = _load(R4 / f"reliability_learned_{CF}{sfx}_ophases.json")
        pos = _load(R4 / f"reliability_within_position_learned_{CF}{sfx}_ophases.json")
        mm = _load(A / f"meta_metrics_learned_{CF}{sfx}_ophases.json")
        pv = _load(R5 / f"predictive_validity_ophases_learned_{CF}{psfx}.json")
        if None in (rel, pos, mm, pv):
            return None
        key = {"_excess": "excess", "_pit": "pit"}.get(
            sfx, "departure" if met == "nll_ind" else "team"
        )
        out.append(one(key, lab, rel, pos, mm, pv, met))
    rel_r = _load(R4 / "reliability_ophases.json")
    pos_r = _load(R4 / "reliability_within_position_ophases.json")
    mm_r = _load(A / "meta_metrics_ophases.json")
    for k, lab, f in (("sag_ft", "sag (rule ghost)", "predictive_validity_ophases.json"),
                      ("dev_ft", "deviation (rule ghost)", "predictive_validity_ophases_dev.json")):  # fmt: skip
        pv = _load(R5 / f)
        if None in (rel_r, pos_r, mm_r, pv):
            return None
        out.append(one(k, lab, rel_r, pos_r, mm_r, pv, k))
    return out


def fisher_ci(r: float, n: int) -> tuple[float, float]:
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)


def tab_measures_summary() -> str:
    ms = measures()
    if ms is None:
        return "skip measures summary (missing result files)"
    rows = []
    for m in ms:

        def r2(v: float) -> str:
            s = f"{v:.2f}"
            return "0.00" if s == "-0.00" else s

        pp = " / ".join(r2(m["pred"][d]["xfg_m3_cf"]["rho"]) for d in DIRS)
        pw = " / ".join(r2(m["pred"][d]["xfg_m3_cf__within_position"]["rho"]) for d in DIRS)
        rows.append(f"{m['label']} & {m['rep_team']:.2f} & {m['rep_pos']:.2f} & {m['indep']:.2f} & "
                    f"{pp.replace('-', '$-$')} & {pw.replace('-', '$-$')} & {m['team_share']:.2f}")  # fmt: skip
    n = (
        ms[0]["pred"][DIRS[0]]["xfg_m3_cf"]["n_players"],
        ms[0]["pred"][DIRS[1]]["xfg_m3_cf"]["n_players"],
    )
    return _tex("measures_summary.tex", "lcccccc",
                r"measure & repeatability, within team & repeatability, within position & "
                r"independence from role & prediction, pooled & prediction, within position & "
                r"team share (descriptive)", rows,
                note=f"Offense-phase specification. {ms[0]['n_team']} players with $\\geq$ 300 defensive possessions. "
                "Repeatability: split-half correlation of player means, odd vs even games, after "
                "removing team or listed-position means. Independence: share of signal variance "
                "not explained by listed position, height and the shooting threat of the men "
                "guarded, noise-corrected (Franks et al. 2016), within team. Prediction: Spearman "
                "correlation of the measure in one half of the games with the shooter-aware xFG "
                "allowed as primary defender in the other half (odd $\\to$ even / even $\\to$ odd; "
                f"{n[0]} and {n[1]} players). Team share: team means' share of the systematic "
                "variance, descriptive.")  # fmt: skip


def fig_measure_guide_journal() -> str:
    ms = measures()
    if ms is None:
        return "skip measure guide (missing result files)"
    labs = {"excess": "Excess", "departure": "Departure", "pit": "PIT version",
            "team": "Team-ghost\ndeparture", "sag_ft": "Sag", "dev_ft": "Deviation"}  # fmt: skip
    ny = len(ms)
    y = np.arange(ny)[::-1].astype(float)
    fig, axs = plt.subplots(1, 3, figsize=(5.4, 0.42 * ny + 0.9), sharey=True,
                            gridspec_kw={"wspace": 0.12})  # fmt: skip
    # (a) repeatability: within team (filled) and within position (open), Fisher-z intervals
    ax = axs[0]
    for yy, m in zip(y, ms, strict=True):
        for v, n, dy, mk, fc in ((m["rep_team"], m["n_team"], 0.13, "o", BLUE),
                                 (m["rep_pos"], m["n_pos"], -0.13, "o", "white")):  # fmt: skip
            lo, hi = fisher_ci(v, n)
            ax.errorbar(v, yy + dy, xerr=[[v - lo], [hi - v]], fmt=mk, ms=3.5, color=BLUE,
                        mfc=fc, lw=0.9, capsize=1.5)  # fmt: skip
    ax.set_xlim(0.8, 1.0)
    ax.set_xticks([0.8, 0.85, 0.9, 0.95])
    ax.set_title("Repeatable?\n(odd vs even games)", fontsize=7, loc="left")
    ax.text(0.81, y[-1] - 0.75, "● within team  ○ within position", fontsize=5.5, color="0.35")
    # (b) independence from role, player-bootstrap intervals
    ax = axs[1]
    for yy, m in zip(y, ms, strict=True):
        ax.barh(yy, 1, color="0.92", height=0.5)
        ax.barh(yy, m["indep"], color=BLUE if m["indep"] >= 0.7 else "0.6", height=0.5)
        if m.get("indep_ci"):
            lo, hi = m["indep_ci"]
            ax.errorbar(m["indep"], yy, xerr=[[m["indep"] - lo], [hi - m["indep"]]], fmt="none",
                        ecolor="0.15", lw=0.9, capsize=1.5)  # fmt: skip
        ax.text(0.03, yy, f"{m['indep']:.2f}", ha="left", va="center", fontsize=6.5,
                color="white", fontweight="bold")  # fmt: skip
    ax.set_xlim(0, 1.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75])
    ax.set_title("Share not explained by role\n(position, height, man)", fontsize=7, loc="left")
    # (c) prediction, both directions, bootstrap intervals
    ax = axs[2]
    for i, (yy, m) in enumerate(zip(y, ms, strict=True)):
        for d, dy, tag in zip(DIRS, (0.13, -0.13), ("odd→even", "even→odd"), strict=True):
            e = m["pred"][d]["xfg_m3_cf"]
            ax.errorbar(e["rho"], yy + dy, xerr=[[e["rho"] - e["ci95"][0]], [e["ci95"][1] - e["rho"]]],
                        fmt="o", color="0.25", ms=3, capsize=1.5, lw=0.9)  # fmt: skip
            if i == 0:
                ax.text(e["ci95"][1] + 0.015, yy + dy, tag, va="center", fontsize=5.5, color="0.35")
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlim(-0.15, 0.55)
    ax.set_title("Predicts xFG allowed in\nother games? (rank corr.)", fontsize=7, loc="left")
    for a in axs:
        a.set_ylim(y[-1] - 0.9, y[0] + 0.5)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(axis="x", labelsize=6.5, length=2)
        a.tick_params(axis="y", length=0)
    axs[0].set_yticks(y, [labs[m["key"]] for m in ms], fontsize=7)
    fig.savefig(FIG / "measure_guide_journal.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return "measure_guide_journal.png"


# ------------------------------------------------------------------ Figure 2
def fig_calibration_sharpness() -> str:
    """Figure 2. (a) actual minus nominal coverage of the individual ghost's
    highest-density regions, all test defender-steps and by situation, with game-bootstrap
    intervals; (b) its HPD PIT histogram on all test defender-steps (16 bins: the PIT takes the
    values k/128 of the Monte Carlo draws); (c) sharpness at equal coverage: the learned ghost, the
    matchup-free rule (one curve) and the conformal heteroscedastic rule."""
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    cbc = _load(P3 / f"{RUN}_calibration_by_context.json")
    cc = _load(P3 / f"{RUN}_conditional_calibration.json")
    sc = _load(P3 / f"{RUN}_sharpness_curve.json")
    if None in (cbc, cc, sc):
        return "skip calibration-sharpness figure"
    fig, (a, h, b) = plt.subplots(1, 3, figsize=(7.2, 2.7),
                                  gridspec_kw={"wspace": 0.42, "width_ratios": [1.1, 0.8, 1.1]})  # fmt: skip
    ctx = {"all": ("all steps", BLUE, "o", 0.0), "release": ("shot release", "#c0504d", "s", -0.006),
           "screen": ("around screens", "#4f9e4f", "^", 0.006), "early": ("early in possession", "0.45", "D", 0.012)}  # fmt: skip
    for key, (lab, col, mk, dx) in ctx.items():
        c = cbc["game_bootstrap"]["coverage"]["individual"][key]
        lv = sorted(k for k in c if k != "n_defender_steps")
        x = [float(k) + dx for k in lv]
        y = [100 * (c[k]["coverage"] - float(k)) for k in lv]
        err = [[100 * (c[k]["coverage"] - c[k]["ci95"][0]) for k in lv],
               [100 * (c[k]["ci95"][1] - c[k]["coverage"]) for k in lv]]  # fmt: skip
        a.errorbar(x, y, yerr=err, fmt=mk + ("-" if key == "all" else ""), color=col, ms=3.2,
                   lw=1 if key == "all" else 0.8, capsize=1.5, label=lab)  # fmt: skip
    a.axhline(0, color="0.5", lw=0.7)
    a.set_ylim(-2.5, 2.5)
    a.set_xticks([0.5, 0.8, 0.9, 0.95], ["50", "80", "90", "95"])
    a.set_xlim(0.45, 1.0)
    a.set_xlabel("nominal level (%)")
    a.set_ylabel("actual $-$ nominal coverage (points)")
    a.legend(frameon=False, fontsize=5.8, loc="lower left")
    a.set_title("(a) Coverage error", fontsize=8.5, loc="left")
    # (b) PIT
    p = np.asarray(cc["pit_hist_16"]) * len(cc["pit_hist_16"])
    edges = np.linspace(0, 1, p.size + 1)
    h.bar(edges[:-1], p, width=1 / p.size, align="edge", color=BLUE, alpha=0.85, lw=0)
    h.axhline(1, color="0.3", ls=":", lw=0.8)
    h.set_ylim(0, 1.4)
    h.set_xlim(0, 1)
    h.set_xlabel("HPD PIT")
    h.set_ylabel("relative density (uniform = 1)")
    h.set_title("(b) PIT, all steps", fontsize=8.5, loc="left")
    # (c) sharpness at equal coverage
    ext = sc["extended"]["levels"]
    lv = sc["levels"]
    cl = [v["learned_coverage"] for v in lv.values()]
    al = [v["learned_area_mean_sqft"] for v in lv.values()]
    pts = sorted([(v["rule_nominal_area_sqft"], v["rule_nominal_coverage"]) for v in lv.values()]
                 + [(v["rule_area_at_learned_coverage_sqft"], v["learned_coverage"]) for v in lv.values()])  # fmt: skip
    b.plot(al, cl, "o-", color=BLUE, ms=3.2, lw=1.2, label="learned ghost")
    b.plot([q[0] for q in pts], [q[1] for q in pts], "s-", color=GREY, ms=2.6, lw=1.1,
           label="matchup-free rule")  # fmt: skip
    hx = [v["hetero_area_mean_sqft"] for v in ext.values()]
    hy = [v["hetero_coverage"] for v in ext.values()]
    b.plot(hx, hy, "^--", color="#8064a2", ms=2.8, lw=0.9, label="heteroscedastic (conformal)")
    a80, c80 = lv["0.80"]["learned_area_mean_sqft"], lv["0.80"]["learned_coverage"]
    r80 = lv["0.80"]["rule_area_at_learned_coverage_sqft"]
    b.plot([a80, r80], [c80, c80], color="0.4", lw=0.7, ls=":")
    b.text(290, 0.70, f"{a80:.0f} vs {r80:.0f} sq ft\nat {100 * c80:.1f}%", fontsize=5.8,
           color="0.25", va="top")  # fmt: skip
    b.set_xscale("log")
    ticks = [25, 50, 100, 200, 400, 800]
    b.xaxis.set_major_locator(FixedLocator(ticks))
    b.xaxis.set_minor_locator(NullLocator())
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xticklabels([str(t) for t in ticks])
    b.set_xlim(20, 1400)
    b.set_ylim(0.45, 1.0)
    b.set_xlabel("mean area (sq ft, log scale)")
    b.set_ylabel("actual coverage")
    b.legend(frameon=False, fontsize=5.6, loc="lower right", handlelength=1.6)
    b.set_title("(c) Sharpness at equal coverage", fontsize=8.5, loc="left")
    for ax in (a, h, b):
        ax.tick_params(labelsize=6.5)
        ax.xaxis.label.set_size(7)
        ax.yaxis.label.set_size(7)
    fig.savefig(FIG / "ghost_calibration_sharpness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return "ghost_calibration_sharpness.png"


# ------------------------------------------------------------------ Table 3
def tab_team_panel_compact() -> str:
    th, b = _load(A / "help_threshold.json"), _load(A / "help_threshold_band.json")
    m = _load(A / "help_misclassification.json")
    if None in (th, b, m):
        return "skip compact team panel"
    specs = ("team_fe", "team_and_opponent_fe")

    def cell(e, key="ci95_twoway"):
        return f"{_n(e['coef'])} {_ci(*e[key])}"

    rows = []
    r = []
    for s in specs:
        e = th["threshold_curve"]["1.0"][s]["single"]["early"]
        pa = b[s]["analytic_cgm"]["single"]["curve"]["1.0"]["p_adjusted_maxt"]
        r.append(f"{cell(e)}; adj.\\ $p$ {pa:.2f}")
    rows.append(r"early help ($\leq$ 1 s), alone & " + " & ".join(r))
    for key, lab in (("early", "joint model: early help"),
                     ("late", "joint model: late help (1--3 s)")):  # fmt: skip
        rows.append(f"{lab} & " + " & ".join(cell(th["threshold_curve"]["1.0"][s]["joint"][key])
                                             for s in specs))  # fmt: skip
    r = []
    for s in specs:
        e = th["threshold_curve"]["1.0"][s]["joint"]["difference"]
        pa = b[s]["analytic_cgm"]["diff"]["curve"]["1.0"]["p_adjusted_maxt"]
        r.append(
            f"{cell(e)}; adj.\\ $p$ {pa:.2f}" if pa >= 0.1 else f"{cell(e)}; adj.\\ $p$ {pa:.3f}"
        )
    rows.append(r"joint model: early $-$ late & " + " & ".join(r))
    half = []
    for s in specs:
        d = th["threshold_curve"]["1.0"][s]["joint"]["difference"]
        half.append(f"{_n(d['coef'] / 2)} {_ci(*(v / 2 for v in d['ci95_twoway']))}")
    rows.append(r"early +5 pp and late $-$5 pp & " + " & ".join(half))
    g = m["gamma0_correction"]
    rows.append("real early help if false detections are unrelated to points & " + " & ".join(
        f"{_n(g[s]['single_early']['beta_T'], 1)} {_ci(*g[s]['single_early']['ci95'], 1)}"
        for s in specs))  # fmt: skip
    return _tex("team_panel_compact.tex", "lcc",
                r"quantity & team fixed effects & + opponent fixed effects", rows,
                note="1,262 team-games. Points allowed per 100 possessions per 10 percentage "
                "points of the rate per on-ball screen; 95\\% intervals clustered by defending "
                "team and opponent. Adjusted $p$: maximum $|t|$ over 11 thresholds from 0.4 to "
                "3 s. Last row: rescaled by the clip precision 0.25, intervals from a bootstrap of "
                "the reviewed clips; it rescales the estimate without adding evidence.")  # fmt: skip


# ------------------------------------------------------------------ review-queue example
def _outcome(desc: str, pts: int) -> str:
    """Shot or other ending, without names: e.g. 'made 26-ft three', 'missed 17-ft jumper'."""
    d = desc or ""
    m = re.search(r"(\d+)'\s+(3PT\s+)?([A-Za-z ]*?)(?:\s+Shot|\s*\(|$)", d)
    if m:
        kind = "three" if m.group(2) else (m.group(3).strip().lower() or "shot")
        kind = {
            "jump": "jumper",
            "pullup jump": "pull-up jumper",
            "step back jump": "step-back jumper",
        }.get(kind, kind)
        return f"{'missed' if d.upper().startswith('MISS') else 'made'} {m.group(1)}-ft {kind}"
    for k, lab in (("Layup", "layup"), ("Dunk", "dunk"), ("Hook", "hook shot")):
        if k.lower() in d.lower():
            return f"{'missed' if d.upper().startswith('MISS') else 'made'} {lab}"
    for k, lab in (("Turnover", "turnover"), ("Foul", "foul"), ("Violation", "violation")):
        if k.lower() in d.lower():
            return lab
    return "other"


def tab_review_queue_example() -> str:
    import polars as pl

    p = ROOT / "reports/ssac27/clip_list_0021500569.csv"
    if not p.exists():
        return "skip review queue example"
    d = pl.read_csv(p)
    home = "IND"  # game 0021500569: Indiana (home) vs Phoenix, 2016-01-12

    def who(team, pos):
        return f"{'home' if team == home else 'away'} {(pos or '').lower()}".strip()

    d = d.with_columns((pl.col("period") * 10000 - pl.col("clock_s")).alias("_order")).sort(
        "_order"
    )
    rows = []
    for r in d.iter_rows(named=True):
        xfg = f"{r['xfg_real']:.2f}" if r["xfg_real"] is not None else "---"
        rows.append(" & ".join([
            f"Q{r['period']} {r['game_clock']}", who(r["defender_team"], r["defender_position"]),
            who(r["man_team"], r["man_position"]), f"{r['duration_s']:.1f}",
            f"{r['peak_nll_ind']:.1f}", _outcome(r["terminal_desc"], r["points"]),
            str(r["points"]), xfg,
        ]))  # fmt: skip
    return _tex("review_queue_example.tex", "lllcclcc",
                r"period, clock & defender & man before & seconds & peak NLL & outcome & points "
                r"& xFG", rows,
                note="One test game (2016-01-12). Sustained departures: individual-ghost NLL "
                "above its league 80th percentile for at least 1 s, the first of each cascade; of "
                f"those with an inferred matchup, the {d.height} with the highest xFG, in game "
                "order. Players by home / away and listed position. Not a ranking of defenders.")  # fmt: skip
