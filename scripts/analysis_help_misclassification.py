"""Help-event misclassification and the within-team early-help coefficient (journal version; 2026-11-27).

Setting. For team-game g, the measured early-help rate R_g is the share of on-ball screens whose
first detected third-defender help starts within 1 s of contact. On video (quick check, test
games) about a quarter of detected help events were real help (full or stunt). Write
R = T + F (real and false detections, as shares of screens) and suppose, within a defence,

    points_g = team_t + beta_T * T_g + gamma * F_g + e_g .

The panel regression of points on R with team fixed effects (Table 9) then estimates

    beta_R = lambda * beta_T + (1 - lambda) * gamma,   lambda = Cov(T, R) / Var(R)   (within team),

lambda being the share of the game-to-game variation of the measured rate that is real help. If
the share of real events among a team's detections varies across its games only by chance
(binomial thinning, assumption A1), lambda equals the clip precision pi.

(1) Correction with gamma = 0 (false detections unrelated to points): beta_T = beta_R / lambda,
    per 10 pp of real early help. Same sign and same t as beta_R; larger in size.
(2) Sign breakdown: beta_T < 0 unless gamma < beta_R / (1 - lambda), i.e. unless the false
    detections on their own go with more fewer points than the measured rate does.
(3) Second measure: strict events (defender within 8 ft of the handler and >= 12 ft from his
    man; in-sample clip precision 5/7). Under A1 for both measures, with the strict filter keeping
    real detections with probability k_T and false ones with k_F (constant within team),
        S = a R + (k_T - k_F) u + v,   u = T - pi R (thinning noise), v = strict-filter noise,
    so Cov(points, S - a R) = (k_T - k_F) Var(u) (beta_T - gamma): games in which the strict rate
    is high for their broad rate are games in which more of the detected help was real. With
    a from the within-team slope of S on R, k_T - k_F = a (pi_S / pi - (1 - pi_S) / (1 - pi)) and
    Var(u) = pi (1 - pi) D / N^2 (D detected early-help screens, N screens; within-team, weighted),
    beta_T - gamma is identified, hence beta_T = beta_R + (1 - pi) (beta_T - gamma) and
    gamma = beta_R - pi (beta_T - gamma). The strict rate is not an instrument: it is built from
    the same events as R, so its errors are not independent of R's.

Uncertainty: joint bootstrap of the 48 reviewed help clips (pi and pi_S together) and of defence
teams (the panel), 2,000 draws; for (1) also beta_R from its two-way (CGM) normal approximation.
Joint early / late model for (1): early and late precisions 6/23 and 4/15 (stratified).

Output: reports/analysis/help_misclassification.json

Usage:
    uv run python scripts/analysis_help_misclassification.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_help_strict_sensitivity as HS  # noqa: E402
import analysis_help_threshold as HT  # noqa: E402
from ghost import data as D  # noqa: E402

OUT = Path("reports/analysis/help_misclassification.json")
B, SEED = 2000, 20261127
SCALE = 100 * 0.10  # per 10 pp, per 100 possessions


def clips(H: pl.DataFrame) -> pl.DataFrame:
    """The reviewed help clips: category, consensus yes / no, strict flag (can't-tell dropped)."""
    root = Path("data/annotations")
    al = json.loads((root / "quick" / "gdq_v1" / "allocation.json").read_text())["items"]
    ans = {c: json.loads((root / "raw" / f"{c}_gdq_v1_answers.json").read_text(
        encoding="utf-8"))["answers"] for c in ("A1", "A2", "ADJ")}  # fmt: skip
    rows = []
    for i, a in al.items():
        if a["task"] != "E" or a["category"] not in ("help_early", "help_late", "help_corner"):
            continue
        x, y = ans["A1"][i]["a"], ans["A2"][i]["a"]
        c = x if x == y else ans["ADJ"][i]["a"]
        if c == "cant":
            continue
        h = (H.filter((pl.col("game_id") == a["game_id"])
                      & (pl.col("possession_id") == a["possession_id"])
                      & (pl.col("def_id") == a["defs"][0]))
             .with_columns((pl.col("t_start_ms") - a["t_ms"]).abs().alias("d")).sort("d")
             .row(0, named=True))  # fmt: skip
        strict = h["min_dist_to_handler_ft"] <= 8.0 and h["max_dist_from_man_ft"] >= 12.0
        rows.append({"category": a["category"], "yes": c in ("full", "stunt"), "strict": strict})
    return pl.DataFrame(rows)


def panel(cfg: D.DataConfig) -> pl.DataFrame:
    """Per team-game: screens N, early broad D_R, early strict D_S, late broad, points, weight."""
    base = cfg.processed_dir / "all"
    S0 = HT.screens(cfg)
    H0 = pl.read_parquet(base / "events" / "help.parquet").filter(pl.col("definition") == "B")
    Sb = HS.first_help(S0, H0)
    Ss = HS.first_help(S0, H0.filter(HS.VARIANTS["strict"]))
    db = Sb["help_delay_s"].fill_null(99)
    ds = Ss.select(["screen_group", pl.col("help_delay_s").fill_null(99).alias("ds")])
    S = Sb.with_columns(db.alias("db")).join(ds, on="screen_group", how="left")
    G = S.group_by(["game_id", "defense_team_id"]).agg(
        pl.len().alias("N"),
        (pl.col("db") <= 1.0).sum().alias("D_R"),
        (pl.col("ds") <= 1.0).sum().alias("D_S"),
        ((pl.col("db") > 1.0) & (pl.col("db") <= 3.0)).sum().alias("D_L"),
    )
    pts = HT.points(cfg, drop_garbage=False)
    return (
        G.join(pts, on=["game_id", "defense_team_id"], how="inner")
        .with_columns(
            (pl.col("D_R") / pl.col("N")).alias("R"),
            (pl.col("D_S") / pl.col("N")).alias("S"),
            (pl.col("D_L") / pl.col("N")).alias("L"),
        )
        .sort(["game_id", "defense_team_id"])
    )


def demean(x: np.ndarray, w: np.ndarray, g: np.ndarray) -> np.ndarray:
    _, inv = np.unique(g, return_inverse=True)
    m = np.bincount(inv, w * x) / np.bincount(inv, w)
    return x - m[inv]


def moments(P: dict, pi: float, pi_s: float) -> dict:
    """Within-team weighted moments and the estimators (per 10 pp, per 100 possessions)."""
    w, g = P["w"], P["g"]
    y, R, S = (demean(P[k], w, g) for k in ("y", "R", "S"))
    W = w.sum()
    cov = lambda a, b: float((w * a * b).sum() / W)  # noqa: E731
    vR = cov(R, R)
    b_R = cov(y, R) / vR
    a = cov(S, R) / vR
    # thinning variance of u = T - pi R, within team (one-way demeaning factor)
    _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    var_u = float((w * pi * (1 - pi) * P["D_R"] / P["N"] ** 2 * (1 - 1 / cnt[inv])).sum() / W)
    k_diff = a * (pi_s / pi - (1 - pi_s) / (1 - pi))
    # model check (A1, A3): Var(S - aR) = (k_T - k_F)^2 Var(u) + Var(v), v = binomial noise of
    # the strict filter on the D_R detections (probability a)
    var_v = float((w * a * (1 - a) * P["D_R"] / P["N"] ** 2 * (1 - 1 / cnt[inv])).sum() / W)
    resid = S - a * R
    c_res = cov(y, resid)
    # beta_T - gamma; not identified when the two precisions coincide (k_T = k_F)
    diff = c_res / (k_diff * var_u) if abs(k_diff) > 1e-12 else float("nan")
    b_T = b_R + (1 - pi) * diff
    gam = b_R - pi * diff
    return {
        "beta_R": b_R * SCALE,
        "slope_S_on_R": a,
        "mean_ratio_S_to_R": float(P["S"].mean() / P["R"].mean()),
        "var_u_pp2": var_u * 1e4,
        "var_R_within_pp2": vR * 1e4,
        "var_resid_within_pp2": cov(resid, resid) * 1e4,
        "var_resid_predicted_pp2": (k_diff**2 * var_u + var_v) * 1e4,
        "k_T_minus_k_F": k_diff,
        "cov_points_resid": c_res,
        "beta_T_minus_gamma": diff * SCALE,
        "beta_T_two_measure": b_T * SCALE,
        "gamma_two_measure": gam * SCALE,
        "beta_T_if_gamma0": b_R / pi * SCALE,
        "gamma_breakdown": b_R / (1 - pi) * SCALE,
    }


def pi_sensitivity(corr: dict) -> dict:
    """Rescaling factor 1/pi, the gamma = 0 correction and the sign-breakdown gamma over pi
    (the two analysts alone gave 0.24 and 0.63)."""
    out = {}
    for pi in (0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.63, 0.65):
        row = {"rescale_factor": 1 / pi}
        for spec, c in corr.items():
            b = c["single_early"]["beta_R"]
            row[spec] = {"beta_T_if_gamma0": b / pi, "breakdown_gamma": b / (1 - pi)}
        out[f"{pi:.2f}"] = row
    return out


def fieller(th: dict, yes: np.ndarray, z: float = 1.96) -> dict:
    """Fieller interval for beta_T = beta_R / pi with beta_R ~ N(b, s^2) (two-way CGM) and
    pi ~ N(p, p(1-p)/n) (clip precision), independent."""
    out = {}
    p, n = float(yes.mean()), len(yes)
    vp = p * (1 - p) / n
    for spec in ("team_fe", "team_and_opponent_fe"):
        e = th["threshold_curve"]["1.0"][spec]["single"]["early"]
        b = e["coef"]
        s = (e["ci95_twoway"][1] - e["ci95_twoway"][0]) / (2 * 1.96)
        # (b - t p)^2 <= z^2 (s^2 + t^2 vp)  ->  A t^2 - 2 B t + C <= 0
        A, Bq, C = p**2 - z**2 * vp, b * p, b**2 - z**2 * s**2
        disc = Bq**2 - A * C
        if A > 0 and disc >= 0:
            r = sorted([(Bq - np.sqrt(disc)) / A, (Bq + np.sqrt(disc)) / A])
            kind = "bounded"
        elif disc >= 0:
            r = sorted([(Bq - np.sqrt(disc)) / A, (Bq + np.sqrt(disc)) / A])
            kind = "complement of an interval (unbounded)"
        else:
            r, kind = [-np.inf, np.inf], "whole line"
        out[spec] = {"estimate": b / p, "interval": [float(r[0]), float(r[1])], "kind": kind,
                     "includes_zero": bool(kind != "bounded" or r[0] <= 0 <= r[1])}  # fmt: skip
    return out


def q(a, lo=2.5, hi=97.5) -> list[float]:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, lo)), float(np.percentile(a, hi))]


def main() -> None:
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    H0 = pl.read_parquet(base / "events" / "help.parquet").filter(pl.col("definition") == "B")
    C = clips(H0)
    Pn = panel(cfg)
    P = {
        "y": Pn["pts_per_poss"].to_numpy(),
        "w": Pn["n_poss"].to_numpy().astype(float),
        "g": Pn["defense_team_id"].to_numpy(),
        "R": Pn["R"].to_numpy(),
        "S": Pn["S"].to_numpy(),
        "D_R": Pn["D_R"].to_numpy().astype(float),
        "N": Pn["N"].to_numpy().astype(float),
    }
    yes, strict = C["yes"].to_numpy(), C["strict"].to_numpy()
    cat = C["category"].to_numpy()
    pi, pi_s = float(yes.mean()), float(yes[strict].mean())
    est = moments(P, pi, pi_s)

    # (1) gamma = 0 correction with beta_R from Table 9 (two-way CGM), clip precision bootstrap
    th = json.loads(Path("reports/analysis/help_threshold.json").read_text())
    rng = np.random.default_rng(SEED)
    corr = {}
    for spec in ("team_fe", "team_and_opponent_fe"):
        s1 = th["threshold_curve"]["1.0"][spec]["single"]["early"]
        j1 = th["threshold_curve"]["1.0"][spec]["joint"]
        se1 = (s1["ci95_twoway"][1] - s1["ci95_twoway"][0]) / (2 * 1.96)
        bR = rng.normal(s1["coef"], se1, B)
        ix = rng.integers(0, len(yes), (B, len(yes)))
        pib = yes[ix].mean(axis=1)
        e_m, l_m = cat == "help_early", cat == "help_late"
        pe, pl_ = float(yes[e_m].mean()), float(yes[l_m].mean())
        ie = rng.integers(0, e_m.sum(), (B, e_m.sum()))
        il = rng.integers(0, l_m.sum(), (B, l_m.sum()))
        peb, plb = yes[e_m][ie].mean(axis=1), yes[l_m][il].mean(axis=1)
        sde = (j1["early"]["ci95_twoway"][1] - j1["early"]["ci95_twoway"][0]) / 3.92
        sdl = (j1["late"]["ci95_twoway"][1] - j1["late"]["ci95_twoway"][0]) / 3.92
        sdd = (j1["difference"]["ci95_twoway"][1] - j1["difference"]["ci95_twoway"][0]) / 3.92
        # early and late coefficients drawn with the covariance implied by the difference's SE
        rho = (sde**2 + sdl**2 - sdd**2) / (2 * sde * sdl)
        z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], B)
        be = j1["early"]["coef"] + sde * z[:, 0]
        bl = j1["late"]["coef"] + sdl * z[:, 1]
        ok = (peb > 0) & (plb > 0)
        be, bl, peb, plb = be[ok], bl[ok], peb[ok], plb[ok]
        corr[spec] = {
            "single_early": {
                "beta_R": s1["coef"],
                "pi": pi,
                "beta_T": s1["coef"] / pi,
                "ci95": q((bR / pib)[pib > 0]),
                "beta_T_pi_early_only": s1["coef"] / pe,
                "share_draws_negative": float(((bR / pib) < 0)[pib > 0].mean()),
                "breakdown_gamma": s1["coef"] / (1 - pi),
            },  # fmt: skip
            "joint": {
                "pi_early": pe,
                "pi_late": pl_,
                "beta_T_early": j1["early"]["coef"] / pe,
                "beta_T_late": j1["late"]["coef"] / pl_,
                "difference": j1["early"]["coef"] / pe - j1["late"]["coef"] / pl_,
                "difference_ci95": q(be / peb - bl / plb),
                "share_draws_negative": float(((be / peb - bl / plb) < 0).mean()),
                "draws_used": int(ok.sum()),
                "corr_early_late_implied": float(rho),
            },  # fmt: skip
        }

    # (3) two-measure estimator: joint bootstrap of clips and defence teams
    teams = np.unique(P["g"])
    tix = {t: np.flatnonzero(P["g"] == t) for t in teams}
    draws = []
    for _ in range(B):
        ci = rng.integers(0, len(yes), len(yes))
        y_, s_ = yes[ci], strict[ci]
        if s_.sum() == 0:
            continue
        pi_b, pis_b = float(y_.mean()), float(y_[s_].mean())
        if not (0 < pi_b < 1):
            continue
        pick = rng.choice(teams, teams.size, replace=True)
        rows = np.concatenate([tix[t] for t in pick])
        # duplicated teams must stay separate groups for the within-team demeaning
        gid = np.concatenate([np.full(tix[t].size, k) for k, t in enumerate(pick)])
        Pb = {k: v[rows] for k, v in P.items() if k != "g"} | {"g": gid}
        m = moments(Pb, pi_b, pis_b)
        draws.append([m["beta_R"], m["beta_T_minus_gamma"], m["beta_T_two_measure"],
                      m["gamma_two_measure"], pis_b - pi_b,
                      m["var_resid_within_pp2"], m["var_resid_predicted_pp2"]])  # fmt: skip
    d = np.array(draws)
    rep = {
        "units": "points allowed per 100 possessions per 10 pp (of the measured or the real rate)",
        "n_team_games": int(Pn.height),
        "clips": {
            "n": int(len(yes)),
            "confirmed": int(yes.sum()),
            "pi": pi,
            "n_strict": int(strict.sum()),
            "confirmed_strict": int(yes[strict].sum()),
            "pi_strict": pi_s,
            "by_category": {
                c: {"n": int((cat == c).sum()), "confirmed": int(yes[cat == c].sum())}
                for c in np.unique(cat)
            },
        },  # fmt: skip
        "rates": {
            "mean_R": float(Pn["R"].mean()),
            "mean_S": float(Pn["S"].mean()),
            "within_team_corr_R_S": float(
                np.corrcoef(demean(P["R"], P["w"], P["g"]), demean(P["S"], P["w"], P["g"]))[0, 1]
            ),
        },  # fmt: skip
        "gamma0_correction": corr,
        "two_measure": est
        | {
            "bootstrap": {
                "draws": int(len(d)),
                "beta_R_ci95_team_bootstrap": q(d[:, 0]),
                "beta_T_minus_gamma_ci95": q(d[:, 1]),
                "beta_T_ci95": q(d[:, 2]),
                "gamma_ci95": q(d[:, 3]),
                "share_beta_T_negative": float((d[:, 2] < 0)[np.isfinite(d[:, 2])].mean()),
                "draws_not_identified": int((~np.isfinite(d[:, 2])).sum()),
                "share_pi_s_le_pi": float((d[:, 4] <= 0).mean()),
                "unit": "48 clips and 30 defence teams, resampled jointly",
            },
        },
        # the thinning check with its uncertainty (same draws)
        "thinning_check_bootstrap": {
            "observed_pp2_ci95": q(d[:, 5]),
            "predicted_pp2_ci95": q(d[:, 6]),
            "ratio_observed_to_predicted": float(
                est["var_resid_within_pp2"] / est["var_resid_predicted_pp2"]
            ),
            "ratio_ci95": q(d[:, 5] / d[:, 6]),
        },  # fmt: skip
        "pi_sensitivity": pi_sensitivity(corr),
        "fieller": fieller(th, yes),
        "regression_calibration_note": (
            "Under A1 the regression-calibration estimate E[T | R] = pi R gives beta_R / pi, the "
            "rescaling above; the 48 clips validate events, not team-games, so they cannot "
            "estimate a game-level calibration beyond pi"
        ),
        "assumptions": [
            "A1: within a defence, the share of real events among detections varies across its "
            "games only by chance (binomial thinning), so lambda = clip precision",
            "A2: one association per unit of real help (beta_T) and one per unit of false "
            "detection (gamma), the same for broad and strict detections",
            "A3: the strict filter keeps real and false detections with fixed probabilities",
            "the clip precisions (test games) hold for all games; the strict thresholds were read "
            "off the same 48 clips (in-sample, optimistic pi_strict)",
            "as for Table 9: descriptive within-team associations, no causal claim",
        ],
        "bootstrap": {"draws": B, "seed": SEED},
    }
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("clips", "rates")}, indent=1))
    print(json.dumps(rep["gamma0_correction"], indent=1))
    print(json.dumps(rep["two_measure"], indent=1))


if __name__ == "__main__":
    main()
