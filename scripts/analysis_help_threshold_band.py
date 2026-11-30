"""Selective inference for the early-help threshold (journal version; 2026-11-27).

The 1 s threshold of early help was chosen after the first results. Over the grid of thresholds
tau = 0.4 ... 3.0 s of analysis_help_threshold.py this script gives

  * a simultaneous 95 % band for the threshold curve, by the max-|t| over thresholds, and
  * the selection-adjusted p-value at 1 s: P(max_tau |t*_tau| >= |t_obs(1 s)|),

for two curves and both fixed-effect specifications:
  single   the within-team coefficient of the early-help share (help within tau s of contact)
  diff     early - late in the joint model (late = help in (tau, 3] s); tau < 3 only.

Main version (analytic, consistent with the two-way intervals in the paper): the joint
Cameron-Gelbach-Miller two-way covariance of the coefficients at all thresholds (defence team,
opponent, minus their intersection; same small-sample factors as twoway_se), computed from the
stacked influence functions; the max-|t| critical value comes from 200,000 draws of the
multivariate normal with that correlation (a non-positive-definite matrix is clipped at its
eigenvalues).

Check (resampling): a two-way pigeonhole bootstrap (Owen 2007). Each draw resamples the 30 defence teams
and, independently, the 30 opponents with replacement; a team-game gets the weight
n_poss * (times its defence team drawn) * (times its opponent drawn), and the model is refitted
with its fixed effects. Every threshold is refitted on the same draw, so the dependence between
thresholds is kept. t*_tau = (b*_tau - b_tau) / se_tau with se_tau the bootstrap SD. The
pigeonhole variance is about V_defence + V_opponent: with about one game per team pair the
game-level noise enters both terms, so it counts that noise twice and is conservative (wider
than the CGM variance, which subtracts the team-by-opponent term).

Output: reports/analysis/help_threshold_band.json

Usage:
    uv run python scripts/analysis_help_threshold_band.py [--draws 1999] [--seed 20261127]
"""

from __future__ import annotations

import argparse
import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_help_threshold as AH  # noqa: E402
import analysis_team_game_panel as TG  # noqa: E402
from ghost import data as D  # noqa: E402

OUT = Path("reports/analysis/help_threshold_band.json")


def _p_norm(t: float) -> float:
    return float(2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2)))))


def designs(S: pl.DataFrame, pts: pl.DataFrame, fe: tuple[str, ...]) -> tuple[dict, dict]:
    """Design matrices per threshold; all thresholds share the same team-game rows."""
    single, diff, keys = {}, {}, None
    for tau in AH.TAUS:
        Pn = (
            AH.rates(S, tau)
            .join(pts, on=["game_id", "defense_team_id"], how="inner")
            .sort(["game_id", "defense_team_id"])
        )
        k = Pn.select(["game_id", "defense_team_id"])
        if keys is None:
            keys, base = k, Pn
        assert k.equals(keys)
        single[tau] = TG.design(Pn, "early", fe)
        if tau < AH.HELP_WINDOW_S:
            # coefficient on early when the regressors are early and early + late = early - late
            diff[tau] = TG.design_multi(Pn, ["early", "total"], fe)
    return {"single": single, "diff": diff}, {
        "y": base["pts_per_poss"].to_numpy(),
        "w": base["n_poss"].to_numpy().astype(float),
        "gd": base["defense_team_id"].to_numpy(),
        "go": base["offense_team_id"].to_numpy(),
    }


def coef1(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    beta, _ = TG.wls(X, y, w)
    return float(beta[1])


def _infl(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray]:
    """Coefficient on column 1 and its per-observation influence (inv @ x_i w_i e_i)[1]."""
    beta, inv = TG.wls(X, y, w)
    e = y - X @ beta
    return float(beta[1]), (X * (w * e)[:, None]) @ inv[1]


def analytic(fam: dict, d: dict, rng: np.random.Generator, n_mc: int = 200_000) -> dict:
    """Joint two-way CGM covariance across thresholds and the max-|t| critical value."""
    y, w, gd, go = d["y"], d["w"], d["gd"], d["go"]
    g12 = np.array([f"{a}|{b}" for a, b in zip(gd, go, strict=True)])
    keys = list(fam)
    b, Psi = zip(*(_infl(fam[k], y, w) for k in keys), strict=True)
    b, Psi = np.array(b), np.column_stack(Psi)
    n, kcol = y.size, fam[keys[0]].shape[1]
    V = np.zeros((len(keys), len(keys)))
    parts = {}
    for sign, g, name in ((1, gd, "defence"), (1, go, "opponent"), (-1, g12, "pair")):
        u, inv = np.unique(g, return_inverse=True)
        Sg = np.zeros((u.size, len(keys)))
        np.add.at(Sg, inv, Psi)
        Vg = Sg.T @ Sg * (u.size / (u.size - 1)) * ((n - 1) / (n - kcol))
        parts[name] = Vg
        V += sign * Vg
    ev, U = np.linalg.eigh(V)
    clipped = int((ev <= 0).sum())
    V = (U * np.clip(ev, 1e-12 * ev.max(), None)) @ U.T
    se = np.sqrt(np.diag(V))
    R = V / np.outer(se, se)
    Z = rng.multivariate_normal(np.zeros(len(keys)), R, size=n_mc, method="cholesky")
    mx = np.abs(Z).max(axis=1)
    c = float(np.quantile(mx, 0.95))
    s = AH.SCALE
    out = {}
    for j, k in enumerate(keys):
        t = b[j] / se[j]
        out[k] = {
            "coef": float(b[j] * s),
            "se_cgm_twoway": float(se[j] * s),
            "se_defence_plus_opponent": float(
                np.sqrt(parts["defence"][j, j] + parts["opponent"][j, j]) * s
            ),  # fmt: skip
            "ci95_pointwise": [float((b[j] - 1.96 * se[j]) * s), float((b[j] + 1.96 * se[j]) * s)],
            "band95_simultaneous": [float((b[j] - c * se[j]) * s), float((b[j] + c * se[j]) * s)],
            "t": float(t),
            "p_unadjusted": _p_norm(t),
            "p_adjusted_maxt": float((mx >= abs(t)).mean()),
            "band_excludes_zero": bool(abs(t) > c),
        }
    return {"critical_value_maxt": c, "eigenvalues_clipped": clipped,
            "min_corr_between_thresholds": float(R.min()), "curve": out}  # fmt: skip


def run(fam: dict, d: dict, B: int, rng: np.random.Generator) -> dict:
    y, w, gd, go = d["y"], d["w"], d["gd"], d["go"]
    teams_d, id_d = np.unique(gd, return_inverse=True)
    teams_o, id_o = np.unique(go, return_inverse=True)
    taus = sorted(fam)
    b_hat = np.array([coef1(fam[t], y, w) for t in taus])
    cgm = []
    for t in taus:
        X = fam[t]
        beta, inv = TG.wls(X, y, w)
        cgm.append(TG.twoway_se(X, y, w, beta, inv, gd, go))
    draws = np.empty((B, len(taus)))
    for b in range(B):
        md = rng.multinomial(teams_d.size, np.full(teams_d.size, 1 / teams_d.size))
        mo = rng.multinomial(teams_o.size, np.full(teams_o.size, 1 / teams_o.size))
        wb = w * md[id_d] * mo[id_o]
        draws[b] = [coef1(fam[t], y, wb) for t in taus]
    se = draws.std(axis=0, ddof=1)
    tstar = (draws - b_hat) / se
    mx = np.abs(tstar).max(axis=1)
    c = float(np.quantile(mx, 0.95))
    s = AH.SCALE
    curve = {}
    for j, t in enumerate(taus):
        tobs = b_hat[j] / se[j]
        curve[f"{t:.1f}"] = {
            "coef": float(b_hat[j] * s),
            "se_boot": float(se[j] * s),
            "ci95_pointwise_boot": [
                float((b_hat[j] - 1.96 * se[j]) * s),
                float((b_hat[j] + 1.96 * se[j]) * s),
            ],  # fmt: skip
            "ci95_pointwise_cgm_twoway": [
                float((b_hat[j] - 1.96 * cgm[j]) * s),
                float((b_hat[j] + 1.96 * cgm[j]) * s),
            ],  # fmt: skip
            "band95_simultaneous": [
                float((b_hat[j] - c * se[j]) * s),
                float((b_hat[j] + c * se[j]) * s),
            ],  # fmt: skip
            "t": float(tobs),
            "p_unadjusted_boot_se": _p_norm(tobs),
            "p_adjusted_maxt": float((1 + (mx >= abs(tobs)).sum()) / (B + 1)),
            "band_excludes_zero": bool(abs(tobs) > c),
        }
    return {"critical_value_maxt": c, "critical_value_pointwise": 1.96, "curve": curve,
            "_tstar": tstar}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1999)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()
    cfg = D.DataConfig.load(game_set="all")
    S = AH.screens(cfg)
    pts = AH.points(cfg, drop_garbage=False)
    rep: dict = {
        "units": "points per 100 possessions per 10 percentage points of the rate",
        "taus": AH.TAUS,
        "draws": args.draws,
        "seed": args.seed,
        "resampling": "two-way pigeonhole bootstrap (defence teams x opponents), refit with FE",
        "studentisation": "bootstrap SD per threshold",
    }
    for name, fe in AH.FE.items():
        fams, d = designs(S, pts, fe)
        rep["n_team_games"] = int(d["y"].size)
        rng = np.random.default_rng([args.seed, len(fe)])
        res = {k: run(v, d, args.draws, rng) for k, v in fams.items()}
        arng = np.random.default_rng([args.seed, len(fe), 11])
        ana = {k: analytic({f"{t:.1f}": X for t, X in v.items()}, d, arng)
               for k, v in fams.items()}  # fmt: skip
        ana["both_curves"] = analytic(
            {f"single_{t:.1f}": X for t, X in fams["single"].items()}
            | {f"diff_{t:.1f}": X for t, X in fams["diff"].items()}, d, arng)  # fmt: skip
        # both curves together (selection over threshold and over single vs difference); the
        # two curves are fitted on separate draws, so combine through a joint rerun
        rng = np.random.default_rng([args.seed, len(fe), 7])
        joint = {f"single_{t}": v for t, v in fams["single"].items()} | {
            f"diff_{t}": v for t, v in fams["diff"].items()}  # fmt: skip
        both = _run_named(joint, d, args.draws, rng)
        for k in res:
            res[k].pop("_tstar")
        res["both_curves"] = both
        rep[name] = {"analytic_cgm": ana, "pigeonhole_bootstrap": res}
    OUT.write_text(json.dumps(rep, indent=1))
    for name in AH.FE:
        for k in ("single", "diff"):
            r = rep[name]["analytic_cgm"][k]
            one = r["curve"]["1.0"]
            excl = [t for t, v in r["curve"].items() if v["band_excludes_zero"]]
            print(f"CGM  {name:22s} {k:6s} c={r['critical_value_maxt']:.2f}  1 s: "
                  f"{one['coef']:+.2f} ptw {one['ci95_pointwise'][0]:+.2f} to "
                  f"{one['ci95_pointwise'][1]:+.2f} band {one['band95_simultaneous'][0]:+.2f} to "
                  f"{one['band95_simultaneous'][1]:+.2f}  p_unadj {one['p_unadjusted']:.3f}"
                  f"  p_adj {one['p_adjusted_maxt']:.3f}  band excl. 0 at {excl}  "
                  f"clipped {r['eigenvalues_clipped']}")  # fmt: skip
        bb = rep[name]["analytic_cgm"]["both_curves"]
        print(
            f"CGM  {name:22s} both   c={bb['critical_value_maxt']:.2f}  p_adj single 1 s "
            f"{bb['curve']['single_1.0']['p_adjusted_maxt']:.3f}, diff 1 s "
            f"{bb['curve']['diff_1.0']['p_adjusted_maxt']:.3f}"
        )
    for name in AH.FE:
        for k in ("single", "diff"):
            r = rep[name]["pigeonhole_bootstrap"][k]
            one = r["curve"]["1.0"]
            excl = [t for t, v in r["curve"].items() if v["band_excludes_zero"]]
            print(f"BOOT {name:22s} {k:6s} c={r['critical_value_maxt']:.2f}  1 s: "
                  f"{one['coef']:+.2f} band {one['band95_simultaneous'][0]:+.2f} to "
                  f"{one['band95_simultaneous'][1]:+.2f}  p_unadj {one['p_unadjusted_boot_se']:.3f}"
                  f"  p_adj {one['p_adjusted_maxt']:.3f}  band excl. 0 at {excl}")  # fmt: skip
        b = rep[name]["pigeonhole_bootstrap"]["both_curves"]
        print(
            f"BOOT {name:22s} both   c={b['critical_value_maxt']:.2f}  p_adj single 1 s "
            f"{b['p_adjusted']['single_1.0']:.3f}, diff 1 s {b['p_adjusted']['diff_1.0']:.3f}"
        )


def _run_named(fam: dict, d: dict, B: int, rng: np.random.Generator) -> dict:
    """max-|t| over a named family of designs (keys need not be thresholds)."""
    y, w, gd, go = d["y"], d["w"], d["gd"], d["go"]
    _, id_d = np.unique(gd, return_inverse=True)
    _, id_o = np.unique(go, return_inverse=True)
    nd, no = id_d.max() + 1, id_o.max() + 1
    keys = list(fam)
    b_hat = np.array([coef1(fam[k], y, w) for k in keys])
    draws = np.empty((B, len(keys)))
    for b in range(B):
        wb = w * rng.multinomial(nd, np.full(nd, 1 / nd))[id_d] * rng.multinomial(
            no, np.full(no, 1 / no))[id_o]  # fmt: skip
        draws[b] = [coef1(fam[k], y, wb) for k in keys]
    se = draws.std(axis=0, ddof=1)
    mx = np.abs((draws - b_hat) / se).max(axis=1)
    c = float(np.quantile(mx, 0.95))
    return {
        "family": "single and diff curves over all thresholds",
        "critical_value_maxt": c,
        "p_adjusted": {
            k: float((1 + (mx >= abs(b_hat[j] / se[j])).sum()) / (B + 1))
            for j, k in enumerate(keys)
        },  # fmt: skip
    }


if __name__ == "__main__":
    main()
