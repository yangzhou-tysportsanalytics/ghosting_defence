"""Team-game panel: dependence, covariates and noise (journal version; 2026-11-27).

Model (Table 3), for team-game i = (game g, defence d, opponent o):
    y_i = alpha_d [+ delta_o] + beta' x_i + e_i,   weights w_i = possessions of d in g,
y_i = points allowed per possession (x 100 in the tables), x_i = the early-help rate (single
model) or the early and late rates (joint model; early - late = the coefficient on early when the
regressors are early and early + late). Weighted least squares with defence fixed effects
(alpha_d), optionally opponent fixed effects (delta_o).

(1) Variance under dyadic dependence (Aronow, Samii and Assenova 2015): rows that share a team in
    either role are dependent; meat = sum_t S_t S_t' - sum_{unordered pairs} S_p S_p' (S_t = sum of
    scores of rows in which team t takes part), so each dependent pair is counted once. Reported
    with the two-way (CGM) variance for comparison, for Table 3's rows, and the simultaneous band
    over the thresholds under the dyadic covariance (max-|t|, multivariate normal).
(2) Wild cluster restricted bootstrap (MacKinnon, Nielsen and Webb 2021): null imposed, Webb
    six-point weights by defending team (30 clusters), t studentised with the two-way variance;
    also with weights by opponent. p-values for Table 3's rows at 1 s.
(3) Covariates: a home indicator; arena (home team) fixed effects; the team-game share of
    possessions with tracking gaps; and that share as the outcome against early help.
(4) Sampling noise: the share of the within-team variance of the early-help rate that is binomial
    noise, p(1 - p) / n_screens averaged over team-games.
(5) Threshold grid sizes: 11 thresholds for early help alone (0.4-3 s), 10 for early - late (no
    late help is left at 3 s).

Output: reports/analysis/panel_dyadic.json

Usage:
    uv run python scripts/analysis_panel_dyadic.py [--boot 1999] [--seed 20261127]
    # 2026-11-30: Table 3 / 4 / S23 p-values with 9,999 draws, the 1,999-draw file kept
    uv run python scripts/analysis_panel_dyadic.py --boot 9999 --seed 20261130 --wcr-only         --out reports/analysis/panel_dyadic_b9999.json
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

OUT = Path("reports/analysis/panel_dyadic.json")
SCALE = AH.SCALE
SPECS = {"team_fe": ("defense_team_id",), "team_and_opponent_fe": ("defense_team_id",
         "offense_team_id")}  # fmt: skip
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def p_norm(t: float) -> float:
    return float(2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2)))))


def build(cfg: D.DataConfig) -> pl.DataFrame:
    S = AH.screens(cfg)
    pts = AH.points(cfg, drop_garbage=False)
    P = AH.rates(S, 1.0).join(pts, on=["game_id", "defense_team_id"], how="inner")
    g = D.games(cfg).select(["game_id", "home_team_id"])
    led = D.L.ledger(cfg.version)
    gaps = led.group_by(["game_id", "defense_team_id"]).agg(
        pl.col("data_gap").fill_null(True).cast(pl.Float64).mean().alias("gap_share")
    )
    return (
        P.join(g, on="game_id", how="left")
        .join(gaps, on=["game_id", "defense_team_id"], how="left")
        .with_columns(
            (pl.col("defense_team_id") == pl.col("home_team_id")).cast(pl.Float64).alias("home"),
            pl.col("home_team_id").alias("arena"),
        )
        .sort(["game_id", "defense_team_id"])
    )


def design(
    P: pl.DataFrame, xs: list[str], fe: tuple[str, ...], covs: tuple[str, ...] = ()
) -> np.ndarray:
    X = TG.design(P, xs[0], fe) if len(xs) == 1 else TG.design_multi(P, xs, fe)
    if covs:
        extra = []
        for c in covs:
            if c == "arena":
                lv = sorted(P["arena"].unique().to_list())[1:]
                v = P["arena"].to_numpy()
                extra += [(v == a).astype(float) for a in lv]
            else:
                extra.append(P[c].to_numpy().astype(float))
        X = np.column_stack([X, *extra])
    return X


def scores(X, y, w):
    beta, inv = TG.wls(X, y, w)
    e = y - X @ beta
    return beta, inv, X * (w * e)[:, None]


def meat_groups(s: np.ndarray, g: np.ndarray) -> np.ndarray:
    _, inv = np.unique(g, return_inverse=True)
    S = np.zeros((inv.max() + 1, s.shape[1]))
    np.add.at(S, inv, s)
    return S.T @ S


def vcov_dyadic(X, y, w, gd, go) -> tuple[np.ndarray, np.ndarray]:
    beta, inv, s = scores(X, y, w)
    pair = np.array([f"{min(a, b)}|{max(a, b)}" for a, b in zip(gd, go, strict=True)])
    # each team: rows in which it defends or attacks
    teams = np.unique(np.concatenate([gd, go]))
    M = np.zeros((s.shape[1], s.shape[1]))
    for t in teams:
        St = s[(gd == t) | (go == t)].sum(0)
        M += np.outer(St, St)
    M -= meat_groups(s, pair)
    return beta, inv @ M @ inv


def vcov_twoway(X, y, w, gd, go) -> tuple[np.ndarray, np.ndarray]:
    beta, inv = TG.wls(X, y, w)
    g12 = np.array([f"{a}|{b}" for a, b in zip(gd, go, strict=True)])
    V = (TG.cluster_vcov(X, y, w, beta, inv, gd) + TG.cluster_vcov(X, y, w, beta, inv, go)
         - TG.cluster_vcov(X, y, w, beta, inv, g12))  # fmt: skip
    return beta, V


def cell(beta, V, j=1) -> dict:
    se = float(np.sqrt(max(V[j, j], 0.0)))
    b = float(beta[j])
    return {"coef": b * SCALE, "se": se * SCALE, "ci95": [(b - 1.96 * se) * SCALE,
            (b + 1.96 * se) * SCALE], "p_normal": p_norm(b / se) if se > 0 else None}  # fmt: skip


def wild_restricted(X, y, w, gd, go, j: int, clus: np.ndarray, B: int, rng) -> float:
    """WCR bootstrap p-value for H0: beta_j = 0, Webb weights by ``clus``, two-way t."""
    _, V = vcov_twoway(X, y, w, gd, go)
    b_hat = TG.wls(X, y, w)[0][j]
    t_obs = b_hat / np.sqrt(max(V[j, j], 1e-300))
    Xr = np.delete(X, j, axis=1)
    br, _ = TG.wls(Xr, y, w)
    fit, u = Xr @ br, y - Xr @ br
    _, ci = np.unique(clus, return_inverse=True)
    hits = 0
    for _ in range(B):
        v = rng.choice(WEBB, ci.max() + 1)[ci]
        ys = fit + u * v
        bs, Vs = vcov_twoway(X, ys, w, gd, go)
        if abs(bs[j] / np.sqrt(max(Vs[j, j], 1e-300))) >= abs(t_obs):
            hits += 1
    return (hits + 1) / (B + 1)


def band_dyadic(P_by_tau: dict, fe, rng, n_mc: int = 200_000) -> dict:
    """Max-|t| band over thresholds with the joint dyadic covariance (as the CGM band of
    analysis_help_threshold_band.py, with the dyadic meat)."""
    keys = list(P_by_tau)
    Xs = {k: v for k, v in P_by_tau.items()}
    any_P = next(iter(Xs.values()))[1]
    y, w = any_P["pts_per_poss"].to_numpy(), any_P["n_poss"].to_numpy().astype(float)
    gd, go = any_P["defense_team_id"].to_numpy(), any_P["offense_team_id"].to_numpy()
    b, Psi = [], []
    for k in keys:
        X = Xs[k][0]
        beta, inv, s = scores(X, y, w)
        b.append(beta[1])
        Psi.append(s @ inv[1])
    b, Psi = np.array(b), np.column_stack(Psi)
    teams = np.unique(np.concatenate([gd, go]))
    M = np.zeros((len(keys), len(keys)))
    for t in teams:
        St = Psi[(gd == t) | (go == t)].sum(0)
        M += np.outer(St, St)
    pair = np.array([f"{min(a, c)}|{max(a, c)}" for a, c in zip(gd, go, strict=True)])
    M -= meat_groups(Psi, pair)
    ev, U = np.linalg.eigh(M)
    clipped = int((ev <= 0).sum())
    M = (U * np.clip(ev, 1e-12 * ev.max(), None)) @ U.T
    se = np.sqrt(np.diag(M))
    R = M / np.outer(se, se)
    Z = rng.multivariate_normal(np.zeros(len(keys)), R, size=n_mc, method="cholesky")
    mx = np.abs(Z).max(1)
    c = float(np.quantile(mx, 0.95))
    curve = {}
    for j, k in enumerate(keys):
        t = b[j] / se[j]
        curve[k] = {"coef": float(b[j] * SCALE), "ci95_pointwise": [float((b[j] - 1.96 * se[j]) * SCALE),
                    float((b[j] + 1.96 * se[j]) * SCALE)], "band95": [float((b[j] - c * se[j]) * SCALE),
                    float((b[j] + c * se[j]) * SCALE)], "p_unadjusted": p_norm(t),
                    "p_adjusted_maxt": float((mx >= abs(t)).mean()), "band_excludes_zero": bool(abs(t) > c)}  # fmt: skip
    return {"critical_value": c, "eigenvalues_clipped": clipped, "curve": curve}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1999)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--wcr-only", action="store_true",
                    help="only the Table S23 rows (intervals and WCR p); no covariates or band")  # fmt: skip
    args = ap.parse_args()
    cfg = D.DataConfig.load(game_set="all")
    P = build(cfg)
    y, w = P["pts_per_poss"].to_numpy(), P["n_poss"].to_numpy().astype(float)
    gd, go = P["defense_team_id"].to_numpy(), P["offense_team_id"].to_numpy()
    rep: dict = {"n_team_games": P.height, "units": "points allowed per 100 possessions per 10 pp",
                 "equation": "y_i = alpha_d(i) [+ delta_o(i)] + beta' x_i + e_i, WLS with weights = "
                 "possessions; i = team-game; x_i = early-help rate, or early and late rates",
                 "rows": {}}  # fmt: skip
    rng = np.random.default_rng(args.seed)
    for spec, fe in SPECS.items():
        out = {}
        rows = {
            "early_alone": (["early"], 1),
            "joint_early": (["early", "late"], 1),
            "joint_late": (["early", "late"], 2),
            "early_minus_late": (["early", "total"], 1),
        }
        for name, (xs, j) in rows.items():
            X = design(P, xs, fe)
            bt, Vt = vcov_twoway(X, y, w, gd, go)
            bd, Vd = vcov_dyadic(X, y, w, gd, go)
            out[name] = {
                "twoway_cgm": cell(bt, Vt, j),
                "dyadic": cell(bd, Vd, j),
                "wcr_p_defence_clusters": wild_restricted(X, y, w, gd, go, j, gd, args.boot, rng),
                "wcr_p_opponent_clusters": wild_restricted(X, y, w, gd, go, j, go, args.boot, rng),
            }
            for k in ("wcr_p_defence_clusters", "wcr_p_opponent_clusters"):
                p_ = out[name][k]
                out[name][k.replace("wcr_p", "wcr_mcse")] = float(
                    np.sqrt(p_ * (1 - p_) / args.boot)
                )
            print(spec, name, out[name]["wcr_p_defence_clusters"], out[name]["wcr_p_opponent_clusters"],
                  flush=True)  # fmt: skip
        if args.wcr_only:
            rep["rows"][spec] = out
            continue
        # covariates (two-way and dyadic), single and early - late
        cov = {}
        for cname, covs in (("home", ("home",)), ("home_arena", ("home", "arena")),
                            ("gap_share", ("gap_share",)), ("all", ("home", "arena", "gap_share"))):  # fmt: skip
            cov[cname] = {}
            for name, (xs, j) in (
                ("early_alone", (["early"], 1)),
                ("early_minus_late", (["early", "total"], 1)),
            ):
                X = design(P, xs, fe, covs)
                bt, Vt = vcov_twoway(X, y, w, gd, go)
                bd, Vd = vcov_dyadic(X, y, w, gd, go)
                cov[cname][name] = {"twoway_cgm": cell(bt, Vt, j), "dyadic": cell(bd, Vd, j)}
        out["covariates"] = cov
        # gap share as the outcome (per 10 pp of early help, share in percentage points)
        Xg = design(P, ["early"], fe)
        yg = P["gap_share"].to_numpy()
        bg, Vg = vcov_twoway(Xg, yg, w, gd, go)
        out["gap_share_on_early"] = {"coef_pp_per_10pp": float(bg[1] * 100 * 0.1),
                                     "ci95": [float((bg[1] - 1.96 * np.sqrt(Vg[1, 1])) * 10),
                                              float((bg[1] + 1.96 * np.sqrt(Vg[1, 1])) * 10)]}  # fmt: skip
        # dyadic band over thresholds
        S = AH.screens(cfg)
        pts = AH.points(cfg, drop_garbage=False)
        Ps, Pd = {}, {}
        for tau in AH.TAUS:
            Pt = AH.rates(S, tau).join(pts, on=["game_id", "defense_team_id"], how="inner").sort(
                ["game_id", "defense_team_id"])  # fmt: skip
            Ps[f"{tau:.1f}"] = (TG.design(Pt, "early", fe), Pt)
            if tau < AH.HELP_WINDOW_S:
                Pd[f"{tau:.1f}"] = (TG.design_multi(Pt, ["early", "total"], fe), Pt)
        out["band_dyadic"] = {"single": band_dyadic(Ps, fe, rng), "diff": band_dyadic(Pd, fe, rng)}
        rep["rows"][spec] = out
    # sampling noise in the early-help rate
    p, n = P["early"].to_numpy(), P["n_screens"].to_numpy().astype(float)
    _, gi, cnt = np.unique(gd, return_inverse=True, return_counts=True)
    dm = p - (np.bincount(gi, p) / cnt)[gi]
    binom = float(np.mean(p * (1 - p) / n) * np.mean(1 - 1 / cnt[gi]))
    rep["sampling_noise"] = {"within_team_var_early": float(dm.var(ddof=1)),
                             "binomial_var_mean": binom,
                             "share_noise": binom / float(dm.var(ddof=1)),
                             "mean_screens_per_team_game": float(n.mean())}  # fmt: skip
    rep["threshold_grid"] = {"single": len(AH.TAUS), "early_minus_late": len([t for t in AH.TAUS
                             if t < AH.HELP_WINDOW_S]), "taus": AH.TAUS}  # fmt: skip
    rep["bootstrap"] = {
        "draws": args.boot,
        "seed": args.seed,
        "weights": "Webb six-point",
        "studentisation": "two-way CGM",
        "mcse": "sqrt(p (1 - p) / draws)",
    }
    args.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1)[:6000])


if __name__ == "__main__":
    main()
