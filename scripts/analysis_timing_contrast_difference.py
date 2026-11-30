"""Difference between the raw and the ghost-filtered early - late contrasts of Table 4 (journal
version; 2026-11-30).

Both contrasts are WLS coefficients on the same 1,262 team-games, with the same outcome and
weights, and filtered help events are a subset of the raw ones. With the influence function of
each coefficient, psi_i = (X'WX)^-1 x_i w_i e_i (component j), the covariance of the two comes
from the stacked influence functions, under the dyadic-robust meat of analysis_panel_dyadic.py
(rows sharing a team in either role are dependent) and, for comparison, under two-way CGM
clustering. Reported: filtered - raw, its standard error, 95 % interval and normal p, and the
correlation of the two estimates; team FE and team + opponent FE. No bootstrap.

Output: reports/analysis/timing_contrast_difference.json

Usage:
    uv run python scripts/analysis_timing_contrast_difference.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_ghost_help_dyadic as GD  # noqa: E402
import analysis_help_strict_sensitivity as HS  # noqa: E402,F401
import analysis_help_threshold as AH  # noqa: E402
import analysis_panel_dyadic as PD  # noqa: E402
from ghost import data as D  # noqa: E402

OUT = Path("reports/analysis/timing_contrast_difference.json")
J = 1  # coefficient on early when the regressors are early and total = early - late contrast


def influence(P: pl.DataFrame, fe) -> tuple[float, np.ndarray]:
    X = PD.design(P, ["early", "total"], fe)
    y, w = P["pts_per_poss"].to_numpy(), P["n_poss"].to_numpy().astype(float)
    beta, inv, s = PD.scores(X, y, w)
    return float(beta[J]), s @ inv[J]


def meat_dyadic(Psi: np.ndarray, gd: np.ndarray, go: np.ndarray) -> np.ndarray:
    M = np.zeros((Psi.shape[1], Psi.shape[1]))
    for t in np.unique(np.concatenate([gd, go])):
        St = Psi[(gd == t) | (go == t)].sum(0)
        M += np.outer(St, St)
    pair = np.array([f"{min(a, b)}|{max(a, b)}" for a, b in zip(gd, go, strict=True)])
    return M - PD.meat_groups(Psi, pair)


def meat_twoway(Psi: np.ndarray, gd: np.ndarray, go: np.ndarray) -> np.ndarray:
    g12 = np.array([f"{a}|{b}" for a, b in zip(gd, go, strict=True)])
    return PD.meat_groups(Psi, gd) + PD.meat_groups(Psi, go) - PD.meat_groups(Psi, g12)


def summary(bf: float, br: float, V: np.ndarray) -> dict:
    d = bf - br
    var = V[0, 0] + V[1, 1] - 2 * V[0, 1]
    se = float(np.sqrt(max(var, 0.0)))
    S = PD.SCALE
    return {"filtered": bf * S, "raw": br * S, "difference_filtered_minus_raw": d * S,
            "se": se * S, "ci95": [(d - 1.96 * se) * S, (d + 1.96 * se) * S],
            "p_normal": PD.p_norm(d / se) if se > 0 else None,
            "se_filtered": float(np.sqrt(V[0, 0])) * S, "se_raw": float(np.sqrt(V[1, 1])) * S,
            "corr_estimates": float(V[0, 1] / np.sqrt(V[0, 0] * V[1, 1]))}  # fmt: skip


def main() -> None:
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    Ed = pl.read_parquet(base / "analysis" / "ghost_help_events.parquet")
    H0 = pl.read_parquet(base / "events" / "help.parquet").filter(pl.col("definition") == "B")
    Hk = H0.join(Ed.filter(pl.col("keep")).select(GD.KEY), on=GD.KEY, how="semi")
    S0 = AH.screens(cfg)
    pts = AH.points(cfg, drop_garbage=False)
    Pf, Pr = GD.panel(S0, Hk, pts), GD.panel(S0, H0, pts)
    k = ["game_id", "defense_team_id"]
    assert Pf.select(k).equals(Pr.select(k)), "the two panels must have the same team-games"
    for c in ("pts_per_poss", "n_poss"):
        assert np.allclose(Pf[c].to_numpy(), Pr[c].to_numpy())
    gd, go = Pr["defense_team_id"].to_numpy(), Pr["offense_team_id"].to_numpy()
    rep: dict = {"n_team_games": Pr.height, "units": "points allowed per 100 possessions per 10 pp",
                 "contrast": "early - late (coefficient on early with early and total)"}  # fmt: skip
    for spec, fe in PD.SPECS.items():
        bf, pf = influence(Pf, fe)
        br, pr = influence(Pr, fe)
        Psi = np.column_stack([pf, pr])
        rep[spec] = {"dyadic": summary(bf, br, meat_dyadic(Psi, gd, go)),
                     "twoway_cgm": summary(bf, br, meat_twoway(Psi, gd, go))}  # fmt: skip
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
