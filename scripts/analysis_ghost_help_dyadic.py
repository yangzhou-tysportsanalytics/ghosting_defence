"""Ghost-filtered help under the one inference procedure (journal version; 2026-11-29).

Main-text Table 4 sets ghost-filtered help (definition (b) of analysis_ghost_help.py) against raw
help on the same screens. This gives both columns with the procedure of analysis_panel_dyadic.py:
dyadic-robust 95 % intervals (Aronow, Samii and Assenova 2015) and wild cluster restricted bootstrap
p-values (Webb weights by defending team and by opponent, two-way t, 1,999 draws), with the
two-way CGM intervals alongside for comparison. Rows: early alone, joint early, joint late,
early - late; team FE and team + opponent FE. The raw column reproduces panel_dyadic.json.

Input: <processed>/all/analysis/ghost_help_events.parquet (from analysis_ghost_help.py).
Output: reports/analysis/ghost_help_dyadic.json

Usage:
    uv run python scripts/analysis_ghost_help_dyadic.py [--boot 1999] [--seed 20261129]
    # 2026-11-30: 9,999 draws, the 1,999-draw file kept
    uv run python scripts/analysis_ghost_help_dyadic.py --boot 9999 --seed 20261130         --out reports/analysis/ghost_help_dyadic_b9999.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_help_strict_sensitivity as HS  # noqa: E402
import analysis_help_threshold as AH  # noqa: E402
import analysis_panel_dyadic as PD  # noqa: E402
from ghost import data as D  # noqa: E402

OUT = Path("reports/analysis/ghost_help_dyadic.json")
ROWS = {
    "early_alone": (["early"], 1),
    "joint_early": (["early", "late"], 1),
    "joint_late": (["early", "late"], 2),
    "early_minus_late": (["early", "total"], 1),
}
KEY = ["game_id", "possession_id", "def_id", "t_start_ms"]


def panel(S0: pl.DataFrame, H: pl.DataFrame, pts: pl.DataFrame) -> pl.DataFrame:
    S = HS.first_help(S0, H)
    return (
        AH.rates(S, 1.0)
        .join(pts, on=["game_id", "defense_team_id"], how="inner")
        .sort(["game_id", "defense_team_id"])
    )


def fit_rows(P: pl.DataFrame, boot: int, rng) -> dict:
    y, w = P["pts_per_poss"].to_numpy(), P["n_poss"].to_numpy().astype(float)
    gd, go = P["defense_team_id"].to_numpy(), P["offense_team_id"].to_numpy()
    res: dict = {"n_team_games": P.height}
    for spec, fe in PD.SPECS.items():
        res[spec] = {}
        for name, (xs, j) in ROWS.items():
            X = PD.design(P, xs, fe)
            bt, Vt = PD.vcov_twoway(X, y, w, gd, go)
            bd, Vd = PD.vcov_dyadic(X, y, w, gd, go)
            res[spec][name] = {
                "twoway_cgm": PD.cell(bt, Vt, j),
                "dyadic": PD.cell(bd, Vd, j),
                "wcr_p_defence_clusters": PD.wild_restricted(X, y, w, gd, go, j, gd, boot, rng),
                "wcr_p_opponent_clusters": PD.wild_restricted(X, y, w, gd, go, j, go, boot, rng),
            }
            for k in ("wcr_p_defence_clusters", "wcr_p_opponent_clusters"):
                p_ = res[spec][name][k]
                res[spec][name][k.replace("wcr_p", "wcr_mcse")] = float(
                    np.sqrt(p_ * (1 - p_) / boot)
                )
            print(spec, name, res[spec][name]["wcr_p_defence_clusters"],
                  res[spec][name]["wcr_p_opponent_clusters"], flush=True)  # fmt: skip
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1999)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    Ed = pl.read_parquet(base / "analysis" / "ghost_help_events.parquet")
    H0 = pl.read_parquet(base / "events" / "help.parquet").filter(pl.col("definition") == "B")
    Hk = H0.join(Ed.filter(pl.col("keep")).select(KEY), on=KEY, how="semi")
    S0 = AH.screens(cfg)
    pts = AH.points(cfg, drop_garbage=False)
    rng = np.random.default_rng(args.seed)
    rep = {
        "units": "points allowed per 100 possessions per 10 pp",
        "ghost_filtered": fit_rows(panel(S0, Hk, pts), args.boot, rng),
        "raw_same_screens": fit_rows(panel(S0, H0, pts), args.boot, rng),
        "bootstrap": {
            "draws": args.boot,
            "seed": args.seed,
            "weights": "Webb six-point",
            "studentisation": "two-way CGM",
        },
    }
    args.out.write_text(json.dumps(rep, indent=1))
    for col in ("ghost_filtered", "raw_same_screens"):
        for spec in PD.SPECS:
            for name in ROWS:
                c = rep[col][spec][name]
                lo, hi = c["dyadic"]["ci95"]
                print(f"{col:17s} {spec:21s} {name:17s} {c['dyadic']['coef']:+.2f} "
                      f"({lo:+.2f} to {hi:+.2f}) p {c['wcr_p_defence_clusters']:.3f} / "
                      f"{c['wcr_p_opponent_clusters']:.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
