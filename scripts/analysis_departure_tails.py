"""Tails of departure (journal version; 2026-11-27).

From the per-step files of phase4_learned_ghost_spread.py (cross-fitted individual ghost):
(a) a winsorised-departure variant: each step's NLL capped at the league 99th percentile of all
    defender-steps, written in the layout of the excess / PIT variants
    (learned_ghost/<name>_wins/<game>.parquet with nll_ind replaced, and
    analysis/learned_ghost_dev_<name>_wins.parquet), so the reliability, meta-metric,
    hierarchical and predictive scripts run on it with --ghost learned:<name>_wins;
(b) for each player with >= 300 defensive possessions, the share of his total departure (sum
    of his step values, shifted by the league minimum so that all are positive) that comes from
    his own top 1 % of steps, and the same for the excess; quantiles over players.

Outputs: the variant files above; reports/analysis/departure_tails.json

Usage:
    uv run python scripts/analysis_departure_tails.py [--name cf_gpu_d128_lr1e-3]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ghost import data as D  # noqa: E402
from phase4_learned_ghost_dev import _per_defender  # noqa: E402

KEYS = ["game_id", "possession_id", "def_slot", "step"]
MIN_POSS = 300


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cf_gpu_d128_lr1e-3")
    args = ap.parse_args()
    base = D.DataConfig.load(game_set="all").processed_dir / "all"
    src = base / "learned_ghost" / f"{args.name}_spread"
    files = sorted(src.glob("*.parquet"))
    S = pl.concat([pl.read_parquet(f, columns=["game_id", "possession_id", "def_id", "def_slot",
                                               "step", "nll", "entropy"]) for f in files])  # fmt: skip
    S = S.with_columns((pl.col("nll") - pl.col("entropy")).alias("excess"))
    q99 = float(S["nll"].quantile(0.99))
    # (a) winsorised variant
    out_dir = base / "learned_ghost" / f"{args.name}_wins"
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for f in files:
        L = pl.read_parquet(base / "learned_ghost" / args.name / f.name)
        W = pl.read_parquet(f, columns=[*KEYS, "nll"]).with_columns(pl.col("nll").clip(None, q99))
        J = L.join(W, on=KEYS, how="inner").with_columns(pl.col("nll").alias("nll_ind")).drop("nll")
        J.write_parquet(out_dir / f.name)
        parts.append(_per_defender(J))
    dev = pl.concat(parts).with_columns(pl.lit(f"{args.name}_wins").alias("ghost"))
    dev.write_parquet(base / "analysis" / f"learned_ghost_dev_{args.name}_wins.parquet")
    # (b) share of a player's total from his own top 1 % of steps
    nposs = S.select(["game_id", "possession_id", "def_id"]).unique().group_by("def_id").len()
    players = nposs.filter(pl.col("len") >= MIN_POSS)["def_id"].to_list()
    P = S.filter(pl.col("def_id").is_in(players))
    rep: dict = {
        "name": args.name,
        "n_defender_steps": S.height,
        "nll_q99_league": q99,
        "share_steps_capped": float((S["nll"] > q99).mean()),
        "mean_nll": float(S["nll"].mean()),
        "mean_nll_winsorised": float(S["nll"].clip(None, q99).mean()),
        "n_players": len(players),
        "top1pct_share": {},
    }
    for col in ("nll", "excess"):
        # NLL and excess can be negative at single steps; the share uses the values shifted by
        # the league minimum so that it is a share of a positive total
        lo = float(S[col].min())
        sh = (
            P.with_columns((pl.col(col) - lo).alias("v"))
            .group_by("def_id")
            .agg(
                (
                    pl.col("v").sort(descending=True).head(pl.len() // 100).sum()
                    / pl.col("v").sum()
                ).alias("share")
            )
        )["share"].to_numpy()
        rep["top1pct_share"][col] = {
            "shift": lo,
            "median": float(np.median(sh)),
            "p10_p90": [float(np.quantile(sh, 0.1)), float(np.quantile(sh, 0.9))],
            "max": float(sh.max()),
        }
    Path("reports/analysis/departure_tails.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
