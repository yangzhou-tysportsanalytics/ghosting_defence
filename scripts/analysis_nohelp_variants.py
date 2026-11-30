"""Learned-ghost player measures without the HMM help-state steps (journal version, check 2;
definitions in docs/journal_v33_checks_definitions.md; 2026-11-30).

For the departure, excess and PIT per-step files of the cross-fitted ghost, drop the defender-steps
whose decoded matchup state (hmm_strat_help) is the help state (5), and recompute the
per-(possession, defender) means as phase4_learned_ghost_dev.py does. Writes the per-step files
and the per-defender tables under new names (<name>_nohelp), so the existing reliability,
hierarchical, meta-metric and predictive scripts run on them with --ghost learned:<name>_nohelp.
Also writes each player's share of steps in the help state (all games).

Outputs (private, no coordinates):
    <processed>/all/learned_ghost/<name>_nohelp/<game_id>.parquet
    <processed>/all/analysis/learned_ghost_dev_<name>_nohelp.parquet
    <processed>/all/analysis/help_state_share_players.parquet
and reports/analysis/nohelp_variants.json (counts).

Usage:
    uv run python scripts/analysis_nohelp_variants.py
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from ghost import data as D

CF = "cf_gpu_d128_lr1e-3"
NAMES = (CF, f"{CF}_excess", f"{CF}_pit")
HELP = 5
KEYS = ["game_id", "possession_id", "def_slot", "step"]


def per_defender(steps: pl.DataFrame) -> pl.DataFrame:
    return steps.group_by(["game_id", "possession_id", "def_id"]).agg(
        *[pl.col(k).mean() for k in ("nll_team", "nll_ind", "d_mean", "d_mode")],
        pl.len().alias("n_steps_ghost"),
    )


def main() -> None:
    base = D.DataConfig.load(game_set="all").processed_dir / "all"
    for n in NAMES:
        (base / "learned_ghost" / f"{n}_nohelp").mkdir(parents=True, exist_ok=True)
    agg: dict = {n: [] for n in NAMES}
    share = []
    n_all = n_help = n_nostate = 0
    games = sorted(p.stem for p in (base / "learned_ghost" / CF).glob("*.parquet"))
    for i, gid in enumerate(games, 1):
        M = pl.read_parquet(base / "matchups" / "hmm_strat_help" / f"{gid}.parquet",
                            columns=["game_id", "possession_id", "def_slot", "step", "state"])  # fmt: skip
        for n in NAMES:
            L = pl.read_parquet(base / "learned_ghost" / n / f"{gid}.parquet")
            J = L.join(M.select([*KEYS, "state"]), on=KEYS, how="left")
            if n == CF:
                n_all += J.height
                n_help += int((J["state"] == HELP).sum())
                n_nostate += int(J["state"].is_null().sum())
                share.append(J.group_by("def_id").agg(
                    pl.len().alias("n_steps"), (pl.col("state") == HELP).sum().alias("n_help")))  # fmt: skip
            keep = J.filter((pl.col("state") != HELP) | pl.col("state").is_null()).drop("state")
            keep.write_parquet(base / "learned_ghost" / f"{n}_nohelp" / f"{gid}.parquet")
            agg[n].append(per_defender(keep))
        if i % 100 == 0:
            print(f"[{i}/{len(games)}]", flush=True)
    for n, parts in agg.items():
        dev = pl.concat(parts).with_columns(pl.lit(f"{n}_nohelp").alias("ghost"))
        dev.write_parquet(base / "analysis" / f"learned_ghost_dev_{n}_nohelp.parquet")
        print(f"learned_ghost_dev_{n}_nohelp.parquet: {dev.height} possession-defenders")
    sh = (pl.concat(share).group_by("def_id").agg(pl.col("n_steps").sum(), pl.col("n_help").sum())
          .with_columns((pl.col("n_help") / pl.col("n_steps")).alias("help_share")))  # fmt: skip
    sh.write_parquet(base / "analysis" / "help_state_share_players.parquet")
    rep = {"defender_steps": n_all, "help_state_steps": n_help, "share_help_state": n_help / n_all,
           "steps_without_state": n_nostate,
           "possession_defenders_with_steps_left": pl.read_parquet(
               base / "analysis" / f"learned_ghost_dev_{CF}_nohelp.parquet").height,
           "possession_defenders_before": pl.read_parquet(
               base / "analysis" / f"learned_ghost_dev_{CF}.parquet").height}  # fmt: skip
    Path("reports/analysis/nohelp_variants.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
