"""Player effects with and without the HMM help-state steps (journal version, check 2;
docs/journal_v33_checks_definitions.md; 2026-11-30).

For departure, excess and PIT: the hierarchical player effects (within team, game-clustered cell
variances, offense-phase specification) with all steps and without the help-state steps
(analysis_nohelp_variants.py, then phase4_hier.py). One row per player: the player-team cell with
most possessions (348 players; one traded player has two cells). Reports
  * Spearman correlation of the effects with and without the help-state steps;
  * the number of players whose decile in the ranking of the effect moves by more than one;
  * each player's share of steps in the help state (all games): distribution, and its Spearman
    correlation with the effect (with the help steps) and with the change (without - with).
Aggregates only; no player names.

Output: reports/analysis/nohelp_players.json

Usage:
    uv run python scripts/analysis_nohelp_players.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from ghost import data as D

R4 = Path("reports/phase4/v1.6_all")
CF = "cf_gpu_d128_lr1e-3"
VERSIONS = {"departure": "", "excess": "_excess", "pit": "_pit"}


def effects(name: str) -> pl.DataFrame:
    E = pl.read_csv(R4 / f"hier_players_nll_ind_learned_{name}_ophases_gclust.csv")
    return (E.sort(["player_id", "n_poss"], descending=[False, True])
            .unique(subset=["player_id"], keep="first", maintain_order=True)
            .select("player_id", "effect_mean"))  # fmt: skip


def deciles(x: np.ndarray) -> np.ndarray:
    return (stats.rankdata(x, method="ordinal") - 1) * 10 // len(x)


def main() -> None:
    base = D.DataConfig.load(game_set="all").processed_dir / "all"
    sh = pl.read_parquet(base / "analysis" / "help_state_share_players.parquet").select(
        pl.col("def_id").alias("player_id"), "help_share"
    )
    rep: dict = {"definitions": "docs/journal_v33_checks_definitions.md", "measures": {}}
    for k, v in VERSIONS.items():
        J = effects(f"{CF}{v}").join(effects(f"{CF}{v}_nohelp"), on="player_id",
                                     suffix="_nohelp").join(sh, on="player_id", how="left")  # fmt: skip
        a, b = J["effect_mean"].to_numpy(), J["effect_mean_nohelp"].to_numpy()
        h = J["help_share"].to_numpy()
        dd = np.abs(deciles(a) - deciles(b))
        rep["measures"][k] = {
            "n_players": J.height,
            "spearman_with_vs_without": float(stats.spearmanr(a, b)[0]),
            "pearson_with_vs_without": float(np.corrcoef(a, b)[0, 1]),
            "n_players_decile_change_gt1": int((dd > 1).sum()),
            "n_players_decile_change_eq1": int((dd == 1).sum()),
            "max_decile_change": int(dd.max()),
            "spearman_help_share_vs_effect": float(stats.spearmanr(h, a)[0]),
            "spearman_help_share_vs_effect_without": float(stats.spearmanr(h, b)[0]),
            "spearman_help_share_vs_change": float(stats.spearmanr(h, b - a)[0]),
        }
        if k == "excess":
            q = np.quantile(h, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
            rep["help_share_players"] = {"n_players": J.height, "mean": float(h.mean()),
                                         "quantiles_0_10_25_50_75_90_100": q.tolist()}  # fmt: skip
    out = Path("reports/analysis/nohelp_players.json")
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
