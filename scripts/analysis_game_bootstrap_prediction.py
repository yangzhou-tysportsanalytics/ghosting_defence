"""Game-level bootstrap of the cross-half prediction in Table 3 (journal version, check A;
docs/journal_v34_checks_definitions.md; 2026-11-30).

Table 3's intervals resample players. Here whole games are resampled, separately within the odd
and the even half (game parity), keeping every player of a game: a game drawn m times contributes
its possessions and attributed shots m times. Per draw, from saved rows:
  * trait: context-adjusted per-(possession, defender) measure (offense-phase specification, the
    adjustment of phase5_predictive_validity.py fitted once on all rows), mean per player and half;
  * outcome: shooter-aware xFG (M3, cross-fitted) residual of the shots a player allowed as primary
    defender (rows of phase5_predictive_validity.py --save-rows), mean per player and half;
  * eligibility re-applied (>= 150 possessions in the trait half, >= 30 shots in the outcome half,
    listed position);
  * Spearman in both directions, their average, the same within listed position, and the paired
    differences excess - departure and PIT - departure.
Nothing is refitted (context adjustment, outcome location regression, xFG, ghosts): the intervals
are conditional on those fits. 2,000 draws, seed 20261130; percentile intervals (fixed beforehand)
and, added after seeing the skew, bias-corrected percentile intervals and the bootstrap mean.

Output: reports/analysis/game_bootstrap_prediction.json

Usage:
    uv run python scripts/analysis_game_bootstrap_prediction.py [--draws 2000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ghost import data as D  # noqa: E402
from phase4_reliability import CONTEXTS, adjust, listed_positions, with_phases  # noqa: E402

CF = "cf_gpu_d128_lr1e-3"
MEASURES = {"excess": f"{CF}_excess", "departure": CF, "pit": f"{CF}_pit"}
PAIRS = (("excess", "departure"), ("pit", "departure"))
OUTCOME = "xfg_m3_cf_resid"
MIN_TRAIT, MIN_SHOTS = 150, 30
OUT = Path("reports/analysis/game_bootstrap_prediction.json")
KEYS = ["game_id", "possession_id", "def_id"]


def adjusted_trait(base: Path, name: str) -> pl.DataFrame:
    """Per-(possession, defender) adjusted trait exactly as phase5_predictive_validity.py."""
    dev = pl.read_parquet(base / "analysis" / "rule_ghost_dev.parquet")
    lg = pl.read_parquet(base / "analysis" / f"learned_ghost_dev_{name}.parquet")
    dev = dev.join(lg.select([*KEYS, "nll_ind"]), on=KEYS, how="inner")
    dev = with_phases(dev, base)
    adj, _ = adjust(dev, "nll_ind", CONTEXTS["offense_phases"])
    return dev.select("game_id", "def_id", "parity").with_columns(pl.Series("v", adj))


def player_game(df: pl.DataFrame, pid: str, players: dict, games: dict):
    """Sparse (players x games) sums and counts of v."""
    g = df.group_by(pid, "game_id").agg(pl.col("v").sum().alias("s"), pl.len().alias("n"))
    g = g.filter(pl.col(pid).is_in(list(players)))
    r = np.array([players[x] for x in g[pid].to_list()])
    c = np.array([games[x] for x in g["game_id"].to_list()])
    shape = (len(players), len(games))
    return (sparse.csr_matrix((g["s"].to_numpy(), (r, c)), shape=shape),
            sparse.csr_matrix((g["n"].to_numpy().astype(float), (r, c)), shape=shape))  # fmt: skip


def center(v: np.ndarray, grp: np.ndarray) -> np.ndarray:
    out = v.copy()
    for g in np.unique(grp):
        m = grp == g
        out[m] -= out[m].mean()
    return out


def stats_once(T, Y, pos) -> dict:
    """T, Y: dict half -> (mean, count) arrays over players; both directions, pooled and within."""
    r, rp, n = [], [], []
    for a, b in ((0, 1), (1, 0)):
        m = (T[a][1] >= MIN_TRAIT) & (Y[b][1] >= MIN_SHOTS)
        ta, yb = T[a][0][m], Y[b][0][m]
        r.append(stats.spearmanr(ta, yb)[0])
        rp.append(stats.spearmanr(center(ta, pos[m]), center(yb, pos[m]))[0])
        n.append(int(m.sum()))
    return {"fwd": r[0], "rev": r[1], "pooled": float(np.mean(r)), "pos_fwd": rp[0],
            "pos_rev": rp[1], "pos_pooled": float(np.mean(rp)), "n_fwd": n[0], "n_rev": n[1]}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    B = ap.parse_args().draws
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    pos = listed_positions(cfg)
    R = pl.read_parquet(base / "analysis" / "pv_players" / "rows_ophases.parquet")
    R = R.select("game_id", pl.col("primary_def_id").alias("def_id"), "parity",
                 pl.col(OUTCOME).alias("v"))  # fmt: skip
    Tr = {k: adjusted_trait(base, n) for k, n in MEASURES.items()}
    # check the recomputed traits against the saved per-player tables of the Table 3 runs
    check = {}
    for k, n in MEASURES.items():
        saved = pl.read_parquet(
            base / "analysis" / "pv_players" / f"traits_ophases_learned_{n}.parquet"
        )
        mine = (
            Tr[k]
            .group_by("def_id", "parity")
            .agg(pl.col("v").mean().alias("t"), pl.len().alias("n"))
        )
        J = saved.join(mine, on=["def_id", "parity"])
        check[k] = {"n_saved": saved.height, "n_matched": J.height,
                    "max_abs_diff": float((J["trait"] - J["t"]).abs().max()),
                    "count_equal": bool((J["n_poss"] == J["n"]).all())}  # fmt: skip
    players = sorted(set(pos) & (set(R["def_id"].to_list())
                                 | set().union(*[set(t["def_id"].to_list()) for t in Tr.values()])))  # fmt: skip
    pidx = {p: i for i, p in enumerate(players)}
    P = np.array([pos[p] for p in players])
    halves = {}
    for h in (0, 1):
        gl = sorted(set(R.filter(pl.col("parity") == h)["game_id"].to_list())
                    | set().union(*[set(t.filter(pl.col("parity") == h)["game_id"].to_list())
                                    for t in Tr.values()]))  # fmt: skip
        gidx = {g: i for i, g in enumerate(gl)}
        halves[h] = {
            "n_games": len(gl),
            "Y": player_game(R.filter(pl.col("parity") == h), "def_id", pidx, gidx),
            "T": {k: player_game(t.filter(pl.col("parity") == h), "def_id", pidx, gidx)
                  for k, t in Tr.items()},
        }  # fmt: skip

    def means(SN, w):
        s, n = SN[0] @ w, SN[1] @ w
        with np.errstate(invalid="ignore", divide="ignore"):
            return s / n, n

    def run(w0, w1) -> dict:
        W = {0: w0, 1: w1}
        Y = {h: means(halves[h]["Y"], W[h]) for h in (0, 1)}
        return {k: stats_once({h: means(halves[h]["T"][k], W[h]) for h in (0, 1)}, Y, P)
                for k in MEASURES}  # fmt: skip

    ones = {h: np.ones(halves[h]["n_games"]) for h in (0, 1)}
    est = run(ones[0], ones[1])
    rng = np.random.default_rng(20261130)
    draws = []
    for b in range(B):
        w = {h: np.bincount(rng.integers(0, halves[h]["n_games"], halves[h]["n_games"]),
                            minlength=halves[h]["n_games"]).astype(float) for h in (0, 1)}  # fmt: skip
        draws.append(run(w[0], w[1]))
        if (b + 1) % 500 == 0:
            print(f"[{b + 1}/{B}]", flush=True)

    def ci(vals):
        v = np.asarray(vals, float)
        return [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]

    def bc(vals, point):
        """Bias-corrected percentile interval (Efron 1981), mean and share of draws below the
        estimate: resampled games add noise to player means, which pulls correlations toward 0."""
        v = np.asarray(vals, float)
        v = v[~np.isnan(v)]
        p0 = float(np.mean(v < point))
        z0 = stats.norm.ppf(min(max(p0, 1e-4), 1 - 1e-4))
        lo, hi = stats.norm.cdf(2 * z0 + stats.norm.ppf([0.025, 0.975]))
        return {"bc_ci95": [float(np.quantile(v, lo)), float(np.quantile(v, hi))],
                "boot_mean": float(v.mean()), "share_draws_below_estimate": p0}  # fmt: skip

    keys = ("fwd", "rev", "pooled", "pos_fwd", "pos_rev", "pos_pooled")
    rep: dict = {
        "definitions": "docs/journal_v34_checks_definitions.md",
        "draws": B, "seed": 20261130, "unit": "game, within each parity half",
        "n_games": {str(h): halves[h]["n_games"] for h in (0, 1)},
        "conditional_on": "fitted ghosts, xFG model, context adjustment and outcome location "
                          "regression (not refitted per draw)",
        "trait_recomputation_check": check, "measures": {}, "paired_differences": {},
    }  # fmt: skip
    for k in MEASURES:
        rep["measures"][k] = {
            **{x: float(est[k][x]) for x in keys},
            **{f"{x}_ci95": ci([d[k][x] for d in draws]) for x in keys},
            **{f"{x}_bc": bc([d[k][x] for d in draws], est[k][x]) for x in keys},
            "n_players": {"fwd": est[k]["n_fwd"], "rev": est[k]["n_rev"]},
            "n_players_draws_quantiles_5_50_95": {
                dd: [float(np.quantile([d[k][f"n_{dd}"] for d in draws], q)) for q in (0.05, 0.5, 0.95)]
                for dd in ("fwd", "rev")},
        }  # fmt: skip
    for a, b in PAIRS:
        rep["paired_differences"][f"{a}_minus_{b}"] = {
            x: {"difference": float(est[a][x] - est[b][x]),
                "ci95": ci([d[a][x] - d[b][x] for d in draws]),
                **bc([d[a][x] - d[b][x] for d in draws], est[a][x] - est[b][x])} for x in keys
        }  # fmt: skip
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps({"check": check, "excess": rep["measures"]["excess"],
                      "diff": rep["paired_differences"]}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
