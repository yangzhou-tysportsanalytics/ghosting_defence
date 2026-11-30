"""Calibration of the learned individual ghost in help-likely situations defined only from what the
ghost sees (journal version, check 1; definitions fixed beforehand in
docs/journal_v33_checks_definitions.md; 2026-11-30). No rescoring: the per-step file of
analysis_conditional_calibration.py (final model, 126 test games, 128 draws) is regrouped.

Situations (defender-steps):
  (a) third defenders after on-ball screens: defenders other than the screened defender and the
      screener's defender (event layer, fixed at contact), from contact to 2 s after;
  (b) off-ball defenders during drives: from the drive's start (same handler gains >= 8 ft toward
      the rim within 2 s; first step of each run) to 1 s after, all defenders except the
      driver's defender by the reference matchup;
  (c) ball handler in the paint: defenders whose man by the reference matchup is outside the
      paint at the step.
Reference matchup: R1 = decoded state 1 s before the window (for (c), 1 s before the step);
R0 = state at the window's anchor ((a), (b) only).

Per situation: share of test defender-steps, coverage at 50 / 80 / 90 / 95 % with game-bootstrap
95 % intervals (2,000), mean excess, PIT histogram (16 bins), share in the HMM help state at the
step, and the same split by help state vs not.

Output: reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_visible_help_calibration.json

Usage:
    uv run python scripts/analysis_visible_help_calibration.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ghost import data as D  # noqa: E402
from ghost.court import HOOP_LEFT  # noqa: E402
from ghost.ghost.dataset import load_arrays  # noqa: E402
from ghost.tensors import load_game_set  # noqa: E402

RUN = "gpu_d128_lr1e-3_final"
LEVELS = (0.5, 0.8, 0.9, 0.95)
HELP = 5
REF = 5  # 1 s at 5 Hz
SCREEN_WIN, DRIVE_WIN, DRIVE_K, DRIVE_GAIN = 10, 5, 10, 8.0
PAINT_X, PAINT_HALF_W = 19.0, 8.0
N_BOOT = 2000
KEY = ["game_id", "possession_id", "def_id", "step"]


def in_paint(xy: np.ndarray) -> np.ndarray:
    return (xy[..., 0] <= PAINT_X) & (np.abs(xy[..., 1] - 25.0) <= PAINT_HALF_W)


def situations(base: Path, gid: str, P: pl.DataFrame, screens: pl.DataFrame) -> dict:
    """Rows (possession_id, def_id, step) per situation / version for one game."""
    pt = load_game_set(base / "frames", [gid], P)
    M = pl.read_parquet(base / "matchups" / "hmm_strat_help" / f"{gid}.parquet",
                        columns=["possession_id", "def_slot", "step", "state"])  # fmt: skip
    key = {int(p): i for i, p in enumerate(pt.possession_id)}
    n, T = pt.valid.shape
    st = np.full((n, 5, T), -1, dtype=np.int8)
    M = M.filter(pl.col("possession_id").is_in(list(key)))
    ri = np.array([key[int(p)] for p in M["possession_id"]], dtype=int)
    st[ri, M["def_slot"].to_numpy(), M["step"].to_numpy()] = M["state"].to_numpy()
    out: dict = {k: [] for k in ("a", "b_R1", "b_R0", "c_R1")}
    counts = {"screens": 0, "drives": 0, "drives_without_R1_reference": 0,
              "c_defender_steps_excluded_no_man": 0}  # fmt: skip

    def add(name, i, slots, steps):
        for d in slots:
            for s in steps:
                if pt.valid[i, s]:
                    out[name].append((int(pt.possession_id[i]), int(pt.def_ids[i, d]), int(s)))

    # (a) third defenders after on-ball screens
    for r in screens.iter_rows(named=True):
        i = key.get(int(r["possession_id"]))
        if i is None:
            continue
        ok = np.flatnonzero(pt.valid[i] & (pt.t[i] >= r["t_contact_ms"]))
        if ok.size == 0:
            continue
        a = int(ok[0])
        counts["screens"] += 1
        slots = [d for d in range(5) if int(pt.def_ids[i, d]) not in
                 (r["screened_def_id"], r["screener_def_id"])]  # fmt: skip
        add("a", i, slots, range(a, min(a + SCREEN_WIN, T - 1) + 1))
    for i in range(n):
        h, v = pt.handler[i], pt.valid[i]
        hv = (h >= 0) & v
        hxy = pt.off_xy[i, np.arange(T), np.clip(h, 0, 4)]
        dh = np.linalg.norm(hxy - HOOP_LEFT, axis=-1)
        # (b) drives
        cond = np.zeros(T, bool)
        for s in range(T - DRIVE_K):
            cond[s] = (hv[s] and hv[s + DRIVE_K] and h[s] == h[s + DRIVE_K]
                       and dh[s] - dh[s + DRIVE_K] >= DRIVE_GAIN)  # fmt: skip
        for s in np.flatnonzero(cond & ~np.r_[False, cond[:-1]]):
            counts["drives"] += 1
            win = range(s, min(s + DRIVE_WIN, T - 1) + 1)
            driver = int(h[s])
            add("b_R0", i, [d for d in range(5) if st[i, d, s] != driver], win)
            if s - REF < 0:
                counts["drives_without_R1_reference"] += 1
                continue
            add("b_R1", i, [d for d in range(5) if st[i, d, s - REF] != driver], win)
        # (c) ball handler in the paint
        hp = hv & in_paint(hxy)
        for s in np.flatnonzero(hp):
            if s - REF < 0:
                continue
            for d in range(5):
                k = int(st[i, d, s - REF])
                if k < 0 or k >= 5:
                    counts["c_defender_steps_excluded_no_man"] += 1
                    continue
                if not in_paint(pt.off_xy[i, s, k]):
                    add("c_R1", i, [d], [s])
    rows = {k: pl.DataFrame(v, schema={"possession_id": pl.Int64, "def_id": pl.Int64,
                                       "step": pl.Int64}, orient="row").unique()
            for k, v in out.items()}  # fmt: skip
    return {"rows": rows, "counts": counts}


def stats_of(X: pl.DataFrame, n_all: int, rng) -> dict:
    """Coverage, excess, PIT histogram and help-state share; game-bootstrap coverage intervals."""
    if X.height == 0:
        return {"n": 0}
    g = X.group_by("game_id").agg(pl.len().alias("n"),
                                  *[(pl.col("pit") <= L).sum().alias(f"c{L}") for L in LEVELS])  # fmt: skip
    n_g = g["n"].to_numpy()
    idx = rng.integers(0, g.height, size=(N_BOOT, g.height))
    cov = {}
    for L in LEVELS:
        c = g[f"c{L}"].to_numpy()
        b = c[idx].sum(1) / n_g[idx].sum(1)
        cov[str(L)] = {"coverage": float(c.sum() / n_g.sum()),
                       "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]}  # fmt: skip
    h = np.histogram(X["pit"].to_numpy(), bins=16, range=(0, 1))[0]
    return {
        "n": X.height,
        "share_of_test_steps": X.height / n_all,
        "coverage": cov,
        "mean_excess": float((X["nll"] - X["entropy"]).mean()),
        "pit_hist_16": (h / h.sum()).tolist(),
        "share_help_state": float((X["state"] == HELP).mean()),
    }


def main() -> None:
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    R = pl.read_parquet(base / "analysis" / f"conditional_calibration_steps_{RUN}.parquet",
                        columns=["row", "def_id", "step", "nll", "entropy", "pit", "game_id"])  # fmt: skip
    _, K = load_arrays(base / "ghost_arrays", "test", mmap=True)
    R = R.join(K.select(pl.col("row").cast(pl.Int64), "possession_id"), on="row", how="left")
    R = R.with_columns(pl.col("possession_id").cast(pl.Int64), pl.col("def_id").cast(pl.Int64),
                       pl.col("step").cast(pl.Int64))  # fmt: skip
    P = pl.read_parquet(base / "possessions.parquet").filter(~pl.col("is_transition"))
    SC = pl.read_parquet(base / "analysis" / "onball_screens.parquet")
    parts: dict = {k: [] for k in ("a", "b_R1", "b_R0", "c_R1")}
    counts: dict = {}
    states = []
    games = sorted(R["game_id"].unique().to_list())
    for j, gid in enumerate(games, 1):
        res = situations(base, gid, P.filter(pl.col("game_id") == gid),
                         SC.filter(pl.col("game_id") == gid))  # fmt: skip
        for k, v in res["rows"].items():
            parts[k].append(v.with_columns(pl.lit(gid).alias("game_id")))
        for k, v in res["counts"].items():
            counts[k] = counts.get(k, 0) + v
        M = pl.read_parquet(base / "matchups" / "hmm_strat_help" / f"{gid}.parquet",
                            columns=["game_id", "possession_id", "def_id", "step", "state"])  # fmt: skip
        states.append(M.with_columns(pl.col("possession_id").cast(pl.Int64),
                                     pl.col("def_id").cast(pl.Int64), pl.col("step").cast(pl.Int64)))  # fmt: skip
        if j % 25 == 0:
            print(f"[{j}/{len(games)}]", flush=True)
    R = R.join(pl.concat(states), on=KEY, how="left")
    n_all = R.height
    rng = np.random.default_rng(20261130)
    rep: dict = {"model_run": RUN, "n_test_defender_steps": n_all, "n_games": len(games),
                 "definitions": "docs/journal_v33_checks_definitions.md", "counts": counts,
                 "all_steps": stats_of(R, n_all, rng), "situations": {}}  # fmt: skip
    for k, v in parts.items():
        S = R.join(pl.concat(v).unique(), on=KEY, how="semi")
        rep["situations"][k] = {
            "all": stats_of(S, n_all, rng),
            "help_state": stats_of(S.filter(pl.col("state") == HELP), n_all, rng),
            "not_help_state": stats_of(S.filter(pl.col("state") != HELP), n_all, rng),
        }
    # the union of the three (R1), and all test steps outside it
    U = pl.concat([pl.concat(parts[k]) for k in ("a", "b_R1", "c_R1")]).unique()
    rep["situations"]["union_R1"] = {"all": stats_of(R.join(U, on=KEY, how="semi"), n_all, rng)}
    rep["situations"]["outside_union_R1"] = {
        "all": stats_of(R.join(U, on=KEY, how="anti"), n_all, rng)
    }
    rep["help_state_all_steps"] = stats_of(R.filter(pl.col("state") == HELP), n_all, rng)
    out = Path(f"reports/phase3/{cfg.version}_all_{RUN}_visible_help_calibration.json")
    out.write_text(json.dumps(rep, indent=1))
    for k, v in rep["situations"].items():
        a = v["all"]
        print(k, a.get("n"), round(a.get("share_of_test_steps", 0), 4),
              {L: round(a["coverage"][L]["coverage"], 3) for L in a.get("coverage", {})},
              round(a.get("mean_excess", 0), 3), round(a.get("share_help_state", 0), 3))  # fmt: skip
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
