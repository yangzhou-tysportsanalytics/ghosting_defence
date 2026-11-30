"""Calibration of the xFG model for wide-open shots, by zone, on the test games.

A shot is wide open when the nearest defender at the ball-derived release is at least
``OPEN_FT`` feet away. Also reports the features and per-term logit contributions of one shot
given with ``--shot GAME_ID:POSSESSION_ID`` (default: the Q3 8:57 jumper of Table 1).

Outputs: reports/analysis/xfg_open_calibration.json

Usage:
    uv run python scripts/xfg_open_calibration.py
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import polars as pl

from ghost import data as D
from ghost.xfg import api
from ghost.xfg.model import ZONES, design

ROOT = Path(__file__).resolve().parents[1]
OPEN_FT = 10.0
COLS = [
    "shooter_id",
    "zone",
    "made",
    "dist_ft",
    "angle_deg",
    "is_three",
    "def1_ft",
    "def_front_ft",
    "n_dribbles",
    "catch_and_shoot",
    "is_transition",
]


def _cell(p: np.ndarray, y: np.ndarray, sel: np.ndarray) -> dict:
    n = int(sel.sum())
    o = float(y[sel].mean())
    se = float(np.sqrt(o * (1 - o) / n))
    return {
        "n": n,
        "pred": float(p[sel].mean()),
        "obs": o,
        "obs_lo": o - 1.96 * se,
        "obs_hi": o + 1.96 * se,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", default="0021500569:95")
    args = ap.parse_args()
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    with open(base / "analysis" / "xfg_model.pkl", "rb") as fp:
        xfg = pickle.load(fp)
    S = pl.read_parquet(base / "analysis" / "shots.parquet").filter(
        pl.col("release_method").is_in(api.TRUSTED_METHODS) & pl.col("def1_ft").is_not_null()
    )
    T = S.filter(pl.col("split") == "test")
    p = xfg.predict(T.select(COLS))
    y = T["made"].to_numpy().astype(float)
    d1 = T["def1_ft"].to_numpy()
    z = T["zone"].to_numpy()
    out = {
        "open_ft": OPEN_FT,
        "n_test": int(T.height),
        "share_open": float((d1 >= OPEN_FT).mean()),
        "open_by_zone": {zz: _cell(p, y, (z == zz) & (d1 >= OPEN_FT)) for zz in ZONES},
        "open_all": _cell(p, y, d1 >= OPEN_FT),
        "mid_not_open": _cell(p, y, (z == "mid") & (d1 < OPEN_FT)),
        "mid_all": _cell(p, y, z == "mid"),
    }

    gid, pid = args.shot.split(":")
    r = S.filter((pl.col("game_id") == gid) & (pl.col("possession_id") == int(pid)))
    if r.height == 1:
        X1 = r.select(COLS)
        sk = xfg.prior.skill(X1, leave_one_out=False)
        Xd, names = design(X1, xfg.groups, sk)
        coef = xfg.coefficients()
        n_mid, m_mid = xfg.prior.counts.get((int(r["shooter_id"][0]), "mid"), (0, 0))
        out["shot"] = {
            "game_id": gid,
            "possession_id": int(pid),
            "split": r["split"][0],
            "release_method": r["release_method"][0],
            "zone": r["zone"][0],
            "dist_ft": float(r["dist_ft"][0]),
            "angle_deg": float(r["angle_deg"][0]),
            "def1_ft": float(r["def1_ft"][0]),
            "def_front_ft": float(r["def_front_ft"][0]),
            "n_dribbles": r["n_dribbles"][0],
            "touch_s": r["touch_s"][0],
            "catch_and_shoot": bool(r["catch_and_shoot"][0]),
            "shooter_train_mid_attempts": n_mid,
            "shooter_train_mid_makes": m_mid,
            "xfg": float(xfg.predict(X1)[0]),
            "logit_terms": {"intercept": coef["intercept"]}
            | {
                n: float(coef[n] * x)
                for n, x in zip(names, Xd[0], strict=True)
                if abs(coef[n] * x) > 1e-9
            },
        }
    path = ROOT / "reports" / "analysis" / "xfg_open_calibration.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
