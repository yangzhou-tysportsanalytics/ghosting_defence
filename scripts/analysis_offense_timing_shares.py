"""Offense-timing phase shares for the context adjustment (journal version, check C;
docs/journal_v34_checks_definitions.md; 2026-11-30).

The offense-phase specification (D-038) adjusts for the shares of the pre-screen and screen
phases of phase4_phase_context.py. There, one phase is assigned per step in the priority order
help > closeout > recovery > screen > pre-screen > other, and shares are fractions of the
defender's man-guarding steps, so a defender's own help or closeout inside a screen window lowers
his screen share. Here the two step indicators come from the offense's timing only and are the
same for the five defenders:
  * screen window: 0.5 s before to 1.0 s after any on-ball screen contact (windows merge);
  * pre-screen: before the first screen window (none without an on-ball screen);
and each share is the fraction of the possession's valid steps (share_screen_ot,
share_pre_screen_ot), on the same (possession, defender) rows as the phase table.
Also reported: among man-guarding steps inside a screen window (and before the first window), the
share that the priority rule labels help, closeout or recovery.

Outputs:
    <processed>/all/analysis/phase_context_otiming.parquet (private)
    reports/analysis/offense_timing_shares.json

Usage:
    uv run python scripts/analysis_offense_timing_shares.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from ghost import data as D
from ghost.deviation.phases import PHASES, PhaseDefs, phase_labels, rule_ghost_deviation
from ghost.matchup.events import EventConfig, stable_path
from ghost.tensors import load_game_set

MIN_STEPS = 5  # as phase4_phase_context.py
OUT = Path("reports/analysis/offense_timing_shares.json")


def intervals(df: pl.DataFrame, s: str, e: str) -> dict:
    out: dict = {}
    for pid, did, a, b in zip(df["possession_id"], df["def_id"], df[s], df[e], strict=True):
        out.setdefault((int(pid), int(did)), []).append((int(a), int(b)))
    return out


def offense_indicators(t_ms: np.ndarray, contacts: list[int], defs: PhaseDefs):
    """(pre-screen, screen window) step indicators from the screen contacts only."""
    pre, scr = np.zeros(t_ms.shape[0], bool), np.zeros(t_ms.shape[0], bool)
    if contacts:
        pre = t_ms < min(contacts) - defs.screen_before_s * 1000
        for c in contacts:
            scr |= (t_ms >= c - defs.screen_before_s * 1000) & (
                t_ms <= c + defs.screen_after_s * 1000
            )
    return pre, scr


def main() -> None:
    defs = PhaseDefs.variant("A")
    cfg = D.DataConfig.load(game_set="all")
    base = cfg.processed_dir / "all"
    prm = json.loads((base / "matchups" / "hmm_strat_help_params.json").read_text())
    g_strong, g_weak = np.array(prm["gamma"]["strong"]), np.array(prm["gamma"]["weak"])
    hold = EventConfig().steps(EventConfig().min_hold_s)
    P = pl.read_parquet(base / "possessions.parquet").filter(~pl.col("is_transition"))
    H = pl.read_parquet(base / "events" / "help.parquet").filter(pl.col("definition") == "B")
    C = pl.read_parquet(base / "events" / "closeouts.parquet")
    S = pl.read_parquet(base / "analysis" / "onball_screens.parquet")
    rows, t0 = [], time.time()
    # man-guarding steps inside the indicator, by priority label
    cnt = {w: np.zeros(len(PHASES), np.int64) for w in ("screen", "pre_screen")}
    games = sorted(P["game_id"].unique().to_list())
    for gi, gid in enumerate(games, 1):
        Pg = P.filter(pl.col("game_id") == gid)
        pt = load_game_set(base / "frames", [gid], Pg)
        M = pl.read_parquet(base / "matchups" / "hmm_strat_help" / f"{gid}.parquet")
        n, T = pt.valid.shape
        key = {int(p): i for i, p in enumerate(pt.possession_id)}
        path = np.full((n, 5, T), -1, dtype=np.int8)
        ri = np.array([key[int(p)] for p in M["possession_id"]])
        path[ri, M["def_slot"].to_numpy(), M["step"].to_numpy()] = M["state"].to_numpy()
        h_iv = intervals(H.filter(pl.col("game_id") == gid), "t_start_ms", "t_end_ms")
        c_iv = intervals(C.filter(pl.col("game_id") == gid), "t_catch_ms", "t_closed_ms")
        Sg = S.filter(pl.col("game_id") == gid)
        contacts: dict = {}
        for pid, c in zip(Sg["possession_id"], Sg["t_contact_ms"], strict=True):
            contacts.setdefault(int(pid), []).append(int(c))
        for i in range(n):
            pid, valid = int(pt.possession_id[i]), pt.valid[i]
            stable = stable_path(path[i], valid, hold)
            dxy, oxy = pt.def_xy[i].astype(np.float64), pt.off_xy[i].astype(np.float64)
            dev, _ = rule_ghost_deviation(
                dxy, oxy, pt.ball[i, :, :2].astype(np.float64), stable, valid, g_strong, g_weak
            )
            ids = [int(x) for x in pt.def_ids[i]]
            t_ms = pt.t[i].astype(np.int64)
            lab = phase_labels(
                t_ms,
                [h_iv.get((pid, d), []) for d in ids],
                [c_iv.get((pid, d), []) for d in ids],
                contacts.get(pid, []),
                defs,
            )
            pre, scr = offense_indicators(t_ms, contacts.get(pid, []), defs)
            nv = max(int(valid.sum()), 1)
            sh_scr, sh_pre = float((scr & valid).sum() / nv), float((pre & valid).sum() / nv)
            for d in range(5):
                man = ~np.isnan(dev[d])
                if man.sum() < MIN_STEPS:  # same rows as phase4_phase_context.py
                    continue
                for w, ind in (("screen", scr), ("pre_screen", pre)):
                    cnt[w] += np.bincount(lab[d, man & ind], minlength=len(PHASES))
                rows.append({"game_id": gid, "possession_id": pid, "def_id": ids[d],
                             "share_screen_ot": sh_scr, "share_pre_screen_ot": sh_pre})  # fmt: skip
        if gi % 100 == 0 or gi == len(games):
            print(f"[{gi}/{len(games)}] {time.time() - t0:.0f}s rows={len(rows)}", flush=True)
    R = pl.DataFrame(rows)
    R.write_parquet(base / "analysis" / "phase_context_otiming.parquet")
    old = pl.read_parquet(base / "analysis" / "phase_context_A.parquet")
    J = old.join(R, on=["game_id", "possession_id", "def_id"], how="inner")
    rep: dict = {"definitions": "docs/journal_v34_checks_definitions.md", "n_rows": R.height,
                 "n_rows_phase_table": old.height, "n_rows_matched": J.height,
                 "man_steps_in_indicator_by_priority_label": {}}  # fmt: skip
    for w, c in cnt.items():
        tot = int(c.sum())
        rep["man_steps_in_indicator_by_priority_label"][w] = {
            "n_man_steps": tot,
            **{p: float(c[k] / tot) for k, p in enumerate(PHASES)},
            "share_reassigned_help_closeout_recovery": float(
                sum(c[PHASES.index(p)] for p in ("help", "closeout", "recovery")) / tot
            ),
        }
    rep["old_vs_new"] = {
        k: {"mean_old": float(J[o].mean()), "mean_new": float(J[nn].mean()),
            "pearson": float(np.corrcoef(J[o].to_numpy(), J[nn].to_numpy())[0, 1])}
        for k, o, nn in (("screen", "share_screen", "share_screen_ot"),
                         ("pre_screen", "share_pre_screen", "share_pre_screen_ot"))
    }  # fmt: skip
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
