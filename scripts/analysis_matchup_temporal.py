"""Why an HMM: temporal evaluation of the matchups (journal version; 2026-11-27).

At random moments the HMM's matchups are as accurate as the best per-frame rule (quick check,
-0.003). This script evaluates them where time matters.

Lanes compared (attacker slot per defender and 5 Hz step; -1 = help / no man):
  hmm_stable      the stable HMM path (1 s hold; help state -> -1): the paper's matchups and the
                  pre-labels the analysts saw graded
  hmm_raw         the HMM's decoded path before the 1 s hold
  min_residual    per frame, the attacker nearest the Franks centre (0.62 man, 0.11 ball, 0.27 rim)
  rule_hold       min_residual with the same 1 s hold (smoothing without a model)
  nearest         per frame, the nearest attacker
  franks_fixed    Viterbi path of the published Franks et al. (2015) HMM (fixed weights)

(A) Stability on all half-court possessions of the test games: matchup changes per defender per
    possession and per 10 s, all changes and man-to-man changes only; share of defender-
    possessions with any change. Reference rates: detected reassignments (switch-B events) and
    screen switches per defender-possession.
(B) The analysts' two moments (quick check, 40 possessions): for each defender named with a man
    at both moments, did his man change? Agreement of each lane's "changed" with the analyst's,
    and the number of lane changes between the two moments when the analyst saw no change
    (a lower bound on spurious changes) and when he saw one.
(C) Moments 0-2 s after on-ball screen contact among the quick-check moments: how many, and the
    accuracy of each lane there (screen defenders and all defenders).
Intervals: 95 % possession bootstrap (2,000 draws).

Output: reports/phase2/matchup_temporal.json (aggregates only)

Usage:
    uv run python scripts/analysis_matchup_temporal.py [--skip-a]   # --skip-a: keep part A
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ghost import data as D  # noqa: E402
from ghost.matchup.events import EventConfig, stable_path  # noqa: E402
from ghost.tensors import load_game_set  # noqa: E402
from phase2_annotation_eval import franks_fixed, min_residual, nearest_defender  # noqa: E402

MODEL = "hmm_strat_help"
VERSION = "gdq_v1"
ROOT = Path("data/annotations")
OUT = Path("reports/phase2/matchup_temporal.json")
CANT = -9
LANES = ("hmm_stable", "hmm_raw", "min_residual", "rule_hold", "nearest", "franks_fixed")
REPS, SEED = 2000, 20261127
HOLD = EventConfig().steps(EventConfig().min_hold_s)


def lanes_of(poss: dict, raw: np.ndarray, stable: np.ndarray) -> dict[str, np.ndarray]:
    n = len(poss["off"])
    mr = min_residual(poss)
    return {
        "hmm_stable": stable[:, :n],
        "hmm_raw": np.where(raw[:, :n] >= 5, -1, raw[:, :n]),
        "min_residual": mr,
        "rule_hold": stable_path(mr, np.ones(n, bool), HOLD)[:, :n],
        "nearest": nearest_defender(poss),
        "franks_fixed": franks_fixed(poss),
    }


def changes(lane: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per defender: all changes, and man-to-man changes (both states a man)."""
    a, b = lane[:, :-1], lane[:, 1:]
    ch = a != b
    return ch.sum(1), (ch & (a >= 0) & (b >= 0)).sum(1)


def part_a(cfg: D.DataConfig) -> dict:
    base = cfg.processed_dir / "all"
    test = D.splits(cfg).filter(pl.col("split") == "test")["game_id"].to_list()
    P = pl.read_parquet(base / "possessions.parquet")
    SW = pl.read_parquet(base / "events" / "switches.parquet")
    rows = []
    for gid in sorted(test):
        mp = base / "matchups" / MODEL / f"{gid}.parquet"
        if not mp.exists():
            continue
        M = pl.read_parquet(mp)
        Pg = P.filter(pl.col("game_id") == gid).join(
            M.select(["game_id", "possession_id"]).unique(), on=["game_id", "possession_id"],
            how="semi")  # fmt: skip
        if Pg.height == 0:
            continue
        pt = load_game_set(base / "frames", [gid], Pg)
        sw = SW.filter(pl.col("game_id") == gid)
        for i in range(len(pt)):
            pid = int(pt.possession_id[i])
            n = int(pt.valid[i].sum())
            if n < 2:
                continue
            T = pt.valid.shape[1]
            raw = np.full((5, T), -1, dtype=np.int16)
            Mi = M.filter(pl.col("possession_id") == pid)
            raw[Mi["def_slot"].to_numpy(), Mi["step"].to_numpy()] = Mi["state"].to_numpy()
            st = stable_path(raw, pt.valid[i], HOLD)
            st = np.where(st >= 5, -1, st)
            poss = {"off": pt.off_xy[i, :n], "def": pt.def_xy[i, :n], "ball": pt.ball[i, :n]}
            L = lanes_of(poss, raw, st)
            r = {"game_id": gid, "possession_id": pid, "n_steps": n}
            for k, v in L.items():
                a, m = changes(v)
                r[f"{k}_all"], r[f"{k}_man"] = int(a.sum()), int(m.sum())
                r[f"{k}_any"] = int((a > 0).sum())
            s = sw.filter(pl.col("possession_id") == pid)
            r["switch_b_events"] = s.height
            r["screen_switch_events"] = (
                s.filter(pl.col("event_class") == "screen_switch").height
                if "event_class" in s.columns else 0)  # fmt: skip
            rows.append(r)
    R = pl.DataFrame(rows)
    ndp = 5 * R.height
    sec = float(R["n_steps"].sum() - R.height) / 5  # step transitions / 5 Hz
    out = {"n_possessions": R.height, "n_defender_possessions": ndp,
           "mean_steps": float(R["n_steps"].mean()), "lanes": {}}  # fmt: skip
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, R.height, (REPS, R.height))
    for k in LANES:
        a, m, y = (R[f"{k}_{s}"].to_numpy() for s in ("all", "man", "any"))
        boot = a[idx].sum(1) / (5 * R.height)
        out["lanes"][k] = {
            "changes_per_defender_possession": float(a.sum() / ndp),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "man_to_man_changes_per_defender_possession": float(m.sum() / ndp),
            "changes_per_defender_10s": float(10 * a.sum() / (5 * sec)),
            "share_defender_possessions_with_change": float(y.sum() / ndp),
        }
    out["reference"] = {
        "switch_b_per_defender_possession": float(R["switch_b_events"].sum() / ndp),
        "screen_switch_per_defender_possession": float(R["screen_switch_events"].sum() / ndp),
    }
    return out


def quick_items(cfg: D.DataConfig) -> tuple[list[dict], dict]:
    alloc = json.loads((ROOT / "quick" / VERSION / "allocation.json").read_text())["items"]
    bundle = json.loads((ROOT / "bundles" / f"{VERSION}.json").read_text(encoding="utf-8"))
    by = {(p["game_id"], int(p["possession_id"])): p for p in bundle["possessions"]}
    ans = {}
    for c in ("A1", "A2"):
        f = ROOT / "raw" / f"{c}_{VERSION}_answers.json"
        ans[c] = json.loads(f.read_text(encoding="utf-8"))["answers"]
    base = cfg.processed_dir / "all"
    items = []
    for iid, a in alloc.items():
        if a["task"] != "M":
            continue
        p = by[(a["game_id"], a["possession_id"])]
        n = p["n_steps"]
        mp = base / "matchups" / MODEL / f"{a['game_id']}.parquet"
        Mi = pl.read_parquet(mp).filter(pl.col("possession_id") == a["possession_id"])
        raw = np.full((5, n), -1, dtype=np.int16)
        Mi = Mi.filter(pl.col("step") < n)
        raw[Mi["def_slot"].to_numpy(), Mi["step"].to_numpy()] = Mi["state"].to_numpy()
        st = np.asarray(p["matchup_prelabel"], dtype=int)
        L = lanes_of(p, raw, st)
        items.append({"iid": iid, "stratum": a["category"], "game_id": a["game_id"],
                      "possession_id": a["possession_id"], "t0": p["t_start_ms"],
                      "keyframes": a["keyframes"], "def_ids": [d["id"] for d in p["defense"]],
                      "lanes": L, "ans": {c: ans[c].get(iid) for c in ans}})  # fmt: skip
    return items, by


def part_b(items: list[dict]) -> dict:
    """Did the man change between the two moments? Per analyst and where both agree."""
    res = {}
    for who in ("A1", "A2", "both"):
        recs = []
        for it in items:
            k1, k2 = it["keyframes"][:2]
            for d in range(5):
                vals = []
                for c in ("A1", "A2") if who == "both" else (who,):
                    a = it["ans"][c]
                    if a is None:
                        vals = None
                        break
                    v1, v2 = a["km"][0][d], a["km"][1][d]
                    if v1 is None or v2 is None or v1 < 0 or v2 < 0:
                        vals = None
                        break
                    vals.append((v1, v2))
                if not vals or (who == "both" and vals[0] != vals[1]):
                    continue
                v1, v2 = vals[0]
                r = {"poss": it["iid"], "changed": v1 != v2}
                for k, L in it["lanes"].items():
                    seg = L[d, k1 : k2 + 1]
                    r[f"{k}_changed"] = bool(L[d, k1] != L[d, k2])
                    r[f"{k}_n"] = int((seg[1:] != seg[:-1]).sum())
                    r[f"{k}_ok"] = bool(L[d, k1] == v1 and L[d, k2] == v2)
                recs.append(r)
        R = pl.DataFrame(recs)
        ch = R["changed"].to_numpy()
        polls = R["poss"].to_numpy()
        up = np.unique(polls)
        rng = np.random.default_rng(SEED)
        out = {"n_defender_pairs": R.height, "n_analyst_changed": int(ch.sum()),
               "mean_seconds_between_moments": float(np.mean(
                   [(it["keyframes"][1] - it["keyframes"][0]) / 5 for it in items])),
               "lanes": {}}  # fmt: skip
        boots = [np.concatenate([np.flatnonzero(polls == u) for u in rng.choice(up, up.size)])
                 for _ in range(REPS)]  # fmt: skip
        for k in LANES:
            lc = R[f"{k}_changed"].to_numpy()
            nn = R[f"{k}_n"].to_numpy()
            ok = R[f"{k}_ok"].to_numpy()
            agree = lc == ch
            out["lanes"][k] = {
                "agree_changed": float(agree.mean()),
                "agree_ci95": [
                    float(np.quantile([agree[b].mean() for b in boots], q)) for q in (0.025, 0.975)
                ],  # fmt: skip
                "both_moments_correct": float(ok.mean()),
                "both_correct_ci95": [
                    float(np.quantile([ok[b].mean() for b in boots], q)) for q in (0.025, 0.975)
                ],  # fmt: skip
                "recall_of_changes": float(lc[ch].mean()) if ch.any() else None,
                "false_change_rate": float(lc[~ch].mean()),
                "mean_lane_changes_when_unchanged": float(nn[~ch].mean()),
                "mean_lane_changes_when_changed": float(nn[ch].mean()) if ch.any() else None,
                "share_unchanged_with_any_lane_change": float((nn[~ch] > 0).mean()),
            }
            # spurious changes (lane changes while the analyst saw none) vs the HMM, paired
            if k != "hmm_stable":
                h = R["hmm_stable_n"].to_numpy()
                dd = (nn - h).astype(float)
                bd = [dd[b][~ch[b]].mean() for b in boots]
                out["lanes"][k]["extra_changes_vs_hmm_when_unchanged"] = float(dd[~ch].mean())
                out["lanes"][k]["extra_changes_ci95"] = [float(np.quantile(bd, q))
                                                         for q in (0.025, 0.975)]  # fmt: skip
                da = (R[f"{k}_changed"].to_numpy() == ch).astype(float) - (
                    R["hmm_stable_changed"].to_numpy() == ch)  # fmt: skip
                ba = [da[b].mean() for b in boots]
                out["lanes"][k]["agree_minus_hmm"] = float(da.mean())
                out["lanes"][k]["agree_minus_hmm_ci95"] = [float(np.quantile(ba, q))
                                                           for q in (0.025, 0.975)]  # fmt: skip
        res[who] = out
    return res


def part_c(cfg: D.DataConfig, items: list[dict]) -> dict:
    """Quick-check moments 0-2 s after on-ball screen contact."""
    base = cfg.processed_dir / "all"
    S = pl.read_parquet(base / "analysis" / "onball_screens.parquet")
    out = {}
    for who in ("A1", "A2"):
        hits = {k: [0, 0] for k in LANES}
        hits_scr = {k: [0, 0] for k in LANES}
        n_mom, n_mom_screen = 0, 0
        for it in items:
            a = it["ans"][who]
            if a is None:
                continue
            s = S.filter((pl.col("game_id") == it["game_id"])
                         & (pl.col("possession_id") == it["possession_id"]))  # fmt: skip
            for j, k in enumerate(it["keyframes"][:2]):
                t = it["t0"] + 200 * k
                near = s.filter(
                    (pl.col("t_contact_ms") <= t) & (t - pl.col("t_contact_ms") <= 2000)
                )
                if near.height == 0:
                    continue
                n_mom += 1
                scr = set(near["screened_def_id"].drop_nulls().to_list()
                          + near["screener_def_id"].drop_nulls().to_list())  # fmt: skip
                for d in range(5):
                    v = a["km"][j][d]
                    if v is None or v == CANT:
                        continue
                    is_scr = it["def_ids"][d] in scr
                    n_mom_screen += is_scr
                    for ln, L in it["lanes"].items():
                        hit = int(L[d, k] == v)
                        hits[ln][0] += hit
                        hits[ln][1] += 1
                        if is_scr:
                            hits_scr[ln][0] += hit
                            hits_scr[ln][1] += 1
        out[who] = {
            "moments_within_2s_after_contact": n_mom,
            "screen_defender_moments": n_mom_screen,
            "accuracy_all_defenders": {k: (h[0] / h[1] if h[1] else None) for k, h in hits.items()},
            "n_all_defenders": hits["hmm_stable"][1],
            "accuracy_screen_defenders": {
                k: (h[0] / h[1] if h[1] else None) for k, h in hits_scr.items()
            },  # fmt: skip
        }
    return out


def main() -> None:
    cfg = D.DataConfig.load(game_set="all")
    items, _ = quick_items(cfg)
    rep = {"model": MODEL, "lanes": LANES, "hold_steps": HOLD}
    rep["B_two_moments"] = part_b(items)
    rep["C_after_screen"] = part_c(cfg, items)
    if "--skip-a" in sys.argv and OUT.exists():  # reuse part A (it reads every test game)
        rep["A_stability_test_games"] = json.loads(OUT.read_text())["A_stability_test_games"]
    else:
        rep["A_stability_test_games"] = part_a(cfg)
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
