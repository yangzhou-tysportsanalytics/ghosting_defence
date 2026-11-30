"""Matchup checks for the journal version (2026-11-27).

(a) Help state against the analysts' "nobody" answers. At the quick-check moments, for each
    defender the analyst named a man (attacker slot), "nobody" (-1) or can't tell. The HMM's
    stable path is -1 when the defender is in the help state. Confusion table per analyst:
    analyst nobody / man x HMM help / man; also for the HMM before the hold.
(b) Accuracy against the analysts' agreement: moments where both analysts gave the same answer
    (a practical consensus; the matchup part had no joint review), for every lane.
(c) Fold formation of the cross-fitted models (from games.parquet): games per fold, split mix.

Output: reports/phase2/matchup_help_state.json (aggregates only)

Usage:
    uv run python scripts/analysis_matchup_help_state.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_matchup_temporal as MT  # noqa: E402
from ghost import data as D  # noqa: E402

OUT = Path("reports/phase2/matchup_help_state.json")
CANT = -9


def main() -> None:
    cfg = D.DataConfig.load(game_set="all")
    items, _ = MT.quick_items(cfg)
    rep: dict = {}
    for who in ("A1", "A2"):
        tab = {lane: {"nobody_help": 0, "nobody_man": 0, "man_help": 0, "man_man": 0}
               for lane in ("hmm_stable", "hmm_raw")}  # fmt: skip
        for it in items:
            a = it["ans"][who]
            if a is None:
                continue
            for j, k in enumerate(it["keyframes"][:2]):
                for d, v in enumerate(a["km"][j]):
                    if v is None or v == CANT:
                        continue
                    for lane in tab:
                        h = int(it["lanes"][lane][d, k]) < 0
                        key = f"{'nobody' if v < 0 else 'man'}_{'help' if h else 'man'}"
                        tab[lane][key] += 1
        out = {}
        for lane, t in tab.items():
            n_nob = t["nobody_help"] + t["nobody_man"]
            n_help = t["nobody_help"] + t["man_help"]
            out[lane] = t | {
                "analyst_nobody": n_nob,
                "hmm_help": n_help,
                "recall_of_nobody": t["nobody_help"] / n_nob if n_nob else None,
                "precision_of_help_state": t["nobody_help"] / n_help if n_help else None,
            }
        rep[f"A_{who}"] = out
    # (b) agreed moments
    hits = {lane: [0, 0] for lane in MT.LANES}
    hits_man = {lane: [0, 0] for lane in MT.LANES}
    n_agree = n_both = 0
    for it in items:
        a1, a2 = it["ans"]["A1"], it["ans"]["A2"]
        if a1 is None or a2 is None:
            continue
        for j, k in enumerate(it["keyframes"][:2]):
            for d in range(5):
                v1, v2 = a1["km"][j][d], a2["km"][j][d]
                if v1 is None or v2 is None or CANT in (v1, v2):
                    continue
                n_both += 1
                if v1 != v2:
                    continue
                n_agree += 1
                for lane, L in it["lanes"].items():
                    hit = int(L[d, k] == v1)
                    hits[lane][0] += hit
                    hits[lane][1] += 1
                    if v1 >= 0:
                        hits_man[lane][0] += hit
                        hits_man[lane][1] += 1
    rep["B_agreed_moments"] = {
        "n_both_answered": n_both,
        "n_agreed": n_agree,
        "accuracy": {k: h[0] / h[1] for k, h in hits.items()},
        "accuracy_named_man": {k: h[0] / h[1] for k, h in hits_man.items()},
        "n_named_man": hits_man["hmm_stable"][1],
        "note": "unweighted; the matchup part had no joint review, so agreement is the consensus",
    }
    # (c) folds
    S = D.splits(cfg)
    f = S.group_by(["fold", "split"]).len().sort(["fold", "split"])
    rep["C_folds"] = {
        "games_per_fold": {str(r["fold"]): int(r["len"]) for r in
                           S.group_by("fold").len().sort("fold").iter_rows(named=True)},
        "by_split": [{k: (int(v) if isinstance(v, (int, np.integer)) else v) for k, v in r.items()}
                     for r in f.iter_rows(named=True)],
        "rule": "random by game over all usable games, seed 9, independent of the date split "
        "(nbacore C-009)",
    }  # fmt: skip
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
