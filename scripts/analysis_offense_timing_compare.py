"""Table 3 under the offense-timing shares vs the offense-phase shares (journal version, check C;
docs/journal_v34_checks_definitions.md; 2026-11-30).

Reads the two summaries written by analysis_journal_v21_summary.py (offense_phases from
journal_v21_measures_summary.json, offense_timing from journal_v21_measures_summary_otiming.json)
and the paired differences of analysis_measure_checks.py (main set vs --set otiming); lists every
Table 3 cell old vs new and flags changes at two decimals.

Output: reports/analysis/offense_timing_compare.json

Usage:
    uv run python scripts/analysis_offense_timing_compare.py
"""

from __future__ import annotations

import json
from pathlib import Path

A = Path("reports/analysis")
ROWS = (("excess", "learned", "excess"), ("departure", "learned", "departure"),
        ("density rank (PIT)", "learned", "pit"), ("team-ghost departure", "learned", "team_ghost"),
        ("sag", "rule", "sag_ft"), ("deviation", "rule", "dev_ft"))  # fmt: skip
CELLS = ("rep_within_team", "rep_within_position", "independence", "independence_ci95",
         "pred_xfg", "pred_xfg_within_position", "hier_team_share")  # fmt: skip


def r2(x):
    if isinstance(x, list):
        return [round(float(v), 2) for v in x]
    return None if x is None else round(float(x), 2)


def main() -> None:
    old = json.loads((A / "journal_v21_measures_summary.json").read_text())["offense_phases"]
    new = json.loads((A / "journal_v21_measures_summary_otiming.json").read_text())[
        "offense_timing"
    ]
    rep: dict = {"definitions": "docs/journal_v34_checks_definitions.md", "table3": {},
                 "changed_at_two_decimals": []}  # fmt: skip
    for label, kind, key in ROWS:
        o, n = old[kind][key], new[kind][key]
        row = {}
        for c in CELLS:
            if c not in o:
                continue
            row[c] = {"old": o[c], "new": n.get(c), "old_2dp": r2(o[c]), "new_2dp": r2(n.get(c))}
            if r2(o[c]) != r2(n.get(c)):
                rep["changed_at_two_decimals"].append(f"{label}: {c} {r2(o[c])} -> {r2(n.get(c))}")
        rep["table3"][label] = row
    mo = json.loads((A / "measure_checks.json").read_text())["paired_differences"]
    mn = json.loads((A / "measure_checks_otiming.json").read_text())["paired_differences"]
    rep["paired_differences"] = {
        k: {x: {"old": mo[k][x], "new": mn[k][x]} for x in ("pred", "pred_pos", "rep")}
        for k in ("excess_minus_departure", "pit_minus_departure")
    }
    for k, v in rep["paired_differences"].items():
        for x, d in v.items():
            if r2(d["old"]["difference"]) != r2(d["new"]["difference"]):
                rep["changed_at_two_decimals"].append(
                    f"{k} {x}: {r2(d['old']['difference'])} -> {r2(d['new']['difference'])}"
                )
    (A / "offense_timing_compare.json").write_text(json.dumps(rep, indent=1))
    print("\n".join(rep["changed_at_two_decimals"]) or "no Table 3 cell changes at two decimals")


if __name__ == "__main__":
    main()
