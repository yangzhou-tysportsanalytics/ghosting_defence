#!/usr/bin/env bash
# Journal version (D-038): player measures under the offense-phase specification.
# Learned-ghost variants: departure (the base ghost, also carries the team-ghost NLL), excess,
# PIT, winsorised departure; rule ghost: sag and deviation. Then the unadjusted checks.
# Usage: bash scripts/run_journal_v21_measures.sh   (from the repository root; CPU, ~1-2 h)
set -euo pipefail
export PYTHONUTF8=1
PY="uv run python"
G=cf_gpu_d128_lr1e-3
CTX=offense_phases

for v in "" _excess _pit _wins; do
  echo "=== learned:${G}${v}"
  $PY scripts/phase4_reliability.py --context $CTX --ghost learned:${G}${v}
  $PY scripts/phase4_hier.py --context $CTX --ghost learned:${G}${v} --cell-variance game_clustered
  $PY scripts/analysis_meta_metrics.py --context $CTX --ghost learned:${G}${v}
  $PY scripts/phase5_predictive_validity.py --context phases --ghost learned:${G}${v} > /dev/null
  $PY scripts/phase5_predictive_validity.py --context $CTX --ghost learned:${G}${v} > /dev/null
  $PY scripts/phase5_predictive_validity.py --context $CTX --ghost learned:${G}${v} --xfg-variant m3h > /dev/null
done
echo "=== team ghost"
$PY scripts/phase5_predictive_validity.py --context $CTX --ghost learned:${G} --trait nll_team > /dev/null
$PY scripts/phase5_predictive_validity.py --context $CTX --ghost learned:${G} --trait nll_team --xfg-variant m3h > /dev/null
echo "=== rule ghost"
$PY scripts/phase4_reliability.py --context $CTX
$PY scripts/phase4_hier.py --context $CTX --cell-variance game_clustered
$PY scripts/analysis_meta_metrics.py --context $CTX
for t in sag_ft dev_ft; do
  $PY scripts/phase5_predictive_validity.py --context phases --trait $t > /dev/null
  $PY scripts/phase5_predictive_validity.py --context $CTX --trait $t > /dev/null
  $PY scripts/phase5_predictive_validity.py --context $CTX --trait $t --xfg-variant m3h > /dev/null
done
echo "=== no adjustment (excess, PIT)"
for v in _excess _pit; do
  $PY scripts/phase4_reliability.py --context none --ghost learned:${G}${v}
  $PY scripts/analysis_meta_metrics.py --context none --ghost learned:${G}${v}
  $PY scripts/phase5_predictive_validity.py --context none --ghost learned:${G}${v} > /dev/null
done
echo "done"
