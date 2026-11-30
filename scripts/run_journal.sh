#!/usr/bin/env bash
# Journal version (AoAS): every analysis behind the journal manuscript and its supplement that is
# not part of `make pipeline-all` or the learned-ghost steps (PART=learned bash
# scripts/pipeline_all.sh). Run from the repository root after those, on game set "all".
#
# CPU only. About 6-8 h on a 16-core laptop, dominated by the ghost-expected help (~2 h, resumable
# per 20 games), the play-level bootstrap with 1,000 draws and the two 9,999-draw wild cluster
# bootstraps (~40 min). Inputs that are not redistributed and must exist locally:
#   * annotation files (data/annotations/raw/): analysis_matchup_temporal, analysis_help_misclassification;
#   * Basketball-Reference awards and box plus-minus: analysis_player_validity;
#   * the final learned ghost, the test arrays and its per-step scores: phase3_sharpness_curve,
#     analysis_conditional_calibration, analysis_visible_help_calibration, analysis_model_agreement.
# Every random draw uses a fixed seed; the seeds below are those of the reported results.
#
# Usage: bash scripts/run_journal.sh            (or one section: SECTION=4 bash scripts/run_journal.sh)
set -euo pipefail
export PYTHONUTF8=1
PY="uv run python"
G=cf_gpu_d128_lr1e-3
CTX=offense_phases
SECTION=${SECTION:-all}
run() { [[ "$SECTION" == all || "$SECTION" == "$1" ]]; }

if run 1; then
  echo "=== 1. help thresholds, selective inference, misclassification, matchups over time, sharpness"
  $PY scripts/analysis_help_threshold.py
  $PY scripts/analysis_help_threshold_band.py
  $PY scripts/analysis_help_extremes.py
  $PY scripts/analysis_help_misclassification.py
  $PY scripts/analysis_matchup_temporal.py
  $PY scripts/analysis_ghost_points_open_mid.py
  $PY scripts/phase3_sharpness_curve.py
  $PY scripts/phase5_predictive_validity.py --context phases --trait dev_ft
  $PY scripts/analysis_ledger_gaps.py
fi

if run 2; then
  echo "=== 2. player measures under the offense-phase specification (excess, PIT, winsorised)"
  $PY scripts/analysis_departure_tails.py --name $G
  bash scripts/run_journal_v21_measures.sh
  $PY scripts/analysis_measure_checks.py
  $PY scripts/analysis_player_validity.py --spec journal
  $PY scripts/analysis_journal_v21_summary.py
fi

if run 3; then
  echo "=== 3. calibration by situation, baselines, model agreement, help state"
  $PY scripts/analysis_conditional_calibration.py
  $PY scripts/analysis_rule_baselines.py
  $PY scripts/analysis_model_agreement.py
  $PY scripts/analysis_matchup_help_state.py
fi

if run 4; then
  echo "=== 4. team-game help panel: dyadic variance and wild cluster restricted bootstrap"
  $PY scripts/analysis_panel_dyadic.py --boot 1999 --seed 20261127
  $PY scripts/analysis_panel_dyadic.py --boot 9999 --seed 20261130 --wcr-only \
    --out reports/analysis/panel_dyadic_b9999.json
  $PY scripts/analysis_ghost_help.py
  $PY scripts/analysis_ghost_help_dyadic.py --boot 1999 --seed 20261129
  $PY scripts/analysis_ghost_help_dyadic.py --boot 9999 --seed 20261130 \
    --out reports/analysis/ghost_help_dyadic_b9999.json
  $PY scripts/analysis_timing_contrast_difference.py
fi

if run 5; then
  echo "=== 5. play-level help timing, 1,000 game-bootstrap draws"
  $PY scripts/analysis_help_timing_matched.py --boot 1000
  $PY scripts/analysis_help_timing_sensitivity.py
fi

if run 6; then
  echo "=== 6. supplement values under the offense-phase specification"
  $PY scripts/analysis_departure_spread.py --spec phases
  $PY scripts/analysis_departure_spread.py --spec ophases
  $PY scripts/phase4_context_time_robustness.py --spec ophases
  $PY scripts/analysis_learned_vs_rule.py --spec ophases
  $PY scripts/phase4_opponent_skill.py --spec ophases
  $PY scripts/phase5_predictive_validity.py --context $CTX --xfg-variant m3d
  $PY scripts/phase5_predictive_validity.py --context $CTX --xfg-variant m3c
fi

if run 7; then
  echo "=== 7. checks: help-likely situations seen by the ghost, without help-state steps, by date"
  # definitions fixed before computing: docs/journal_v33_checks_definitions.md
  $PY scripts/analysis_visible_help_calibration.py
  $PY scripts/analysis_nohelp_variants.py
  for v in _nohelp _excess_nohelp _pit_nohelp; do
    $PY scripts/phase4_reliability.py --context $CTX --ghost learned:$G$v
    $PY scripts/phase4_hier.py --context $CTX --ghost learned:$G$v --cell-variance game_clustered
    $PY scripts/analysis_meta_metrics.py --context $CTX --ghost learned:$G$v
    $PY scripts/phase5_predictive_validity.py --context $CTX --ghost learned:$G$v > /dev/null
  done
  $PY scripts/analysis_nohelp_players.py
  $PY scripts/analysis_measure_checks.py --set nohelp
  for g in learned:$G learned:${G}_excess learned:${G}_pit rule; do
    $PY scripts/phase5_predictive_validity.py --context $CTX --ghost $g --split date > /dev/null
  done
  $PY scripts/analysis_measure_checks.py --set datesplit
fi

if run 9; then
  echo "=== 9. checks of docs/journal_v34_checks_definitions.md"
  $PY scripts/phase5_predictive_validity.py --context $CTX --save-rows > /dev/null
  $PY scripts/phase5_predictive_validity.py --context $CTX --xfg-variant m3h --save-rows > /dev/null
  $PY scripts/analysis_game_bootstrap_prediction.py
  $PY scripts/analysis_timing_class_transitions.py
  $PY scripts/analysis_primary_vs_nearest.py
  $PY scripts/analysis_offense_timing_shares.py
  for v in "" _excess _pit; do
    $PY scripts/phase4_reliability.py --context offense_timing --ghost learned:$G$v
    $PY scripts/phase4_hier.py --context offense_timing --ghost learned:$G$v --cell-variance game_clustered
    $PY scripts/analysis_meta_metrics.py --context offense_timing --ghost learned:$G$v
    $PY scripts/phase5_predictive_validity.py --context offense_timing --ghost learned:$G$v > /dev/null
  done
  $PY scripts/phase5_predictive_validity.py --context offense_timing --ghost learned:$G --trait nll_team > /dev/null
  $PY scripts/phase4_reliability.py --context offense_timing
  $PY scripts/phase4_hier.py --context offense_timing --cell-variance game_clustered
  $PY scripts/analysis_meta_metrics.py --context offense_timing
  $PY scripts/phase5_predictive_validity.py --context offense_timing > /dev/null
  $PY scripts/phase5_predictive_validity.py --context offense_timing --trait dev_ft > /dev/null
  $PY scripts/analysis_journal_v21_summary.py --otiming
  $PY scripts/analysis_measure_checks.py --set otiming
  $PY scripts/analysis_offense_timing_compare.py
fi

if run 8; then
  echo "=== 8. supplement summary, tables and figures"
  $PY scripts/analysis_supp_ophases_values.py
  $PY scripts/make_figures.py
  $PY scripts/make_journal_tables.py
fi
echo "done"
