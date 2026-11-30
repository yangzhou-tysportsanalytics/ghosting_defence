# ghost-defense

Matchup inference, ghost defenders and defensive-positioning measures on the public 2015-16 NBA
SportVU tracking data (631 games, October 2015 – January 2016).

This repository contains the code, the aggregate results and a link to the derived data behind
our journal manuscript "Where Would a Typical NBA Defender Stand?" (submitted; derived data
release v1.3), our MIT Sloan Sports Analytics Conference 2027 research paper (release v1.2) and
its earlier abstract. It covers:

- **Possessions and ball handlers**: half-court possession windows at 5 Hz, mapped to one basket.
- **Matchup inference**: the hidden Markov model of Franks et al. (2015), fitted by EM, with
  strong-side / weak-side emission weights and a help (no man) state.
- **Screen defence**: switches and third-defender help on on-ball screens.
- **Rule ghost and deviations**: each defender's league-average position given the offence (the
  fitted mixture of his man, the ball and the rim), per-defender deviation and "sag" toward the
  rim, split-half reliability, and a hierarchical team / within-team decomposition.
- **Learned ghost**: an online masked-completion transformer with a Gaussian-mixture density
  over the defenders: a team ghost (all five hidden) and an individual ghost (one hidden, the four
  real teammates visible). Each component mean is a learned correction to the rule ghost
  (attention over the attackers' rule positions plus an offset, D-022). Deviations are
  cross-fitted over five folds, so no deviation is in-sample. "Online" refers to the offence and
  context: the velocity inputs are central differences and so look 0.2 s ahead. With strictly
  past-only velocities the final model's test NLL rises by 0.017 (team) and 0.053 (individual),
  about 3 % of its advantage over the rule ghost, without retraining; a causally trained
  prototype fits as well as the original (`phase3_lookahead_sharpness.py`, D-031).

Ghosts here are *descriptive*: where a league-average defender would be given the offence, not
where a defender should have been. Player-level numbers describe observed positioning; they are
not a ranking of defenders.

## Results in the journal manuscript and where they come from

Every number printed in the journal manuscript and its supplement is listed, section by section,
with the result file and key it is read from, in
[`docs/manuscript_sources.md`](docs/manuscript_sources.md). The main specification is the
offense-phase context adjustment, with the excess as the primary learned-ghost player measure and
game-clustered hierarchical intervals (D-037, D-038). The analyses that are not part of `make
pipeline-all` or the learned-ghost steps are run by `bash scripts/run_journal.sh` (`make
journal`); tables and figures by `make_journal_tables.py` and `make_figures.py`.

| manuscript | result files | scripts |
|---|---|---|
| §2, Supp. A | `reports/phase1/v1.6_all/possessions_stats.json`, `reports/phase0/data_provenance.json`, `reports/analysis/stopped_clock_windows.json`, `reports/analysis/second_chance_sensitivity.json`, `reports/analysis/ledger_gaps.json` | `phase1_possessions.py`, `data_provenance.py`, `analysis_stopped_clock_windows.py`, `second_chance_sensitivity.sh`, `analysis_ledger_gaps.py` |
| §2.1, Supp. B (matchups, events, video check) | `reports/phase2/v1.6_all/{matchup_fit,em_init_sensitivity,events_summary,screen_rates,event_hmm}.json`, `reports/phase2/quick_check_eval.json`, `reports/phase2/matchup_temporal.json`, `reports/phase2/matchup_help_state.json` | `phase2_matchups.py`, `phase2_em_init_sensitivity.py`, `phase2_events.py`, `phase2_screen_rates.py`, `phase2_event_hmm.py`, `quick_check_eval.py`, `analysis_matchup_temporal.py`, `analysis_matchup_help_state.py` |
| §3, Table 1, Fig. 1, Supp. C–D (references, model, ablations, compute) | `reports/phase3/v1.6_all_gpu_*_eval.json`, `..._final_lookahead_sharpness.json`, `..._final_multimodality.json`, `..._final_slot_coincidence.json`, `reports/phase3/v1.6_all_gpu_compute.json`, `reports/phase3/v1.6_all_model_agreement.json`, `reports/phase4/v1.6_all/conditioned_ghosts_valtest.json`, `paper/figures/learned_ghost_frames.{png,json}` (`...` = `reports/phase3/v1.6_all_gpu_d128_lr1e-3`) | `phase3_train.py` (via `gpu.py`), `phase3_lookahead_sharpness.py`, `phase3_multimodality.py`, `phase3_slot_coincidence.py`, `phase3_compute_summary.py`, `analysis_model_agreement.py`, `analysis_conditioned_ghosts.py`, `make_figure_learned_ghost_frames.py` (needs tracking data) |
| §3.1, Table 2, Fig. 2, Supp. D.2 (fit, calibration, sharpness) | `..._final_test_uncertainty.json`, `reports/phase3/v1.6_all_rule_baselines{,_extended}.json`, `..._final_calibration_by_context.json`, `..._final_conditional_calibration.json`, `..._final_visible_help_calibration.json`, `..._final_sharpness_curve.json`, `reports/phase3/v1.6_all_rule_area_actual_coverage.json`, `reports/phase3/v1.6_all_release_density_baseline_gpu_d128_lr1e-3_final_test.json` (`...` = `reports/phase3/v1.6_all_gpu_d128_lr1e-3`) | `phase3_test_uncertainty.py`, `phase3_rule_baselines.py`, `analysis_rule_baselines.py`, `phase3_calibration_by_context.py`, `analysis_conditional_calibration.py`, `analysis_visible_help_calibration.py`, `phase3_sharpness_curve.py`, `analysis_rule_area_actual_coverage.py`, `analysis_release_density_baseline.py --learned` |
| §4, Table 3, Fig. 3, Supp. E–F (player measures) | `reports/analysis/journal_v21_measures_summary.json`, `reports/analysis/measure_checks{,_nohelp,_datesplit}.json`, `reports/analysis/nohelp_{variants,players}.json`, `reports/analysis/departure_spread{,_ophases}.json`, `reports/analysis/meta_metrics*_ophases.json`, `reports/analysis/player_validity_journal.json`, `reports/analysis/supp_ophases_values.json`, `reports/phase4/v1.6_all/*_ophases*.json`, `reports/phase5/v1.6_all/predictive_validity_ophases*.json`; checks: `reports/analysis/game_bootstrap_prediction.json`, `reports/analysis/primary_vs_nearest.json`, `reports/analysis/offense_timing_{shares,compare}.json`, `reports/analysis/{measure_checks,journal_v21_measures_summary}_otiming.json` and the `*_otiming*` files in `reports/phase4/v1.6_all/`, `reports/phase5/v1.6_all/` | `run_journal_v21_measures.sh` (`phase4_reliability.py`, `phase4_hier.py --cell-variance game_clustered`, `analysis_meta_metrics.py`, `phase5_predictive_validity.py`, all with `--context offense_phases`), `analysis_measure_checks.py`, `analysis_departure_tails.py`, `analysis_nohelp_variants.py`, `analysis_nohelp_players.py`, `analysis_departure_spread.py`, `analysis_player_validity.py --spec journal`, `analysis_journal_v21_summary.py`, `analysis_supp_ophases_values.py`; excess and PIT inputs: `phase4_learned_ghost_spread.py --variants`; checks (definitions in `docs/journal_v34_checks_definitions.md`): `analysis_game_bootstrap_prediction.py`, `analysis_primary_vs_nearest.py`, `analysis_offense_timing_shares.py` and the pipeline with `--context offense_timing`, `analysis_offense_timing_compare.py` |
| §4.3, Supp. E.4–E.6, G (sag, shot model) | `reports/phase4/v1.6_all/{hier,reliability,opponent_skill,context_time_robustness}_ophases*.json`, `reports/phase5/v1.6_all/predictive_validity_{phases,ophases}_m3{d,h,c}.json`, `reports/phase4/v1.6_all/xfg.json`, `reports/analysis/xfg_{defender_variant,subgroup_calibration,open_calibration}.json` | `phase4_opponent_skill.py --spec ophases`, `phase4_context_time_robustness.py --spec ophases`, `phase5_predictive_validity.py --xfg-variant`, `phase4_xfg.py`, `analysis_xfg_defender_features.py`, `analysis_xfg_subgroups.py`, `xfg_open_calibration.py` |
| §5, Table 4, Supp. H–I (help after ball screens) | `reports/analysis/ghost_help.json`, `reports/analysis/ghost_help_dyadic{,_b9999}.json`, `reports/analysis/panel_dyadic{,_b9999}.json`, `reports/analysis/timing_contrast_difference.json`, `reports/analysis/timing_class_transitions.json`, `reports/analysis/help_{threshold,threshold_band,extremes,misclassification,strict_sensitivity,timing,timing_matched,timing_sensitivity,value}.json`, `reports/analysis/team_{game_panel,validity,screen_defense,out_of_sample}.json`, `reports/analysis/corner_help_opportunity.json`, `reports/analysis/help_left_man.json` | `analysis_ghost_help.py`, `analysis_ghost_help_dyadic.py`, `analysis_panel_dyadic.py`, `analysis_timing_contrast_difference.py`, `analysis_timing_class_transitions.py`, `analysis_help_threshold.py`, `analysis_help_threshold_band.py`, `analysis_help_extremes.py`, `analysis_help_misclassification.py`, `analysis_help_strict_sensitivity.py`, `analysis_help_timing.py`, `analysis_help_timing_matched.py --boot 1000`, `analysis_help_timing_sensitivity.py`, `analysis_help_value.py`, `analysis_team_game_panel.py`, `analysis_team_validity.py`, `analysis_team_screen_defense.py`, `analysis_corner_help_opportunity.py`, `analysis_help_left_man.py` |
| Supp. J–K (shot value, sustained departures) | `reports/phase4/v1.6_all/{ghost_points,learned_ghost_points_reliability_cf_gpu_d128_lr1e-3}.json`, `reports/phase4/v1.6_all/breakdowns*.json`, `reports/analysis/ghost_points_open_mid.json`, `reports/ssac27/clip_list_0021500569*.csv` | `phase4_ghost_points.py`, `phase4_learned_ghost_points.py`, `analysis_learned_points_reliability.py`, `phase4_breakdowns.py`, `analysis_ghost_points_open_mid.py`, `ssac_cards.py` |
| tables and figures | `paper/tables/*.tex`, `paper/figures/*.png` | `make_journal_tables.py` (with `journal_v2_items.py`), `make_figures.py` |

## Results in the SSAC 2027 paper (release v1.2) and where they come from

| paper | result | file (generated by) |
|---|---|---|
| §2, App. C | learned ghost on the 126 test games: 50 / 80 / 90 / 95 % regions hold the real defender 50.6 / 79.3 / 88.9 / 94.0 % of the time (individual ghost) | `reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_calibration_by_context.json` (`phase3_calibration_by_context.py`) |
| §2, App. C | 2,000-possession test subsample: 80 % regions average 73 sq ft; the rule ghost's region needs 196 sq ft to reach 80 % | `..._final_lookahead_sharpness.json` (`phase3_lookahead_sharpness.py`), `reports/phase3/v1.6_all_rule_area_actual_coverage.json` (`analysis_rule_area_actual_coverage.py`) |
| §2, App. C | at the shot release, final model vs a single-moment density network: individual NLL 4.36 vs 5.29 | `reports/phase3/v1.6_all_release_density_baseline_gpu_d128_lr1e-3_final_test.json` (`analysis_release_density_baseline.py --learned`) |
| §2, App. A | video check on held-out games: matchup accuracy 0.86 / 0.87 (two analysts, pool-weighted), screen switches confirmed 21 / 25, detected help confirmed 12 / 48 | `reports/phase2/quick_check_eval.json` (`quick_check_eval.py`; sample `select_quick_check.py`; D-036) |
| §3, App. E | sag repeatability 0.96; departure repeatability 0.86 within team, 95 % of it independent of position, height and guarded threat | `reports/analysis/meta_metrics.json`, `reports/analysis/meta_metrics_learned_cf_gpu_d128_lr1e-3.json` (`analysis_meta_metrics.py`); spread check `reports/analysis/departure_spread.json` (D-034) |
| §3, Fig. 4 | player cards | `reports/ssac27/player_cards.csv`, `player_card_candidates.csv` (`ssac_cards.py`), intervals from `reports/phase4/v1.6_all/hier_*_gclust.json` (`phase4_hier.py`) |
| §4, App. D | early help on 28 % of 93,453 on-ball screens; within team, early +5 / late −5 percentage points: −0.96 points per 100 possessions (two-way interval −1.87 to −0.06), −0.78 with opponents fixed (−1.36 to −0.19); threshold curve, censoring, garbage time | `reports/analysis/help_threshold.json` (`analysis_help_threshold.py`), `team_game_panel.json` (`analysis_team_game_panel.py`) |
| §4, App. D | stricter help events (within 8 ft of the handler; ≥ 12 ft from his man; both) | `reports/analysis/help_strict_sensitivity.json` (`analysis_help_strict_sensitivity.py`) |
| §4 | early help vs a team's later points allowed (r = −0.19) | `reports/analysis/team_out_of_sample.json` (`analysis_team_out_of_sample.py`) |
| §4, App. D | strong-side corner help per drive (69 % vs 41 % above the break) | `reports/analysis/corner_help_opportunity.json` (`analysis_corner_help_opportunity.py`) |
| §4, Fig. 6 | team cards | `reports/ssac27/team_cards.csv` (`ssac_cards.py`) |
| §5, App. F | review queue of one game (56 sustained departures → 36 clips) | `reports/ssac27/clip_list_0021500569*.csv` (`phase4_breakdowns.py`, `ssac_cards.py`) |
| §6 | half-court windows starting with the clock stopped > 1 s: 2.4 % | `reports/analysis/stopped_clock_windows.json` (`analysis_stopped_clock_windows.py`) |
| App. G | 2.60 wins per point of net rating per 100 possessions | `reports/analysis/wins_per_point.json` (`analysis_wins_per_point.py`) |

The paper's figures are drawn by `ssac_figures.py` and `ssac_cards.py` from these files;
Figure 1 and Figure C1 need the tracking data (`ssac_figure1.py`,
`make_figure_learned_ghost_frames.py`).

## Results in the abstract and where they come from

| result | file (generated by) |
|---|---|
| 89,245 half-court possessions; ball handler = pbp shooter on 96.6 % of 79,377 shots; pbp clock lags the release by a median 2.0 s | `reports/phase1/v1.6_all/possessions_stats.json` (`phase1_possessions.py`) |
| (man, ball, rim) weights 0.620 / 0.108 / 0.272; strong / weak side | `reports/phase2/v1.6_all/matchup_fit.json` (`phase2_matchups.py`), `paper/tables/franks_weights.tex` |
| same weights from four EM starting points | `reports/phase2/v1.6_all/em_init_sensitivity.json` (`phase2_em_init_sensitivity.py`) |
| switch rate 10.4 % of on-ball screens (3 % ORL – 17 % GSW); third-defender help within 3 s 39–53 % | `reports/analysis/team_screen_defense.{json,csv}` (`analysis_team_screen_defense.py`). `reports/phase2/v1.6_all/screen_rates.json` also reports 10.5 % (`switch_rate`) for the same 93,453 screen groups: it also counts a switch by an off-ball candidate grouped with the on-ball screen (80 groups); its `switch_rate_on_ball_candidates_only` = 10.4 % is the reported definition |
| team help rate vs points allowed r = −0.46 (95 % CI −0.71 to −0.12); without SAS −0.39; switch rate r = −0.17 | `reports/analysis/team_validity.json` (`analysis_team_validity.py`), `paper/figures/help_vs_points.png` |
| play level: helped screens +0.07 points (95 % CI 0.05–0.09) | `reports/analysis/help_value.json` (`analysis_help_value.py`) |
| sag split-half reliability 0.92 within listed position (348 players, ≥ 300 defensive possessions); team share of systematic variation ≈ 8 % | `reports/phase4/v1.6_all/reliability_within_position.json`, `reliability.json` (`phase4_reliability.py`), `hier.json` (`phase4_hier.py`), `paper/figures/reliability_curve.png` |

## Further results (all-phases specification, as in the SSAC paper)

| result | file (generated by) |
|---|---|
| help timing: league median 0.88 s from screen contact; help within 1 s on 28 % of on-ball screens; team early-help rate vs points allowed r = −0.41 (95 % CI −0.67 to −0.06) | `reports/analysis/help_timing.json` (`analysis_help_timing.py`) |
| restricted to likely-real screens (nbacore `screen_confidence`): help vs points r = −0.48 (≥ 0.5), −0.51 (top half) | `reports/analysis/help_timing.json` → `confidence_sensitivity` |
| phases (pre-screen, screen, help, closeout, recovery; D-020): mean sag in help +2.18 ft | `reports/phase4/v1.6_all/phase_context_{A,B}.json` (`phase4_phase_context.py`) |
| main specification (context adjustment with phase shares, D-021): sag reliability within listed position 0.925; team share 7.4 % (95 % interval 7.1–7.8 %) | `reliability_phases.json`, `reliability_within_position_phases.json`, `hier_phases.json` in `reports/phase4/v1.6_all/`, `paper/figures/reliability_curve_phases.png` |
| predictive validity: per ft of the primary defender's sag in the 2 s before the release, the nearest defender is 0.15 ft farther at the release; player sag on one half of the games predicts shooter-aware xFG allowed on the other half (Spearman 0.29; 0.16 / 0.13 within listed position) | `reports/phase5/v1.6_all/predictive_validity{,_phases}.json` (`phase5_predictive_validity.py`) |
| second-chance possessions included (+3.8 % half-court possessions): reliability, team share, player effects (r = 0.9997) and the team help / points association unchanged | `reports/analysis/second_chance_sensitivity.json` (`second_chance_sensitivity.sh`, `compare_second_chance.py`) |

## Learned ghost (all-phases specification, as in the SSAC paper)

| result | file (generated by) |
|---|---|
| model choice: d_model 128, 4 blocks, lr 1e-3 (1.16 M parameters), lowest mean validation NLL of a pre-specified sweep; anchored head kept (D-026) | `reports/phase3/v1.6_all_gpu_*_eval.json` (`phase3_train.py` via `gpu.py`) |
| test games (17,526 possessions): team-ghost NLL 6.074 vs rule ghost 6.610; individual-ghost NLL 4.260 vs 6.348; position error 5.46 / 4.71 ft vs 6.08 / 8.18 ft | `reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_eval.json`, `paper/tables/ghost_vs_baseline_gpu_d128_lr1e-3_final.tex` |
| calibration on test (all 17,526 possessions): coverage of the 50 / 80 / 90 / 95 % regions 50.6 / 79.3 / 88.9 / 94.0 % (individual), 49.4 / 79.7 / 90.3 / 95.6 % (team); 93.7 % at the shot release, 94.2 % around screens (individual, 95 %); game-bootstrap intervals in the file. (`..._final_eval.json` holds the coverage of the first 256 test possessions only.) | `..._final_calibration_by_context.json` → `game_bootstrap` (`phase3_calibration_by_context.py`), `paper/figures/ghost_calibration*.png` |
| ablations (validation NLL team / individual): unanchored 5.757 / 4.332, L2 loss 6.566 / 5.332, lineup-conditioned 6.058 / 4.246, team-conditioned 6.049 / 4.221; conditioned ghosts not used as the reference (D-028) | `reports/phase3/v1.6_all_gpu_d128_lr1e-3_{noanchor,l2,lineup,scheme}_eval.json`, `reports/phase4/v1.6_all/conditioned_ghosts_valtest.json`, `paper/figures/ghost_ablations.png` |
| at the shot release, against single-moment density networks fitted on the same moment: individual task 4.31 vs 5.29, team task 6.03 vs 6.13 (rule ghost 6.57 / 6.41), with the cross-fitted ghost; with the final model (trained on training games only, as in the SSAC paper) 4.36 vs 5.29 and 6.03 vs 6.13 | `reports/phase3/v1.6_all_release_density_baseline.json`, `..._gpu_d128_lr1e-3_final_test.json` (`analysis_release_density_baseline.py`), `paper/figures/release_density_baseline.png` |
| player effects of the individual-ghost deviation: within-team split-half reliability 0.86 (within position 0.89); independence of position, height and the threat of the men guarded 0.95 (sag 0.31) | `reports/phase4/v1.6_all/reliability_learned_cf_gpu_d128_lr1e-3_phases.json`, `reports/analysis/meta_metrics_learned_cf_gpu_d128_lr1e-3.json`, `paper/figures/learned_vs_rule_reliability.png` |
| compute: 17.1 hours on one MIG slice (3/7) of an NVIDIA H100, in jobs under 3 h | `reports/phase3/v1.6_all_gpu_compute.json` (`phase3_compute_summary.py`) |

## Robustness and checks (all-phases specification, as in the SSAC paper)

| result | file (generated by) |
|---|---|
| meta-metrics (Franks et al. 2016): sag discrimination 0.98, stability between early and late games 0.95, independence of position, height and guarded threat 0.31 | `reports/analysis/meta_metrics.json` (`analysis_meta_metrics.py`) |
| early help vs the rest, xFG of the shot: robust to an unmeasured confounder three times as strong as the strongest covariate (E-value 1.76); the points and early-vs-late comparisons are not | `reports/analysis/help_timing_sensitivity.json` (`analysis_help_timing_sensitivity.py`) |
| xFG by shooter subgroup on test: overall calibration slope 0.98; the 50 highest-volume shooters under-predicted by 2.2 points | `reports/analysis/xfg_subgroup_calibration.json` (`analysis_xfg_subgroups.py`) |
| xFG with the nearest defender's height and closing speed: test log loss 0.6553 → 0.6521; the player-level sag – xFG-allowed association disappears within position once the defender's height is credited | `reports/analysis/xfg_defender_variant.json`, `reports/phase5/v1.6_all/predictive_validity_phases_m3{d,h,c}.json` |
| help by the man left: 18.0 helps per 1,000 steps guarding a corner man vs 10.4 above the break and 8.0 inside, independent of the corner man's three-point attempt rate | `reports/analysis/help_left_man.json` (`analysis_help_left_man.py`) |

Breakdown events (D-015) use a possession-level threshold (D-023: the worst fifth of
possessions); `phase4_breakdowns.py` computes them against the rule ghost for reference only, and
they are reported against the learned ghost (D-020).

Design choices are listed in `docs/decisions.md`; the tracking-data format in `docs/data_schema.md`.

**xFG as a separate component.** The expected field-goal models (`ghost.xfg`) can be installed
and refitted on their own, without tracking data: tag `xfg-v1.0`, release asset
`ghost-xfg-v1.0.zip`, light dependencies. See `docs/xfg.md`.

## Data

1. **Raw data (not redistributed).** SportVU tracking logs: github.com/linouk23/NBA-Player-Movements.
   Play-by-play: github.com/sumitrodatta/nba-alt-awards. Their licence is unclear, so this
   repository does not re-host them.
2. **nbacore data layer.** Cleaning, events, possession ledger and the fixed train / val / test
   split come from [nbacore](https://github.com/yangzhou-tysportsanalytics/nbacore), tag
   `data-v1.6`. Its public derived tables (no player or ball tracks):
   [release data-v1.6](https://github.com/yangzhou-tysportsanalytics/nbacore/releases/tag/data-v1.6),
   package `nbacore-derived-v1.6-shot-p1`,
   zip sha256 `d44a4a92f584204f10972d56a3ed5c3c9cc278df39fbe53d5c305aacd7c0a92f`,
   `MANIFEST.json` sha256 `1551d916078c58df702cf9d32a438eed6c54e48a3c1accd4fd582ae0db855fda`.
3. **Derived data of this project.** [Release data-v1.3](https://github.com/yangzhou-tysportsanalytics/ghosting_defence/releases/tag/data-v1.3),
   file `ghost-defense-derived-v1.3.zip` (231,306,579 bytes,
   sha256 `a9303612b7edb5b66d02b05b5b888434dc2b619bb17559ece2c1d4eb59e0aefa`; `MANIFEST.json` sha256 `e68304e2e6cdd61b66e9f6ac48746b5cd6c6cdf5f713d6e2b81d938a6978650e`):
   possession index, per-step matchup labels, switch / help / closeout events, per-(possession,
   defender) deviations, on-ball screens, shots with xFG features, rule-ghost shot values, and
   the team / player result tables, the trained learned-ghost models and the anonymised answers
   of the video check. Release v1.3 (journal manuscript) adds the per-(possession, defender)
   excess and PIT of the learned ghost (also without the help-state steps), the player effects
   under the offense-phase specification, the ghost-filtered help events and the expected help
   spots; the files of v1.2 are unchanged except the video-check summary (one added key). See
   `README_DATA.md` inside the zip. No player or ball tracks; the only point coordinates are
   shot locations. Release data-v1.2 (SSAC paper) stays available.

## Reproducing

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.12, about 3 h on a 16-core laptop CPU for
the full season, except the learned ghost. Training the learned ghost needs a GPU (17 hours on
one H100 MIG slice); `scripts/gpu.py` runs it as resumable steps, also in short Slurm jobs
(`scripts/slurm_ghost.sbatch`), and `scripts/gpu.py selftest` checks every step on a few batches.

Use the current `main` branch. The commit tagged `data-v1.1` locks an earlier nbacore commit
that is no longer in nbacore's public history (the code is the same; only comments changed), so
installing from that tag may fail. The `data-v1.1` derived-data package is unchanged and
remains valid.

```bash
uv sync
uv run pytest -q
```

The pipeline reads per-frame tracking data, which is not distributed: build the nbacore data
release `v1.6` from the raw logs with the nbacore code (see its README), then point
`NBA_DATA_ROOT` at it:

```bash
export NBA_DATA_ROOT=/path/to/nba_data
bash scripts/pipeline_all.sh          # or: make pipeline-all
PART=learned bash scripts/pipeline_all.sh   # learned-ghost results (needs the trained models)
bash scripts/run_journal.sh           # or: make journal (journal-only analyses)
make figures
```

Without the tracking data, the team- and player-level results can be recomputed from the
derived-data package (e.g. the team correlations from `team_screen_defense.csv` and
`team_points_allowed.csv`; reliability from `rule_ghost_deviations.parquet`).

## Pipeline steps

Scripts are numbered by pipeline stage (`phase1_…` to `phase5_…`); each stage reads the outputs
of the previous one. `scripts/pipeline_all.sh` runs them in dependency order.

| stage | script | what it does |
|---|---|---|
| 1. Possessions | `phase1_possessions.py` | half-court possession windows (midcourt crossing → shot release / turnover / foul), mapped to one basket, resampled to 5 Hz; ball handler per frame |
| 2. Matchups and events | `phase2_matchups.py` | fits the matchup HMM (EM) and labels who guards whom at every step |
| | `phase2_em_init_sensitivity.py` | refits the HMM from several starting points (robustness of the weights) |
| | `phase2_events.py` | changes of matchup and help events |
| | `phase2_screen_events.py` | links matchup changes to screens (screen switches) and finds closeouts |
| | `phase2_screen_rates.py` | switch rates per screen |
| 3. Learned ghost | `phase3_export_arrays.py` | packs the model inputs per split (private: contains positions) |
| | `phase3_train.py` | trains / evaluates the ghost model (league, lineup or scheme; cross-fitting folds) |
| | `phase3_gpu.sh` | GPU stages: check, smoke, sweep, final (test once), ablation, conditions, cross-fitting, deviations |
| | `phase3_multimodality.py`, `phase3_overlay.py` | multimodality at screens; overlay videos (kept private) |
| 4. Deviations and models | `phase4_rule_ghost.py` | league-average rule ghost; per-defender deviation and sag |
| | `phase4_learned_ghost_dev.py` | out-of-fold learned-ghost deviations (negative log density, distance to the nearest mode) |
| | `phase4_phase_context.py` | phases of each defender-step and help-geometry descriptors |
| | `phase4_reliability.py` | split-half reliability, stability curves, team vs player variance (`--context phases`: main specification) |
| | `phase4_hier.py` | hierarchical model: team means and within-team player effects with intervals (`--context phases`) |
| | `phase4_breakdowns.py` | breakdown events (reference computation on the rule ghost) |
| | `phase4_xfg_data.py`, `phase4_xfg.py` | shot table and expected field-goal (xFG) model |
| | `phase4_ghost_points.py` | xFG at real vs ghost defender positions |
| 5. Validation | `phase5_predictive_validity.py` | deviations before the shot vs openness and xFG at the release; out-of-sample player level |
| Analyses | `analysis_team_screen_defense.py` | team switch and help rates on on-ball screens |
| | `analysis_team_validity.py` | team rates vs points allowed, with robustness and intervals |
| | `analysis_help_timing.py` | help delay after screen contact, early-help rates, screen-confidence sensitivity |
| | `analysis_help_value.py` | play-level association of help with points and shot quality |
| | `analysis_player_validity.py` | player measures vs public defensive metrics |
| Sensitivity | `second_chance_sensitivity.sh` | reruns the chain with second-chance possessions (`build_windows_second_chance.py`) and compares (`compare_second_chance.py`) |
| Video check | `select_quick_check.py`, `make_quick_check.py`, `make_quick_adjudication.py` | sample and offline pages of the held-out video check (`tools/quick_check/`; pages contain positions and are not distributed) |
| | `quick_check_eval.py` | matchup accuracy and event precision against the two analysts and their consensus |
| Outputs | `make_figures.py` | figures and tables in `paper/` |
| | `ssac_figures.py`, `ssac_cards.py`, `ssac_figure1.py` | figures, cards and the review queue of the SSAC paper |
| | `build_derived_release.py`, `check_release.py` | derived-data package and its no-tracks check |

Results are written to `reports/<stage>/<data version>_<game set>/`, e.g.
`reports/phase4/v1.6_all/` = stage 4 on nbacore data v1.6, all games; team and player analyses
go to `reports/analysis/`.

## Repository layout

```
src/ghost/        package: possessions, tensors, matchup HMM and events, ghost models, xFG,
                  hierarchical model
scripts/          one entry point per step; pipeline_all.sh runs them in order
configs/          data version pin and game sets
reports/          aggregate results (JSON / CSV / PNG), no coordinates
paper/            figures and tables generated by scripts/make_figures.py
docs/             design decisions, data schema
tests/            unit tests (tests that need local data are skipped without it)
```

## Data and terms

- Code: MIT licence (`LICENSE`).
- Underlying tracking and play-by-play data © NBA / NBA.com. Derived tables are shared for
  research reproducibility.
- FiveThirtyEight RAPTOR (CC BY 4.0) is used for validation, via the nbacore package; credit
  FiveThirtyEight. Basketball-Reference metrics used for validation are not redistributed.
