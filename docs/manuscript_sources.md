# Sources of the numbers in the journal manuscript

For each section of the manuscript and its supplement, the result files (and, where useful, the
keys inside them) that every printed number is read from, as recorded next to the text while it
was written (draft v5.3; the notes of the checks of 2026-11-30 were added from the result
files). Paths are relative to the repository root. A file named without a directory is in
`reports/phase4/v1.6_all/`, `reports/phase5/v1.6_all/`, `reports/analysis/` or `reports/phase3/`
(`git ls-files | grep <name>` finds it). Braces list variants, e.g. `predictive_validity_ophases{,_learned_cf_gpu_d128_lr1e-3}`.
The script that writes each file is named in its docstring and in the README tables;
`bash scripts/run_journal.sh` reruns the journal-only analyses after `make pipeline-all` and the
learned-ghost steps. Tables are written by `scripts/make_journal_tables.py` and
`scripts/make_figures.py` into `paper/tables/`, figures into `paper/figures/`.


## Abstract

- as in the body; difference of contrasts: reports/analysis/timing_contrast_difference.json

## 2. Tracking data and defensive assignments

- reports/phase1/v1.6_all/possessions_stats.json; Supplement A.3 (89,245 → 92,613, +3,368)

## 2.1 Who guards whom?

- reports/phase2/v1.6_all/matchup_fit.json; em_init_sensitivity.json; reports/phase2/quick_check_eval.json; reports/phase2/matchup_temporal.json; reports/phase2/matchup_help_state.json; video check as Supplement B.3 (0.86 [0.82, 0.90], 0.87 [0.83, 0.91], 0.88, kappa 0.85, n = 379; switches per defender-possession 0.98 / 2.12, with 1 s hold 0.89 / 1.07; help state 12–20 % at "nobody")

## 3. Two references for a defender's position

- v1.6_all_gpu_d128_lr1e-3_final_lookahead_sharpness.json (past-only velocities +0.053 individual; RMSE 4.71 → 4.88); reports/phase3/v1.6_all_model_agreement.json (player-mean excess 0.991, 333 players); Supplement D.3 (coincident slots 21 % vs 6 %)

## 3.1 Does the learned reference put defenders in the right part of the court?

- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_test_uncertainty.json; reports/phase3/v1.6_all_rule_baselines_extended.json (scripts/analysis_rule_baselines.py); calibration_by_context.json (learned coverage, 256 draws)
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_sharpness_curve.json (ratio 2.44 [2.22, 2.72]; 1.44–5.88; conformal 1.43–6.78); v1.6_all_release_density_baseline_gpu_d128_lr1e-3_final_test.json (5.29 vs 4.36)
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_conditional_calibration.json (help state 0.0506, 0.766; excluding 0.945; teams 74.5–83.0 %; directional PIT); reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_visible_help_calibration.json (R1: (a) 0.796 / 0.937, help 3.2 %; (b) 0.799 / 0.940, 2.5 %; (c) 0.808 / 0.945, 2.4 %)

## 4.2 Comparing players across games

- reports/analysis/journal_v21_measures_summary.json; reports/analysis/measure_checks.json; paper/tables/measures_summary.tex

## 4.3 Sag, role and shot quality

- Supplement E.4–E.6 (Table S17: 0.92 / 0.85 at 100 possessions); journal_v21_measures_summary.json (position share 0.473); hier_ophases_gclust.json (7.8 % [7.1, 8.6]; 349 cells, one player traded); predictive_validity_phases*.json (0.45 / 0.43; 0.29 / 0.29; 0.15 / 0.13; with height −0.02 / 0.00)
- reports/analysis/primary_vs_nearest.json share_agree (0.790: primary = nearest defender on 79 % of 47,950 attributed shots); player_level.sag.xfg_m3_agreeing_shots, xfg_m3h_agreeing_shots (pattern on the agreeing shots; scripts/analysis_primary_vs_nearest.py)

## 4.4 What changes when the entropy is removed?

- departure_spread.json (r2 0.281 / 0.203); measure_checks.json (corr 0.056; role share of entropy 0.74; +0.077 [0.044, 0.113]; outcome reliability 0.33 [0.22, 0.44]; disattenuated 0.337 [0.170, 0.504]); journal_v21_measures_summary.json (rank corr with departure effects 0.942); predictive_validity_phases_m3h*.json (0.33 / 0.22); measure_checks_datesplit.json (0.21 [0.09, 0.33], 278; +0.084 [0.037, 0.130]); nohelp_players.json (0.988; 0.53 / 0.49); measure_checks_nohelp.json (+0.097 [0.058, 0.141])
- predictive_validity_phases_learned_cf_gpu_d128_lr1e-3.json (0.32 ft, 1.27 pp per SD); predictive_validity_phases_nodef_learned_cf_gpu_d128_lr1e-3.json (0.66); player_validity_journal.json (excess p 0.007)
- reports/analysis/game_bootstrap_prediction.json paired_differences.excess_minus_departure.pooled.{ci95 [0.039, 0.090], bc_ci95 [0.065, 0.109]} (games resampled within each half, 2,000 draws, conditional on the fitted ghosts and shot model; scripts/analysis_game_bootstrap_prediction.py)

## 5. Help after a ball screen

- reports/analysis/ghost_help.json (kept 0.130; early help 6.5 % vs 28.0 %; consensus 3/4, Wilson [0.30, 0.95]; raw 10/41; analysts 1/4 and 3/4); video check: Supplement B.3 (21/25; 12/48, [0.15, 0.39]; 24 % and 63 %)

## 5.1 Help timing and points allowed within teams

- reports/analysis/ghost_help_dyadic.json (filtered) and panel_dyadic.json (raw), as paper/tables/help_ghost_filtered.tex and help_panel_dyadic.tex
- reports/analysis/timing_contrast_difference.json (+3.26 [1.72, 4.81]; +2.59 [0.45, 4.73]; CGM +3.26 [0.33, 6.20], +2.59 [−0.39, 5.58]); Supplement H.7 (36 %; −1.28 [−2.75, 0.18]; −0.87 [−1.81, 0.07]; selection-adjusted p 0.14 / 0.042); ghost_help_dyadic_b9999.json (p 0.49 / 0.49, 0.48 / 0.49); team_validity.json (r −0.46 [−0.71, −0.12], Bonferroni 0.059)
- reports/analysis/timing_class_transitions.json counts_raw_x_filtered (early: 6,052 early / 747 late / 19,406 none of 26,205 = 74 % none, 2.9 % late; late: 4,200 late / 14,391 none of 18,591 = 77 % none; 747 = 0.8 % of 93,453 screens); panel_without_early_to_late.filtered.team_fe.early_minus_late (+0.97 [−1.75, 3.69]) (scripts/analysis_timing_class_transitions.py)

## A.1 Data

- reports/phase1/v1.6_all/possessions_stats.json n_games
- reports/analysis/stopped_clock_windows.json share_stopped_start_gt_1s 0.0236
- possessions_stats.json shot_time.release_minus_pbp_s_quantiles (0.05: −3.84, 0.5: −2.0, 0.95: −0.2); cropped_frac 0.0144
- possessions_stats.json n_halfcourt_v1, n_transition, per_game_halfcourt_mean, terminal_type_counts, duration_s_quantiles
- possessions_stats.json handler_frame_coverage_mean 0.8385
- possessions_stats.json games_by_split, halfcourt_by_split; reports/analysis/team_validity.json fixed_split
- reports/phase0/data_provenance.json regular_season_games_in_period 661, games_used 631, missing_by_reason, games_per_team_min_max [38, 45], raw_archives.n_matching_upstream_git_sha 636; reports/phase0/raw_checksums.csv

## A.2 Data and code availability

- second, independent rebuild of all rule-ghost results and learned-ghost deviation analyses from the tracking data (2026-10-24), after fixing the resampling order of the player bootstrap and the cell order of the hierarchical model; the commands are in Makefile (pipeline-all) and scripts/pipeline_all.sh

## A.3 Second-chance sensitivity

- reports/analysis/second_chance_sensitivity.json windows, main, with_sc, player_effects_main_vs_with_sc (max_abs_change_ft sag 0.055 base / 0.057 main), deviation_by_possession_type_with_sc

## B.1 Matchup inference

- reports/phase2/v1.6_all/matchup_fit.json n_fit_train, n_eval_val; em_init_sensitivity.json fits.*.init, n_train_possessions

## B.2 Screen-defense events and validation sample

- reports/phase2/v1.6_all/screen_rates.json caveat
- reports/phase2/v1.6_all/events_summary.json config (help_leave_ft 6, help_speed_fts 3, help_zone_ft 20, help_min_s 0.4, co_far_ft 8, co_near_ft 4, co_window_s 1, co_speed_fts 8)
- reports/phase2/quick_check_eval.json by_annotator.*.matchups.{counts (possessions 40; defender_moments 394 / 385; cant_tell 6 / 15; by_stratum 10/10/8/6/6), weights}, consensus.{n_reviewed 42, n_unresolved 0}, agreement; scripts/phase2_annotation_eval.py (BASELINES min_residual, nearest_defender, franks_fixed; possession bootstrap 2,000 draws, seed 9); docs/decisions.md D-036 (moments: one in each half, from 0.6 s; the earlier design had not started)
- reports/phase2/quick_check_eval.json (version gdq_v1, split test, annotators A1 / A2, consensus); design: docs/decisions.md D-036

## B.3 Pipeline components: possessions, matchups and shot model

- possessions_stats.json handler_vs_shooter.match_frac 0.9659, n_shot_possessions 79377, has_handler_frac 0.9977
- matchup_fit.json models.hmm.params (gamma.all 0.6198/0.1081/0.2721, sigma_ft 3.216, rho 0.9839); models.hmm_strat_help.params (strong 0.6438/0.1010/0.2552, weak 0.5831/0.0959/0.3209, help_lam 0.6654)
- matchup_fit.json models.*.val_loglik_per_obs
- em_init_sensitivity.json fits.*.gamma, iterations; max_abs_spread_across_inits [0,0,0]
- matchup_fit.json models.hmm.at_shot (assigned_is_nearest 0.8483, assigned_dist_ft_median 4.1984, nearest_dist_ft_median 4.0741)
- reports/phase2/matchup_temporal.json A_stability (lanes hmm_stable, hmm_raw, franks_fixed, rule_hold, min_residual, nearest), B_two_moments.{A1, A2} (n_defender_pairs 167 / 169; n_analyst_changed 42 / 32; mean_seconds_between_moments 4.77; mean_lane_changes_when_unchanged; paired differences)
- reports/phase2/quick_check_eval.json by_annotator.{A1, A2}.matchups.{hmm_pool_weighted 0.861 / 0.867, min_residual_pool_weighted 0.862 / 0.862, franks_fixed_pool_weighted 0.862 / 0.874, nearest_defender_pool_weighted 0.718 / 0.715, hmm_minus_best_baseline −0.0025 [−0.025, 0.015] / −0.0026 [−0.016, 0.011]}, agreement.matchups (0.876, kappa 0.849, n 379)
- reports/phase2/quick_check_eval.json consensus.{switch 21/25, help 12/48 by stratum, help_lenient 17/48, stunts 4}, by_annotator.*.help (12/50, 31/49; stunts 6 / 19), agreement.events (0.68, kappa 0.40, n 88), consensus.no_event (help 1/8, switch 1/6)
- xfg.json models.*.test; effect_plus_2ft_catch_shoot_above3

## B.4 Event-dependent switching in the matchup model

- reports/phase2/matchup_temporal.json (scripts/analysis_matchup_temporal.py) A_stability, B_two_moments, C_after_screens
- reports/phase2/v1.6_all/event_hmm.json patterns_val.{none 0.0163, screen+involved 0.0274, screen+involved+pass+drive 0.0578}.switch_prob_per_step_event_dependent; val_loglik_gain_per_obs 0.00119; models.{constant_rho, event_dependent}.val.{switch_b_per_possession 2.9358 / 2.9622, switch_b_share_within_1s_of_screen 0.5195 / 0.5249}; lr_statistic_train 12421.2; constant_rho val_loglik_per_obs −5.03555 reproduces hmm_strat_help

## C.1 Rule ghost and deviations

- reports/phase4/v1.6_all/reliability.json, reliability_phases.json metrics.*.context_r2 (sag 0.098 / 0.128; dev 0.149 / 0.1549)
- reports/analysis/offense_timing_shares.json man_steps_in_indicator_by_priority_label.{screen.share_reassigned_help_closeout_recovery 0.119, pre_screen 0.023} (scripts/analysis_offense_timing_shares.py)
- reports/analysis/offense_timing_compare.json table3.*.{old, new} and changed_at_two_decimals (departure independence 0.95 → 0.94, pooled prediction 0.16 / 0.05 → 0.15 / 0.05; every cell within 0.01); measure_checks_otiming.json paired_differences.excess_minus_departure.pred (0.079); journal_v21_measures_summary_otiming.json offense_timing.rule.sag_ft.hier_team_share (7.8 %) (context offense_timing of scripts/phase4_reliability.py; scripts/analysis_offense_timing_compare.py)

## C.2 Score, clock and garbage time

- reports/phase4/v1.6_all/context_time_robustness.json metrics.sag_ft.with_score_and_clock (0.9242, team share 0.0775, r 0.9999); garbage_time_dropped (sag 0.9208, dev 0.9114, share_rows_dropped 0.0564, r 0.9993)

## D.1 Learned ghost

- src/ghost/ghost/model.py, dataset.py, train.py; final_eval.json config); velocity look-ahead: src/ghost/possession/resample.py _velocity
- reports/phase3/v1.6_all_gpu_{d64_lr3e-4, d64_lr1e-3, d128_lr3e-4, d128_lr1e-3}_eval.json val_team.slot_mixture_nll_ft, val_individual.nll_ft; v1.6_all_gpu_d128_lr1e-3_final_eval.json n_params 1161618. Decision: D-026.

## D.2 The rule and learned ghosts

- paper/figures/learned_ghost_frames.json (window_uid 0021500569:454 and 0021500639:392; eligible screens 648 with a switch, 4,298 without; NLL bounds 3.61–4.67; screen_confidence ≥ 0.81; ≥ 1.4 s after contact); scripts/make_figure_learned_ghost_frames.py; D-029
- reports/phase3/v1.6_all_rule_baselines.json test.* (6.6104, 6.0763, individual_leftover nll 6.3479, rmse 8.1779, sigma 5.8516)
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_test_uncertainty.json metrics.*.{estimate, ci95, design_effect_vs_independent_possessions, effective_possessions}, differences.*; max_abs_deviation_from_eval 2e-8
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_eval.json test.{team.slot_mixture_nll_ft 6.0744, individual.nll_ft 4.2600, team.rmse_ft 5.4608, individual.rmse_ft 4.7145, baseline_attacker_mixture, baseline_individual_leftover}
- reports/phase3/v1.6_all_rule_baselines_extended.json (scripts/analysis_rule_baselines.py); reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_sharpness_curve.json key extended (scripts/phase3_sharpness_curve.py)
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_conditional_calibration.json (scripts/analysis_conditional_calibration.py), keys by group, pit_hist_16, coverage_curve, directional PIT
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_visible_help_calibration.json (scripts/analysis_visible_help_calibration.py; regroups the per-step file of the conditional calibration; definitions docs/journal_v33_checks_definitions.md); R1 for (a)–(c), R0 for (b): 494,757 steps; (a) 531,782 steps; (b) 240,429; (c) 188,127, 14,155 excluded
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_sharpness_curve.json (scripts/phase3_sharpness_curve.py; same 2,000 possessions, seed and grid as Table S5b)
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_lookahead_sharpness.json sharpness.{learned_area_sqft.{mean 73.39, median 33.5, p10_p90 [15.75, 126.75]}, learned_coverage 0.7892, rule_area_sqft 346.26, rule_coverage 0.8599}; reports/phase3/v1.6_all_rule_area_actual_coverage.json rule_area_at_actual_level_sqft 195.80, rule_radius_at_actual_level_ft 7.89
- final_calibration_by_context.json game_bootstrap (all test possessions; supersedes final_eval.json test.calibration, which used the first 256 test possessions); v1.6_all_gpu_d128_lr1e-3_final_calibration_by_context.json contexts.individual.{release, screen, early, other}.coverage.0.95, release_distance_to_shooter.defender_nearest_by_ghost.share_ghost_draws_farther (0.4958)
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_{l2,final,noanchor,lineup,scheme}_eval.json val_team.rmse_ft / val_individual.rmse_ft (validation RMSE: L2 5.35 / 4.82; chosen 5.45 / 4.95; unanchored 5.07 / 4.84; lineup 5.41 / 4.86; scheme 5.42 / 4.83)
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_{noanchor, l2, lineup, scheme}_eval.json val_team.slot_mixture_nll_ft, val_individual.nll_ft
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_slot_coincidence.json team_ghost_slot_modes.{share_steps_any_pair_within_3ft 0.213, share_pairs_within_3ft 0.023}, real_defenders.{0.060, 0.006}; 892,456 steps
- reports/phase4/v1.6_all/conditioned_ghosts_valtest.json comparisons.{lineup, scheme}.{nll_ind, nll_team}.{league_mean, conditioned_mean, player_effects.{corr_league_vs_conditioned, split_half_r_league, split_half_r_conditioned}, team_means.sd_ratio_conditioned_to_league (0.881–0.949)}; n_games 176, n_rows 123442, n_players 327 (≥ 100 possessions)
- reports/phase3/v1.6_all_release_density_baseline_gpu_d128_lr1e-3_final_test.json models.ind_snapshot.{test_nll.{learned_ghost 4.3613, mdn_snapshot 5.2864, rule_ghost 6.5668}, difference_learned_minus_mdn_ci95 [−0.939, −0.913], best_epoch 38}, team_snapshot.{6.0273, 6.1277, ci [−0.109, −0.092]}, team_shot_features.test_nll.mdn_snapshot 6.3823; n_train_shots 46077, n_test_shots 12706. Supersedes v1.6_all_release_density_baseline.json (cross-fitted scores; 0.97 nats).
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_lookahead_sharpness.json lookahead.{team_nll, individual_nll}.{central, backward, difference, ci95}, individual_mse (22.23 → 23.81, RMSE 4.71 → 4.88); decision D-031

## D.3 Learned ghost: baseline, multimodality, ablations and compute

- src/ghost/ghost/model.py, dataset.py, train.py; reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_eval.json config, n_params
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_calibration_by_context.json game_bootstrap; individual ghost: each defender hidden alone
- reports/phase3/v1.6_all_gpu_compute.json sum_step_wall_hours 17.08 (17.12 including failed attempts), n_jobs 20, device, training_seconds_per_epoch.{gpu_d128_lr1e-3 141.4, folds 156–158}
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_multimodality.json share_bimodal_steps.{switch 0.182, no_switch 0.089, away 0.125}, weight_on_real_man_end_of_window.{switch 0.771, no_switch 0.816}
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_{noanchor, l2, lineup, scheme}_eval.json val_team.slot_mixture_nll_ft, val_individual.nll_ft
- reports/phase3/v1.6_all_release_density_baseline_gpu_d128_lr1e-3_final_test.json models.*.test_nll
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_lookahead_sharpness.json sharpness; reports/phase3/v1.6_all_rule_area_actual_coverage.json
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_final_sharpness_curve.json

## E.2 Hierarchical model (definitional decomposition)

- reports/phase4/v1.6_all/hier.json metrics.sag_ft.sigma_e_ft 1.5038 (base); hier_phases.json 1.4758 (main)

## E.4 Reliability and structure of the player measures

- reports/analysis/supp_ophases_values.json (scripts/analysis_supp_ophases_values.py; phases vs ophases, with the source file of every value)
- reports/analysis/journal_v21_measures_summary.json (old = all phases, new = offense phases, with the result files it reads); reports/phase4/v1.6_all/*_ophases*.json; reports/phase5/v1.6_all/predictive_validity_ophases*.json; reports/analysis/meta_metrics*_ophases.json
- reliability.json / reliability_phases.json metrics.*.split_half_r_adjusted, split_half_r_player_within_team; reliability_within_position.json / reliability_within_position_phases.json *.split_half_r_within_position (sag 0.9215 / 0.9250; dev 0.921 / 0.9199)
- (date split) reports/phase4/v1.6_all/context_time_robustness.json metrics.*.split_by_date (sag adjusted 0.924, within position 0.857; dev 0.873, 0.854; cutoff 2015-12-09)
- reliability_within_position_phases.json *.by_position, share_player_variance_explained_by_position (sag 0.483, dev 0.146); reliability_phases.json stability_curve_adjusted / stability_curve_within_position
- reports/phase4/v1.6_all/opponent_skill.json metrics.sag_ft.phases.{without_skill, with_skill}.split_half_r_within_position (0.925, 0.915), split_half_r_player_within_team (0.957, 0.945); metrics.dev_ft.phases.*.split_half_r_within_position (0.920, 0.919); corr_player_means_without_vs_with_skill (0.989, 0.993); metrics.sag_ft.player_level_main_spec (r2_pooled 0.594, r2_within_position 0.272, corr_within_position_guarded_three_rate −0.521)
- reports/analysis/meta_metrics.json metrics.{sag_ft_within_team, dev_ft_within_team, help_b_rate}.{discrimination, stability_parity.stability, stability_date.stability, independence.{position, position_height, position_height_guarded_threat}.independence, external_correlations.{raptor_defense, dbpm}.pearson}
- reports/phase4/v1.6_all/hier_phases.json metrics.*.prior_sensitivity.1.0.{tau_team, tau_player}; hier_phases_gclust.json (team_share 0.0738 [0.0665, 0.0814]; dev 0.1462 [0.1332, 0.1605]; share_player_intervals_excluding_zero 0.805 / 0.708); hier_gclust.json (base: 0.0776 [0.0704, 0.0851], 0.808; dev 0.702)
- opponent_skill.json metrics.sag_ft.phases.{without_skill, with_skill}.team_share_of_systematic (0.0774, 0.1030)
- reports/phase4/v1.6_all/hier_phases_gclust.json, hier_gclust.json metrics.*.{team_share, share_player_intervals_excluding_zero, tau_team, tau_player, prior_sensitivity}; independent-cell check: hier_phases.json / hier.json (phases 0.914 / 0.785; base 0.908 / 0.788); n_player_cells_ge300 349
- phase_context_A.json league_by_phase.*.mean_sag_ft; phase_context_A_decomposition.json (base / all phases / geometry only); phase_context_B.json; offense phases: reports/phase4/v1.6_all/{reliability,reliability_within_position,hier}_ophases.json, reports/analysis/meta_metrics_ophases.json, reports/phase5/v1.6_all/predictive_validity_ophases.json; help share only: reliability_helponly.json
- reports/phase3/v1.6_all_gpu_d128_lr1e-3_fold{0..4}_eval.json val_team.slot_mixture_nll_ft (6.046–6.072), val_individual.nll_ft (4.200–4.274); reports/phase4/v1.6_all/learned_ghost_dev_cf_gpu_d128_lr1e-3.json n_possession_defender
- (offense phases) Table S14 values from reports/analysis/supp_ophases_values.json (ophases; source files named there: *_ophases* reliability, within-position reliability and game-clustered hierarchical files). Earlier all-phases sources: reliability_learned_cf_gpu_d128_lr1e-3_phases.json, hier_learned_cf_gpu_d128_lr1e-3_phases_gclust.json. The independent-cell check of the learned-ghost hierarchical model (0.69 / 0.82 / 0.54, hier_learned_cf_gpu_d128_lr1e-3_phases.json) exists for the all-phases specification only; it is not printed, and an offense-phase run was not made (decided 2026-11-30).
- reports/phase4/v1.6_all/learned_vs_rule_players_cf_gpu_d128_lr1e-3.json correlations.raw.{nll_ind__dev_ft 0.687 [0.624, 0.741], nll_team__dev_ft 0.913 [0.897, 0.927]}; correlations.main.{nll_ind__dev_ft 0.732, nll_team__dev_ft 0.877, nll_ind__sag_ft −0.268, nll_team__sag_ft −0.614}
- reports/analysis/meta_metrics_learned_cf_gpu_d128_lr1e-3.json metrics.nll_ind_within_team.{discrimination 0.925, stability_date.stability 0.892, independence.position_height_guarded_threat 0.952, external_correlations.{raptor_defense, dbpm}.pearson}
- reports/analysis/departure_spread.json spread.defender_step.{r 0.469, entropy_mean 4.1577, nll_mean 4.2254, coverage_80 0.7912}, spread.player_level.{r2_mean_departure_on_mean_entropy 0.301, r2_within_team 0.223} (step-level corr 0.47; between-player share explained by mean entropy 0.30; reliability, independence, predictive and rank correlations for nll / excess / pit); decision D-034 (conference version keeps NLL)

## E.5 Validity of the player measures

- reports/analysis/player_validity.json spearman.*, spearman.{nll_ind_learned_effect__raptor_defense −0.021, nll_ind_learned_effect__dbpm 0.107 (p 0.0452), nll_team_learned_effect__raptor_defense −0.153 (p 0.0041)}, all_defense.{nll_ind_learned_effect 0.0528, nll_team_learned_effect 0.0551, dev_effect 0.0031}
- src group definition: 2015-16 All-Defensive Team voting (Basketball-Reference, not redistributed); all 49 are among the 348 players
- reports/phase5/v1.6_all/predictive_validity_phases_nodef.json possession_level.xfg_nodef_cf.pre_sag_ft (0.0071 [0.0069, 0.0073]); predictive_validity_phases_lag2to4s.json possession_level.{def1_ft 0.0828 [0.0755, 0.0902], xfg_m3_cf 0.0033}
- reports/phase5/v1.6_all/predictive_validity.json possession_level.def1_ft.pre_sag_ft, r2_location_only, r2_with_predictors; xfg_m2_cf / xfg_m3_cf .pre_sag_ft.coef (0.0073)
- predictive_validity_phases.json player_level.*.{def1_ft__within_team 0.534 / 0.506, xfg_m3_cf__within_team 0.348 / 0.309}; predictive_validity_phases_nodef.json player_level.*.xfg_nodef_cf (0.437 / 0.497; within position 0.240 / 0.239)
- reports/phase5/v1.6_all/predictive_validity_phases.json and predictive_validity.json player_level.*.def1_ft, .xfg_m3_cf, *__within_position (rerun with fixed player order, 2026-10-24: 0.453 / 0.435; within 0.188 (0.078–0.295) / 0.195 (0.080–0.304); xFG 0.290 / 0.290; within 0.157 (0.041–0.261) / 0.133 (0.010–0.243))
- reports/phase5/v1.6_all/predictive_validity_phases_{m3d,m3h,m3c}.json player_level.*.xfg_m3d_cf(__within_position), possession_level.xfg_m3d_cf.{pre_sag_ft, pre_dev_ft}.coef
- reports/phase5/v1.6_all/predictive_validity_phases_nodef_learned_cf_gpu_d128_lr1e-3.json possession_level.xfg_nodef_cf (per SD 0.0066 [0.0060, 0.0072]; 47,950 shots)
- reports/phase5/v1.6_all/predictive_validity_phases_learned_cf_gpu_d128_lr1e-3.json possession_level.{def1_ft, xfg_m3_cf, xfg_m3_cf__with_rule_terms}.*.per_sd; player_level.*.xfg_m3_cf(__within_position).{rho, ci95}
- reports/analysis/nohelp_variants.json; reports/phase4/v1.6_all/reliability_learned_cf_gpu_d128_lr1e-3{,_excess,_pit}_nohelp_ophases.json; hier_learned_*_nohelp_ophases_gclust.json; reports/analysis/meta_metrics_learned_*_nohelp_ophases.json; reports/phase5/v1.6_all/predictive_validity_ophases_learned_*_nohelp.json; reports/analysis/measure_checks_nohelp.json; reports/analysis/nohelp_players.json
- reports/analysis/measure_checks_datesplit.json (analysis_measure_checks.py --set datesplit); reports/phase5/v1.6_all/predictive_validity_ophases{,_learned_cf_gpu_d128_lr1e-3{,_excess,_pit}}_datesplit.json (phase5_predictive_validity.py --split date; cutoff 2015-12-09)
- Game-level resampling: reports/analysis/game_bootstrap_prediction.json measures.{excess, departure, pit}.{fwd, rev, pooled}{, _ci95, _bc.bc_ci95}, n_players_draws_quantiles_5_50_95 (medians 281 / 280), paired_differences.{excess_minus_departure, pit_minus_departure}.pooled (scripts/analysis_game_bootstrap_prediction.py; definitions docs/journal_v34_checks_definitions.md)
- Primary and nearest defender: reports/analysis/primary_vs_nearest.json share_agree 0.790, by_flags.*.share_agree (96.3 / 86.6 / 79.4 / 63.7 %), n_agreeing_shots 37,875, player_level.{sag, excess}.*_agreeing_shots (264 players each direction) (scripts/analysis_primary_vs_nearest.py)

## F.1 Departure as a log score: derivations

- reports/phase3/v1.6_all_rule_baselines.json test.individual_leftover (nll 6.3479, sigma 5.8516); v1.6_all_gpu_d128_lr1e-3_final_lookahead_sharpness.json sharpness.{rule_area_sqft 346.26, rule_coverage 0.8599}. H = 1 + log(2π · 5.8516²) = 6.371.

## G.1 Shot-quality model (xFG)

- reports/phase4/v1.6_all/xfg.json n

## G.2 Shot-quality model: calibration by shooter and defender attributes

- reports/analysis/xfg_subgroup_calibration.json overall.M3, by_skill_decile.{1,10}.{M2,M3}.obs_minus_pred, top50_vs_rest.top50.M3, zone_by_top50.{corner3_top50, paint_top50}.M3
- reports/analysis/xfg_open_calibration.json open_by_zone (mid-range), mid_not_open, open_by_zone (three)
- reports/analysis/xfg_defender_variant.json test.{M3,M3D}, test_prediction_change.corr, coefficients_M3D.{def1_height_z, def1_closing_10fps}, share_with_def1_id 0.9994

## H.1 Screen defense, team outcomes and play-level analyses

- reports/analysis/corner_help_opportunity.json (35,547 opportunities in 29,891 episodes; 12,534 strict corner)
- reports/analysis/help_threshold_band.json (scripts/analysis_help_threshold_band.py); reports/analysis/help_misclassification.json (scripts/analysis_help_misclassification.py)

## H.2 Screen defense across the league

- events_summary.json switch_B, help_B, help_A, help_A_B_overlap; screen_events_summary.json switch_B_by_class, closeouts
- reports/analysis/team_screen_defense.json league.* ; screen_rates.json off_ball.switch_rate
- screen_rates.json on_ball.switch_rate_on_ball_candidates_only 0.1039; switch_rate 0.1048 also counts off-ball candidates grouped with the on-ball screen (80 groups) — mention in a footnote if the table reports both
- reports/analysis/help_timing.json teams.*, players.*
- reports/analysis/corner_help_opportunity.json (help rate strict corner 0.69 vs above the break 0.41; by_threat_tercile 0.70 / 0.70 / 0.68, diff −0.023 [−0.048, 0.004]; by 3P% top tercile −0.026 [−0.046, −0.005]; points per 100 +2.7 [−1.2, 6.7], high-volume −0.7 [−6.5, 5.4]; corner man three 0.015 vs 0.026; team r −0.12, p 0.54); corner_help_opportunity_by_team.csv. An earlier per-step "about three times" (help_left_man.json by_side) is withdrawn.
- reports/analysis/help_left_man.json by_side.{rates_per_1000_guarding_steps.*, corner_helps_by_side.{at_onset, one_second_before}, outcomes_by_first_help.corner3_{strong,weak}.{points, man_shoots}, team_early_help_without_strong_corner.{share_of_early_helps_leaving_strong_side_corner_man 0.160, spearman_original_vs_without 0.964}}
- reports/analysis/help_left_man.json rates_per_1000_guarding_steps.* (helps 70,067 corner / 70,904 above / 87,207 inside), outcomes_by_first_help.{corner3, above3, inside, corner3_threat0, corner3_threat2}.points, *.man_shoots, early_help_screens.{share_leaving_corner_man 0.465, share_leaving_corner_top_threat 0.214}, team_early_help.{spearman_original_vs_without_corner_shooter 0.945, spearman_original_vs_without_corner 0.786, team_share_of_early_help_leaving_corner_man_min_max}

## H.3 Team-level association with points allowed

- help_timing.json teams.early_help_rate_vs_pts
- team_validity.json (per-test p); inference_pts_allowed_per_poss.help_p_bonferroni_6; Bonferroni over 8 and Holm from the methods analysis of 2026-09-30
- help_timing.json confidence_sensitivity.*
- reports/analysis/help_misclassification.json clips (pi 0.25; 6/23, 4/15; strict 5/7), gamma0_correction.{team_fe, team_and_opponent_fe}.{single_early.{beta_T, ci95, share_draws_negative, breakdown_gamma}, joint.{difference, difference_ci95}}, thinning check (8.2 vs 7.5 pp²), two_measure (beta_T −1.52, gamma −1.34, difference −0.19, share negative 0.81); paper/tables/help_misclassification.tex, help_two_measure.tex
- reports/analysis/team_game_panel.json models.*.{ci95_twoway}, early_vs_3s_help (joint model; contrast_5pp), by_screen_possessions; reports/analysis/help_threshold.json threshold_curve, censoring_left_ge_3s, share_screens_left_lt_3s 0.357, share_screens_left_lt_1s 0.071, no_garbage_time; extremes: reports/analysis/help_extremes.json (scripts/analysis_help_extremes.py; slope_all −1.365 [−2.053, −0.621], slope_without_extreme_eighths −0.620 [−1.956, 0.878], spearman −0.068, p 0.015); reports/analysis/help_strict_sensitivity.json variants, results, quick_check_precision_in_sample
- reports/analysis/team_game_panel.json (new keys: two-way clustering, wild-cluster bootstrap B = 999, joint early/late model, screen / non-screen outcomes); paper/tables/team_game_panel_inference.tex; reports/analysis/team_out_of_sample.json r_early_help_vs_drtg_after (−0.192 [−0.484, 0.126], p 0.31), regression_drtg_after.early_help_per_sd 0.175 [−0.708, 1.053]; games_after_per_team [36, 41]
- reports/analysis/team_game_panel.json models.{early_help_rate, help_rate_3s, switch_rate}.{pooled, team_fe, team_and_opponent_fe}.coef, ci95_cluster, ci95_game_bootstrap; n_team_games 1262; mean_screens_per_team_game 74.05
- team_validity.json help_rate_3s__vs__pts_allowed_per_poss, …__robustness, inference_pts_allowed_per_poss, help_rate_3s__vs__pts_allowed_per_hc_poss, switch_rate__vs__…, help_delay_median_s__vs__…

## H.4 Screen-confidence sensitivity

- help_timing.json confidence_sensitivity.*

## H.5 Team-game panel: inference, robustness and stricter help

- reports/analysis/team_game_panel.json (new keys); paper/tables/team_game_panel_inference.tex

## H.6 Ghost-expected help

- reports/analysis/timing_contrast_difference.json (scripts/analysis_timing_contrast_difference.py)
- Which screens change timing class: reports/analysis/timing_class_transitions.json counts_raw_x_filtered, per_team_game_share, panel_full and panel_without_early_to_late.{raw, filtered}.{team_fe, team_and_opponent_fe} (filtered late −2.73 [−4.73, −0.73], −2.59 [−4.61, −0.57]; early − late +0.97 [−1.75, 3.69], +1.01 [−1.17, 3.18]; raw rows change by at most 0.051) (scripts/analysis_timing_class_transitions.py)

## Methods

- reports/analysis/ledger_gaps.json (scripts/analysis_ledger_gaps.py): 12.4 % of 122,768 ledger possessions left out; 1.13 vs 1.02 points per possession

## Results

- reports/analysis/panel_dyadic.json (scripts/analysis_panel_dyadic.py): rows.*.{dyadic, wcr_p_defence_clusters, wcr_p_opponent_clusters}, selection under the dyadic covariance, covariates (home, arena FE, gap share), gap share as outcome (+0.45 [−0.56, 1.45]), sampling-noise share 0.52; paper/tables/team_panel_compact.tex; WCR p at 9,999 draws (seed 20261130): reports/analysis/panel_dyadic_b9999.json, as paper/tables/help_panel_dyadic.tex
- help_threshold_band.json and panel_dyadic.json (selection); help_threshold.json censoring_left_ge_3s (joint), no_garbage_time; help_extremes.json; help_misclassification.json pi_sensitivity, fieller, thinning_check_bootstrap; team_out_of_sample.json
- reports/analysis/team_screen_defense.json, help_timing.json, team_validity.json, help_timing_matched.json, help_timing_sensitivity.json

## I.1 Play-level association

- reports/analysis/help_timing_matched.json and help_timing_sensitivity.json (scripts/analysis_help_timing_matched.py --boot 1000; analysis_help_timing_sensitivity.py); logs help_timing_matched_b1000.log, help_timing_sensitivity_b1000.log
- reports/analysis/help_timing_sensitivity.json comparisons.*.{e_value_estimate, e_value_ci_bound, rv_q1, benchmark_partial_r2.{h_dist_rim, h_v_to_rim, ...}, strongest_observed_covariate, strongest_observed_covariate_with_outcome, contour}; paper/tables/help_timing_sensitivity.tex; rerun 2026-10-30 with backward-difference velocities at contact
- (rerun 2026-10-30, backward-difference velocities) reports/analysis/help_timing_matched.json comparisons.A_early_vs_rest / B_early_vs_late_help .points / .xfg_of_shot: ato_overlap_weighted, ato_ci95_game_bootstrap, att_trimmed_aipw, share_kept_by_trimming, max_abs_smd_before, max_abs_smd_overlap_weighted; n, n_treated
- help_value.json points_on_possession.*, xfg_of_possession_shot.* (n 93453 / 70455)

## J.2 Shot value relative to the ghosts: results

- reports/phase4/v1.6_all/ghost_points.json; reports/analysis/team_validity.json rule_ghost_dEP__vs__pts_allowed_per_poss
- reports/analysis/ghost_points_open_mid.json (scripts/analysis_ghost_points_open_mid.py) {learned, rule}.drop_open_mid
- reports/phase4/v1.6_all/learned_ghost_points_reliability_cf_gpu_d128_lr1e-3.json league_mean_xfg_{real, individual_ghost}, league_mean_dEP_individual_per_defender_shot, player_dEP_individual_split_half_r 0.481, player_n_ge_100_per_half 331, player_dEP_individual_sd_ge_200 0.0042; learned_ghost_points_cf_gpu_d128_lr1e-3.json n_shots 64060

## K.1 Sustained departures (review queue)

- reports/phase4/v1.6_all/breakdowns_stepthr{,_q95}.json and breakdowns_learned_cf_gpu_d128_lr1e-3_nll_ind_stepthr{,_q95}.json possession_outcomes.share_possessions_with_breakdown (learned 0.9517 / 0.5103)
- reports/ssac27/clip_list_0021500569_all.csv, clip_list_0021500569.csv, clip_list_0021500569_no_matchup.csv
- reports/phase4/v1.6_all/breakdowns_learned_cf_gpu_d128_lr1e-3_nll_ind.json threshold_nll_ind 9.296, n_breakdowns, gaps.1s.{league_initiated_per_100_poss 4.39, share_breakdowns_in_multi_cascades 0.320, split_half_r_player_rate 0.727}, possession_outcomes.within_length_quintile
- reports/phase4/v1.6_all/breakdowns.json threshold_ft, gaps.1s, possession_outcomes (duration_s_with 11.44, duration_s_without 9.79, within_length_quintile differences −0.001, −0.011, −0.014, +0.003, +0.008)

## L.4 The 2013 benchmark teams, three seasons later

- reports/analysis/help_timing_teams.csv (MIA early_help_rate 0.3015, help_rate_3s 0.4995, help_delay_median_s 0.841; TOR early_help_rate 0.3174, help_rate_3s 0.5183; ranks computed from the 30 rows; four teams share 0.841 s); team range from reports/analysis/help_timing.json teams.team_early_help_range; quotation verified verbatim against Lowe (2013a); attributed there to Alex Rucker
