# Definitions for three checks of the journal version (fixed 2026-11-30, before computing)

The checks: calibration in help-likely situations seen by the ghost (check 1), player measures without the help-state steps (check 2), forward prediction by date (check 3). This file was committed before any of them was computed and was not changed afterwards (except this paragraph). Final model `gpu_d128_lr1e-3_final` on the 126 test games for check 1. Cross-fitted models `cf_gpu_d128_lr1e-3` for checks 2 and 3. Offense-phase specification (D-038) throughout.

## Common
- **Grid.** The 5 Hz grid of the possession tensors, step k at `t[k]`. This is the grid of the ghost arrays and of the decoded matchups (`matchups/hmm_strat_help`).
- **Decoded state.** Of a defender at a step: 0–4 = guarding that attacker, 5 = help state; a missing state is treated as "no state".
- **Paint.** In left-half coordinates (ft): x ≤ 19 and |y − 25| ≤ 8 (16 ft lane, 19 ft from the baseline).
- **Handler.** The tensors' `handler` (sticky ball-handler inference of Phase 1). −1 = none.
- **Reference matchup.** "His man" is the decoded state at a reference time *before* the window. It is never the state at the step being scored. Two versions:
  - **primary (R1):** the state 1 s (5 steps) before the window starts;
  - **secondary (R0):** the state at the window's anchor (screen contact or drive start).
  - The anchor step is itself in the window, so R0 uses the state at the first step of the window. R1 is therefore the strict version. Both are reported.

## Check 1: help-likely situations defined from what the ghost sees
Coverage is per defender-step of the conditional-calibration file, unchanged: the same 128 draws, HPD PIT, NLL and entropy. Each situation is a set of (possession, defender, step).

**(a) Third defenders after on-ball screens.**
- Screens: `analysis/onball_screens.parquet`, which gives the contact time `t_contact_ms`, the screened defender `screened_def_id` and the screener's defender `screener_def_id`. The event layer fixes both at contact.
- Anchor: the first grid step with `t ≥ t_contact_ms`.
- Window: anchor to anchor + 10 steps (2 s) inclusive.
- Defenders: the three that are neither `screened_def_id` nor `screener_def_id`. This needs no matchup.
- R1 / R0 is used only to report the help-state share by reference state. If a window overlaps another window, the step counts once.

**(b) Off-ball defenders during drives.**
- A drive starts at step s when:
  - the same handler holds the ball at s and at s + 10;
  - his distance to the rim falls by ≥ 8 ft over those 2 s;
  - the condition did not hold at s − 1.
- This is the drive rule of the event HMM (`ghost.matchup.hmm_event`, `drive_gain_ft` = 8, 10 steps), taken at the first step of each run.
- Window: s to s + 5 (1 s) inclusive.
- Defenders: all except the driver's defender, i.e. the defender whose reference state is the driver.
  - Under R1 that is the state at s − 5; under R0, the state at s.
  - A defender with no state or the help state at the reference time is kept: he does not guard the driver.

**(c) Ball handler in the paint.**
- Steps at which the handler is in the paint.
- Defenders whose man, by the reference state, is outside the paint at that step.
  - **R1:** the state 5 steps (1 s) before *that step*. For (c) the window is the step itself, so the reference is 1 s before each step.
  - **R0:** not defined for (c). The "at the anchor" option is the state at the step itself, which is excluded (the reference must precede the scored step).
- Defenders with no state or the help state at the reference time are excluded from (c), because "his man" is not defined for them. Their count is reported.

**Reported for each situation (R1; R0 for (a) and (b) as well):**
- share of all test defender-steps;
- coverage at 50 / 80 / 90 / 95 % with game-bootstrap 95 % intervals (2,000 resamples of the 126 games);
- mean excess;
- PIT histogram on 16 bins;
- share of the steps in the HMM help state at the step;
- the same quantities split by help state vs not.

## Check 2: player measures without the HMM help-state steps
- For the departure, excess and PIT per-step files, drop the steps whose decoded state is 5. Recompute the per-(possession, defender) means as `phase4_learned_ghost_dev._per_defender` does.
- New names: `cf_gpu_d128_lr1e-3_nohelp`, `cf_gpu_d128_lr1e-3_excess_nohelp`, `cf_gpu_d128_lr1e-3_pit_nohelp`.
- Then run the Table 3 pipeline unchanged, with the offense-phase specification:
  - reliability, hierarchical model (game-clustered), meta-metrics, predictive validity;
  - the paired checks of `analysis_measure_checks.py` on these three measures.
- **Player help-state share:** help-state steps / all steps of the player, over all games.
- **Correlations reported:**
  - its Spearman correlation with the player's excess effect (hierarchical, within team, with the help steps);
  - the Spearman correlation of the player effects with and without the help steps.
- **Decile changes:** players whose decile in the excess-effect ranking moves by more than one, among the 348.

## Check 3: forward prediction by date
- Split at the median game date of the half-court possessions, 2015-12-09, as in `phase4_context_time_robustness.py`: **early** = games before it, **late** = games on or after it.
- The parity of `phase5_predictive_validity.py` is replaced by this split (`--split date`). Eligibility is unchanged:
  - ≥ 150 possessions in the trait half;
  - ≥ 30 shots as primary defender in the outcome half.
- **Primary:** early trait → late outcome. **Secondary:** late → early.
- **Measures:** excess, departure, PIT, sag. Prediction is computed on each measure's eligible players; the paired differences use the same resampled players.
- **Outcome reliability:** early vs late Spearman correlation of the outcome.
