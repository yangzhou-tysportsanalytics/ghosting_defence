# Definitions for four further checks of the journal version (fixed 2026-11-30, before computing)

Saved outputs only: final and cross-fitted learned ghosts, offense-phase specification (D-038), no
retraining. Players, eligibility and outcomes as in Table 3 (`analysis_measure_checks.py`): trait
= context-adjusted per-(possession, defender) measure averaged over a player's possessions in one
half of the games (odd / even game parity), >= 150 possessions; outcome = mean shooter-aware xFG
(M3, cross-fitted) residual (shot location regressed out on all attributed shots) of the shots a
player allowed as primary defender in the other half, >= 30 shots; players with a listed position.

## Check A: game-level uncertainty of the Table 3 prediction
- **Draw.** Within parity 0 and within parity 1 separately, draw the games with replacement (as
  many as the half has). A game drawn m times contributes all its possessions and shots m times,
  for every player in it.
- **Recomputed per draw:** each player's trait mean and possession count per half, and outcome
  mean and shot count per half, from the saved per-(possession, defender) adjusted values and the
  saved per-shot residuals.
- **Not refitted:** the context adjustment, the location regression of the outcome, the xFG
  models and the ghosts. The interval is conditional on all of them.
- **Eligibility is re-applied in every draw** (>= 150 resampled possessions in the trait half,
  >= 30 resampled shots in the outcome half); the distribution of the number of players per
  direction is reported.
- **Statistics:** for excess, departure and PIT, Spearman of trait (half a) with outcome (half b)
  for both directions, their average, and the same within listed position (both centred on
  position means); paired differences excess - departure and PIT - departure on the same draws.
- 2,000 draws, seed 20261130; percentile intervals. The point estimates are recomputed from the
  same saved rows and must equal the Table 3 values.

## Check B: screens that change timing class under the ghost filter
- **Screens:** the on-ball screens of the team-game panel (Table 4): the screens of team-games
  that have points in the possession ledger (the panel's inner join).
- **Class of a screen:** first third-defender help onset after contact (the panel's rule:
  neither screen defender, onset 0-3 s after contact). Early if <= 1 s, late if in (1, 3] s,
  none otherwise. Raw: all definition-B help events. Filtered: the events kept by the ghost
  filter (`ghost_help_events.parquet`, keep = true).
- **Report:** the 3 x 3 table (raw class x filtered class), counts and shares; per team-game,
  the share of its screens in each cell (mean and quantiles over team-games).
- **Panel without early -> late screens:** the raw and the filtered within-team panels (team FE;
  team + opponent FE) refitted with the screens that move from early to late removed from both;
  early, late, early - late with dyadic 95 % intervals (no wild bootstrap).

## Check C: offense-timing shares in the context adjustment
- **Step indicators from offense timing only** (5 Hz grid of the possession, on-ball screen
  contacts of `onball_screens.parquet`), identical for the five defenders:
  - screen window: 0.5 s before to 1.0 s after any on-ball screen contact (overlapping windows
    merge);
  - pre-screen: before the first screen window; none if the possession has no on-ball screen.
- **Shares:** fraction of the possession's valid steps in each indicator (`share_screen_ot`,
  `share_pre_screen_ot`). They replace `share_screen` and `share_pre_screen` (which are fractions
  of the defender's man-guarding steps after the priority rule help > closeout > recovery >
  screen > pre-screen) in the offense-phase adjustment; nothing else changes. New context
  `offense_timing`, suffix `_otiming`; rows: the same (possession, defender) rows as the phase
  table.
- **Reassignment share:** among man-guarding steps inside a screen window, the share that the
  priority rule labels help, closeout or recovery (and each separately); same for the pre-screen
  indicator.
- **Rerun** for the six Table 3 measures (excess, departure, PIT, team-ghost departure, sag,
  deviation): split-half repeatability within team and within position, independence (meta
  metrics), prediction pooled and within position in both directions, team share (game-clustered
  hierarchical model); and the excess - departure and PIT - departure paired differences (player
  bootstrap, as Table 3).
- **Report:** old vs new for every Table 3 cell; whether any main-text number changes at two
  decimals.

## Check D: primary defender vs nearest defender at the release
- **Shots:** those attributed to a primary defender in the player-level prediction (offense-phase
  run of `phase5_predictive_validity.py`).
- **Nearest defender:** `def1_id` of `shots_def1.parquet` (nearest defender at the release, the
  defender whose distance and height enter xFG and M3D / M3H).
- **Agreement:** primary defender id = nearest defender id. Shares overall and by two flags over
  the 2 s before the release (any defender of the possession): a matchup change (switch event,
  any class, at a step in the window) and a help onset (definition B).
- **On agreeing shots only:** outcome means re-aggregated from the same per-shot residuals,
  >= 30 shots in the outcome half; traits unchanged. Spearman for sag and excess with xFG (M3),
  pooled and within position, both directions, and for sag also with M3H (height credited);
  numbers of players.
