# PitchMetric FPL: final fix, verify and freeze

Copy everything below the line into a coding agent that has your repository and the v4 technical description.

---

## 1. Role and goal

You are a senior football data scientist and TypeScript engineer. Finish PitchMetric v4: repair the simulation, verify the point model, prove performance on unseen gameweeks, then freeze the system. Add no new features or model families.

## 2. Keep these

- Cross-season matching by FPL `code`.
- Strict pre-deadline cut-offs and rules held in `FPL_2026_27_RULES`.
- Exact discrete calculations for goals conceded, saves and defensive contributions.
- One `scoreFixturePrediction` function for live and walk-forward use.
- `v4-intercept` as the current choice, chosen over the residual model for simplicity.
- Gameweek block bootstrap with a fixed seed.

## 3. Working rules

- Work one stage at a time, report results and wait for approval.
- Confirm each suspected problem in the code before changing it. If it is not present, say so.
- Keep v3 and current v4 frozen as benchmarks.
- Write a failing test before each fix.
- Never invent data or results.

## Stage 0: freeze and report

1. Tag current v4.
2. Store predictions for the next unstarted gameweek before its deadline.
3. Run one command that reports, for v4-physics, v4-intercept, v4-residual, v3 and last-5: RMSE, MAE, Spearman, overall bias, bias by position and prediction band, captain points, and paired 95% intervals.
4. State whether v4-intercept beats v4-physics, not only whether the residual model fails to beat it.
5. State which gameweeks influenced any choice. Treat those as development data.

## Stage 1: rebuild the simulation by match

The current `simulateFixture10k` is seeded and run for each player, so outcomes are not linked across players. Replace it with one simulation per fixture.

In each of at least 10,000 draws:

- Draw lineups, substitutions and minutes that are possible for a whole team.
- Draw one score for the match.
- Allocate goals and assists among players who are on the pitch, including own goals and penalties, without counting penalties twice.
- Derive clean sheets and goals conceded from that score and each player’s time on the pitch.
- Draw saves, cards and defensive actions consistently with the match.
- Calculate BPS for every participant and award bonus by rank, with official tie rules.

Then:

- For double gameweeks, add each player’s points draw by draw. Do not multiply blank probabilities or add percentiles.
- Take mean, 80% interval, blank and haul probability from the same draws.
- Remove the shift applied to percentiles. Report the gap between simulated and analytical means, find its cause and fix the component.
- Decide on one source for expected points. Use the simulation mean only if it is at least as accurate as the analytical value.
- If an intercept is still needed, state how it affects intervals and probabilities.

**Gate:** tests show that team goals reconcile with player and own goals, teammates share clean sheet outcomes, bonus follows the ranking, and double gameweek totals match the summed draws.

## Stage 2: verify the point model

1. **Missing 2024/25 defensive data.** Confirm that absent defensive contribution fields are treated as missing, not zero, in priors and dispersion.
2. **Dispersion.** Check whether pooling all players mixes differences between players with match-to-match variation. Compare a within-player estimate.
3. **Minutes.** Confirm that goals conceded and saves reflect time on the pitch. Check start and 60+ calibration.
4. **Scales.** Check that assist and bonus scales, and the intercept, use only earlier gameweeks and do not correct the same error twice.
5. **Components.** Compare predicted and actual points by component and position.

**Gate:** a before and after table for every change.

## Stage 3: decision layer

- Check that a missing `chance_of_playing_next_round` for an available player is not treated as below 75.
- Compare the screened transfer search with an exhaustive or integer-programming solution on past gameweeks.
- Extend transfer planning to 5 to 6 gameweeks with banked transfers, hits, selling prices and chips, using an integer-programming solver.
- Take captain and vice-captain values from the joint simulation draws.
- Backtest captaincy against most owned, most expensive and best last-5 average.

**Gate:** every recommended squad is legal, and the planner does at least as well as the current search in backtests.

## Stage 4: final test

Agree the number of unseen gameweeks and these criteria with me before looking at results. Freeze all code and settings first.

- Expected points: RMSE no worse than current v4 and clearly better than last-5.
- No position or prediction band with bias clearly different from zero.
- 80% intervals: coverage close to 80%, reported by position, allowing for whole-number points.
- Blank and haul probabilities: calibrated, with Brier skill above the base rate.
- Captaincy: report the difference from each simple pick with its uncertainty.
- Live and backtest outputs identical for identical inputs.

If the sample cannot decide a criterion, mark it inconclusive. Do not tune on the test results. Any change after this starts a new test period.

## Stage 5: freeze and monitor

- Release the version that passes, with rollback to current v4.
- Refit its normal weekly values, but do not change its design during the season.
- Save every prediction and availability snapshot before the deadline.
- Every 6 gameweeks, report accuracy, calibration and captaincy.
- Reopen development only for a rule change, a data source change, a reproducible bug or calibration drift beyond limits agreed now.

## 4. Definition of done

The project is finished when all gates pass or are clearly marked inconclusive, the tests run from one command, and a short model card lists what the system cannot do. A missed captain pick or one poor gameweek is not a reason to redesign it.

## Start now

Run Stage 0 and inspect the simulation code. Report your findings before changing anything.
