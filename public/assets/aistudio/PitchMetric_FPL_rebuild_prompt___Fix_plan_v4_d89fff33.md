# PitchMetric FPL v4: verify, correct and prove

Copy everything below the line into a coding agent that has your repository, together with the `residual-dc-v3` technical description.

---

## 1. Role and goal

You are a senior football data scientist and TypeScript engineer. Turn `residual-dc-v3` into `v4`. Fix the known errors, make live and backtest behaviour identical, train on more seasons and keep only the parts that prove their value.

The main files include `server/predictionEngine.ts` and its shared function `extractPlayerFixtureFeatures`.

## 2. Where v3 stands

Walk-forward, 2026/27 GW4 to GW16, 5,141 rows:

| Model | RMSE | MAE | Spearman | Overall bias | 4.5+ band bias |
| --- | --- | --- | --- | --- | --- |
| residual-dc-v3 | 2.70 | 1.86 | 0.474 | -0.07 | +0.22 |
| Component sum | 2.71 | 1.82 | 0.480 | -0.21 | +0.09 |
| ridge-dc-v2 | 2.71 | 1.88 | 0.476 | 0.00 | +0.55 |
| Last-5 average | 2.88 | 1.98 | 0.426 | +0.05 | +1.88 |

- v3 beat last-5 on RMSE in all 13 gameweeks.
- Its RMSE is not clearly different from v2: 95% interval of the difference \[-0.010, +0.002\].
- The extra ML layer has not clearly beaten the component sum.
- The archive feeds priors and dispersion. The residual and calibration models still learn from 2026/27 only.

## 3. Keep these

- One shared feature function and strict pre-deadline cut-offs.
- Scoring rules applied by season config, with historical rows re-scored.
- Evaluation rows chosen independently of any model.
- Zero points for a player with zero play probability.
- Card points that can never be positive.
- Whole-gameweek paired bootstrap.

## 4. Working rules

- Work one stage at a time, report results and wait for my approval.
- Keep v3, v2, component sum and last-5 frozen as benchmarks.
- Confirm each suspected problem in the code before changing it. If it is not there, say so.
- Make one change at a time and record its effect.
- Add a test for every bug that fails before the fix and passes after.
- Never invent data or use present-day values in historical rows.

## Stage 0: freeze and record

1. Tag the current code and settings as v3.
2. Reproduce the table in section 2 from one command.
3. Store v3 predictions for the next unstarted gameweek before its deadline, and never overwrite them.
4. Mark the first gameweek whose results nobody has inspected. That gameweek onwards is the final test. GW17 was partly played when v3 was described, so treat it as development data if anyone has checked it.

## Stage 1: urgent corrections

### Penalties

Check whether the xG input already includes penalties. If so, remove the extra +0.22 live boost. Later, model penalties separately only if non-penalty xG is available, so nothing is counted twice and the same logic runs in backtests.

### Intervals

Hide the current square-root intervals and haul badges until Stage 6. Haaland’s shown range of 3.6 to 13.1 conflicts with roughly a 38% chance of no goal or assist implied by his components.

### Captain metric

The top picks listed for GW4 to GW16 scored 100 points, an average of 7.69. v3 reports 15.38 (doubled) while last-5 reports 7.69. Recompute every model the same way and report raw captain points and the captain bonus separately.

### Live and backtest parity

- Clean sheet Brier uses player xGC in the backtest and matchup-adjusted team goals live. Use one function.
- Haul probability uses two different formulas. Use one function.

**Gate:** a test proving that live and backtest paths return identical outputs from identical inputs.

## Stage 2: audit every scoring component

For each position, compare mean predicted with mean actual points for appearance, goals, assists, clean sheets, goals conceded, saves, bonus, cards, penalties, own goals and defensive contributions. Show results by gameweek and prediction band.

Use this to explain the component sum’s -0.21 bias and the positive residual and calibration intercepts. Own goals and missed penalties subtract points, so they cannot explain under-prediction.

Check these:

1. **Goals conceded.** Points depend on the expected value of floor(goals / 2), not expected goals / 2. For a Poisson mean of 1.36 the correct value is about 0.45 against 0.68 for the shortcut. Condition on time on the pitch.
2. **Saves.** Use the expected value of floor(saves / 3) from a save-count distribution.
3. **Assists.** FPL awards assists more broadly than xA measures them. Estimate the conversion by position from earlier data.
4. **Defensive contributions.** Calculate the threshold probability for each minutes scenario and combine them. Do not apply it at average minutes. Check calibration.
5. **Bonus.** Check average predicted bonus per match against actual awards under the 2026/27 BPS rules.
6. **Minutes.** Check calibration of the start and 60+ probabilities separately.

**Gate:** a component bias table before and after each correction.

## Stage 3: data

- Match players across seasons using FPL’s persistent `code` field, not full names. Verify coverage and list unmatched players.
- Refresh provisional results after the score lockdown and re-run affected calculations.
- Add match actions from [FPL-Core-Insights](https://github.com/olbauday/FPL-Core-Insights) for 2024/25, which the current 2024/25 archive rows lack for defensive contributions. Check accuracy and terms of use.
- A [third-party project reports](https://github.com/tyronecragg/fantasy-football) wrong defender counts in that source for 2025/26 GW2 to GW10. Rebuild from separate actions and test.
- Report coverage by season, position and field.

## Stage 4: multi-season walk-forward

- Run walk-forward testing across 2025/26, using only information available before each deadline. Add earlier seasons where the fields allow.
- Fit the residual and calibration models on multi-season rows, with a season weight separate from recent-form decay.
- Estimate defensive contribution dispersion from data earlier than the rows being tested.
- Tune shrinkage constants, decay, window and ridge penalty inside the walk-forward loop only.
- Handle new players, promoted teams, transfers and position changes explicitly.

**Gate:** results for each season separately and combined.

## Stage 5: make the ML layer earn its place

Compare on identical rows:

1. Corrected component sum.
2. Component sum plus one intercept per position.
3. Component sum plus residual ridge.
4. Each of 2 and 3 with and without linear calibration.

Remove residual terms one at a time and report each term’s effect in predicted points and RMSE. Keep the simplest version unless a more complex one gives a gain whose 95% interval excludes zero.

## Stage 6: simulation, then challengers

- Simulate each fixture at least 10,000 times so goals, assists, minutes, clean sheets and bonus stay consistent.
- Produce expected points, 80% interval, blank probability and haul probability from the same simulations.
- Test a position-specific LightGBM model and a blend against the best simpler model.
- Add cup and European fixtures to congestion, and keep them only if they help.

## Stage 7: squad decisions

- Replace single-transfer ranking with integer programming over 5 to 6 gameweeks.
- Include budget, bank, selling prices, squad and formation limits, 3 per club, banked transfers, point hits, captain, bench order, automatic substitutions and chips.
- Show the best plan and two alternatives with expected gain and minutes risk.
- Never optimise on the 0 to 10 rating.

**Gate:** every squad is legal and simulated season points beat the current single-transfer method.

## Stage 8: captain recommender

Add a feature that answers “Who should I captain?” for the next gameweek. It recommends one captain and one vice-captain, and rates the other options.

### Inputs and views

- **My squad** (default): rank only the players the user owns.
- **All players:** rank everyone, to show possible transfer targets.
- Use the same predictions as the squad optimiser. Do not build a separate captain model.

### Ranking and rating

- Rank by expected points, adding both fixtures in a double gameweek. Exclude blank players and players with zero play probability.
- Choose the captain and vice-captain as a pair: captain expected points plus the chance the captain plays 0 minutes times the vice-captain’s expected points given that absence.
- Give each player a Captain Rating: 10 × their expected points ÷ the highest expected points in that view. The top scorer by expected points rates 10.
- Keep this separate from the existing 0 to 10 player rating, and never feed either rating back into the model.

### What to show

| Column | Meaning |
| --- | --- |
| Rank and player | With opponent and home or away |
| Captain Rating | 0 to 10 |
| Expected points | Normal and as captain (doubled) |
| Play and 60+ minute chance | Minutes risk |
| Blank and haul chance | 2 points or fewer, and 10 or more |
| Gap to top pick | Expected points lost by choosing this player |
| Ownership | Saved before the deadline |
| Reason | Two or three factors from the point components |

- Show the recommended captain, vice-captain and at least five alternatives.
- Label a **safer pick** (lowest blank chance) and a **differential** (highest rated under 10% ownership), only among players rated 8 or more.
- Say “close call” when the leading players’ difference is within model uncertainty.
- Show the triple captain gain, but do not recommend the chip from one gameweek alone.
- Show when the data was last updated and warn about injury doubts.

Until Stage 6 simulations pass, rank on calibrated expected points and hide blank chance, haul chance, safer pick and close-call labels.

### Testing

- Backtest with only pre-deadline information.
- Compare captain points with three simple picks: most owned, most expensive and best last-5 average.
- Report weekly results, total points and the uncertainty of the difference.

**Gate:** ratings match the expected point order, unavailable players are never recommended, and the backtest report runs from one command. Claim an advantage over the simple picks only if the results support it.

## 5. Acceptance criteria

Confirm these with me before running the final test.

- v4 has lower RMSE than the corrected component sum and frozen v3, or the simpler model ships.
- Spearman and captain points are no worse.
- No position or prediction band shows bias clearly different from zero.
- 80% intervals contain about 80% of results. Because FPL points are whole numbers, also report coverage by position and band.
- Haul probability beats the base rate and is calibrated.
- No leakage, and live matches backtest.

If there are too few unseen gameweeks to decide, report the result as inconclusive and keep logging.

## 6. Deliverables

1. Component audit report.
2. Updated code and tests.
3. Effect of every change.
4. Comparison against all benchmarks.
5. Model card with remaining limits.

## Start now

Run Stage 0, then inspect the code for each Stage 1 problem. Report what is confirmed before changing anything.
