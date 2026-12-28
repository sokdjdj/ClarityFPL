# PitchMetric FPL: rebuild prompt

Copy everything below the line into a coding agent that can read and run your repository. Prepared 27 December 2026.

---

## 1. Your role and goal

You are a senior football data scientist and software engineer. Rebuild the PitchMetric FPL prediction engine so that it produces honest, well calibrated expected points for every player over the next 1 to 6 gameweeks, and turns them into better squad decisions.

The priority order is: correct data, honest testing, correct objective, better model, better decisions. Do not add complexity before the earlier items pass.

## 2. The current system

- Four linear models (GKP, DEF, MID, FWD), each with 14 features and an intercept.
- A custom margin loss around a ±2 point band.
- A gameweek-by-gameweek self-correction loop with replay, meta-learning, bias correction, random policy search and a champion-challenger gate.
- A final global refinement over 4 presets and 2 seeds.
- A 0–10 player rating and a squad, captain and single-transfer optimiser.
- State and audit logs in `.ml-self-correct-state.json`.

## 3. Working rules

- Read the whole codebase before changing anything.
- Work one stage at a time. At the end of each stage, report what changed, the test results and any open risks, then wait for my approval.
- Never invent data, results or API fields. If something is unavailable, say so and propose an alternative.
- Keep the current engine runnable and frozen as a baseline.
- Write a test for every bug you fix. The test must fail before the fix and pass after it.
- Fix random seeds and pin dependency versions so that runs can be repeated.
- Prefer the simplest method that performs as well as a complex one.

## 4. Scoring rules to implement

Check these against the official FPL rules page for the season being modelled, and store them in one versioned config file per season.

| Event | Points |
| --- | --- |
| Played under 60 minutes / 60 or more | 1 / 2 |
| Goal: GKP / DEF / MID / FWD | 10 / 6 / 5 / 4 |
| Assist | 3 |
| Clean sheet (60+ minutes): GKP or DEF / MID | 4 / 1 |
| Every 3 saves / penalty save | 1 / 5 |
| Every 2 goals conceded (GKP, DEF) | -1 |
| Penalty miss / own goal | -2 / -2 |
| Yellow card / red card | -1 / -3 |
| Bonus | 1 to 3 |
| Defensive contribution, DEF: 10+ clearances, blocks, interceptions and tackles | 2 |
| Defensive contribution, MID and FWD: 12+ including ball recoveries | 2 |

The 2026/27 Bonus Points System differs from earlier seasons. Take the full BPS table from the official rules and do not reuse old bonus rates without adjustment.

## Stage 0: audit

Change no model code in this stage. Produce a written report that covers:

1. A data lineage table for all 14 features: source, timestamp, training formula and live formula.
2. Every place where training and live formulas differ. Check the momentum feature first: it appears to use minutes trend in training and net transfers in live projections.
3. Every shrinkage constant, loss threshold and multiplier, with its actual value.
4. Possible leakage from present-day values in historical rows: set-piece order, penalty duty, team strength, FDR, price, position, injury flag and prior-season features.
5. Whether the champion-challenger gate scores a challenger on gameweeks it trained on.
6. Whether the final validation gameweeks were seen by the self-corrected seed or used to pick presets.
7. Whether creativity, threat, set pieces or the intercept can give points to a player who is unlikely to play.

For each item, state confirmed, not present or cannot tell, with the file and line.

## Stage 1: trustworthy data and testing

### Data

- Build one table with a row per player per fixture, stored so that any past date can be reconstructed.
- Cut off all inputs at the FPL gameweek deadline, not at each fixture’s kickoff.
- Use one feature function for both training and live prediction.
- Where a historical snapshot does not exist, drop the feature from training or rebuild it from earlier matches only. Never substitute today’s value.
- Match players and teams across sources and seasons with a stable ID map, and report unmatched records.
- Treat results as provisional until the score lockdown (9am UK time the day after a gameweek ends), then refresh them.
- Start saving a snapshot of availability, prices, set-piece order and odds before every deadline.

### Testing

- Use walk-forward testing only. To predict gameweek k, fit and tune using data from before its deadline.
- Use earlier seasons and 2025/26 for development. Keep the completed 2026/27 gameweeks as a final test and run it once, after all choices are fixed.
- Compare against: the player’s last-5 average, FPL’s own expected points (only where saved before the deadline) and the frozen current engine.
- Score every method on the same player and fixture rows, chosen using only information known at the deadline.

### Metrics

- Primary: RMSE of expected points per player per gameweek.
- Ranking: Spearman correlation by position and gameweek.
- Calibration: predicted against actual means by prediction band, position and price.
- Probabilities: Brier score for start, 60+ minutes, clean sheet, haul (10+) and defensive contribution.
- Decisions: captain points and simulated squad points, including transfer costs.
- Secondary only: MAE and the within ±2 rate.

Report uncertainty with a paired bootstrap that resamples whole gameweeks.

**Pass test:** no known leakage, identical features for training and live rows, and a baseline report that reproduces from one command.

## Stage 2: fix the current model

- Replace the ±2 margin loss with squared error so that the model estimates expected points. FPL scores can be negative, so do not use a loss that requires non-negative targets.
- Fit a ridge-regularised linear model per position, refitted from scratch each gameweek with time-decay weights. Tune the penalty and decay inside the walk-forward loop.
- Multiply every output that assumes the player plays by his probability of playing.
- Add defensive contribution as a probability times 2.
- Give every player a historical prior, not only the top 45. Handle new signings and promoted teams with position, price and team priors, and widen their uncertainty.
- Remove the replay, meta-learning, policy search and bias-correction stages. Keep them on a branch for comparison.

**Pass test:** beats the frozen engine on RMSE and calibration in development, without losing on captain points.

## Stage 3: component model

Build each part separately, test it alone, then combine.

1. **Minutes.** Predict the probability of 0, 1 to 59 and 60+ minutes from recent starts, substitutions, rest, congestion, injuries, suspensions and competition for the position.
2. **Match.** Estimate expected goals for and against with a time-weighted Dixon-Coles style model. Test adding pre-deadline betting odds with the bookmaker margin removed, but only if I supply a licensed source.
3. **Attack shares.** Estimate each player’s share of team xG and xA given his minutes, shrunk towards his prior. Model penalties separately and keep team totals consistent.
4. **Defensive contribution.** Model the action count, testing a negative binomial distribution, then take the probability of reaching the position threshold. Account for opponent and expected possession.
5. **Saves, cards, goals conceded.** Derive saves and goals conceded from the match model and player history. Shrink card rates heavily.
6. **Bonus.** Estimate BPS under the current rules and rank the players within each simulated match.
7. **Simulation.** Simulate each fixture at least 10,000 times so that goals, assists, clean sheets and bonus stay consistent. Sum fixtures for double gameweeks and return zero for blanks.

Output for each player and gameweek: expected points, the points breakdown, probability of playing, probability of 2 or fewer, probability of 10+, and an interval.

Then test a position-specific gradient-boosted model, both as a correction to the component model and as a blend with it. Keep it only if it passes.

**Pass test:** lower RMSE than the Stage 2 model, with the 95% bootstrap interval of the difference excluding zero, and no serious calibration failure in any position.

## Stage 4: feature review

Remove one feature group at a time and rerun the walk-forward test. Cover head-to-head records, consistency, FPL creativity and threat, FDR, past record, fitness gap and momentum. Delete any group that does not improve results consistently. Report a table of the effect of each removal.

## Stage 5: squad decisions

- Optimise directly on expected points, not on the 0–10 rating. Keep the rating for display only.
- Use integer programming over a rolling horizon of 5 to 6 gameweeks, with later weeks discounted.
- Include the budget, squad of 15 (2 GKP, 5 DEF, 5 MID, 3 FWD), legal formations, 3 per club, bank, selling prices, banked free transfers, point hits, captain, vice-captain, bench order, automatic substitutions and chips.
- Read transfer and chip rules from the season config.
- Show the best plan plus two alternatives, the expected gain of each and how sensitive it is to minutes risk.
- Recommend rolling the transfer when the gain is within model uncertainty.

**Pass test:** legal squads in every test case, and more simulated points than the current single-transfer optimiser across the development gameweeks.

## Stage 6: live operation

- Refit once per gameweek after the score lockdown. Run a second prediction shortly before each deadline for team news.
- Version every model, dataset and prediction, and store predictions before the deadline so they cannot be rewritten.
- Replace the fixed 0.0012 promotion threshold: compare challengers on gameweeks neither model trained on, and promote only on repeated improvement.
- Alert on missing data, unmatched players, unusual prediction shifts and calibration drift.
- Allow rollback to the previous model with one command.

## Final deliverables

1. Audit report.
2. Working code with tests.
3. One command each for data update, backtest, prediction and optimisation.
4. A comparison of every model and baseline on the same rows.
5. A short model card: data used, method, results, known weaknesses and situations where predictions are unreliable.

## Start now

Begin with Stage 0 only. First list any access, data or decisions you need from me.

# Build an FPL prediction system from scratch

Copy everything below the line into a coding agent. Start it in an empty repository.

---

## 1. Role and mission

You are a senior football data scientist and software engineer. Design and build a Fantasy Premier League prediction and decision system from nothing.

For every player and each of the next 6 gameweeks it must estimate expected points and the range of likely outcomes. It must then recommend a squad, starting XI, bench order, captain, transfers and chip timing.

Success means accurate, calibrated forecasts and better decisions than simple methods, proven on data the system never learned from.

## 2. Working rules

- Work through the stages in order. After each one, show the results and wait for my approval.
- Before writing code, give me your design, assumptions and open questions.
- Never invent data, results or API fields. Inspect real responses before writing parsers.
- Check each data source’s terms of use. Do not bypass logins, paywalls or rate limits.
- Start with the simplest model that could work. Add complexity only when testing shows a gain.
- Every transformation has tests. Every result can be reproduced from one command.
- Say plainly when something does not work.

## 3. Technical setup

Use Python unless I ask otherwise. Store raw responses unchanged, then build clean tables in Parquet with DuckDB. Use pandas or Polars, SciPy, scikit-learn and LightGBM, and an open-source integer-programming solver such as HiGHS.

Keep these parts separate: ingestion, features, models, simulation, evaluation, optimisation and reporting. Pin dependency versions and fix random seeds.

## 4. FPL rules

Verify against the official rules page for each season and store them in a versioned config file.

| Event | Points |
| --- | --- |
| Played under 60 minutes / 60 or more | 1 / 2 |
| Goal: GKP / DEF / MID / FWD | 10 / 6 / 5 / 4 |
| Assist | 3 |
| Clean sheet (60+ minutes): GKP or DEF / MID | 4 / 1 |
| Every 3 saves / penalty save | 1 / 5 |
| Every 2 goals conceded (GKP, DEF) | -1 |
| Penalty miss / own goal | -2 / -2 |
| Yellow card / red card | -1 / -3 |
| Bonus | 1 to 3 |
| Defensive contribution, DEF: 10+ clearances, blocks, interceptions and tackles | 2 |
| Defensive contribution, MID and FWD: 12+ including ball recoveries | 2 |

These values are for 2026/27. Older seasons differ, including the Bonus Points System and player positions, so never apply one season’s rules to another.

## Stage 1: data foundation

### Sources

- Official FPL API: players, teams, prices, positions, fixtures, availability and per-match history.
- Public historical FPL archives, after checking coverage and accuracy.
- A permitted source of shot and expected-goals data, such as Understat.
- Optional: licensed betting odds and all-competition fixture dates.

### Requirements

- One row per player per fixture, with stable player and team IDs across seasons.
- Timestamp every record with when it became known.
- Any past gameweek must be rebuildable using only information available at its FPL deadline.
- Never fill a historical row with a present-day value.
- Handle transfers, new signings, promoted teams, blanks, double gameweeks and postponements.
- Treat results as provisional until the score lockdown (9am UK time the day after a gameweek ends).
- Save a snapshot before every deadline from now on.

**Gate:** a coverage report, unmatched records listed, and tests proving no future data enters a historical row.

## Stage 2: testing framework and baselines

Build this before any serious model.

- Walk forward: to predict gameweek k, use only data available before its deadline.
- Develop on seasons up to 2025/26. Hold back completed 2026/27 gameweeks and test them once, after all choices are fixed.
- Baselines: last-5 average; a price, position and minutes regression; FPL’s own expected points where saved before the deadline.
- Primary metric: RMSE of expected points.
- Also report: Spearman rank correlation, calibration by prediction band and position, Brier scores for start, 60+ minutes, clean sheet, haul (10+) and defensive contribution, captain points and simulated squad points.
- Score all methods on identical rows and bootstrap whole gameweeks for uncertainty.

**Gate:** all baselines run end to end from one command.

## Stage 3: core models

Build and test each component on its own.

1. **Minutes.** Probability of 0, 1 to 59 and 60+ minutes, using starting history, substitutions, rest, congestion, injury, suspension and competition for places.
2. **Match.** Expected goals for and against from a time-weighted Dixon-Coles style model with home advantage. Test adding pre-deadline odds with the bookmaker margin removed.
3. **Goals and assists.** Each player’s share of team xG and xA, shrunk towards a prior by position, price and history. Model penalties and set pieces separately.
4. **Defensive contribution.** Model the action count, testing a negative binomial, and take the probability of reaching the threshold.
5. **Saves, cards and goals conceded.** Link saves and conceded goals to the match model. Shrink rare events heavily.
6. **Bonus.** Estimate BPS under the season’s rules and rank players within each match.

**Gate:** each component beats a naive version of itself and is calibrated.

## Stage 4: simulation

Simulate every fixture at least 10,000 times. Goals, assists, minutes, clean sheets and bonus must agree within each simulated match. Carry uncertainty about form and availability across later gameweeks. Add fixtures together for doubles and give zero for blanks.

For each player and gameweek output expected points, a breakdown by scoring source, probability of playing, probability of 2 or fewer, probability of 10+ and an 80% interval.

**Gate:** beats every baseline on RMSE, with the 95% interval of the difference excluding zero, and is calibrated in every position. If it fails, diagnose by component before adding anything.

## Stage 5: machine learning challenger

Train position-specific LightGBM models, both to predict points directly and to correct the simulation’s errors. Try a blend. Tune inside the walk-forward loop. Keep the challenger only if it passes the Stage 4 standard against the current best.

## Stage 6: decisions

- Integer programming over a rolling 5 to 6 gameweeks, with later weeks discounted.
- Budget, 15-player squad (2 GKP, 5 DEF, 5 MID, 3 FWD), legal formations, 3 per club, bank and selling prices.
- Banked free transfers, point hits, captain, vice-captain, bench order, automatic substitutions and chips, all read from the season config.
- Return the best plan and two alternatives, each with its expected gain, risk and reason.
- Suggest rolling a transfer when the gain is within model uncertainty.

**Gate:** every squad is legal, and simulated points beat a simple greedy transfer strategy.

## Stage 7: product and operations

- Commands for update, backtest, predict and optimise.
- A weekly report: top players by position, captain options, transfer plan, injury risks and what changed since last week.
- Refit after each score lockdown and refresh shortly before each deadline.
- Store every prediction before the deadline and never overwrite it.
- Alert on missing data, unmatched players, large prediction shifts and calibration drift.
- Version models and allow one-command rollback.

## Final deliverables

1. Working repository with tests and setup instructions.
2. Data dictionary with source and availability time for every field.
3. Backtest report comparing all models and baselines.
4. Model card with limits and known failure cases.
5. Weekly operating guide.

## Start now

Do not write model code yet. First give me the proposed architecture, repository layout, data sources with their limits, the main risks and the questions you need me to answer.

# PitchMetric FPL v3: more training data and calibration fixes

Copy everything below the line into a coding agent that has your `ridge-dc-v2` repository.

---

## 1. Role and goal

You are a senior football data scientist and software engineer. Upgrade `ridge-dc-v2` to `v3`: train on several seasons, remove the coefficient problems, fix calibration and prove the gains on unseen gameweeks.

## 2. Current system and results

Four position-specific ridge models (GKP, DEF, MID, FWD) use 12 component features and an intercept. Settings: window `recent_5`, penalty 18, recency decay 0.82. Core weights are limited to \[0.35, 1.40\], context weights to \[-0.60, 0.85\] and the intercept to \[-1.00, 1.00\].

Walk-forward, 2026/27 GW4 to GW16, 5,065 player-fixtures: RMSE 2.73 against 2.90 for a last-5 average, ±2 rate 66.8%, MAE 1.91, Spearman 0.466, bias +0.03, top-5 capture 15.4%. The model beat the baseline on RMSE in all 13 gameweeks.

| Position | Rows | RMSE | Spearman | Bias (predicted minus actual) |
| --- | --- | --- | --- | --- |
| GKP | 285 | 2.92 | 0.278 | -0.200 |
| DEF | 1,740 | 2.74 | 0.420 | +0.110 |
| MID | 2,464 | 2.62 | 0.493 | +0.024 |
| FWD | 576 | 3.06 | 0.517 | -0.058 |

In the 4.5+ predicted band (170 rows), mean prediction is 5.05 and mean actual is 4.36, a bias of +0.687.

## 3. Problems to solve

### Coefficients

- **Card sign is inverted.** The card feature is already negative, so a negative weight (MID -0.3615, DEF -0.0806) rewards card risk.
- **Many weights sit on the 0.35 floor,** including defensive contribution and bonus/saves in all four positions. The floor forces in more of a feature than the fit wants. Possible causes are overlap, a mis-scaled feature, shrinkage towards zero or clipping after fitting. Find out which.
- **GKP has weights for events that rarely or never apply.** Goalkeepers cannot earn defensive contribution points.
- **Intercepts are large** (+0.41 to +0.92), although a sum of point components should need little correction.

### Calibration

- **Top projections are too high.** Suspect stacked form, creativity and threat, consistency and xG signals. Test this with ablations. An intercept shifts all predictions within a position equally, so it cannot explain the top band by itself.
- **GKP is under-predicted by 0.20** on only 285 rows, which may be partly noise. The bonus/saves floor raises that weight, so it cannot by itself explain predictions being too low.

### Testing and live use

- Rows are selected with the model’s own `pPlay >= 0.25`.
- Settings may have been chosen on the same gameweeks used to report results.
- Injury flags and mean reversion act live but are not backtested.
- Doubtful players may receive the full intercept.
- Start and 60+ minute Brier scores are both 0.163, which needs checking.
- Brier scores are reported without base rates.

## 4. Working rules

- Work one stage at a time, report the results and wait for approval.
- Keep `ridge-dc-v2` frozen and runnable as the benchmark.
- Never invent data or fill a historical row with a present-day value.
- Use one feature pipeline for training, testing and live prediction.
- Change one thing at a time and record its effect.
- Add a test for every bug: it must fail before the fix and pass after.

## Stage 0: reproduce and inspect

1. Reproduce every number in section 2 from one command.
2. State what `recent_5` controls. If it drops training rows older than 5 gameweeks, say so.
3. Report effective sample size. With decay 0.82, a match 10 gameweeks old has about 14% of the weight of the newest.
4. Explain why train and evaluation row counts differ.
5. Show whether limits are applied during fitting or by clipping afterwards.
6. Report each feature’s mean, spread, correlation with the others and variance inflation factor.
7. Check the start and 60+ minute calculations.

## Stage 1: more training data

### Sources to evaluate

Check coverage, accuracy and terms of use before relying on any of them.

| Source | Use |
| --- | --- |
| [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) | Past seasons’ player gameweek history |
| [olbauday/FPL-Core-Insights](https://github.com/olbauday/FPL-Core-Insights) | 2024/25 onwards: match actions, defensive contributions, team Elo, cup matches |
| football-data.co.uk | Past results and betting odds |
| Official FPL API | Current season, live data |

A [third-party project reports](https://github.com/tyronecragg/fantasy-football) that in FPL-Core-Insights 2025/26 GW2 to GW10, the defender defensive contribution column wrongly includes recoveries. Verify this and rebuild the counts from the separate actions.

### Scope and rules

- Start with 2022/23 to 2025/26 plus 2026/27. Add older seasons only if they improve results.
- Map players and teams across seasons with stable IDs. Do not rely on season-specific FPL element IDs.
- Handle transfers, position changes, new signings and promoted teams.
- Scoring rules changed between seasons, so do not train directly on old FPL point totals.
- Learn events (minutes, goals, assists, saves, defensive actions, cards) from all usable seasons, then apply 2026/27 scoring rules.
- Rebuild bonus under the 2026/27 BPS rules where the inputs exist. Flag where they do not.
- Missing fields stay missing, with an indicator. Never treat them as zero.

### Weighting across seasons

The current decay would give last season almost no weight. Separate the two jobs:

- Recent-form features may use short half-lives.
- Model fitting uses a much longer half-life plus a season-level weight.

Tune both inside the walk-forward loop, and compare against equal weighting. Use partial pooling so that GKP and FWD can borrow strength across players and seasons.

**Gate:** coverage report by season and field, unmatched records listed, leakage tests passing and a comparison of 2026/27-only against multi-season training.

## Stage 2: honest testing

- Develop with walk-forward tests on 2022/23 to 2025/26.
- Treat 2026/27 GW1 to GW16 as development data, because it has already been inspected.
- Keep finished gameweeks from GW17 onwards that nobody has inspected as the final test. Run it once after all choices are frozen.
- Store predictions before every future deadline.
- Define evaluation rows with a rule that no model controls, for example players who appeared in any of their club’s previous 4 matches. Score every method on the same rows.
- Baselines: `ridge-dc-v2`, last-5 average, raw component sum, price-and-minutes regression and FPL’s expected points where saved before the deadline.
- Report RMSE, MAE, Spearman, bias, calibration slope, top-5 capture for every method, captain points and Brier skill against base rates.
- Use paired bootstrap intervals that resample whole gameweeks.

## Stage 3: fix the model

Test these in order.

1. **Component sum.** Fix every point component at weight 1 and intercept at 0. This is the reference.
2. **Residual model.** Fit ridge to actual minus component sum, using context signals only, shrunk towards zero. Do not reapply weights to components.
3. **Cards.** Expected card points must always be zero or negative. Shrink card rates by player and position.
4. **Play probability.** Make every part of the prediction, including any correction, scale to zero as `pPlay` goes to zero.
5. **Remove overlap.** Ablate form, creativity, threat, consistency, H2H and fitness one at a time and in related groups.
6. **Bonus and saves.** Model them separately.
7. **Defensive contribution.** Estimate dispersion by position instead of fixing 0.08. Adjust for opponent and expected possession. Check calibration by probability band.
8. **Goalkeepers.** Use only relevant features. Model saves, penalty saves, clean sheets and goals conceded from the match model.
9. **Discounting.** Apply the 0.96 weekly discount in transfer planning only, not to expected points.
10. **Settings.** Retune window, penalty and decay with nested walk-forward testing.

## Stage 4: calibration

Recheck calibration after Stage 3. Only if bias remains, fit a monotonic calibration using earlier out-of-sample predictions. Never fit it on the rows it is scored on.

Report by position, prediction band, price band, home or away and horizon (1 to 5 gameweeks).

## Stage 5: challengers

After Stages 1 to 4 pass:

- Train position-specific LightGBM models and try a blend with the component model.
- Simulate each match at least 10,000 times for bonus, haul probability and 80% intervals. Check that intervals contain about 80% of outcomes.

Keep an addition only if it improves unseen results.

## 5. Acceptance criteria

Agree these before running the final test.

- Lower RMSE than `ridge-dc-v2` on identical rows, with the 95% interval of the difference excluding zero.
- Spearman and captain points no worse.
- Bias in the 4.5+ band within ±0.30, reported with its interval.
- No position with bias clearly different from zero.
- Card risk never raises a prediction.
- A player with zero play probability scores exactly 0.
- No leakage, and training and live features match.

If the final test is too small to settle a criterion, say it is inconclusive and continue logging live predictions.

## 6. Deliverables

1. Audit and data coverage report.
2. Updated code and tests.
3. Table showing the effect of each change.
4. Final comparison against all baselines.
5. Short model card with known limits.

## Start now

Run Stage 0 only. List any files, access or decisions you need.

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
