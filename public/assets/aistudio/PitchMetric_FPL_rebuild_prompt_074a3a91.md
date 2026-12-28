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
