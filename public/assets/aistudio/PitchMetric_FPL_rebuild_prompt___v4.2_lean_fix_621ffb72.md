# PitchMetric v4.2: small, high-value fixes only

Copy everything below the line into a coding agent that has your repository and the v4.1 documentation.

---

## Role and goal

You are a senior football data scientist and TypeScript engineer. Make a small maintenance release, v4.2, from `v4.1-final-verified`. Verify the risks below, fix real bugs and stop. This is not a redesign.

## Rules

- Confirm each issue in the code with a failing test before fixing it. If it is not there, report that and move on.
- Fix correctness, leakage and legality bugs even if accuracy does not move.
- Accept an accuracy change only if RMSE improves by at least 0.02 and its 95% gameweek-bootstrap interval excludes zero, on data not used to design it.
- Add no new features to the model, new model families or new fitted constants.
- Do not tune anything on a test result.
- If a task grows beyond a small, contained change, stop and tell me the cost and likely benefit.
- Keep v4.1 available for rollback and comparison.

## Task 1: check the unseen test for leakage

For the 2024/25 test, list every season and row that feeds player priors, position priors, dispersion, scales and any other constant.

- A test of season S may use only earlier seasons, plus gameweeks of S before the deadline.
- 2024/25 end-of-season totals and anything from 2025/26 or later must not feed it.
- Check that price and ownership for captain baselines are the values known at each deadline.
- State where hand-set constants came from.

If leakage exists, build priors from earlier seasons and rerun once. Report old and new results, and do not tune afterwards.

## Task 2: fix likely bugs

1. **Doubtful players.** Test `deriveAvailabilityFactor` with status `d` and chances of 75, 50, 25, 0 and missing.
2. **Transfer pruning.** `paretoPruneCandidates` drops a player beaten by one team mate in the same position. A squad can hold two or three of them, and the better one may already be owned. Keep a player unless enough available alternatives beat him to fill every slot he could take.
3. **Solver claims.** Where beam search, shortlists or greedy swaps are used, call the result a heuristic, not exact. Compare it with exhaustive search on small test cases.
4. **Captain source.** Check whether the live captain pick uses simulation means while the backtest uses analytical points. Rank pairs by analytical expected points plus the captain’s chance of not playing times the vice-captain’s expected points. Use the simulation for risk columns. Backtest exactly what ships.
5. **Simulation parity.** The team goal limit is described as applying in live serving. Make live and backtest simulations use the same inputs and limits, and test it.

## Task 3: simplify

- Ship v4-physics if its position and band calibration pass on the clean rerun. The intercept and residual models have not shown a useful gain.
- Keep old models only in the benchmark code.
- Describe the intervals as covering about 85% in testing, not 80%.
- Replace the claim that 58% of variance is irreducible with “not explained by this model”, unless you can prove more.

## Task 4: cheap help for known limits

- Let me override a player’s start probability or minutes after late team news. Show that it is manual and store the original prediction too.
- Alert me when the fixture list, player status or chance of playing changes, then rerun.
- Let me mark a possible blank or double gameweek as a what-if in the planner.

Manual overrides and what-ifs must never enter training data or the model’s accuracy record.

## Leave alone

- Match randomness, red cards and surprise injuries.
- Small position or band biases, unless they persist on unseen gameweeks.
- Joint simulation across future weeks and chaining several chips.
- Cup fixture feeds, betting odds and new machine learning models.
- Defensive contribution tuning before enough unseen gameweeks exist. Just log predictions and results.

## Done when

- Each task is marked fixed, not present or deliberately skipped.
- `npm run verify:all` passes with the new tests.
- The clean 2024/25 result is reported.
- v4.2 is frozen with new checksums, and v4.1 and v4.2 predictions are both saved before the next deadline.

Then stop. Reopen only for a rule or data change, a reproducible bug or a breach of the monitoring limits.

## Start now

Do Task 1 and write the failing tests for Task 2. Report before changing model or solver code.
