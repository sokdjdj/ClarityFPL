# PitchMetric FPL — Gated Engine Rebuild Log

Repository: `sokdjdj/FPL` (starting commit: `cde469f`)
Priority order: `Stage 0 (Audit & Baseline) → Stage 1 (Correct Data) → Stage 2 (Honest Testing) → Stage 3 (Objective & Physics) → Stage 4 (Better Model) → Stage 5 (Better Decisions)`

---

## Stage 0 — Read-Only Audit & Baseline (`cde469f`)

### 1. Local Cache Schema Inventory
- `.cache/vaastav-2324-{gw,players,fixtures,teams}.csv`: Complete 2023/24 season (`value`, `selected`, `transfers_*`, `own_goals`, `penalties_*`, `xG/xA/xGC`; pre-DefCon).
- `.cache/vaastav-2425-{gw,players,fixtures,teams}.csv`: Complete 2024/25 season (includes 322 `"AM"` rows, already filtered out by `parsePos` in `server/historyArchive.ts:178`; pre-DefCon).
- `.cache/fpl-2025-26-walkforward-v2.json`: Pre-Stage-1 cache lacked `value`, `ownGoals`, `penaltiesSaved`, `penaltiesMissed`. Rebuilt in Stage 1 as `fpl-2025-26-walkforward-v3.json` from `vaastav-2526-{gw,players,fixtures,teams}.csv`.

### 2. Stage 0 Findings Table

| Hypothesis | Classification | Exact `file:line` | Evidence & Action |
| :--- | :--- | :--- | :--- |
| Provisional-data training | **Confirmed Defect** | `server/predictionEngine.ts:62,1401,2508`; `server/fplService.ts:699` | `isFixtureComplete` admitted `finished_provisional` into training/ratings before Opta BPS/DefCon lock. Fixed in Stage 1 via `isFixtureOfficial` gating while preserving `isFixtureComplete` for live UI progress. |
| Hardcoded simulator BPS weights | **Confirmed Defect** | `server/predictionEngine.ts:588–599, 1154–1168` | BPS event weights (`penSaved*9`, `CS*12`, `gc*-4`, etc.) were duplicated outside `server/scoringConfig.ts`. Centralized in Stage 1 (`rules.bpsWeights` with official `penaltySave: 8`). |
| Availability train/serve gap | **Confirmed Limitation** | `server/fplService.ts:520–590`; `server/predictionEngine.ts:2606` | Historical CSVs have no per-GW injury flags; labeled `partial reconstruction`, added pre-deadline snapshot helper + 6-GW availability tests in Stage 1. |
| Minutes-pool filter | **Confirmed Weakness** | `server/predictionEngine.ts:2603` | Backtest skipped 0-recent-minute players; Stage 2 evaluates both `All` and strictly pre-deadline observable `Playable` populations identically across models/baselines. |
| Outfield Analytic vs. MC drift | **Confirmed Defect** | `server/predictionEngine.ts:603, 825–855` | 10-fixture GW18 audit showed `GKP 3.086/3.093` matched while `DEF 3.039/3.364` (`+4.0'` mins), `MID 3.159/3.414` (`+3.6'` mins), `FWD 3.509/4.123` (`+9.8'` mins) were inflated by `p/(1-p)` ES weight warping and `ensureMinPos` over-forcing. Fixed in Stage 3. |
| Team `xGC` (`max player xGC` vs `sum opp xG`) | **Acceptable Approximation (Keep)** | `server/fplService.ts:733–742`; `server/predictionEngine.ts:1374` | Benchmarked on 2025/26: `max(player.xGC)` (`gaRMSE=1.07989`, `csBrier=0.17743`) beat `sum(opp.xG)` (`1.07998`, `0.17755`) because summing player xG double-counts rebound passages. Kept `max(player.xGC)`. |
| `finishingMult × goalConversion` double-count | **Probable Weakness** | `server/predictionEngine.ts:2059–2087` | Player `finishingMult` shrunk against raw `xG` instead of `goalConversion[pos] * xG`, slightly double-discounting DEF. Fixed in Stage 3. |
| Magic constants & chip thresholds | **Confirmed Weakness** | `server/transferSolver.ts:130–135, 806–889`; `server/predictionEngine.ts:2299, 3265` | `0.65` auto-sub fudge, flat `0.85` future `pPlay`, `2.2` roll threshold, `14.5` xPts cap, and hardcoded chip thresholds (`TC 4.5 / BB 9.0 / FH 10.0 / WC 12.0`, `FH w<3`, `WC w=0`). Catalogued below and replaced in Stages 3 & 5. |

### 3. Stage 0 Baseline Numbers (`cde469f`, 2025/26 GW4–38 `Playable`, `n = 13,640`)
- **Full RMSE:** `2.6562` | **Oracle-Minutes RMSE:** `2.3083` → **Minutes Error Gap = `0.3479` RMSE** (`GKP 0.163`, `DEF 0.370`, `MID 0.380`, `FWD 0.260`).
- **2024/25 Out-of-Sample:** `ALL` RMSE `2.528`, Bias `+0.015`, Spearman `0.527`, Team GA slope `0.987`.

---

## Stage 1 — Constants Provenance Table

| Constant / Rule | Location | Tag | Notes |
| :--- | :--- | :--- | :--- |
| Goal/Assist/CS/GC/Saves/Cards/DefCon/Squad/Hit/FT limits | `server/scoringConfig.ts:34–70` | **(a) Official FPL rule** | Verified against official 2025/26–2026/27 FPL rules (`DEF 10 CBIT`, `MID/FWD 12 CBIRT`, max `5` FTs, two chip sets GW19/GW38). |
| `bpsWeights` (`3/6`, `12/12/18/24`, `9`, `12`, `2`, `8`, `-6`, `-6`, `-3`, `-9`, `-4`) | `server/scoringConfig.ts` | **(a) Official FPL rule** | Centralized from hardcoded simulator literals in Stage 1. |
| No back-to-back Free Hit (incl. GW19→20) | `server/fplService.ts:deriveAvailableChips` | **(a) Official FPL rule** | Enforced in Stage 1. |
| Team strength `priorK = 6.5`, `xgWeight = 0.65` | `server/predictionEngine.ts:1400, 1480` | **(b) Fit/evaluate in Stage 4** | Validated on both 2024/25 & 2025/26 (`cde469f`). |
| `posPrior90`, `shrinkRate`, `shrinkXG`, `DEFAULT_DEFCON_DISPERSION` | `server/predictionEngine.ts` | **(b) Fit/evaluate in Stage 4** | Prior shrinkage constants; kept minimal unless CI beats them. |
| `computeExpectedGkpSaves90` (`1.45 + 1.0*λ`, `0.65/0.35`) | `server/predictionEngine.ts:552` | **(b) Fit/evaluate in Stage 4** | Affine fixture-weighted saves rate; audited in Stage 2/4. |
| `gkpPenSaveEv` (`+0.055 * p60Plus`) | `server/predictionEngine.ts:2122` | **(b) Fit/evaluate in Stage 3/4** | 3-season empirical net GKP pen-save minus OG EV. |
| `predictFromModel` cap `14.5` | `server/predictionEngine.ts:2299` | **(d) Raise/Delete in Stage 3** | Raised to `25.0` in Stage 3 so elite DGW fixtures are not clipped. |
| `0.65` auto-sub fudge | `server/transferSolver.ts:135`; `predictionEngine.ts:3239` | **(c) Replace in Stage 5** | Replaced with exact formation-legal bench-order auto-sub cascade. |
| Flat `0.85` future-`pPlay` lift | `server/transferSolver.ts:130` | **(c) Replace in Stage 5** | Replaced with Stage 4 `horizonPPlay` (or decaying recovery curve fallback). |
| `2.2` roll threshold | `server/predictionEngine.ts:3265` | **(c) Replace in Stage 5** | Replaced with explicit decaying FT option value (`computeFtOptionValue`). |
| Hard pruning (`chanceOfPlaying < 75`, `expectedMinutes < 35`) | `server/transferSolver.ts:154, 229` | **(c) Replace in Stage 5** | Replaced with dominance-safe Pareto filtering. |
| Chip trigger thresholds (`TC 4.5`, `BB 9.0`, `FH 10.0`, `WC 12.0`) | `server/transferSolver.ts:806–889` | **(c) Replace in Stage 5** | Replaced with remaining-half-season opportunity-cost reserves decaying to `0` at GW19/GW38. |

---

## Stage 2 — Locked Multi-Horizon Evaluation Baseline (`scripts/eval-harness.ts`)

Both seasons run leak-free (`2025/26` with `2023/24 + 2024/25` priors; `2024/25` with `2023/24` priors; labeled *partial reconstruction — no historical injury flags*).

### 2025/26 (`Playable` = `minutes > 0` in `[k-4, k-1]`)
| Horizon | n | Model RMSE | Ridge RMSE | Last-5 RMSE | 95% CI vs Ridge | Bias | Slope |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| h1 | 13,634 | 2.6545 | 2.7138 | 2.9123 | `[-0.071, -0.046]` | +0.015 | 1.031 |
| h2 | 13,234 | 2.7120 | 2.8049 | 2.9595 | `[-0.171, -0.035]` | +0.061 | 0.900 |
| h3 | 12,837 | 2.7343 | 2.8562 | 2.9865 | `[-0.237, -0.034]` | +0.091 | 0.853 |
| h4 | 12,457 | 2.7746 | 2.9106 | 3.0010 | `[-0.256, -0.033]` | +0.115 | 0.767 |
| h5 | 12,066 | 2.8008 | 2.9571 | 3.0244 | `[-0.303, -0.021]` | +0.130 | 0.717 |
| h6 | 11,677 | 2.8010 | 2.9830 | 3.0216 | `[-0.311, -0.040]` | +0.148 | 0.697 |
| cum1_5 | 12,072 | 7.6403 | 8.3928 | 9.5773 | `[-1.296, -0.304]` | +0.397 | 0.860 |

- **`All` population (`h1`, `n = 27,510`):** Model `1.8979` vs Ridge `2.0072` (`CI [-0.123, -0.096]`), Last-5 `2.0775`, Spearman `0.719`; `cum1_5` (`n = 24,171`): `5.6862` vs Ridge `6.6793`.
- **Oracle-Minutes (`Playable h1`):** `2.6545` vs `2.3071` (**gap = `0.3474` RMSE**; `DEF 0.3704`, `MID 0.3803`, `FWD 0.2554`, `GKP 0.1633`).
- **`h1` Distributional (`Playable`):** `[p10, p90]` coverage `88.6%`, Mean CRPS `1.2038`.
- **Probability Brier (`Playable h1`):** `pStart 0.1471` (skill `0.405`), `p60+ 0.1541` (`0.383`), `pPlay 0.1398` (`0.277`), `CS 0.1212` (`0.075`), `DefCon DEF 0.1115` (`0.145`).
- **50-Fixture Analytic vs MC Parity (Starters):** `GKP 3.131/3.123 (-0.008)`, `DEF 3.027/3.332 (+0.304)`, `MID 3.214/3.421 (+0.208)`, `FWD 3.462/4.005 (+0.543)`.

### 2024/25 (`Playable`)
| Horizon | n | Model RMSE | Ridge RMSE | Last-5 RMSE | 95% CI vs Ridge | Bias | Slope |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| h1 | 13,829 | 2.5279 | 2.5769 | 2.7524 | `[-0.058, -0.040]` | +0.015 | 1.072 |
| h2 | 13,435 | 2.5601 | 2.6515 | 2.7777 | `[-0.172, -0.032]` | +0.045 | 0.994 |
| h3 | 13,035 | 2.5872 | 2.6961 | 2.8075 | `[-0.220, -0.025]` | +0.069 | 0.932 |
| h4 | 12,627 | 2.6005 | 2.7300 | 2.8113 | `[-0.240, -0.045]` | +0.085 | 0.893 |
| h5 | 12,240 | 2.6072 | 2.7548 | 2.8082 | `[-0.272, -0.047]` | +0.103 | 0.861 |
| h6 | 11,847 | 2.6131 | 2.8063 | 2.8236 | `[-0.308, -0.070]` | +0.111 | 0.863 |
| cum1_5 | 12,242 | 7.1294 | 7.8341 | 8.8454 | `[-1.259, -0.290]` | +0.337 | 0.952 |

- **Oracle-Minutes (`Playable h1`):** `2.5279` vs `2.2442` (**gap = `0.2837` RMSE**); `[p10, p90]` coverage `88.7%`, Mean CRPS `1.1064`.

### Part 1 Gate Decision: **PASS**
All Stage 1 hygiene/leakage/rules checks and Stage 2 locked multi-horizon benchmarks pass cleanly. Key findings driving Part 2:
1. Outfield MC parity drift (`+0.21` to `+0.54`) must be resolved in Stage 3.
2. Strong `h = 2..6` positive bias (`+0.06 → +0.15`) and slope decay (`1.03 → 0.70`) + large `0.28–0.35` Oracle-Minutes gap make **per-horizon minutes modeling (`h = 1..6`)** the #1 priority for Stage 4.


---

## Stage 3 — Objective Spec, Exact Physics & MC Parity (PASS)

### Changes Implemented
1. **1-Page Objective & Physics Spec:** Created `docs/OBJECTIVE_SPEC.md` defining player RMSE/calibration/Brier/`h=1` CRPS & coverage targets, exact 2026/27 scoring invariants, and exact Stage 5 decision EV formulas.
2. **Exact Conditional Poisson Sampling (CPS) Outfield Lineup Engine (`server/predictionEngine.ts`):**
   - Replaced Efraimidis–Spirakis (`pStart/(1-pStart)`) with `buildCpsLineupPlan` solving exact inclusion-probability weights via 14 iterations of elementary symmetric polynomial prefix/suffix DP (`O(M)` linear-scan sampling per draw).
   - Guarded positional minimums (`ensureMinPos(3,2,1)`) by club positional `pStart` sums (`>= req + 0.15`) so doubtful FWDs are never artificially forced into ~95% starts.
   - Calibrated `pFull90 = clamp((avgMinsWhen60Plus - 74.5) / 15.5, 0.05, 0.98)` and fixed `pAssistTeam` to use `expectedMinutes / 90` (lower bound `0.35`), plus realistic open-play BPS dispersion (`4.5 / 6.2 / 6.8 / 6.5`).
3. **Complete Analytic Event Accounting & Double-Count Fix (`server/predictionEngine.ts`):**
   - Added analytic own-goal + penalty-miss tail EV (`otherEv <= 0`) to `FeatureVector`, `extractPlayerFixtureFeatures`, `normalizeClubStartProbs`, `predictFromModel`, `computeAnalyticPointDistribution`, `compAcc['Pen/OG (Net)']`, and Stage 2 Oracle-Minutes.
   - Fixed `finishingMult × goalConversion` double-counting (`(totGoals + 45) / (totXG * goalMult + 45)`).
   - Raised `predictFromModel` upper cap from `14.5` to `25.0`.

### Stage 3 Verification & Parity Results (`.cache/stage3-physics.json`)
- **Tests & Lint:** `53/53` unit tests pass, `tsc --noEmit` exits `0`.
- **50-Fixture Analytic vs. 10k MC Parity (`2025/26`, likely starters):**

| Position | n | Stage 2 Diff (Sim − Ana) | Stage 3 Ana | Stage 3 Sim | Stage 3 Diff |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GKP | 98 | `-0.008` | `3.126` | `3.116` | **`-0.010`** |
| DEF | 377 | `+0.304` | `3.018` | `3.020` | **`+0.002`** |
| MID | 361 | `+0.208` | `3.207` | `3.126` | **`-0.082`** |
| FWD | 76 | `+0.543` | `3.457` | `3.323` | **`-0.134`** |

- **Locked Harness Check (`Playable` population):**
  - `2025/26`: `h1` `2.6545 → 2.6544` (Bias `+0.015 → +0.010`, CRPS `1.2038 → 1.2036`), `cum1_5` `7.6403 → 7.6364` (Bias `+0.397 → +0.369`).
  - `2024/25`: `h1` `2.5279 → 2.5276` (Bias `+0.015 → +0.009`, CRPS `1.1064 → 1.1062`), `cum1_5` `7.1294 → 7.1244` (Bias `+0.337 → +0.307`).
- **Stage 3 Gate Decision:** **PASS** — all physics invariants and MC parity targets verified with zero regressions; proceed to Stage 4 gated modeling experiments.


---

## Stage 4 — Better Model (Strict Dual-Season Keep-or-Delete Log)

All experiments were evaluated one at a time on the locked Stage 2 multi-horizon harness with **paired GW-clustered 95% bootstrap CIs** across **both** `2025/26` and `2024/25` (baseline = Stage 3 `.cache/stage3-physics.json`).

| Exp | Change | 2025/26 Key Result (95% CI) | 2024/25 Key Result (95% CI) | Decision |
| :--- | :--- | :--- | :--- | :---: |
| **4.1** | Per-horizon minutes logistic models (`h=1`, `h=2`, `h=3..4`, `h=5..6`) + `recentMinsAvg4` + `recentEarlySubRate` + `teammatesAheadPosMins` + evolved schedule `restDays` + attrition-preserving `h>=2` norm | `h1` **-0.0017** `[-0.0032, -0.0003]`, `h4` **-0.0222** `[-0.0297, -0.0148]`, `h6` **-0.0336** `[-0.0486, -0.0190]`, `cum1_5` **-0.0735** `[-0.1149, -0.0307]`, Bias `+0.369 → -0.004` | `h1` **-0.0012** `[-0.0022, -0.0002]`, `h4` **-0.0107** `[-0.0177, -0.0035]`, `h5` **-0.0133** `[-0.0200, -0.0065]`, `h6` **-0.0112** `[-0.0196, -0.0021]`, Bias `+0.307 → -0.036` | **KEEP** |
| **4.2** | Shallow plain-TS Newton depth-2 GBDT 50/50 blend with logistic | `pStart` Brier `0.1469 → 0.1462`, `p60+` `0.1536 → 0.1525`, CRPS `1.2028 → 1.2014`, **but** `h1` RMSE `[-0.0026, +0.0004]` ns | `pStart` Brier `0.1485 → 0.1481`, `h1` RMSE `[-0.0017, +0.0011]` ns, `h3` `+0.0019` `[0.0000, +0.0037]` slight regress | **DISCARD** (deleted `server/gbdtMinutes.ts`) |
| **4.3** | Soft team goal-share normalization toward `0.972 * lambdaTeam` | `h1` `+0.0001` `[-0.0004, +0.0006]` ns, `cum1_5` `0.0000` ns | `cum1_5` **`+0.0008`** `[+0.0003, +0.0012]` SIG REGRESS | **DISCARD** |
| **4.4** | Heavily pooled club home/away attack & defence splits (`K_ha = 16` toward club overall) | `cum1_5` **-0.0052** `[-0.0081, -0.0020]` (`All` `[-0.0054, -0.0014]`), slope `1.026 → 1.021` | `cum1_5` **-0.0058** `[-0.0093, -0.0023]` (`All` `[-0.0066, -0.0016]`), slope `1.069 → 1.061` | **KEEP** |

- **Live Parity Wiring:** Wired `byHorizon` minutes models, `computeTeammatesAheadPosMap`, `pooledHaSplit=true`, and optional `horizonPPlay?: number[]` (`src/types/fpl.ts`) into `runWalkForwardBacktest` and `server/fplService.ts`.
- **Note on Exp 4.2 (GBDT):** Plain-TS depth-2 GBDT consistently shaved `0.0004–0.0011` off `pStart/p60+` Brier and `~0.001` off CRPS on both seasons, showing mild non-linear minutes signal, but failed the pre-registered RMSE CI gate and slightly worsened `h3` slope calibration. Deleted cleanly per discipline.
- **Stage 4 Gate Decision:** **PASS** — Exp 4.1 + 4.4 kept, Exp 4.2 + 4.3 deleted cleanly; proceed to Stage 5 (`transferSolver.ts` exact cascades, chips, optimality gap check, and 2×2 headless replay).


---

## Stage 5 — Better Decisions, Chips, Optimality Gap & 2×2 Replay (PASS)

### Changes Implemented
1. **Exact Armband Cascade (`server/transferSolver.ts`):** `scoreSquadForWeek` now optimizes `(C, VC)` pair EV `val(C) + (1 - pPlay(C)) * val(VC)` across **all** horizon weeks `w = 0..H-1` using per-week `getWeekPPlay(p, w, H)`.
2. **Exact Bench-Order Auto-Sub Cascade (`server/transferSolver.ts`, `server/predictionEngine.ts`):** Added `computeExactAutoSubEV` using exact positional miss-count Poisson-binomial DP and ordered `B1 → B2 → B3` promotion respecting legal formation minimums (`>=3 DEF, >=2 MID, >=1 FWD`, GKP-for-GKP); replaced the flat `0.65` fudge in both `scoreSquadForWeek` and `analyzeSquad`.
3. **Per-Horizon Availability Recovery (`server/transferSolver.ts`):** Replaced flat `0.85` with `getWeekPPlay` reading Stage 4's `horizonPPlay[w]` (fallback smooth curve `1 - (1 - pPlay) * 0.55^w`).
4. **Explicit Decaying FT Option Value (`server/transferSolver.ts`, `server/predictionEngine.ts`):** Replaced flat `2.2` roll threshold with `computeFtOptionValue(fts)` decaying monotonically `[2.0, 1.5, 1.0, 0.55, 0.25, 0.0]`.
5. **Dominance-Safe Candidate Filtering (`server/transferSolver.ts`):** Removed hard `chanceOfPlaying < 75` and `expectedMinutes < 35` exclusions from `paretoPruneCandidates` and `buildHeuristicChipSquad`; pruned only zero-EV (`<= 0.01`) or strictly Pareto-dominated players.
6. **Full Chip Planning & Expiry (`server/transferSolver.ts`):** Added `computeChipOpportunityReserve(chip, targetGw)` using structural DGW/BGW/squad-rebuild benchmarks (`TC: 8.5, BB: 14.5, FH: 14.0, WC: 18.0`) decaying monotonically to `0` at GW19 and GW38 expiry. Evaluated `WC` and `FH` across all `w = 0..H-1`, enforced no back-to-back FH (including GW19→GW20), preserved FTs through WC/FH, and reverted pre-FH squad at `w+1`.

### Optimality Gap Check (`scripts/replay-manager.ts`)
- Synthetic 21-player 2-FT pool: **Exhaustive optimum `+24.00` vs. Upgraded Solver `+24.00` (Gap = `0.00` pts)**.

### Headless GW-by-GW 2×2 Replay Results (GW4–38, Per-GW `value` Prices, Half-Profit Selling Prices)

#### 2025/26 — NO CHIPS (Pure Transfers + Captaincy)
| Strategy | Net Pts | Hits | Transfers | Cap Pts |
| :--- | ---: | ---: | ---: | ---: |
| **Stage 4 Model + Upgraded Solver** | **2084** | 0 | 33 | 260 |
| Stage 4 Model + Legacy Solver | 1944 | 0 | 31 | 195 |
| Stage 2 Ridge + Upgraded Solver | 1812 | 0 | 33 | 167 |
| Never-Transfer Baseline | 1969 | 0 | 0 | 263 |
- **Model gain (same Upgraded Solver):** **`+272`** vs Ridge, **`+115`** vs Never
- **Solver gain (same Stage 4 Model):** **`+140`** vs Legacy
- **Optimizer's Curse (top-15 moves/GW):** pred Δ `+1.71` vs realized Δ `+1.64` (optimism gap = **`0.07` pts/move**)

#### 2025/26 — WITH CHIPS (`WC/FH/BB/TC`, GW19 & GW38 expiry)
| Strategy | Net Pts | Hits | Transfers | Cap Pts | Chips Used |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Stage 4 Model + Upgraded Solver** | **2033** | 0 | 25 | 273 | WC@8, BB@10, TC@11, FH@15, WC@20, TC@26, FH@31, BB@35 |
| Stage 4 Model + Legacy Solver | 1903 | 0 | 26 | 231 | WC@4, BB@5, TC@6, FH@15, WC@20, BB@21, TC@22, FH@25 |
| Stage 2 Ridge + Upgraded Solver | 1847 | 0 | 26 | 170 | WC@9, BB@12, TC@13, FH@15, WC@22, TC@26, FH@31, BB@35 |
- **Model gain:** **`+186`** vs Ridge | **Solver gain:** **`+130`** vs Legacy

#### 2024/25 — NO CHIPS (Pure Transfers + Captaincy)
| Strategy | Net Pts | Hits | Transfers | Cap Pts |
| :--- | ---: | ---: | ---: | ---: |
| **Stage 4 Model + Upgraded Solver** | **2104** | 0 | 33 | 247 |
| Stage 4 Model + Legacy Solver | 2028 | 0 | 31 | 257 |
| Stage 2 Ridge + Upgraded Solver | 2032 | 0 | 34 | 283 |
| Never-Transfer Baseline | 1717 | 0 | 0 | 173 |
- **Model gain (same Upgraded Solver):** **`+72`** vs Ridge, **`+387`** vs Never
- **Solver gain (same Stage 4 Model):** **`+76`** vs Legacy
- **Optimizer's Curse (top-15 moves/GW):** pred Δ `+2.12` vs realized Δ `+1.96` (optimism gap = **`0.16` pts/move**)

#### 2024/25 — WITH CHIPS (`WC/FH/BB/TC`, GW19 & GW38 expiry)
| Strategy | Net Pts | Hits | Transfers | Cap Pts | Chips Used |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Stage 4 Model + Upgraded Solver** | **2031** | 0 | 26 | 280 | WC@8, TC@9, FH@12, BB@16, WC@20, TC@23, FH@29, BB@33 |
| Stage 4 Model + Legacy Solver | 2176 | 0 | 26 | 304 | WC@4, TC@5, BB@8, FH@15, WC@20, BB@21, TC@22, FH@25 |
| Stage 2 Ridge + Upgraded Solver | 2077 | 0 | 26 | 261 | WC@7, TC@13, FH@14, BB@16, WC@20, TC@24, FH@25, BB@35 |
- **Model gain:** `-46` vs Ridge | **Solver gain:** `-145` vs Legacy (high single-path captaincy & WC turnover variance: Legacy WC@4/20 hit +304 cap pts vs +280)

### Honest Chip-Replay Observation
- Structural reserves cleanly stopped burning single-GW chips in GW4–6 and hit real late-season **FH@GW29/31** and **BB@GW33/35** windows.
- In both seasons, playing **Wildcards** without live injury/news flags churned healthy squads into mean-reverting recent-form picks, costing `51–73` pts vs. the `NO CHIPS` path (`2033 vs 2084` and `2031 vs 2104`). Note also: one season is one noisy path — single-season WC/captaincy variance dominates chip-delta comparisons.

### Stage 5 Verification
- **Unit tests:** `54/54` passing (`npm test`).
- **TypeScript lint:** `tsc --noEmit` exits `0`.
- **Production build:** `vite build` succeeds (`254ms`).
- **Bug caught & fixed during Stage 5:** `scripts/replay-manager.ts` initially filtered out `'GK'` rows in `vaastav-2526-gw.csv` (already normalized in `server/historyArchive.ts:181` and `scripts/eval-harness.ts:211`); fixed and re-verified.

---

## Phase 0 — Data Hygiene, Compute De-Bloat, 2026/27 BPS & Joint Chip MILP (STOP FOR REVIEW)

> Standing caveat: **Effective sample size for season-level effects is `n = 2` development seasons (`2024/25`, `2025/26`).** Season-level variance is unquantified until evaluated on clean future pre-deadline `2026/27` snapshots. `snapshots/gw18-predictions-predeadline.json` is explicitly flagged `contaminated: true` and excluded from holdout use.

### Baseline Reproduced Before Phase 0 Changes
- Unit tests: `82/82` passing (`npm test`).
- TypeScript check: `tsc --noEmit` exits `0`.
- `eval-harness.ts --window season_ewma --fast --label phase0-baseline`:
  - `2025/26 Playable`: `h1` RMSE `2.6060` (Ridge `2.6781`, Bias `0.021`, Slope `1.071`, CRPS `1.1837`, Oracle-Mins gap `0.3495`), `cum1_5` RMSE `7.4530` (Bias `0.093`, Slope `1.068`).
  - `2024/25 Playable`: `h1` RMSE `2.5452` (Ridge `2.5862`, Bias `0.013`, Slope `1.030`, CRPS `1.1073`, Oracle-Mins gap `0.2835`), `cum1_5` RMSE `7.0766` (Bias `-0.003`, Slope `1.106`).

### Task 0.1 — Eliminate Redundant Heavy Compute
1. **Baseline / Failure Mode:** Live serving ran the legacy heuristic `solveMultiGwTransferPlans` before HiGHS MILP on every `/api/fpl/manager` & `/api/fpl/squad-analyze` request (`1,348.3 ms` on a 350-player pool), ran dead-unused 10,000-draw live match MC (`890.1 ms` per 10 fixtures), re-ran `runWalkForwardBacktest` on dashboard cache expiry with `O(N^2)` scans, defaulted `server.ts` to `'recent_5'`, and ran an extra shadow-cash MILP solve on every manager profile load. `simulateFixture10k` had zero callers.
2. **Change Implemented:**
   - Added `skipTransferSolver?: boolean` to `analyzeSquad` (`server/predictionEngine.ts`); passed `skipTransferSolver: true` and `includeShadowCash: false` in `server/fplService.ts`. Heuristic solver runs only as fallback inside `enhanceRecommendationWithMilp` (`server/optimizer/index.ts`).
   - Deleted dead `simulateFixture10k` (`server/predictionEngine.ts`). Extended `computeAnalyticPointDistribution` with `pBlank2OrLess`/`pHaul10Plus` and added `convolveAnalyticDistributions` for exact DGW discrete PMF convolution. Removed live `simulateMatchFixture10k` and `jointDrawsCache` from `server/fplService.ts` (offline simulator retained strictly for diagnostics/tests).
   - Added `walkForwardCache` keyed by `(seasonCacheKey, evalLatestGW, liveAuditGW, window)` in `server/fplService.ts` and replaced `O(N^2)` inner loops in `runWalkForwardBacktest` with `byEventPlayerMap` + incremental `priorAll`.
   - Changed `parseWindow` default in `server.ts` from `'recent_5'` to `'season_ewma'`.
3. **Validation Results:**
   - `analyzeSquad` (350 players, 4 chips): `1,348.3 ms → 0.16 ms` (**8,648× faster** before HiGHS).
   - 10-fixture distribution quantiles/probs: `890.1 ms` (10k match MC) → `6.24 ms` (analytic PMF, **143× faster**).
   - `eval-harness.ts --window season_ewma --fast --label phase0-post`: bit-for-bit identical (`2025/26 h1 2.6060 / cum1_5 7.4530`, `2024/25 h1 2.5452 / cum1_5 7.0766`).
4. **Verdict:** `KEEP` (compute hygiene, zero accuracy regression).

### Task 0.2 — Data Hygiene, 2026/27 BPS Rules & Manual Override Propagation
1. **Baseline / Failure Mode:**
   - `parseLiveElementFixtureMatches` (`server/fplService.ts:348`) admitted started/in-play fixtures into `allMatches`, collapsing starters' `pStart` mid-match (e.g., GW18 v5.0 snapshot captured during live MUN v NFO).
   - `server/scoringConfig.ts` lacked explicit 2026/27 BPS fields (`saveInsideBox: 3`, `saveOutsideBox: 2`, `bigChanceSave: 1`, `cbiPerBps: 3`, `tackledDeduction: 0`) and used flat `save: 2` with un-rebased historical `bpsPer90` priors.
   - `analyzeCustomSquad` inline manual overrides capped `nextGwXPts` at `14.5`, scaled components linearly, and failed to propagate overrides beyond `w = 0`.
2. **Change Implemented:**
   - Restricted `parseLiveElementFixtureMatches` strictly to `fx.finished || fx.finished_provisional` (keeping `liveActivePlayers` derived directly from live GW elements for UI progress). Exported `checkClubPStartHygiene` flagging any club with next-GW outfield `pStart` sum `< 9.0` into `auditNotes`. Marked `snapshots/gw18-predictions-predeadline.json` with `"contaminated": true` and reason metadata.
   - Updated `FPL_2026_27_RULES.bpsWeights` (`saveInsideBox: 3`, `saveOutsideBox: 2`, `bigChanceSave: 1`, `save: 2.6` blended approximation, `penaltySave: 8`, `cbiPerBps: 3`, `tackledDeduction: 0`). Added `rebaseHistoricalBpsPer90` and `bpsRuleEra` (`'legacy'` for historical `2024/25–2025/26` evaluations; `'2026_27'` for live serving).
   - Extracted `applyManualOverridesServer` (`server/fplService.ts`): lifts `14.5` cap to `25.0` (aligned in `src/utils/userOverrides.ts`), recomputes components non-linearly, and propagates overrides to `w = 1..H-1` via `0.55^w` recovery attenuation (updating `fiveGwXPts` and captaincy).
   - *Explicit Historical Data Approximation:* `vaastav`/FPL historical CSVs do not expose inside- vs outside-box saves, big-chance saves, raw tackled counts, or isolated CBI split. `save: 2.6` assumes ~60% inside-box PL save share (`0.60*3 + 0.40*2`), and `rebaseHistoricalBpsPer90` applies conservative positional shifts (`DEF -1.1`, `GKP +1.75`, `MID +0.9`, `FWD +1.05`).
3. **Validation Results:** Test-first unit tests failed before fix and pass after (`Phase 0.2.1`, `Phase 0.2.2`, `Phase 0.2.3`, `Phase 0.2 BPS weights`). Historical eval harness unchanged (exact `legacy` era parity).
4. **Verdict:** `KEEP-AS-HYGIENE`.

### Task 0.3 — Joint Multi-Chip MILP Scheduling
1. **Baseline / Failure Mode:** `enhanceRecommendationWithMilp` evaluated `freehit` and `wildcard` one at a time at `w = 0` only and fell back to legacy heuristics for `bboost`/`tcaptain`, allowing unused H1 chips to expire past GW19.
2. **Change Implemented:**
   - Added `mode: 'joint_chips'` (`solveJointChipMilp`) to `server/optimizer/milpSolver.ts` with joint binary chip variables (`wc[w]`, `fh[w]`, `bb[w]`, `tc[w]`), `<= 1` chip per GW, at most once per available chip, no back-to-back Free Hit (including GW19→GW20), FT preservation across WC/FH, automatic FH squad reversion at `w+1`, and opportunity-cost reserves decaying to `0` at GW19 / GW38 expiry.
   - Wired `solveJointChipMilp` into `server/optimizer/index.ts`, added `chipSchedule` to `MultiGwPlanOption` (`src/types/fpl.ts`), and added `nextGwNumber`, `availableChips`, `lastFreeHitGw` to `buildMilpCacheKey` (`server/optimizer/worker.ts`).
3. **Validation Results:**
   - Test `Phase 0.3` (GW17, `['freehit', 'bboost', 'tcaptain']`): scheduled all 3 chips across GW17, GW18, and GW19 (with `fh` preserving FTs and making 0 permanent transfers) in `~1.9s`.
   - Test `Phase 0.3` (GW17, `['wildcard', 'bboost', 'tcaptain']` + `lastFreeHitGw = 19` at GW20): scheduled all 3 chips across GW17, GW18, GW19 with 0 WC hits, FT preservation, and blocked back-to-back FH at GW20 in `~0.4s`.
4. **Verdict:** `KEEP`.

### Phase 0 Gate Verification
- **Unit tests:** `88/88` passing (`npm test`).
- **TypeScript lint:** `tsc --noEmit` exits `0`.
- **Production build:** verified with `npm run build` (`vite build`).
- **Status:** **STOPPED AT PHASE 0 REVIEW GATE** — awaiting approval before Phase 1 (decision-aligned scoreboard, de-vigged bookmaker odds, Understat feature store, all-comp congestion), Phase 2 (penalty decomposition + Python LightGBM minutes & position-specific residual stackers), and Phase 3 (replay-tuned MILP & perturbed-input sensitivity solves).

---

## Phases 1–3 — Decision-Aligned Scoreboard, HistGBDT Models & Perturbed-MILP Sensitivity

> Standing caveat: **Effective sample size for season-level effects is `n = 2` development seasons (`2024/25`, `2025/26`).** All Phase 2 ML models were evaluated strictly **out-of-season** (`2024/25` trained on `2023/24` only; `2025/26` trained on `2023/24 + 2024/25` only) with zero leakage and JSON export parity `< 1.2e-5`. `lightgbm` could not load on this macOS host due to missing `libomp.dylib` (no Homebrew), so `scikit-learn 1.6.1 HistGradientBoostingClassifier / HistGradientBoostingRegressor` (LightGBM-style histogram leaf-wise GBDT with L2 regularization and native missing-value routing) was used and exported to compact JSON for zero-dependency TS inference (`server/gbdtInference.ts`).

### Phase 1 — Decision-Aligned Scoreboard, Odds Pipeline & Feature Store
1. **Baseline / Failure Mode:** Global RMSE over all playable players hid premium shrinkage and DGW underprediction; no pre-closing odds de-vig pipeline or multi-horizon `1/3/5/10/38` feature store existed.
2. **Change Implemented:**
   - **Scoreboard (`scripts/eval-harness.ts`):** Added Top-30/pos `h1` & `cum1_5` RMSE/Spearman, DGW vs SGW calibration, lagged `t-1` price tiers, return tiers, captain/Top-11 pts/GW vs oracle, and paired `--baseline` GW-clustered 95% bootstrap CIs.
   - **Odds Pipeline (`server/oddsModel.ts`, `server/oddsService.ts`, `.env.example`):** Power & multiplicative de-vigging, bivariate Dixon–Coles `(λ_H, λ_A)` solver, anytime-scorer implied xG (`-ln(1 - p)`), strict pre-closing CSV parser (blocks `*C*` closing cols & Friday kickoffs), and optional live `ODDS_API_KEY` adapter.
   - **Feature Store (`server/featureStore.ts`):** Strictly lagged (`event < cutoffEvent`) `1/3/5/10/38` rolling player/team/opponent stats, home/away venue splits, `consecutiveGwsMissed`, `minutesSinceReturn`, `daysUntilNextMatch`, `teamManagerRotationIndex`, and `laggedValue`.
3. **Validation Results (Full GW4–38 `phase1-baseline`):**
   - `2025/26 Playable`: `h1` RMSE **`2.6526`** (Ridge `2.7141`, CI `[-0.073, -0.048]`), Top-30/pos `3.2833` (Spearman `0.315`), Captain `6.60`/GW (`231`), `£7.0–9.9` bias `-0.272`, DGW bias `-0.097`, Brier `pStart 0.1469 / p60+ 0.1536 / CS 0.1213`.
   - `2024/25 Playable`: `h1` RMSE **`2.5260`** (Ridge `2.5768`, CI `[-0.060, -0.041]`), Top-30/pos `3.3994` (Spearman `0.354`), Captain `8.71`/GW (`305`), `£7.0–9.9` bias `-0.197`, `>= £10.0` bias `-0.174` (slope `1.367`), DGW bias `-0.527`, Brier `pStart 0.1485 / p60+ 0.1561 / CS 0.1117`.
   - *Explicit External Data Gaps (Rule 5):* (a) `football-data.co.uk` returned SSL cert error 60 from curl (no cert verification bypass used) — historical odds blend weight kept strictly at `0` by default; (b) `vaastav` Understat exists for `2024/25` only (missing `2025/26`), excluded to avoid asymmetric dev-season training; (c) non-PL cup schedules absent from pinned archives.
4. **Verdict:** `KEEP` (scoreboard + feature store + live-ready odds adapter with honest `w=0` default).

### Phase 2 — Penalty Decomposition, Triage List & Rule-3-Gated HistGBDT Models
1. **Baseline / Failure Mode:** Logistic minutes missed non-linear injury-return ramps, manager rotation, and multi-horizon rolling trends; `penaltiesOrder` was unused analytically; no pre-deadline uncertain-starters triage list existed; `MID` suffered premium shrinkage bias.
2. **Change Implemented:**
   - **Zero-dependency GBDT inference (`server/gbdtInference.ts`, `server/models/index.ts`)** + dataset exporter (`scripts/export-ml-dataset.ts`: `41,274` strictly pre-deadline rows across `2023/24–2025/26`) + Python trainer (`ml/train_models.py`).
   - **Penalty decomposition & triage:** Wired live `penaltiesOrder` into `extractPlayerFixtureFeatures` (`server/predictionEngine.ts`) and added `buildUncertainStartersTriage` onto `DashboardPayload` (`server/fplService.ts`).
   - **HistGBDT Minutes Model (`server/models/gbdt-minutes.json`):** Regularized classifiers (`max_leaf_nodes=15, max_depth=4, min_samples_leaf=80, l2=5.0`) blended with logistic baseline (`started α=0.75`, `played60 α=0.75`, `played α=1.0`).
   - **Position-Specific Residual Stackers (`server/models/gbdt-residuals.json`):** Regularized regressors (`max_leaf_nodes=12, max_depth=3, min_samples_leaf=120, l2=15.0`) tested independently per position.
3. **Validation Results (Strict Out-of-Season Full `eval-harness.ts` vs `phase1-baseline`):**
   - **Minutes Model Only (`exp-gbdt-minutes`):**
     - `2025/26`: `pStart` Brier `0.1469 → 0.1418`, `p60+` `0.1536 → 0.1483`, `Playable h1` RMSE `2.6526 → 2.6404` (**`-0.0122`**, 95% GW-CI **`[-0.016, -0.008]`**), `cum1_5` **`-0.0308`**, CRPS `1.2030 → 1.1918`.
     - `2024/25`: `pStart` Brier `0.1485 → 0.1446`, `p60+` `0.1561 → 0.1523`, `Playable h1` RMSE `2.5260 → 2.5172` (**`-0.0088`**, 95% GW-CI **`[-0.012, -0.006]`**), `cum1_5` **`-0.0203`**, CRPS `1.1055 → 1.0972`.
   - **Position-Specific Residual Stacker (Per-Position Rule 3 Gate):**
     - `MID (w=0.25)`: `2024/25` `2.4876 → 2.4833` `[-0.0073, -0.0014]`; `2025/26` `2.5542 → 2.5515` `[-0.0045, -0.0010]` → **`KEEP`**.
     - `GKP`: `24/25 [-0.0038, +0.0013]`, `25/26 [-0.0030, +0.0003]` → **`REVERT` (`w=0`)**.
     - `DEF`: `24/25 [-0.0024, +0.0020]`, `25/26 [-0.0028, +0.0009]` → **`REVERT` (`w=0`)**.
     - `FWD`: `24/25 [-0.0019, +0.0013]`, `25/26 [-0.0017, +0.0014]` → **`REVERT` (`w=0`)**.
   - **Combined Shipped (`exp-gbdt-minutes-plus-mid-res`):**
     - `2025/26`: `Playable h1` **`2.6526 → 2.6400`** (`-0.0126`, CI **`[-0.017, -0.008]`**), `cum1_5` `-0.0329`, **Captain `6.60 → 6.77`/GW**, **`£7.0–9.9` bias `-0.272 → -0.179`**, **DGW bias `-0.097 → -0.033`** (RMSE `3.7158 → 3.6716`).
     - `2024/25`: `Playable h1` **`2.5260 → 2.5158`** (`-0.0102`, CI **`[-0.014, -0.007]`**), `cum1_5` `-0.0251`, **Top-30 h1 RMSE `3.3994 → 3.3759` (`-0.0235`)**, **Captain `8.71 → 9.40`/GW (`+0.686`/GW)**, **`£7.0–9.9` bias `-0.197 → -0.047`**, **DGW bias `-0.527 → -0.490`** (RMSE `4.4376 → 4.3999`).
4. **Verdict:** **`KEEP`** HistGBDT Minutes (`started`/`played60`/`played`) + `MID` Residual (`w=0.25`); **`REVERT`** `GKP`/`DEF`/`FWD` residuals.

### Phase 3 — HiGHS MILP Replay Sweep & Perturbed-Input MILP Sensitivity
1. **Baseline / Failure Mode:** `decisionLayer.ts` only perturbed 10 already-fixed deterministic plans rather than re-solving the MILP under noise; solver constants (`δ`, `hitMargin`) needed replay verification.
2. **Change Implemented:**
   - Added `server/optimizer/sensitivity.ts` running `N = 50` (interactive) true perturbed HiGHS MILP re-solves (team-correlated + idiosyncratic shocks to **both** `xPts` and `pStart/minutes`, `maxPoolSize=60`, `maxAlternatives=1`, `4.2s` hard cap), surfacing `robustnessPct` & `isFragile` on `TransferPackage` and plan labels.
   - Added off-by-default `differentialMode?: boolean` tie-breaker (`delta <= 0.35`) to `buildCaptainRecommendations`.
3. **Validation Results:**
   - **Replay sweep (`NO CHIPS`, GW4–38, HiGHS MILP):**
     - `2024/25` default (`δ=0.90, β=0.10, hit=2.0`): **`2,126` pts** (2 hits, 37 tr, `318` cap pts, `68.2s` — `+52` vs legacy `SHIPPED 2,074`).
     - `2024/25` `δ=0.85, β=0.10, hit=2.0`: `2,125` pts (4 hits, 39 tr, `303` cap pts — `-1` pt).
     - `2024/25` `δ=0.90, β=0.10, hit=2.5`: `2,022` pts (3 hits, 38 tr, `290` cap pts — `-104` pts).
     - `2025/26` default (`δ=0.90, β=0.10, hit=2.0`, out-of-sample): **`2,090` pts** (8 hits, 43 tr, `258` cap pts, `65.4s` — `+6` vs proxy `2,084`, `+146` vs legacy `1,944`).
   - **Perturbed-MILP Sensitivity test (`server/optimizer/sensitivity.test.ts`):** `N = 50` full solves completed in **`739 ms`** (6.7× faster than 5s budget); dominant move robustly selected (`>= 70%`), thin edges flagged `isFragile = true`.
4. **Verdict:** **`KEEP`** default `δ=0.90, β=0.10, hitMargin=2.0` + **`KEEP`** true perturbed-input MILP sensitivity (`server/optimizer/sensitivity.ts`).

### Final Verification (Phases 0–3 Complete)
- **Unit tests:** `96/96` passing (`npm test`).
- **TypeScript lint:** `tsc --noEmit` exits `0`.
- **Production build:** `vite build` succeeds (`669ms`).

---

### Post-Phase-3 Line-by-Line Engine Audit & Fixes
A line-by-line audit of `git diff main..HEAD` caught and fixed **8 real bugs** (7 live/solver/override bugs + 1 tie-break bug surfaced by the existing `decisionLayer.test.ts` suite), each backed by a test-first regression test:

1. **Live `laggedValue = 0` (`server/featureStore.ts`, `server/fplService.ts`):** `parseLiveElementFixtureMatches` omits `m.value`, blinding both live GBDT models to player price. Added `fallbackValue` on `extractLagFeatures` (used only when historical `m.value` is absent; zero impact on historical evals).
2. **DGW team-match aggregation (`server/featureStore.ts`):** `buildFeatureStoreIndex` keyed `teamMatchStats` by `${teamId}:${event}`, merging Double Gameweeks into a single summed row. Keyed by `${teamId}:${event}:${opponentId}:${wasHome ? 1 : 0}` and deduplicated `teamCompletedGws`.
3. **GBDT overwriting FPL injury/doubtful flags (`server/models/index.ts`, `server/fplService.ts`):** Blending `gbdtMinutesModel` (trained without injury flags) onto pre-scaled doubtful probabilities inflated a 50% doubtful starter from `0.45 → 0.79`. Reconstructed healthy-state inputs/features before blending, then re-scaled final probabilities by `availFactor` (and scaled `applyGbdtResidualAdjustment` delta by `availFactor`, with `[0, 4.0]` denominator clamps on `mScale`/`pScale`/`cScale`).
4. **Cameo-to-starter manual override recovery (`server/fplService.ts`, `src/utils/userOverrides.ts`):** Promoting a 15-minute cameo (`p60Plus = 0`) to an 85-minute starter kept `xCS = 0` and `defCon = 0` and capped `minsScale` at `2.5`. Recomputed `xCS`/`defCon` from conditional probabilities when `p60Plus <= 0.05 && targetP60 > 0.15`, lifted `minsScale` cap for `baseMins < 35`, and lifted non-blank future horizon weeks smoothly when recovering from zero.
5. **Joint-chip MILP Free Hit `w >= 1` stale selling price (`server/optimizer/milpSolver.ts`):** Players owned at `w = 0` and sold at `w = 0` still paid `saleValueTenths` inside FH at `w >= 1` instead of `marketTenths`. Added `retainFh[k, w]` continuous variables (`retainFh <= sFh[p, w]` and `retainFh <= s[p, w - 1]`) for exact FH budgeting.
6. **Joint-chip MILP parity & feasibility (`server/optimizer/milpSolver.ts`, `server/optimizer/index.ts`):** Fixed artificial £50m bank cap (`colUpper[bankCol] = 500` → `Math.max(2000, totalBudgetTenths + 500)`), matched terminal bank objective (`beta / 10`), added `bIdx` `-1e-4` tie-breaker, added `hits[w] <= tr[w]` to both normal and joint-chip MILP, raised joint-chip pool cap to `110`, and populated `chipMoves` for Free Hit (`fhSquadIds`).
7. **Synchronous sensitivity blocking event loop (`server/optimizer/worker.ts`, `server/optimizer/index.ts`):** Added `runMilpSensitivityCached` (worker-thread offload + LRU cache + safe in-process fallback) and replaced synchronous `runMilpSensitivityAnalysis` in `enhanceRecommendationWithMilp`.
8. **Decision-layer tie-break noise (`server/optimizer/decisionLayer.ts`):** `candidatesForTop.sort` flipped mathematically identical plans (`CostlyEq £0.0m ITB` ahead of `CheaperEq £1.5m ITB`) on noisy MC `stdDev`. Ordered `bankAfter` (`>= 0.1`) before `stdDev` within the `<= 1.0 xPt` tie band and applied `byGainThenBank` to `oneMoves`/`freePkgs`/`hitPkgs`.

#### Final Post-Audit Verification
- **Unit tests:** `102/102` passing (`npm run verify:all`, `+6` new regression tests).
- **TypeScript lint:** `tsc --noEmit` exits `0`.
- **Production build:** `vite build` succeeds (`222ms`).
- **Full `eval-harness.ts --window season_ewma --gbdt-minutes --gbdt-residuals` vs. `phase1-baseline`:**
  - `2025/26`: `Playable h1` `2.6526 → 2.6398` (`-0.0128`, 95% GW-CI `[-0.017, -0.009]`), `cum1_5` `7.5570 → 7.5241`, `pStart` Brier `0.1469 → 0.1418`, `p60+` Brier `0.1536 → 0.1482`, `CS` Brier `0.1213 → 0.1207`, `DGW` RMSE `3.7158 → 3.6692` (bias `-0.097 → -0.031`), `£7.0–9.9` bias `-0.272 → -0.179`, Captain `6.60 → 6.771`/GW (`231 → 237`), `CRPS` `1.2030 → 1.1917`.
  - `2024/25`: `Playable h1` `2.5260 → 2.5157` (`-0.0103`, 95% GW-CI `[-0.014, -0.007]`), `cum1_5` `7.0828 → 7.0577`, `pStart` Brier `0.1485 → 0.1446`, `p60+` Brier `0.1561 → 0.1523`, `CS` Brier `0.1117 → 0.1115`, Top-30/pos `h1` RMSE `3.3994 → 3.3757` (Spearman `0.354 → 0.359`), `DGW` RMSE `4.4376 → 4.3999` (bias `-0.527 → -0.490`), `£7.0–9.9` bias `-0.197 → -0.047`, Captain `8.714 → 9.400`/GW (`305 → 329`), `CRPS` `1.1055 → 1.0971`.

---

## ClarityFPL v6 — Availability-Aware Minutes, Returning Players & Evidence Hygiene

> **Standing Caveat (`dev-season only`):** Both `2024/25` and `2025/26` have been reused across development iterations (`n = 2` seasons). All accuracy gains below are strictly out-of-season walk-forward (`2024/25` trained on `2023/24` only; `2025/26` trained on `2023/24 + 2024/25` only) evaluated against the **availability-aware shipped baseline** (`.cache/v6-baseline-avail.json`), NOT a no-injury backtest. All HistGBDT models use `scikit-learn 1.6.1 HistGradientBoosting` with **GW-grouped early stopping** and Python/TS JSON parity `<= 3.49e-6`.

### Keep / Revert Summary (Per Task)

| Task | Change | Dual-Season Result (dev-season only) | Verdict |
| :--- | :--- | :--- | :---: |
| **Task 0** | Pre-deadline availability archive (`Randdalf/fplcache@d6f7bacdabb7f86683a05e2250b97272c3f2e575`, SHA-256 verified, `snapshotIso < deadlineIso`, `is_next === gw`), `AllAvailable` & `ReturningRegular` slices, `h >= 2` `deriveHorizonAvailabilityFactor` parity | 114/114 near-deadline GWs (median `4.4h` pre-deadline) + 114/114 T-48h GWs (median `52.4h`); real flags alone moved `h1` RMSE `-0.0425` (`25/26`) & `-0.0360` (`24/25`), and `h >= 2` horizon flags moved `cum1_5` `-0.1281` (`25/26`) & `-0.1145` (`24/25`) | **KEEP** |
| **Task 1** | Returning regular fix (`isReturningRegularPlayer`: `baseStart 0.20`, `basePlayed 0.39`, `base60 0.85×baseStart`, `avail` applied on top); fringe players (`<=0.035/0.07`) & backup GKPs (`<=0.012/0.014`) stay capped | Wired across `predictionEngine.ts`, `fplService.ts`, `eval-harness.ts`, `export-ml-dataset.ts`, `replay-manager.ts` with unit tests | **KEEP (bug fix)** |
| **Task 2A** | Availability-aware HistGBDT minutes (**Set A**, 35 feats = 28 base + 7 flags/returning, `alpha = 1.0`, GW-grouped early stop, **blend-before-norm**, canonical `recomputeFromMinutes`, flagged players locked out of upward club rescaling) | `25/26`: `h1` **`-0.0102`** `[-0.014, -0.007]`, `AllAvail` **`-0.0089`** `[-0.012, -0.006]`; `24/25`: `h1` **`-0.0077`** `[-0.011, -0.004]`, `AllAvail` **`-0.0074`** `[-0.010, -0.004]`. After-norm was worse (`+0.0024 [0.001, 0.004]` on `25/26`; `+0.0004 [-0.002, 0.002]` on `24/25`) | **KEEP** |
| **Task 2B** | Set B (40 feats: Set A + ownership, transfer velocity, `penaltiesOrder`, `currentPrice`) vs Set A (near-deadline & T-48h) | Near-deadline: `25/26 -0.0030 [-0.005, -0.001]`, `24/25 -0.0011 [-0.003, 0.001]` (crosses 0; Top-30 `+0.0103`). T-48h: `25/26 -0.0022 [-0.004, -0.001]`, `24/25 -0.0012 [-0.002, 0]` (includes 0; Top-30 `+0.0193`) | **REVERT** |
| **Task 2-Res** | Retrained residual stackers (`GKP/DEF/MID/FWD`) on `-v6-res` vs keeping shipped `MID` residual | All 4 retrained residuals collapsed to `15–65` trees with 95% CIs crossing 0. Dropping shipped `MID` residual worsened both seasons (`+0.0003 [0, 0.001]` on `25/26`; `+0.0011 [0, 0.003]` on `24/25`) | **REVERT new / KEEP shipped `MID`** |
| **Task 3 (`h2`, `h34`)** | Horizon minutes GBDT (`34` feats, `alpha = 0.75`) for `h=2` and `h=3-4` | Brier passed strongly on both seasons, but points RMSE failed `24/25`: `h2 +0.0034 [0, 0.007]`, `h3 -0.0019 [-0.005, 0.001]`, `h4 -0.0007 [-0.005, 0.003]` | **REVERT** |
| **Task 3 (`h56`)** | Horizon minutes GBDT (`34` feats, `alpha = 0.75`, GW-grouped early stop) for `h=5-6`, blended before club normalization | `25/26`: `h5` **`-0.0123`** `[-0.019, -0.006]`, `h6` **`-0.0149`** `[-0.023, -0.008]`; `24/25`: `h5` **`-0.0058`** `[-0.011, -0.001]`, `h6` **`-0.0050`** `[-0.009, -0.001]` | **KEEP** |
| **Task 4** | Market odds integration (`Matches.csv` / `ODDS_API_KEY`) | Deferred per user confirmation (no `ODDS_API_KEY`; `Matches.csv` lacks pre-deadline timestamps) | **SKIP** |
| **Task 5** | Evidence hygiene: `snapshot-gw.ts` switched to `season_ewma`, write-once `snapshots` branch workflow (`--only-within-hours 3`), `penaltySave` BPS `8 → 7` + `bigChanceSave` (`7+1=8`) | Verified via unit tests (`scoringConfig.test.ts`, `predictionEngine.test.ts`) | **KEEP (bug/hygiene fix)** |
| **Task 6** | `olbauday/FPL-Core-Insights@e5f4e9a405e3679c68233ffae672c4675a9d82f6` all-comp congestion | `data/2024-2025/matches/matches.csv` has 379 Premier League matches only (no cups/Europe; `player_stats_processed=FALSE`); `2025/26` covers 5 tournaments (missing FA Cup). Cannot dual-season gate | **SKIP** |

### Before vs. After Scoreboard (`eval-harness.ts`, `dev-season only`)

| Metric | `2025/26` Before (`v6-baseline-avail`) | `2025/26` After (`v6-final`) | `2025/26` Δ (95% GW-CI) | `2024/25` Before (`v6-baseline-avail`) | `2024/25` After (`v6-final`) | `2024/25` Δ (95% GW-CI) |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| **`Playable h1` RMSE** | `2.5990` | **`2.5888`** | **`-0.0102` `[-0.014, -0.007]`** | `2.4804` | **`2.4727`** | **`-0.0077` `[-0.011, -0.004]`** |
| **`AllAvailable h1` RMSE** | `2.2414` | **`2.2325`** | **`-0.0089` `[-0.012, -0.006]`** | `2.1994` | **`2.1920`** | **`-0.0074` `[-0.010, -0.004]`** |
| **`Playable h5` RMSE** | `2.7643` | **`2.7520`** | **`-0.0123` `[-0.019, -0.006]`** | `2.5868` | **`2.5810`** | **`-0.0058` `[-0.011, -0.001]`** |
| **`Playable h6` RMSE** | `2.7650` | **`2.7501`** | **`-0.0149` `[-0.023, -0.008]`** | `2.5929` | **`2.5879`** | **`-0.0050` `[-0.009, -0.001]`** |
| **`Playable cum1_5` RMSE** | `7.3749` | **`7.3272`** | **`-0.0477`** | `6.9264` | **`6.8867`** | **`-0.0397`** |
| **`ReturningRegular` RMSE** | `1.9682` | **`1.9269`** | `-0.0413` | `1.9507` | **`1.8214`** | `-0.1293` |
| **`ReturningRegular` `pPlay` Brier** | `0.2502` | **`0.2005`** | `-19.9%` | `0.2644` | **`0.2180`** | `-17.5%` |
| **`Playable` `pStart` Brier** | `0.1295` | **`0.1267`** | `-2.2%` | `0.1318` | **`0.1284`** | `-2.6%` |
| **`Playable` `p60+` Brier** | `0.1376` | **`0.1346`** | `-2.2%` | `0.1412` | **`0.1378`** | `-2.4%` |
| **`Playable` `pPlay` Brier** | `0.1123` | **`0.1067`** | `-5.0%` | `0.1154` | **`0.1096`** | `-5.0%` |
| **`Playable` `CRPS`** | `1.1541` | **`1.1460`** | `-0.0081` | `1.0638` | **`1.0579`** | `-0.0059` |
| **`Top-30/pos h1` RMSE (Spearman)** | `3.2770` (`0.341`) | **`3.2629` (`0.346`)** | `-0.0141` (`+0.005`) | `3.3513` (`0.380`) | `3.3709` (`0.376`) | `+0.0196` (`-0.004`) |
| **Captain pts/GW (sum)** | `6.771` (`237`) | `6.543` (`229`) | `-0.228`/GW | `8.600` (`301`) | **`8.686` (`304`)** | `+0.086`/GW |

### GW4–38 Replay (Shipped Solver, WITH Chips — Noisy Evidence, NOT a Gate)
Availability lookup hit rate: **`100.0%`** on both seasons (`25/26`: `14,077/14,077`; `24/25`: `14,258/14,258`).
- `2025/26`: Before (`v5-base + avail + MID res`) **`2,140`** pts (0 hits, 24 tr, cap `272`) → After (`v6 SetA + ret + h56 + MID res`) **`2,221`** pts (**`+81`**, 0 hits, 21 tr, cap `275`).
- `2024/25`: Before **`2,295`** pts (0 hits, 14 tr, cap `329`, WC@GW5 + TC@GW18) → After **`2,147`** pts (**`-148`**, 0 hits, 16 tr, cap `310`, WC@GW7, TC1 unused). Mean delta across 2 single-squad paths is `-33.5` pts (dominated by single-GW chip-timing variance).

### Line-by-Line Audit & Verification
- **Parity bugs caught & fixed during v6 build/audit:**
  1. `scripts/export-ml-dataset.ts`: captured `preBlendExpMins` before `normalizeClubStartProbs` (and added missing `buildMinutesFeatureArray` import) so training matches `--minutes-before-norm` in eval and live serving.
  2. `server/availabilityArchive.ts`: centralized `parseFplReturnDateMs` & `deriveHorizonAvailabilityFactor` (re-exported from `server/fplService.ts`) with zero circular imports and wired into `eval-harness.ts` & `replay-manager.ts` for `h >= 2`.
  3. `server/predictionEngine.ts`: `recomputeFromMinutes` handles `oldMins <= 0.5` cleanly without NaN/div-by-zero; `normalizeClubStartProbs` locks flagged players (`liveAvailabilityFactor < 0.99`) out of upward rescaling; `simulateMatchFixture10k` uses `bw.penaltySave + bw.bigChanceSave` (`7+1=8`).
  4. `server/gbdtInference.test.ts`: added contract tests asserting committed `server/models/gbdt-minutes.json` matches `MINUTES_SET_A_FEATURES` (35 feats), `server/models/gbdt-horizon-minutes.json` ships ONLY `h56` matching `HORIZON_MINUTES_FEATURES` (34 feats), and `server/models/gbdt-residuals.json` keeps `MID` (55 feats), all producing finite outputs with `avail=0` hard-zeroing.
- **Verification:** `npm test` **`109/109` passing**; `npm run lint` (`tsc --noEmit`) exits `0`; `npm run build` (`vite build`) succeeds (`522ms`).

---

## ClarityFPL v6.1 — Live Pre-Deadline Odds Feed & Untouched 2026/27 Holdout Pipeline

- **Canonical Team-Name Mapper (`server/oddsTeamMap.ts`):** Normalizes external bookmaker club names (25 current/recent EPL clubs) to live FPL teams & fixtures with `±48h` kickoff proximity matching to prevent DGW collisions.
- **Sharp-Weighted Free-Tier Odds Adapter (`server/oddsService.ts`):**
  - De-vigs **each bookmaker independently** (`devigOddsPower`) before sharp-weighted averaging (`pinnacle: 3.0`, `betfair_ex_*: 2.5`, `matchbook/smarkets: 1.5`, others `1.0`).
  - Defaults to `ODDS_API_REGION=eu` (`2` credits/call for `h2h,totals`), `4h` in-memory + read-only-FS-safe disk cache (`.cache/live-odds-cache.json`), and tracks `x-requests-remaining`.
  - Gracefully returns `null` (`w = 0`) when `ODDS_API_KEY` is unset or unreachable.
- **Full-Chain Market Blending (`h = 1` ONLY, `server/predictionEngine.ts`, `server/fplService.ts`, `src/types/fpl.ts`):**
  - Blends $\lambda_{\text{blend}} = (1 - w)\lambda_{\text{DC}} + w\lambda_{\text{market}}$ (`ODDS_BLEND_WEIGHT`, default `0.50` when live odds matched; `0` otherwise).
  - Flows into **both** defenders/keepers (`cleanSheetProb`, `expectedGCPenalty`, `oppDcMult`, `savesExpected`, `rawBonusExpected`) **and** attackers (`xGExpected`, `xAExpected` via `marketAttackRatio = clamp(lambdaBlend / lambdaDC, 0.65, 1.45)`), leaving `horizon >= 2` untouched.
  - Exposes honest `oddsStatus` and `oddsFixtures` on `DashboardPayload`.
  - Keys `dashboardCache` by `${window}:w=<override|env>` so paired shadow evaluations never collide with live responses.
- **Immutable Shadow Snapshots (`.github/workflows/snapshot-gw.yml`, `scripts/snapshot-gw.ts`):**
  - Tightened to `cron: '15,45 * * * *'` with `--only-within-hours 1.5` (write-once T-45 to T-90 min pre-deadline capture), passes `secrets.ODDS_API_KEY`, writes paired `nextGwXPtsNoOdds` (`w = 0`) and `nextGwXPtsWithOdds` (`w = 0.50` or configured live weight), `oddsStatus`, `oddsFixtures`, `gitCommitSha`, and `snapshots/manifest.json` SHA-256 entries.
- **Untouched Holdout Scorer (`scripts/score-holdout.ts`, `npm run score:holdout`):**
  - Hard-rejects any snapshot where `isPreDeadline !== true` or `capturedAt >= deadline`.
  - Scores finalized (`finished === true`) GWs only: `Playable`/`AllAvailable` `h1` RMSE, `pPlay/pStart/p60+/CS` Brier, Top-30/pos Spearman, Captain & Top-11 pts/GW, and paired GW-clustered 95% bootstrap CI comparing `with-odds` vs `no-odds`.
- **Verification:** `npm test` **`113/113` passing** (`+4` new tests in `server/oddsModel.test.ts`); `npm run lint` exits `0`; `npm run build` succeeds (`500ms`).

#### Line-by-Line Audit Fixes (v6.1)
1. **Snapshot cron quota leak (CRITICAL, `scripts/snapshot-gw.ts`):** Moved lightweight `bootstrap-static` check + `shouldCapturePreDeadlineSnapshot` gate *before* `getDashboardPayload(SNAPSHOT_WINDOW, true)` so the 30-min cron spends **0 Odds API credits** outside the T-90m window or when a GW snapshot already exists (and eliminated the duplicate `bootstrap-static` fetch).
2. **Odds API cooldown, timeout & empty-header guard (CRITICAL, `server/oddsService.ts`):** Added 15-min `forceRefresh` cooldown (`shouldReuseCachedOdds`), `AbortSignal.timeout(8000)`, and `parseCreditsRemainingHeader` (`"" → null` instead of `0`).
3. **Holdout manifest SHA-256 tamper guard & code-first join (HIGH, `scripts/score-holdout.ts`):** Added `verifySnapshotManifest` against `snapshots/manifest.json`, prioritized persistent `code` over element `id` on actuals lookup, and fixed `pathToFileURL` CLI guard.
4. **Promoted-club alias coverage (MEDIUM, `server/oddsTeamMap.ts`):** Added Championship promotion contender aliases plus ambiguity-safe unique suffix-stripped fallback (verified `"Manchester City"` vs `"Manchester United"` never collide).
5. **Serving hygiene (`server/fplService.ts`, `server/predictionEngine.ts`):** Included `gbdtHorizonMinutesModel` in the `liveFsIdx` guard, updated `auditNotes[0]` to accurately report `v6.1-physics-gbdt-avail-odds` and live odds blend weight, and defensively clamped `cardsExpected <= 0` in `recomputeFromMinutes`.
- **Final Verification:** `npm test` **`115/115` passing**; `npm run lint` (`tsc --noEmit`) exits `0`; `npm run build` (`vite build`) succeeds (`486ms`).

---

## ClarityFPL v6.2 — Production Hardening, CI Snapshot Fix & Reproducibility

1. **GitHub Actions Snapshot CI Fix (`.github/workflows/snapshot-gw.yml`, `bun.lock`):** Switched from stale `oven-sh/setup-bun` + `bun install --frozen-lockfile` (which failed because `highs` had been added after `bun.lock`) to `actions/setup-node@v4` (Node 22) + `npm ci` + `npm run snapshot:gw -- --only-within-hours 1.5`, and removed stale `bun.lock`.
2. **Cross-Platform `npm ci` & Working `npm start` (`package.json`, `package-lock.json`):** Upgraded `esbuild` `^0.25.0 → ^0.27.0` (resolving `vite@8` peer conflict), regenerated cross-platform `package-lock.json` (locking both `darwin-arm64` and `linux-x64` optional binaries), bundled `server.ts → server.js` in `npm run build`, and switched `npm start` to `NODE_ENV=production node server.js`.
3. **Deployment Security & Removed Public Prompts (`server/security.ts`, `server/security.test.ts`, `server.ts`, `.env.example`, `public/assets/aistudio/`):** Removed all 7 private rebuild prompts from `public/assets/aistudio/` (no longer copied into `dist/`), added sliding-window per-IP rate limiters (`15/15m` on `/api/ai/*`, `3/15m` on `?retrain=true` & `forceRefresh`), and added constant-time optional `APP_ACCESS_TOKEN` / `ADMIN_API_TOKEN` gates.
4. **Fail Loudly on Fresh Clone (`scripts/eval-harness.ts`, `scripts/replay-manager.ts`):** Throws explicit errors with rebuild commands whenever `.cache/fplcache-avail-*.json` or any requested out-of-season GBDT model file is missing (never silently degrades).
5. **Portable Rebuild Scripts & `README.md` (`ml/fetch_fplcache.py`, `ml/train_models.py`, `README.md`):** Removed hardcoded Mac `GH_BIN` path (now auto-detects `shutil.which("gh")` with Python stdlib HTTPS fallback), added `--dataset-tag` (no `=` required; `--dataset-suffix` kept compatible), and added a complete root `README.md`.
6. **Honest DGW Metric Wording (`scripts/eval-harness.ts`, `docs/PHASE_0_TO_5_EXECUTION_REPORT.md`):** Clearly labeled `h1..h6` as per-fixture rows (DGW scored separately), corrected `PHASE_0_TO_5_EXECUTION_REPORT.md`, and added `h1_gw_sum` (summed per player-GW).
- **Verification:** `npm ci` exits `0` (1s, zero peer conflicts); `npm test` **`118/118` passing** (`+3` new security tests); `npm run lint` exits `0`; `npm run build` succeeds (`dist/` 502ms + `server.js` 10ms; `dist/assets/aistudio` absent); `npm start` smoke test returns `HEALTH={"ok":true}` and `AI_UNAUTH_STATUS=401`; `eval-harness.ts` loud failure confirmed (`EXIT_CODE=1`).

---

## ClarityFPL Transfer Planner — Phase 0 to Phase 3 Upgrade Report

> **Standing Caveat (`dev-season only`):** `2024/25` and `2025/26` are development seasons; `2026/27` GW20+ is untouched holdout and was never tuned on. Points and minutes models were held fixed (`v6-h6` frames, `100.0%` pre-deadline availability hit rate: `14,258/14,258` in `2024/25`, `14,077/14,077` in `2025/26`). All gate comparisons use **paired GW-clustered 95% bootstrap CIs** (`scripts/planner-gate.ts`, 10,000 draws, 12 pairwise-distinct starting squads).

### Commit & Keep / Revert Summary

| Phase / Item | Commit | Evidence / Measured Result (dev-season only) | Solve Time (Awake) | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Phase 0** (Runnable, loud-fail, per-season frame cache hash) | `d03d45a` | Fixed 5 audit bugs (`cacheDir` propagation, isolated `computeSeasonModelHash`, strict `--season` & flag checks, `2526`→`2425` CSV check, `--v6-compare` precondition). `MISSING_CACHE_EXIT=1`, `BAD_SEASON_EXIT=1`, cached reload `0.19s` | — | **KEEP** |
| **Phase 1** (Canonical `planGameweekDecision` + 12-squad baseline) | `8679d21` | Live (`enhanceRecommendationWithMilp`) & replay share one function; frames upgraded to horizon 6 (`replay-frames-v6-h6`). Baseline: `24/25 no_chips 2145.33`, `24/25 with_chips 2178.67`, `25/26 no_chips 2056.25`, `25/26 with_chips 2061.42`; **16 fallbacks**; `45–46/96` chips expired unused | Core p50 `15,848ms` (no-chips `10.1s`, with-chips `16.2s`); live+sens p95 `20,592ms` | **KEEP (baseline)** |
| **Stage 0** (GW-clustered bootstrap gate) | `065cd03` | Added `scripts/planner-gate.ts` with deterministic 10k-draw GW-clustered 95% bootstrap CI & awake-latency filter | — | **KEEP** |
| **Phase 2.0** (Tighten FH/BB/WC LP relaxation & speed) | `550f539` | Added `sFh <= fh`, `sFh <= ps`, `ps <= s + sFh`, `sum(ba) == 4*bb` (root cause of 13.8% BB gap), `hits <= 15(1 - wc)`, relaxed implied-integral `s/l/c` to `INT_CONT`. Real frames: **GW6** `86.07` (`221.87%`) → **`254.50` (`0.59%`)**; **GW18** `270.34` (`7.16%`) → **`271.79` (`0.32%`)**; **GW30** `101.52` (`206.35%`) → **`264.14` (`9.08%`)**. Unit `WC/BB/TC`: `620ms → 75.8ms` (**8.2× faster**) | See Phase 2 gate | **KEEP** |
| **Phase 2.1 / Finding #4** (Transitive ranking + coin-flip flag) | `73c018e` | Replaced non-transitive `±1.0` tie comparator with transitive scalar utility `gainVsRoll + 0.5*(winRate - 0.5) - 0.02*stdDev` + total-order tie-breakers + `isCloseCall`/`closeCallMargin`. Verified identical winner & order across all 6 permutations of A/B/C cycle | — | **KEEP (bug fix)** |
| **Phase 2.2 / Finding #1** (Preserve week-0 moves on all chip plans) | `bbd13ec` | Extracted & legally applied `wp0.sells`/`wp0.buys` on `bboost`/`tcaptain`/future-chip weeks too (previously dropped) | — | **KEEP (bug fix)** |
| **Phase 2.3 / Finding #3** (Identical pool & time limit) | `39338c7` | Unified normal & joint-chip MILP to identical `maxPoolSize: 120`, `timeLimitSec: 5` (was `150/10s` vs `110/6s`) and canonical `fplService.ts` calls | ~2× faster no-chips, ~1.6× faster with-chips | **KEEP (bug fix)** |
| **Phase 2.4 / Finding #2** (Single unified ranked decision) | `b82e5bd` | Joint-chip candidates now enter `buildDecisionLayer` with exact `scoreSquadForWeek` & chip role weights (`TC=3×, BB=1×`); `transferPackages[0]` IS the headline decision across Roll, transfers, and chips + UI chip/close-call/robustness badges | — | **KEEP (bug fix)** |
| **Phase 2.5 / Finding #5** (Sensitivity horizon/pool parity) | `826c7cf` | Removed `Math.min(4, H)` & `60/75` clamps in `sensitivity.ts` and `planner.ts`; exposes `horizonGWs` & `poolSize` on `MilpSensitivityResult` | Live+sens p95 **`14,609ms`** (`-6.0s` vs Phase 1!) | **KEEP (bug fix)** |
| **Phase 2.6 / Finding #6** (Log solver errors & fallback notice) | `1d90833` | Zero silent `catch` blocks; explicit `fallbackReason` / `solverFallbackReason` + amber UI banner; manifest JSON fails loudly on corruption. Side catch: logged dev-mode `worker.ts` `ERR_UNKNOWN_FILE_EXTENSION` fallback | — | **KEEP (bug fix)** |
| **Phase 3 Exp 3.3** (Bench/VC approximation error diagnostic) | `a543df8` | Across 40 sampled states (`20` per season): `iter=0` misses exact best in top-10 **`5/40` (`12.5%`, mean regret `0.10`, p95 `0.72` xPts)**; top-10 misses better exact 1-FT Pareto move **`0/40` (`0.0%`, regret `0.00` xPts)** | — | **DIAGNOSTIC KEPT (no solver change needed)** |
| **Phase 3 Exp 3.1** (Dynamic lowered `playGw` DGW/BGW chip reserves) | *(reverted)* | Lowering reserves (`TC=5.5, BB=9.5, FH=8.0, WC=11.0`) discounted by `δ^w` made all 4 chips marginal in SGWs: **GW6** `obj 241.93` (`-9.16` vs normal, gap `7.93%`); **GW30** `obj 200.13` (`-44.81` vs normal, gap `42.79%`) | Regressed | **REVERT** |
| **Phase 3 Exp 3.2** (Constants sweep; select `24/25`, validate `25/26`) | `d94fda8` *(ftTable fix + flags only)* | `24/25 no_chips` vs `2154.83`: `ft_low 2138.17 (-16.66)`, `ft_high 2157.17 (+2.34)`, `hit=3.0 2142.00 (-12.83)`, `δ=0.85 2166.58 (+11.75)`. Validated `δ=0.85` on untouched `25/26`: **`2066.58 (-8.75, [-45.17, 23.83])`**, pooled `+1.50 [-22.04, 23.92]`. Kept defaults (`δ=0.90, hit=2.0, FT=[2.0,1.5,1.0,0.55,0.25]`) | p95 `5,156ms` vs `5,191ms` | **REVERT constants (defaults gate-tested)** |
| **Phase 3 Exp 3.4** (`minutes_scenarios` 200-draw CRN ranking) | *(reverted)* | `no_chips` vs Phase 2: `24/25 +9.00 [-16.83, 35.50]`, **`25/26 -41.50 [-82.08, -4.58]`** (CI strictly `< 0`), pooled `-16.25 [-41.25, 7.67]`, hits rose `3.58 → 5.42` in `25/26` | p95 regressed `5,191 → 5,286ms` | **REVERT** |
| **Phase 3.5** (Fixed-squad holdout plans in immutable snapshots) | `020bbdd` | `generateFixedSquadHoldoutPlans()` saves 3 fixed diverse squads' canonical pre-deadline plans inside every `gw{N}-predictions-predeadline-*.json` snapshot | — | **KEEP** |

### Phase 2 vs. Phase 1 Full 12-Squad Correctness Gate (`scripts/planner-gate.ts`)

| Season | Mode | Squads | Phase 1 Mean | Phase 2 Mean | Δ [95% GW-CI] | Chips (P1→P2) | Fallbacks (P1→P2) | Awake p50 (P1→P2) | Awake p95 (P1→P2) |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | :--- | :--- |
| `2024/25` | `no_chips` | 12 | `2145.33` | **`2154.83`** | `+9.50 [-23.00, 42.83]` | `0→0` | `6→0` | `10,087→5,073ms` | `10,312→5,147ms` |
| `2024/25` | `with_chips` | 12 | `2178.67` | `2167.33` | `-11.33 [-42.33, 20.83]` | `51→43` | `3→0` | `16,148→10,210ms` | `16,465→11,089ms` |
| `2025/26` | `no_chips` | 12 | `2056.25` | **`2075.33`** | `+19.08 [-15.25, 52.67]` | `0→0` | `1→0` | `10,063→5,066ms` | `10,191→5,269ms` |
| `2025/26` | `with_chips` | 12 | `2061.42` | **`2071.17`** | `+9.75 [-26.83, 48.33]` | `50→48` | `6→0` | `16,145→10,160ms` | `16,443→10,453ms` |

- **Pooled mean delta:** **`+6.75 pts [-10.83, 24.11]`** | **Fallbacks:** **`16 → 0`** | **Pooled awake p95:** **`16,334ms → 10,514ms`** | **Verdict: `PASS (KEEP)`**.
- **Live-with-sensitivity end-to-end sample (`n=12`):** Phase 1 `p50=14,487ms / p95=20,592ms` → Phase 2 **`p50=9,563ms / p95=14,609ms`**.

### Unverified / Known Open Items
- `2026/27` GW20+ holdout remains completely untouched (zero tuning performed on it).
- Chip reserve benchmarks (`TC=8.5, BB=14.5, FH=14.0, WC=18.0` evaluated at `horizonEndGw`) remain structural heuristics — Phase 2 `with_chips` still utilized only `43–48/96` chip instances (`25/26` `with_chips 2071.17` vs `no_chips 2075.33`). Future work should test higher/calibrated `playGw` reserves **without** lowering SGW thresholds that trigger branch-and-bound symmetry explosion.
- Dev-mode `tsx` worker threads throw `ERR_UNKNOWN_FILE_EXTENSION` for `.ts` workers and safely log + fall back to in-process WASM solving (production `node server.js` is bundled ESM).
- Live HTTP endpoints against the real FPL API were not exercised inside the offline sandbox.
- `scripts/replay-manager.ts --baseline` slice checkpoint reuse checks schema validity only; pass `--no-cache` or a new `--slice-dir` after changing planner logic.
