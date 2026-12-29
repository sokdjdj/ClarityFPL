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
