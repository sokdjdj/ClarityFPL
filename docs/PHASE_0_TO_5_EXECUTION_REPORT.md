# PitchMetric FPL — Phases 0–5 Execution Report

> Standing caveat: **Effective sample size for season-identity effects (league pace, fixture congestion, injury epidemics) is `n = 2` development seasons (`2024/25`, `2025/26`).** GW-clustered CIs cannot see season-level variance. Every keep below is labeled `[season-variance unquantified]` until it survives future unplayed `2026/27` immutable pre-deadline snapshots.

Claim labels used throughout: **`[verified]`** (directly observed in code/output/tests), **`[inferred]`** (strong mechanism supported by measurements), **`[untested]`** (not yet run/implemented), **`[season-variance unquantified]`** (`n = 2` dev seasons only).

---

## Executive Verdict Summary

| Phase | Item | Verdict | Evidence Label |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Reproduce baseline (`eval-harness --window season_ewma`) | `PASS` — 2024/25 h1 `2.5260`, 2025/26 h1 `2.6542` | `[verified]` |
| **Phase 0** | Pin all 8 `vaastav` archive URLs to SHA `7ca01d38…` + SHA-256 checksums | `KEEP-AS-HYGIENE` (fail-loudly guard + test) | `[verified]` |
| **Phase 0** | `npm install` peer conflict (`vite ^8.3.0` vs `esbuild ^0.25.0`) | Recorded (`bun.lock` runtime; `npm test` + `tsc` work cleanly) | `[verified]` |
| **Phase 1.1** | Transferred-player past-club misattribution in `parseLiveElementFixtureMatches` | `KEEP-AS-HYGIENE` (per-fixture overrides via `/element-summary/{id}/` + test) | `[verified]` |
| **Phase 1.2** | Live DGW `explain[].stats` missing `bps` & `defensive_contribution` | `KEEP-AS-HYGIENE` (288/288 `bps` & 211 `defCon` confirmed missing in GW17; split proportionally by `minShare` + test) | `[verified]` |
| **Phase 1.3** | `v5.0` snapshot club `pStart` sum bug (`GKP 1.08–1.73`, `OUT 6.54–10.69`) | Root cause confirmed as inactive backup GKPs getting `pStart 0.17–0.24`, not `horizon >= 2` guard; two-part invariant test added | `[verified]` |
| **Phase 1.4** | Immutable write-once snapshots + raw transfer counters + hourly GH Actions workflow | `KEEP-AS-HYGIENE` (`{ flag: 'wx' }`, ISO timestamps, `transfers_in/out/selected`) | `[verified]` |
| **Phase 1.5** | Archive `xP` leakage guard | `KEEP-AS-HYGIENE` (`FORBIDDEN_ARCHIVE_COLUMNS = ['xp']` + fail-loud test) | `[verified]` |
| **Phase 2.1** | Align live serving default window (`recent_5` → `season_ewma`) | `KEEP-AS-HYGIENE` (tiny gain on both dev seasons; zero divergence from tested pipeline) | `[verified]` |
| **Phase 2.2** | Holdout separation | `2024/25` & `2025/26` = dev; `2026/27 GW1–17` = touched; only future immutable pre-deadline snapshots are read-only holdout | `[verified]` |
| **Phase 2.3** | As-of-deadline fixture rescheduling reconstruction | `DEFERRED` (no historical schedule snapshot archive; `2024/25` has 10 club-GW DGWs & 10 BGWs, ~1.3% of 760 club-GWs) | `[verified]` / `[untested]` |
| **Phase 2.4** | Stronger baselines (price, ownership, league mean) | `DONE` — PitchMetric `2.5260` beats League Mean `2.8565`, Price OLS `2.7693`, Last-5 `2.7524`, `log(1+selected)` OLS `2.7371`*(post-GW diag)* | `[verified]` |
| **Phase 3** | Objective & calibration diagnostics (`DGW`, price tiers, Brier, CRPS, PIT, sim parity, decision metrics) | `DONE` — surfaced 3 real model flaws (see §3 below) | `[verified]` |
| **Phase 4.1–4.4** | Feature experiments (transfer counters, injuries, odds, GBDT) | `BLOCKED / DEFERRED / DISCARDED` (zero holdout contamination; see §4) | `[verified]` |
| **Phase 5.1** | Wire actual shipped `solveMultiGwTransferPlans` into `replay-manager.ts` + fix future-GW chip guard + 12-seed replay | `DONE` — real shipped replay measured on `2024/25`; single-squad vs multi-squad variance exposed | `[verified]` `[season-variance unquantified]` |
| **Phase 5.2** | HiGHS MIP solver replacement | `DEFERRED` (not installed; revisit only after chip-reserve & DGW calibration fixes) | `[untested]` |

---

## 1. Phase 0–1 Verification Checks

- Unit test suite: **60 / 60 tests passing** (`npm test`), including 4 new permanent tests covering SHA-256 verification + `xP` column block, transferred-player club resolution, live DGW proportional `bps`/`defCon` splitting, and two-part club `pStart` invariants. `[verified]`
- TypeScript check: `npx tsc --noEmit` exits `0`. `[verified]`
- Verified `vaastav` commit SHA `7ca01d3821a68ced454cd1f2195be40ed697629b` pins all 8 URLs (`2024/25` and `2025/26` `merged_gw.csv`, `players_raw.csv`, `fixtures.csv`, `teams.csv`) with exact SHA-256 verification on both remote fetch and local read. `[verified]`

---

## 2. Phase 2 Baseline Comparison (`season_ewma` vs `recent_5` vs Baselines)

### `eval-harness.ts` Walk-Forward Baseline (`Playable`, per-fixture rows — DGW fixtures scored separately) `[verified]` `[season-variance unquantified]`

| Season | Window | `h1` RMSE | Ridge `h1` | Last-5 `h1` | `h1` Bias | `h1` Slope | `h1` CRPS | `[p10,p90]` | `cum1_5` RMSE | `cum1_5` Bias | `cum1_5` Slope |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2025/26` | `season_ewma` | **2.6542** | 2.7149 | 2.9123 | +0.013 | 1.024 | 1.2040 | 88.5% | **7.5674** | -0.003 | 1.061 |
| `2025/26` | `recent_5` | 2.6552 | — | — | — | — | — | — | 7.5784 | +0.037 | — |
| `2024/25` | `season_ewma` | **2.5260** | 2.5768 | 2.7524 | +0.015 | 1.060 | 1.1055 | 88.7% | **7.0828** | -0.014 | 1.116 |
| `2024/25` | `recent_5` | 2.5261 | — | — | — | — | — | — | 7.0832 | +0.026 | — |

CI vs Ridge (`h1 Playable`): `2025/26` `[-0.072, -0.048]`, `2024/25` `[-0.060, -0.041]`.  
CI vs Last-5 (`h1 Playable`): `2025/26` `[-0.283, -0.228]`, `2024/25` `[-0.249, -0.201]`.

- **Oracle-minutes gap (`h1 Playable`)** `[verified]`:
  - `2025/26`: `2.6542` → `2.3085` (**`0.3457` RMSE** — MID `0.3768`, DEF `0.3701`, FWD `0.2542`, GKP `0.1654`)
  - `2024/25`: `2.5260` → `2.2431` (**`0.2829` RMSE** — FWD `0.3329`, MID `0.3066`, DEF `0.2456`, GKP `0.2124`)
- **Stronger baselines (`2024/25 Playable h1`, `n=13,256`)** `[verified]`:
  - League Mean: `2.8565` | Price OLS: `2.7693` | Last-5: `2.7524` | `log(1+selected)` OLS *(post-GW diagnostic only)*: `2.7371` | PitchMetric: **`2.5260`**.

---

## 3. Phase 3 Objective, Calibration & Diagnostic Findings

### Probability & Calibration Metrics (`eval-harness.ts`, `Playable h1`) `[verified]`
- `2025/26`: `pStart` Brier `0.1469` (skill `0.406`), `p60+` `0.1536` (`0.385`), `pPlay` `0.1397` (`0.277`), `CS (DEF/GKP)` `0.1217` (`0.071`), `DefCon (DEF)` `0.1116` (`0.144`).
- `2024/25`: `pStart` Brier `0.1485` (skill `0.401`), `p60+` `0.1561` (`0.376`), `pPlay` `0.1408` (`0.285`), `CS (DEF/GKP)` `0.1117` (`0.080`).

### `2024/25` Per-GW Summed Breakdown (`GW4–38`, `n = 13,825`) `[verified]`
*(Standalone diagnostic omits per-position DefCon dispersion fit & multi-horizon logistic split; overall `rmse=2.5350` vs `eval-harness 2.5260`.)*

| Slice | `n` | Mean Pred | Mean Act | Bias | RMSE | Slope |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ALL | 13,825 | 2.05 | 2.03 | +0.020 | 2.5350 | 1.075 |
| BGW (`nFx=0`) | 193 | 0.00 | 0.00 | 0.000 | 0.0000 | 0.000 |
| SGW (`nFx=1`) | 13,436 | 2.04 | 2.01 | +0.028 | 2.5148 | 1.053 |
| **DGW (`nFx>=2`)** | **196** | **4.36** | **4.87** | **-0.509** | **4.4424** | **1.346** |
| Price `< £5.0` | 7,213 | 1.65 | 1.56 | +0.098 | 2.1550 | 1.055 |
| Price `£5.0–6.9` | 5,759 | 2.27 | 2.32 | -0.049 | 2.6969 | 1.038 |
| **Price `£7.0–9.9`** | **721** | **3.54** | **3.72** | **-0.181** | **3.7307** | **1.085** |
| **Price `>= £10.0`** | **132** | **5.43** | **5.58** | **-0.152** | **5.0919** | **1.301** |

- **Decision metrics (`2024/25`, 35 GWs):** Captain `8.71/GW` (sum `305`) vs oracle `17.94/GW`; Top-11 `62.94/GW` (sum `2,203`) vs oracle `137.54/GW`. `[verified]`
- **SGW mid-PIT (`n=13,436`):** mean `0.487`; deciles `5.5% 11.0% 11.3% 18.2% 10.5% 9.8% 7.2% 8.3% 7.9% 10.2%` (discrete mass concentration at decile 3 and thin lower decile). `[verified]`
- **Analytic-vs-Monte-Carlo simulation parity (`2025/26` likely starters):** `[verified]`
  - `GKP`: `3.129` vs `3.114` (`diff -0.015`, `mcSE 0.0068`)
  - `DEF`: `2.989` vs `2.939` (`diff -0.050`, `mcSE 0.0034`)
  - **`MID`: `3.187` vs `3.062` (`diff -0.126`, `mcSE 0.0034`, ~37σ)**
  - **`FWD`: `3.396` vs `3.250` (`diff -0.146`, `mcSE 0.0078`, ~19σ)**

**Three highest-signal model issues surfaced by Phase 3:**
1. **MID/FWD analytic-vs-sim gap** (`-0.126` / `-0.146` pts, >19σ) — simulation/CPS lineup sampling or scoring diverges from analytic EV for attacking players. `[verified]`
2. **DGW underprediction & compression** (`-0.509` bias, `slope 1.346` on `2024/25` DGWs). `[verified]`
3. **Price-tier shrinkage** (cheap `<£5.0` `+0.098` vs `£7.0–9.9` `-0.181`, `>=£10.0` `slope 1.301`). `[verified]`

---

## 4. Phase 4 Multiplicity Ledger (Cap: 6 Experiments)

| ID | Hypothesis / Feature | Pre-Registered Primary Metric & Rule | Status | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| `P4.1` | Raw `transfers_in/out`, `selected`, `price` in minutes logistic model | `pStart` Brier Δ ≥ `0.002` + GW-CI on both dev seasons + deadline-fixed proof | **BLOCKED / DEFERRED** | `vaastav` CSVs are scraped **post-GW**; training on them leaks post-deadline news. Must wait for verified pre-deadline archive without burning `2026/27` holdout snapshots. `[verified]` |
| `P4.2` | Pre-deadline injury/news flags | `pStart` Brier Δ ≥ `0.002` (no double-count with missed matches) | **DEFERRED** | No historical pre-deadline injury archive exists. `[verified]` |
| `P4.3` | Pre-deadline bookmaker team-goals / CS odds | `h1` RMSE Δ ≥ `0.010` or `CS` Brier Δ ≥ `0.002` | **UNAVAILABLE** | No timestamped pre-deadline odds feed configured. `[verified]` |
| `P4.4` | Plain GBDT on existing features | `h1` RMSE Δ ≥ `0.010` on both dev seasons | **PRIOR DISCARD** | Previously tested in Stage 4 with no gain; code deleted. `[verified]` |

*No Phase 4 experiments were executed on touched `2026/27 GW1–17` or future pre-deadline snapshots.*

---

## 5. Phase 5.1 — Production Solver Parity & Multi-Start-Squad Replay (`2024/25 GW4–38`)

Fixed a real replay parity bug in `decideShipped`: `solveMultiGwTransferPlans` labels chip recommendations with their target GW (e.g. `GW33`), so `decideShipped` now strictly checks `new RegExp('\\bGW' + gw + '\\b').test(topPlan.label)` before executing a chip immediately. `[verified]`

### Single Default Starting Squad (`2024/25`, `GW4–38`) `[verified]` `[season-variance unquantified]`

| Mode | Strategy | Net Pts | Hits | Transfers | Cap Pts | Chips Used | Time |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| No Chips | **Stage 4 + SHIPPED `solveMultiGwTransferPlans`** | **2,074** | 0 | 35 | 289 | — | 237.1s |
| No Chips | Stage 4 + `decideUpgraded` (proxy) | 2,104 | 0 | 33 | 247 | — | 8.0s |
| No Chips | Stage 4 + Legacy Solver | 2,028 | 0 | 31 | 257 | — | 2.3s |
| No Chips | Never-Transfer Baseline | 1,717 | 0 | 0 | 173 | — | 0.2s |
| With Chips | **Stage 4 + SHIPPED `solveMultiGwTransferPlans`** | **2,252** | 0 | 12 | 303 | `WC@GW8`, `WC@GW23`, `FH@GW33`, `BB@GW37`, `TC@GW38` | 209.8s |
| With Chips | Stage 4 + `decideUpgraded` (proxy) | 2,031 | 0 | 26 | 280 | `WC@GW8, TC@9, FH@12, BB@16, WC@20, TC@23, FH@29, BB@33` | 7.6s |
| With Chips | Stage 4 + Legacy Solver | 2,176 | 0 | 26 | 304 | `WC@GW4, TC@5, BB@8, FH@15, WC@20, BB@21, TC@22, FH@25` | 2.5s |

Key shipped-solver findings:
- **First-half chip waste `[verified]`:** With chips, `SHIPPED` held `FH`, `BB`, and `TC` past GW19 expiry (only playing `WC@GW8` in H1), and made only `12` non-chip transfers across 35 GWs — suggesting `computeChipOpportunityReserve` / horizon chip ranking vs normal transfers needs calibration before adding MIP complexity.
- **Latency `[verified]`:** `solveMultiGwTransferPlans` averaged **~6.0–6.8 s/GW** on full ~600-player pool in replay (worth profiling if live UI responsiveness drops).

### 12-Seed Multi-Start-Squad Replay (`2024/25`, `GW4–38`, No Chips, Proxy Solver) `[verified]` `[season-variance unquantified]`
- `Upgraded` mean: **`2134.6 ± 110.5`** (min `2003`, max `2330` — **327-pt spread from starting squad alone**).
- `Legacy` mean: **`2105.7 ± 113.7`** (min `1929`, max `2297`).
- `Never` mean: **`1911.2 ± 103.5`** (min `1770`, max `2071`).
- **Paired `Δ(Upgraded - Never)`:** **`+223.4 ± 80.1` pts** (`SE = 23.1`, `12/12` wins).
- **Paired `Δ(Upgraded - Legacy)`:** **`+28.9 ± 57.7` pts** (`SE = 16.7`, `7/12` wins — directional, not yet separable from noise at `n = 12`).
- **Executed-move Optimizer's Curse (`409` executed moves):** predicted `Δ +2.11` vs realized `Δ +1.39` (**gap = `0.73` pts/move** — 4.5× higher than top-15 pool curse of `0.16`).

---

## 6. Open Risks & Next Highest-ROI Actions

1. **Fix `MID`/`FWD` analytic-vs-simulation parity gap (`-0.126` / `-0.146` pts)** — inspect `computeAnalyticPointDistribution` vs Monte Carlo CPS sampling before tuning any prediction weights. `[verified]`
2. **Fix H1 chip expiry & transfer conservatism in `solveMultiGwTransferPlans`** — ensure decaying chip reserves actually deploy `FH`/`BB`/`TC` before GW19 rather than letting them expire unused. `[verified]`
3. **Accumulate immutable pre-deadline `2026/27` snapshots** via `.github/workflows/snapshot-gw.yml` to unlock genuine read-only holdout testing and pre-deadline `P4.1`/`P4.2` features. `[verified]`
4. **Add shrinkage-free calibration / DGW multiplier check** (only via pre-registered Phase 4 test after #1 passes). `[untested]`
5. **Re-run `SHIPPED` replay on `2025/26`** once pinned `2025/26` CSVs are cached locally (and keep `season-variance unquantified` caveat active until `2026/27` holdout). `[untested]`
