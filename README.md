# ClarityFPL

Full-stack Fantasy Premier League (FPL) **2026/27** projection engine and decision optimizer combining:
- **Decomposed Physics Core** (`server/predictionEngine.ts`): opponent-adjusted Dixon–Coles team ratings, penalty/non-penalty xG split, clean sheets, saves, negative-binomial defensive contributions, 2026/27 BPS rules, returning-regular restoration, and club-level `10 + 1` start-probability normalization.
- **Availability-Aware HistGradientBoosting Models** (`server/models/`): strictly out-of-season walk-forward `scikit-learn HistGradientBoosting` JSON ensembles (`Set A` 35-feature minutes model, `h56` horizon minutes model, and `MID` residual stacker) with GW-grouped early stopping and zero-dependency TypeScript inference.
- **HiGHS MILP Transfer & Joint-Chip Optimizer** (`server/optimizer/`): integer-tenths selling prices, multi-GW transfer planning, joint chip scheduling (WC/FH/BB/TC with GW19/GW38 expiry & no back-to-back FH), and perturbed-input sensitivity (`robustnessPct`).
- **Optional Live Sharp Odds Feed** (`server/oddsService.ts`, `server/oddsTeamMap.ts`): per-bookmaker power de-vigged Pinnacle/Betfair odds blended on `h = 1` only (`ODDS_API_KEY`, free-tier safe with 4h cache & 15m force-refresh cooldown; falls back cleanly to `w = 0`).

---

## Quickstart (Node 22+)

```bash
npm ci
cp .env.example .env   # optional; fill in GEMINI_API_KEY / ODDS_API_KEY as needed
npm run dev            # local dev server (http://localhost:3000)
```

Production build & start:

```bash
npm run build          # builds dist/ (Vite) + server.js (esbuild)
npm start              # runs NODE_ENV=production node server.js
```

Run tests & typecheck:

```bash
npm run verify:all     # runs 118 unit/contract tests + tsc --noEmit
```

---

## Environment Variables & Deployment Secrets

Set these in `.env` (local), **Google AI Studio Secrets** (hosted live app), or **GitHub Actions Secrets** (`Settings → Secrets and variables → Actions`):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | — | Enables AI scouting brief & streaming analyst chat. |
| `ODDS_API_KEY` | *(unset → `w = 0`)* | Free-tier key from [the-odds-api.com](https://the-odds-api.com/) for pre-deadline EPL odds. |
| `ODDS_API_REGION` | `eu` | Includes Pinnacle & Betfair Exchange (`2` credits/call for `h2h,totals`). |
| `ODDS_API_SPORT` | `soccer_epl` | English Premier League feed. |
| `ODDS_BLEND_WEIGHT` | `0.50` | Market blend weight on `h = 1` (`0` = shadow logging only). |
| `APP_ACCESS_TOKEN` | *(open if unset)* | Recommended for public hosting: protects `/api/ai/*` via `Authorization: Bearer` or `x-app-token`. |
| `ADMIN_API_TOKEN` | *(open if unset)* | Recommended for public hosting: gates `?retrain=true` & `forceRefresh` via `Authorization: Bearer` or `x-admin-token`. |

---

## Automated Pre-Deadline Snapshots & Holdout Scoring

`.github/workflows/snapshot-gw.yml` runs every 30 minutes (`cron: '15,45 * * * *'`) using **Node 22 + `npm ci`**. It checks FPL's free `bootstrap-static` first (`0` Odds API credits outside the T-90 min window or if the GW is already captured) and commits one write-once snapshot + SHA-256 `manifest.json` per GW to the `snapshots` branch.

To enable:
1. Ensure **Actions → General → Workflow permissions** is set to **Read and write permissions**.
2. Add `ODDS_API_KEY` under **Settings → Secrets and variables → Actions**.

To score finalized GWs on the untouched 2026/27 holdout:

```bash
git fetch origin snapshots
git worktree add /tmp/snapshots-eval origin/snapshots
npm run score:holdout -- --dir /tmp/snapshots-eval/snapshots --out docs/HOLDOUT_2026_27_REPORT.md
```

---

## Reproducing Offline ML Models & Evaluation (Fresh Clone)

```bash
# 1. Python venv (scikit-learn, numpy)
python3 -m venv .venv
.venv/bin/pip install scikit-learn numpy

# 2. Fetch pinned SHA-256 pre-deadline availability archive (works with gh CLI or direct HTTPS)
.venv/bin/python ml/fetch_fplcache.py

# 3. Export strictly pre-deadline (event < k) datasets
npx tsx scripts/export-ml-dataset.ts --out-suffix -v6
npx tsx scripts/export-horizon-minutes.ts

# 4. Train out-of-season HistGBDT models (GW-grouped early stopping)
.venv/bin/python ml/train_models.py --feature-set setA --dataset-tag v6 --out-tag setA --minutes-only
cp .cache/ml-minutes-setA-eval2425.json .cache/ml-minutes-eval2425.json
cp .cache/ml-minutes-setA-eval2526.json .cache/ml-minutes-eval2526.json
.venv/bin/python ml/train_horizon_minutes.py --alpha 0.75 --buckets h56

# 5. Evaluate (fails loudly if .cache archives or requested ML models are missing)
npx tsx scripts/eval-harness.ts --window season_ewma --gbdt-minutes --gbdt-horizon-minutes --gbdt-residuals
```

See [docs/ENGINE_REBUILD_LOG.md](docs/ENGINE_REBUILD_LOG.md) for the complete experiment log, keep/revert decisions, and `dev-season only` caveat on `2024/25` and `2025/26`.
