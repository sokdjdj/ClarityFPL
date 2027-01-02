/**
 * Stage 5 Headless GW-by-GW FPL Manager Replay & 2x2 Decision Evaluation.
 *
 * Replays BOTH 2024/25 and 2025/26 (GW4..38) strictly pre-deadline using per-GW `value` prices under
 * full official FPL rules:
 *   - 15-man squad (2 GKP, 5 DEF, 5 MID, 3 FWD), <= 3 per club, £100m initial budget
 *   - Exact half-profit selling price reconstruction (floor((curr - buy) / 2))
 *   - 0..5 banked FTs (preserved through WC and FH), -4 hit cost
 *   - Realized GW scoring with exact formation-legal bench-order auto-subs & armband transfer
 *   - All 4 chips (WC, FH, BB, TC) with two half-season sets (expiring GW19 & GW38),
 *     no back-to-back Free Hit (incl. GW19->GW20), and pre-FH squad restoration
 *
 * Outputs:
 *   1. Optimality Gap Check (Upgraded Solver vs. exhaustive search on small synthetic pool)
 *   2. 2x2 Matrix WITHOUT chips AND WITH chips:
 *      - Model gain (same Upgraded Solver): Stage 4 Model vs. Stage 2 Ridge vs. Never-Transfer
 *      - Solver gain (same Stage 4 Model): Upgraded Solver vs. Legacy Solver
 *   3. Optimizer's Curse diagnostic (mean predicted vs. realized delta on top-15 transfers/GW)
 *   4. Realized captaincy points & chip timing gain
 *
 * Usage: npx tsx scripts/replay-manager.ts
 */
import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { spawn } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { buildMultiSeasonBundleFromTexts, getSeason202526WalkForwardDataset } from '../server/historyArchive';
import {
  buildTeamMatchXGIndex,
  computeTeammatesAheadPosMap,
  computeTeamStrengthsPreDeadline,
  DEFAULT_DEFCON_DISPERSION,
  estimatePreDeadlineScales,
  extractMinutesLogisticFeatures,
  extractPlayerFixtureFeatures,
  fitMinutesLogisticModel,
  horizonBucketOf,
  isReturningRegularPlayer,
  normalizeClubStartProbs,
  predictFromModel,
  recomputeFromMinutes,
  type FeatureVector,
  type FixtureRecord,
  type HistoricalPlayerMatch,
  type MinutesLogisticModel,
  type PositionRidgeModel,
  type TeamStrengths,
} from '../server/predictionEngine';
import { FPL_2026_27_RULES } from '../server/scoringConfig';
import { buildFeatureStoreIndex, extractLagFeatures } from '../server/featureStore';
import {
  deriveAvailabilityFactorFromRecord,
  deriveHorizonAvailabilityFactor,
  extractAvailabilityFeatureMap,
  loadAvailabilityArchive,
} from '../server/availabilityArchive';
import {
  applyGbdtMinutesBlend,
  applyGbdtResidualAdjustment,
  buildHorizonMinutesFeatureArray,
  buildMinutesFeatureArray,
  buildResidualFeatureArray,
  horizonMinutesBucketOf,
  loadGbdtHorizonMinutesModel,
  loadGbdtMinutesModel,
  loadGbdtResidualsModel,
} from '../server/models/index';
import {
  buildHeuristicChipSquad,
  computeChipOpportunityReserve,
  computeExactAutoSubEV,
  computeFtOptionValue,
  getWeekPPlay,
  paretoPruneCandidates,
  scoreSquadForWeek,
  solveMultiGwTransferPlans,
  validateSquadLegality,
  type FplChipName,
} from '../server/transferSolver';
import type { PlayerPrediction, Position } from '../src/types/fpl';
import { getHighsInstance, solveFplMilpWithInstance } from '../server/optimizer/milpSolver';
import { buildDecisionLayer } from '../server/optimizer/decisionLayer';
import { CANONICAL_PLANNER_DEFAULTS, planGameweekDecision } from '../server/optimizer/planner';
import { fromTenths, toTenths } from '../server/optimizer/money';
import type { Highs } from 'highs';

const DEFAULT_CACHE = path.resolve(process.cwd(), '.cache');
const POS: Position[] = ['GKP', 'DEF', 'MID', 'FWD'];
const r1 = (v: number) => Math.round(v * 10) / 10;
const r2 = (v: number) => Math.round(v * 100) / 100;
const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);

/**
 * Parses an optional `--season` CLI filter strictly, throwing loudly on any unrecognized value.
 */
export function resolveRequestedReplaySeasons(
  seasonFilter: string | null,
): Array<'2425' | '2526'> {
  if (seasonFilter === null) return ['2425', '2526'];
  const norm = seasonFilter.trim().toLowerCase();
  const out: Array<'2425' | '2526'> = [];
  if (norm === '2024/25' || norm === '2024-25' || norm === '2425') out.push('2425');
  if (norm === '2025/26' || norm === '2025-26' || norm === '2526') out.push('2526');
  if (out.length === 0) {
    throw new Error(
      `Unrecognized --season value "${seasonFilter}". Expected one of: 2024/25, 2024-25, 2425, 2025/26, 2025-26, 2526.`,
    );
  }
  return out;
}

/**
 * Verifies every required replay dataset, availability archive, and out-of-season
 * GBDT eval model exists before running replay (never silently skips or degrades).
 */
export function assertRequiredReplayFiles(
  cacheDir: string,
  seasonsToLoad: Array<'2425' | '2526'> = ['2425', '2526'],
  opts?: { includeV5Base?: boolean },
): void {
  const required = new Set<string>([
    'vaastav-2324-gw.csv',
    'vaastav-2324-players.csv',
    'vaastav-2324-fixtures.csv',
    'vaastav-2324-teams.csv',
  ]);
  // 2025/26 priors and team strengths require the full 2024/25 CSV set as well.
  if (seasonsToLoad.includes('2526')) {
    required.add('vaastav-2425-gw.csv');
    required.add('vaastav-2425-players.csv');
    required.add('vaastav-2425-fixtures.csv');
    required.add('vaastav-2425-teams.csv');
  }
  for (const slug of seasonsToLoad) {
    required.add(`vaastav-${slug}-gw.csv`);
    required.add(`vaastav-${slug}-players.csv`);
    required.add(`vaastav-${slug}-fixtures.csv`);
    required.add(`vaastav-${slug}-teams.csv`);
    required.add(`fplcache-avail-${slug}.json`);
    required.add(`ml-minutes-eval${slug}.json`);
    required.add(`ml-horizon-eval${slug}.json`);
    required.add(`ml-residuals-eval${slug}.json`);
    if (opts?.includeV5Base) {
      required.add(`ml-minutes-v5base-eval${slug}.json`);
    }
  }
  const missing: string[] = [];
  for (const file of required) {
    if (!fs.existsSync(path.join(cacheDir, file))) missing.push(file);
  }
  if (missing.length > 0) {
    throw new Error(
      `Missing required replay files in ${cacheDir}: ${missing.join(', ')}. ` +
        `Rebuild with: .venv/bin/python ml/fetch_fplcache.py && npx tsx scripts/export-ml-dataset.ts --out-suffix -v6 && ` +
        `npx tsx scripts/export-horizon-minutes.ts && .venv/bin/python ml/train_models.py --feature-set setA --dataset-tag v6 --out-tag setA --minutes-only && ` +
        `.venv/bin/python ml/train_horizon_minutes.py --alpha 0.75 --buckets h56`,
    );
  }
}

/**
 * Computes a deterministic cache hash isolated to a single season so single-season
 * (`--season 2025/26`) and two-season runs share identical frame cache keys.
 */
export function computeSeasonModelHash(
  cacheDir: string,
  slug: '2425' | '2526',
  versionTag = 'replay-frames-v6-h6',
): string {
  const h = crypto.createHash('sha1');
  h.update(`${versionTag}|${slug}`);
  for (const rel of [
    'server/predictionEngine.ts',
    'server/scoringConfig.ts',
    'server/availabilityArchive.ts',
    'server/models/index.ts',
  ]) {
    const fp = path.resolve(process.cwd(), rel);
    if (!fs.existsSync(fp)) throw new Error(`Missing engine source file for cache hash: ${fp}`);
    h.update(fs.readFileSync(fp));
  }
  for (const rel of [
    `fplcache-avail-${slug}.json`,
    `ml-minutes-eval${slug}.json`,
    `ml-horizon-eval${slug}.json`,
    `ml-residuals-eval${slug}.json`,
  ]) {
    const fp = path.join(cacheDir, rel);
    if (!fs.existsSync(fp)) throw new Error(`Missing cache input for cache hash: ${fp}`);
    h.update(fs.readFileSync(fp));
  }
  return h.digest('hex').slice(0, 12);
}

function readCache(f: string, cacheDir = DEFAULT_CACHE): string | null {
  const p = path.join(cacheDir, f);
  return fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : null;
}

function parseCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '', inQ = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') inQ = !inQ;
    else if (ch === ',' && !inQ) { out.push(cur); cur = ''; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}

function loadCsvSeason(gwFile: string, playersFile: string, fixturesFile: string, cacheDir = DEFAULT_CACHE) {
  const pText = readCache(playersFile, cacheDir);
  const fText = readCache(fixturesFile, cacheDir);
  const gText = readCache(gwFile, cacheDir);
  if (!pText || !fText || !gText) return null;

  const pLines = pText.split(/\r?\n/);
  const ph = parseCsvLine(pLines[0]).map((s) => s.trim());
  const codeByEl = new Map<number, number>();
  for (let i = 1; i < pLines.length; i++) {
    if (!pLines[i]) continue;
    const c = parseCsvLine(pLines[i]);
    const id = Number(c[ph.indexOf('id')]);
    const code = Number(c[ph.indexOf('code')]);
    if (Number.isFinite(id) && Number.isFinite(code)) codeByEl.set(id, code);
  }

  const fLines = fText.split(/\r?\n/);
  const fh = parseCsvLine(fLines[0]).map((s) => s.trim());
  const fixtures: FixtureRecord[] = [];
  const fxById = new Map<number, FixtureRecord>();
  const teamSet = new Set<number>();
  for (let i = 1; i < fLines.length; i++) {
    if (!fLines[i]) continue;
    const c = parseCsvLine(fLines[i]);
    const id = Number(c[fh.indexOf('id')]);
    const teamH = Number(c[fh.indexOf('team_h')]);
    const teamA = Number(c[fh.indexOf('team_a')]);
    if (!Number.isFinite(id) || !Number.isFinite(teamH)) continue;
    teamSet.add(teamH); teamSet.add(teamA);
    const f: FixtureRecord = {
      id,
      event: Number(c[fh.indexOf('event')]) || null,
      teamH, teamA,
      teamHScore: Number(c[fh.indexOf('team_h_score')]),
      teamAScore: Number(c[fh.indexOf('team_a_score')]),
      teamHDifficulty: Number(c[fh.indexOf('team_h_difficulty')]) || 3,
      teamADifficulty: Number(c[fh.indexOf('team_a_difficulty')]) || 3,
      finished: (c[fh.indexOf('finished')] ?? '').toLowerCase() === 'true',
      started: (c[fh.indexOf('started')] ?? '').toLowerCase() === 'true',
      kickoffTime: c[fh.indexOf('kickoff_time')] || null,
    };
    fixtures.push(f);
    fxById.set(id, f);
  }

  const gLines = gText.split(/\r?\n/);
  const gh = parseCsvLine(gLines[0]).map((s) => s.trim());
  const idx = (k: string) => gh.indexOf(k);
  const seen = new Set<string>();
  const allMatches: HistoricalPlayerMatch[] = [];
  let maxGW = 1;
  for (let i = 1; i < gLines.length; i++) {
    if (!gLines[i]) continue;
    const c = parseCsvLine(gLines[i]);
    const rawPos = (c[idx('position')] ?? '').trim().toUpperCase();
    const pos: Position | null = rawPos === 'GK' || rawPos === 'GKP' ? 'GKP' : rawPos === 'DEF' || rawPos === 'MID' || rawPos === 'FWD' ? rawPos : null;
    if (!pos) continue;
    const pid = Number(c[idx('element')]);
    const fxId = Number(c[idx('fixture')]);
    const ev = Number(c[idx('round')]);
    if (!Number.isFinite(pid) || !Number.isFinite(fxId) || !Number.isFinite(ev)) continue;
    const dedup = `${pid}:${fxId}`;
    if (seen.has(dedup)) continue;
    seen.add(dedup);
    const fx = fxById.get(fxId);
    if (!fx) continue;
    const wasHome = (c[idx('was_home')] ?? '').toLowerCase() === 'true';
    const rawVal = Number(c[idx('value')]);
    if (ev > maxGW) maxGW = ev;
    allMatches.push({
      playerId: pid,
      teamId: wasHome ? fx.teamH : fx.teamA,
      opponentId: wasHome ? fx.teamA : fx.teamH,
      position: pos,
      event: ev,
      wasHome,
      minutes: Number(c[idx('minutes')]) || 0,
      starts: Number(c[idx('starts')]) || 0,
      totalPoints: Number(c[idx('total_points')]) || 0,
      goalsScored: Number(c[idx('goals_scored')]) || 0,
      assists: Number(c[idx('assists')]) || 0,
      cleanSheets: Number(c[idx('clean_sheets')]) || 0,
      goalsConceded: Number(c[idx('goals_conceded')]) || 0,
      saves: Number(c[idx('saves')]) || 0,
      yellowCards: Number(c[idx('yellow_cards')]) || 0,
      redCards: Number(c[idx('red_cards')]) || 0,
      bonus: Number(c[idx('bonus')]) || 0,
      bps: Number(c[idx('bps')]) || 0,
      creativity: Number(c[idx('creativity')]) || 0,
      threat: Number(c[idx('threat')]) || 0,
      influence: Number(c[idx('influence')]) || 0,
      defCon: idx('defensive_contribution') >= 0 ? Number(c[idx('defensive_contribution')]) || 0 : 0,
      xG: Number(c[idx('expected_goals')]) || 0,
      xA: Number(c[idx('expected_assists')]) || 0,
      xGC: Number(c[idx('expected_goals_conceded')]) || 0,
      value: Number.isFinite(rawVal) && rawVal > 0 ? rawVal / 10 : undefined,
      kickoffTime: fx.kickoffTime,
    });
  }
  return { allMatches, fixtures, teamIds: Array.from(teamSet).sort((a, b) => a - b), maxGW, codeByEl };
}

function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const d = M[col][col];
    if (Math.abs(d) < 1e-10) continue;
    for (let r = col + 1; r < n; r++) {
      const f = M[r][col] / d;
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  const sol = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let c = r + 1; c < n; c++) s -= M[r][c] * sol[c];
    sol[r] = Math.abs(M[r][r]) > 1e-10 ? s / M[r][r] : 0;
  }
  return sol;
}

function fitRidge(X: number[][], y: number[], lambda = 60): number[] {
  const d = X[0]?.length ?? 1;
  if (X.length < 40) return new Array<number>(d).fill(0);
  const A: number[][] = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  const b: number[] = new Array<number>(d).fill(0);
  for (let i = 0; i < X.length; i++) {
    for (let j = 0; j < d; j++) {
      b[j] += X[i][j] * y[i];
      for (let k = j; k < d; k++) A[j][k] += X[i][j] * X[i][k];
    }
  }
  for (let j = 0; j < d; j++) {
    for (let k = 0; k < j; k++) A[j][k] = A[k][j];
    A[j][j] += j === 0 ? 0.1 : lambda;
  }
  return solveLinear(A, b);
}

function dot(w: number[], x: number[]): number {
  let s = 0;
  for (let i = 0; i < w.length; i++) s += w[i] * x[i];
  return s;
}

function makePlayerPred(params: {
  id: number; teamId: number; position: Position; price: number; gw: number;
  pPlay: number; expectedMinutes: number; horizonGwXPts: number[]; horizonPPlay: number[];
}): PlayerPrediction {
  const { id, teamId, position, price, gw, pPlay, expectedMinutes, horizonGwXPts, horizonPPlay } = params;
  const next = r2(horizonGwXPts[0] ?? 0);
  const five = r2(horizonGwXPts.slice(0, 5).reduce((s, v) => s + v, 0));
  return {
    id, webName: `P${id}`, fullName: `Player ${id}`, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position, price, ownershipPct: 5, form: 0, totalPoints: 0, pointsPerGame: 0, minutesSeason: 0, startsSeason: 0,
    status: pPlay > 0.05 ? 'a' : 'd', chanceOfPlaying: pPlay >= 0.65 ? 100 : pPlay >= 0.35 ? 50 : 25,
    news: '', xGPer90: 0, xAPer90: 0, xGCPer90: 0, defConPer90: 0, bpsPer90: 0,
    expectedMinutes, pPlay, pStart: pPlay * 0.9, p60Plus: pPlay * 0.8, defConProb: 0, cleanSheetProb: 0,
    nextGwXPts: next, fiveGwXPts: five, horizonGwXPts, horizonPPlay,
    ptsPerMillion5GW: price > 0 ? r2(five / price) : 0, rating10: 5,
    simMeanXPts: next, intervalLow: 0, intervalHigh: 8, pBlank2OrLess: 0.5, pHaul10Plus: 0.1,
    consistencyPct: 50, setPieceRoles: [], teamFitnessScore: 100, restDaysNext: 7, opponentStrengthMult: 1,
    nextOpponentLabel: 'OPP', nextFixtures: [{ event: gw, opponentId: 1, opponentShort: 'OPP', isHome: true, fdr: 3, kickoffTime: null }],
    isBlankNext: horizonGwXPts[0] === 0 && pPlay === 0, isDgwNext: false,
    breakdown: { appearance: 0, xG: 0, xA: 0, xCS: 0, defCon: 0, bonusSaves: 0, cardsMomentum: 0 },
    hasMultiSeasonPrior: false, matchMethod: 'none', transfersInEvent: 0, transfersOutEvent: 0,
  } as unknown as PlayerPrediction;
}

/** Exact FPL half-profit selling price */
function sellPriceOf(buyPrice: number, currPrice: number): number {
  if (currPrice <= buyPrice) return currPrice;
  const gainTenths = Math.round((currPrice - buyPrice) * 10);
  return r1(buyPrice + Math.floor(gainTenths / 2) / 10);
}

/** Realize actual GW score for a squad using exact FPL bench-order auto-subs & armband transfer */
function realizeSquadScore(
  squad: PlayerPrediction[],
  actualByPlayer: Map<number, { pts: number; mins: number }>,
  chip: FplChipName | null,
): { total: number; capPts: number } {
  const val = (p: PlayerPrediction) => p.nextGwXPts;
  const rules = FPL_2026_27_RULES.squadLimits;
  const byPos = (pos: Position) => squad.filter((p) => p.position === pos).sort((a, b) => val(b) - val(a));
  const gkps = byPos('GKP'), defs = byPos('DEF'), mids = byPos('MID'), fwds = byPos('FWD');
  let bestXI: PlayerPrediction[] = [];
  let bestScore = -Infinity;
  for (const f of rules.legalFormations) {
    if (gkps.length < 1 || defs.length < f.def || mids.length < f.mid || fwds.length < f.fwd) continue;
    const xi = [...gkps.slice(0, 1), ...defs.slice(0, f.def), ...mids.slice(0, f.mid), ...fwds.slice(0, f.fwd)];
    const sc = xi.reduce((s, p) => s + val(p), 0);
    if (sc > bestScore) { bestScore = sc; bestXI = xi; }
  }
  const xiIds = new Set(bestXI.map((p) => p.id));
  const bench = squad.filter((p) => !xiIds.has(p.id));
  const benchGk = bench.filter((p) => p.position === 'GKP').sort((a, b) => val(b) - val(a));
  const benchOut = bench.filter((p) => p.position !== 'GKP').sort((a, b) => val(b) - val(a));

  // Analytical (C, VC) pair selection
  const topK = [...bestXI].sort((a, b) => val(b) - val(a)).slice(0, 6);
  let cap = topK[0], vc = topK[1] ?? topK[0], bestPair = -Infinity;
  for (const c of topK) {
    const pz = 1 - Math.max(0, Math.min(1, c.pPlay));
    for (const v of topK) {
      if (v.id === c.id) continue;
      const ev = val(c) + pz * val(v);
      if (ev > bestPair) { bestPair = ev; cap = c; vc = v; }
    }
  }

  const getAct = (id: number) => actualByPlayer.get(id) ?? { pts: 0, mins: 0 };

  if (chip === 'bboost') {
    let sum = 0;
    for (const p of squad) sum += getAct(p.id).pts;
    const cAct = getAct(cap.id);
    const vAct = getAct(vc.id);
    const capBonus = cAct.mins > 0 ? cAct.pts : (vAct.mins > 0 ? vAct.pts : 0);
    return { total: sum + capBonus, capPts: capBonus };
  }

  const playingXI: PlayerPrediction[] = [];
  const missingXI: PlayerPrediction[] = [];
  for (const p of bestXI) {
    if (getAct(p.id).mins > 0) playingXI.push(p);
    else missingXI.push(p);
  }
  const activeXI = [...playingXI];
  // GKP auto-sub
  if (missingXI.some((p) => p.position === 'GKP') && benchGk[0] && getAct(benchGk[0].id).mins > 0) {
    activeXI.push(benchGk[0]);
  }
  // Outfield auto-subs respecting formation minimums
  const countPos = (pos: Position) => activeXI.filter((p) => p.position === pos).length;
  const minP: Record<Position, number> = { GKP: 1, DEF: 3, MID: 2, FWD: 1 };
  let slotsLeft = missingXI.filter((p) => p.position !== 'GKP').length;
  const usedBench = new Set<number>();
  for (const b of benchOut) {
    if (slotsLeft <= 0) break;
    if (getAct(b.id).mins <= 0) continue;
    if (countPos(b.position) < minP[b.position]) {
      activeXI.push(b);
      usedBench.add(b.id);
      slotsLeft--;
    }
  }
  for (const b of benchOut) {
    if (slotsLeft <= 0) break;
    if (usedBench.has(b.id) || getAct(b.id).mins <= 0) continue;
    const remDeficit =
      Math.max(0, 3 - (countPos('DEF') + (b.position === 'DEF' ? 1 : 0))) +
      Math.max(0, 2 - (countPos('MID') + (b.position === 'MID' ? 1 : 0))) +
      Math.max(0, 1 - (countPos('FWD') + (b.position === 'FWD' ? 1 : 0)));
    if (remDeficit <= slotsLeft - 1) {
      activeXI.push(b);
      slotsLeft--;
    }
  }

  let total = activeXI.reduce((s, p) => s + getAct(p.id).pts, 0);
  const cAct = getAct(cap.id);
  const vAct = getAct(vc.id);
  const rawCap = cAct.mins > 0 ? cAct.pts : (vAct.mins > 0 ? vAct.pts : 0);
  const capBonus = chip === 'tcaptain' ? rawCap * 2 : rawCap;
  total += capBonus;
  return { total, capPts: rawCap };
}

/** Legacy pre-Stage-5 scoreSquadForWeek for exact A/B solver comparison */
function scoreSquadLegacy(squad: PlayerPrediction[], weekIdx: number, H: number, chip: FplChipName | null): number {
  const val = (p: PlayerPrediction) => p.horizonGwXPts?.[weekIdx] ?? p.nextGwXPts;
  const rules = FPL_2026_27_RULES.squadLimits;
  const byPos = (pos: Position) => squad.filter((p) => p.position === pos).sort((a, b) => val(b) - val(a));
  const gkps = byPos('GKP'), defs = byPos('DEF'), mids = byPos('MID'), fwds = byPos('FWD');
  let bestXI: PlayerPrediction[] = [];
  let bestScore = -Infinity;
  for (const f of rules.legalFormations) {
    if (gkps.length < 1 || defs.length < f.def || mids.length < f.mid || fwds.length < f.fwd) continue;
    const xi = [...gkps.slice(0, 1), ...defs.slice(0, f.def), ...mids.slice(0, f.mid), ...fwds.slice(0, f.fwd)];
    const sc = xi.reduce((s, p) => s + val(p), 0);
    if (sc > bestScore) { bestScore = sc; bestXI = xi; }
  }
  const xiIds = new Set(bestXI.map((p) => p.id));
  const bench = squad.filter((p) => !xiIds.has(p.id));
  const benchGk = bench.filter((p) => p.position === 'GKP').sort((a, b) => val(b) - val(a));
  const benchOut = bench.filter((p) => p.position !== 'GKP').sort((a, b) => val(b) - val(a));
  const sortedCap = [...bestXI].sort((a, b) => val(b) - val(a));
  const capBonus = weekIdx === 0 && sortedCap.length >= 2
    ? val(sortedCap[0]) + (1 - sortedCap[0].pPlay) * val(sortedCap[1])
    : (sortedCap[0] ? val(sortedCap[0]) : 0);
  const mult = chip === 'tcaptain' ? 2 : 1;
  if (chip === 'bboost') return bestScore + capBonus * mult + bench.reduce((s, p) => s + val(p), 0);
  const effPlay = (p: PlayerPrediction) => weekIdx === 0 ? p.pPlay : (val(p) <= 0.05 ? 0 : Math.max(p.pPlay, 0.85));
  const missingOut = bestXI.filter((p) => p.position !== 'GKP').reduce((s, p) => s + (1 - effPlay(p)), 0);
  const autoSub =
    (1 - effPlay(bestXI.find((p) => p.position === 'GKP') ?? bestXI[0])) * (benchGk[0] ? val(benchGk[0]) : 0) +
    Math.min(1, missingOut) * (benchOut[0] ? val(benchOut[0]) : 0) * 0.65;
  return bestScore + capBonus * mult + autoSub;
}

/** Legacy decision policy (0.65 auto-sub, 0.85 recovery, 2.2 roll threshold, cop>=75 filter, hardcoded chip thresholds) */
function decideLegacy(params: {
  squad: PlayerPrediction[];
  pool: PlayerPrediction[];
  bank: number;
  fts: number;
  sellPrices: Map<number, number>;
  gw: number;
  availableChips: FplChipName[];
  lastFhGw: number | null;
}) {
  const { squad, pool, bank, fts, sellPrices, gw, availableChips, lastFhGw } = params;
  const H = 5;
  const initIds = new Set(squad.map((p) => p.id));
  const holdScores = Array.from({ length: H }, (_, w) => scoreSquadLegacy(squad, w, H, null));
  const holdSum = holdScores.reduce((s, v) => s + v, 0);
  const totBudget = squad.reduce((s, p) => s + (sellPrices.get(p.id) ?? p.price), 0) + bank;

  // Hardcoded legacy chip thresholds (FH only w=0, WC only w=0)
  for (const chip of availableChips) {
    if (chip === 'tcaptain' && scoreSquadLegacy(squad, 0, H, 'tcaptain') - holdScores[0] > 4.5) {
      return { chip: 'tcaptain' as FplChipName, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: squad, newBank: bank };
    }
    if (chip === 'bboost' && scoreSquadLegacy(squad, 0, H, 'bboost') - holdScores[0] > 9.0) {
      return { chip: 'bboost' as FplChipName, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: squad, newBank: bank };
    }
    if (chip === 'freehit' && lastFhGw !== gw - 1) {
      const fhPool = pool.filter((p) => p.chanceOfPlaying >= 75 && p.expectedMinutes >= 35);
      const ownedSellMap = new Map<number, number>(squad.map((p) => [p.id, sellPrices.get(p.id) ?? p.price]));
      const fh = buildHeuristicChipSquad(fhPool, totBudget, 0, H, true, ownedSellMap);
      if (fh && fh.score - holdScores[0] > 10.0) {
        return { chip: 'freehit' as FplChipName, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: fh.squad, newBank: bank };
      }
    }
    if (chip === 'wildcard') {
      const wcPool = pool.filter((p) => p.chanceOfPlaying >= 75 && p.expectedMinutes >= 35);
      const ownedSellMap = new Map<number, number>(squad.map((p) => [p.id, sellPrices.get(p.id) ?? p.price]));
      const wc = buildHeuristicChipSquad(wcPool, totBudget, 0, H, false, ownedSellMap);
      if (wc && wc.score - holdSum > 12.0) {
        return { chip: 'wildcard' as FplChipName, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: wc.squad, newBank: wc.bank };
      }
    }
  }

  // Legacy best 1-FT with cop>=75 filter and flat 2.2 roll threshold
  const elig = pool.filter((p) => !initIds.has(p.id) && p.chanceOfPlaying >= 75 && p.expectedMinutes >= 35);
  let bestGain = -Infinity;
  let bestMove: { outP: PlayerPrediction; inP: PlayerPrediction; newBank: number; nextSq: PlayerPrediction[] } | null = null;
  for (const outP of squad) {
    const sp = sellPrices.get(outP.id) ?? outP.price;
    const cands = elig.filter((p) => p.position === outP.position).slice(0, 40);
    for (const inP of cands) {
      const nb = r1(sp + bank - inP.price);
      if (nb < 0) continue;
      const nextSq = squad.map((p) => (p.id === outP.id ? inP : p));
      if (!validateSquadLegality(nextSq, nb).isLegal) continue;
      let sc = 0;
      for (let w = 0; w < H; w++) sc += scoreSquadLegacy(nextSq, w, H, null);
      const g = sc - holdSum;
      if (g > bestGain) { bestGain = g; bestMove = { outP, inP, newBank: nb, nextSq }; }
    }
  }
  const hitCost = fts >= 1 ? 0 : 4;
  if (bestMove && bestGain - hitCost >= (fts >= 5 ? 0.5 : 2.2)) {
    return {
      chip: null,
      moves: [{ outId: bestMove.outP.id, inP: bestMove.inP }],
      hits: fts >= 1 ? 0 : 1,
      newSquad: bestMove.nextSq,
      newBank: bestMove.newBank,
    };
  }
  return { chip: null, moves: [], hits: 0, newSquad: squad, newBank: bank };
}

/** Upgraded Stage 5 decision policy (uses exact cascades, decaying FT value, dominance-safe pruning, decaying chip reserves) */
function decideUpgraded(params: {
  squad: PlayerPrediction[];
  pool: PlayerPrediction[];
  bank: number;
  fts: number;
  sellPrices: Map<number, number>;
  gw: number;
  availableChips: FplChipName[];
  lastFhGw: number | null;
}) {
  const { squad, pool, bank, fts, sellPrices, gw, availableChips, lastFhGw } = params;
  const H = 5;
  const initIds = new Set(squad.map((p) => p.id));
  const holdScores = Array.from({ length: H }, (_, w) => scoreSquadForWeek(squad, w, H, null));
  const holdSum = holdScores.reduce((s, v) => s + v, 0);
  const totBudget = squad.reduce((s, p) => s + (sellPrices.get(p.id) ?? p.price), 0) + bank;
  const halfEnd = gw <= 19 ? 19 : 38;

  // Check chips executing THIS gw against remaining-half-season decaying reserve
  let bestChip: { chip: FplChipName; surplus: number; gain: number; newSquad: PlayerPrediction[]; newBank: number } | null = null;
  for (const chip of availableChips) {
    if (chip === 'tcaptain') {
      const g = scoreSquadForWeek(squad, 0, H, 'tcaptain') - holdScores[0];
      const surplus = g - computeChipOpportunityReserve('tcaptain', gw);
      if (surplus > 0 && (!bestChip || surplus > bestChip.surplus)) {
        bestChip = { chip, surplus, gain: g, newSquad: squad, newBank: bank };
      }
    } else if (chip === 'bboost') {
      const g = scoreSquadForWeek(squad, 0, H, 'bboost') - holdScores[0];
      const surplus = g - computeChipOpportunityReserve('bboost', gw);
      if (surplus > 0 && (!bestChip || surplus > bestChip.surplus)) {
        bestChip = { chip, surplus, gain: g, newSquad: squad, newBank: bank };
      }
    } else if (chip === 'freehit' && lastFhGw !== gw - 1 && gw <= halfEnd) {
      const ownedSellMap = new Map<number, number>(squad.map((p) => [p.id, sellPrices.get(p.id) ?? p.price]));
      const fh = buildHeuristicChipSquad(pool, totBudget, 0, H, true, ownedSellMap);
      if (fh) {
        const g = fh.score - holdScores[0];
        const surplus = g - computeChipOpportunityReserve('freehit', gw);
        if (surplus > 0 && (!bestChip || surplus > bestChip.surplus)) {
          bestChip = { chip, surplus, gain: g, newSquad: fh.squad, newBank: bank };
        }
      }
    } else if (chip === 'wildcard') {
      const ownedSellMap = new Map<number, number>(squad.map((p) => [p.id, sellPrices.get(p.id) ?? p.price]));
      const wc = buildHeuristicChipSquad(pool, totBudget, 0, H, false, ownedSellMap);
      if (wc) {
        const g = wc.score - holdSum;
        const surplus = g - computeChipOpportunityReserve('wildcard', gw);
        if (surplus > 0 && (!bestChip || surplus > bestChip.surplus)) {
          bestChip = { chip, surplus, gain: g, newSquad: wc.squad, newBank: wc.bank };
        }
      }
    }
  }
  if (bestChip) {
    return { chip: bestChip.chip, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: bestChip.newSquad, newBank: bestChip.newBank };
  }

  // Exact 1-transfer over dominance-safe Pareto-pruned pool with explicit decaying FT option value
  const pareto = paretoPruneCandidates(pool, initIds, H, 0);
  let bestGain = -Infinity;
  let bestMove: { outP: PlayerPrediction; inP: PlayerPrediction; newBank: number; nextSq: PlayerPrediction[] } | null = null;
  for (const outP of squad) {
    const sp = sellPrices.get(outP.id) ?? outP.price;
    for (const inP of pareto.get(outP.position) ?? []) {
      const nb = r1(sp + bank - inP.price);
      if (nb < 0) continue;
      const nextSq = squad.map((p) => (p.id === outP.id ? inP : p));
      if (!validateSquadLegality(nextSq, nb).isLegal) continue;
      let sc = 0;
      for (let w = 0; w < H; w++) sc += scoreSquadForWeek(nextSq, w, H, null);
      const g = sc - holdSum;
      if (g > bestGain) { bestGain = g; bestMove = { outP, inP, newBank: nb, nextSq }; }
    }
  }
  const hitCost = fts >= 1 ? 0 : 4;
  const rollVal = fts >= 1 ? computeFtOptionValue(fts) : 0;
  if (bestMove && bestGain - hitCost > rollVal) {
    return {
      chip: null,
      moves: [{ outId: bestMove.outP.id, inP: bestMove.inP }],
      hits: fts >= 1 ? 0 : 1,
      newSquad: bestMove.nextSq,
      newBank: bestMove.newBank,
    };
  }
  return { chip: null, moves: [], hits: 0, newSquad: squad, newBank: bank };
}

/**
 * Production parity policy (Phase 5.1): invokes the ACTUAL shipped `solveMultiGwTransferPlans`
 * from `server/transferSolver.ts` and executes only the immediate week-0 (gw === current gw) action.
 */
function decideShipped(params: {
  squad: PlayerPrediction[];
  pool: PlayerPrediction[];
  bank: number;
  fts: number;
  sellPrices: Map<number, number>;
  gw: number;
  availableChips: FplChipName[];
  lastFhGw: number | null;
}) {
  const { squad, pool, bank, fts, sellPrices, gw, availableChips, lastFhGw } = params;
  const effChips = lastFhGw === gw - 1 ? availableChips.filter((c) => c !== 'freehit') : availableChips;
  const solved = solveMultiGwTransferPlans({
    squadPlayers: squad,
    allPlayers: pool,
    bank,
    freeTransfers: fts,
    sellingPrices: sellPrices,
    horizonGWs: 5,
    availableChips: effChips,
    nextGwNumber: gw,
  });

  const topPlan = solved.plans[0];
  if (!topPlan) {
    return { chip: null, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: squad, newBank: bank };
  }

  // Respect chip execution ONLY when the shipped plan recommends an immediate week-0 chip (label targets GW{gw})
  if (topPlan.chipRecommended && effChips.includes(topPlan.chipRecommended)) {
    const isThisGw = new RegExp(`\\bGW${gw}\\b`).test(topPlan.label);
    if (isThisGw) {
      const chip = topPlan.chipRecommended;
      const totBudget = squad.reduce((s, p) => s + (sellPrices.get(p.id) ?? p.price), 0) + bank;
      const ownedSellMap = new Map<number, number>(squad.map((p) => [p.id, sellPrices.get(p.id) ?? p.price]));
      if (chip === 'freehit' && lastFhGw !== gw - 1) {
        const fh = buildHeuristicChipSquad(pool, totBudget, 0, 5, true, ownedSellMap);
        if (fh) return { chip, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: fh.squad, newBank: bank };
      } else if (chip === 'wildcard') {
        const wc = buildHeuristicChipSquad(pool, totBudget, 0, 5, false, ownedSellMap);
        if (wc) return { chip, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: wc.squad, newBank: wc.bank };
      } else if (chip === 'bboost' || chip === 'tcaptain') {
        return { chip, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: squad, newBank: bank };
      }
    }
  }

  // Execute only immediate week-0 moves (gw === current gw)
  const nowMoves = topPlan.moves.filter((m) => m.gw === gw);
  if (nowMoves.length === 0) {
    return { chip: null, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: squad, newBank: bank };
  }

  let curSq = [...squad];
  let curBank = bank;
  const applied: Array<{ outId: number; inP: PlayerPrediction }> = [];
  for (const mv of nowMoves) {
    const outIdx = curSq.findIndex((p) => p.id === mv.outPlayer.id);
    if (outIdx < 0) continue;
    const sp = sellPrices.get(mv.outPlayer.id) ?? mv.outPlayer.price;
    const nextBank = r1(curBank + sp - mv.inPlayer.price);
    const nextSq = curSq.map((p, idx) => (idx === outIdx ? mv.inPlayer : p));
    if (nextBank >= -1e-4 && validateSquadLegality(nextSq, Math.max(0, nextBank)).isLegal) {
      curSq = nextSq;
      curBank = Math.max(0, nextBank);
      applied.push({ outId: mv.outPlayer.id, inP: mv.inPlayer });
    }
  }
  const hits = Math.max(0, applied.length - fts);
  return { chip: null, moves: applied, hits, newSquad: curSq, newBank: curBank };
}

/**
 * Exact HiGHS MILP decision policy (Phase 5 head-to-head comparison against shipped heuristic).
 */
function decideMilp(params: {
  highs: Highs;
  squad: PlayerPrediction[];
  pool: PlayerPrediction[];
  bank: number;
  fts: number;
  sellPrices: Map<number, number>;
  gw: number;
  availableChips: FplChipName[];
  lastFhGw: number | null;
  discount: number;
  beta: number;
  hitMargin: number;
  maxAlternatives?: number;
  maxPoolSize?: number;
  timeLimitSec?: number;
}) {
  const {
    highs, squad, pool, bank, fts, sellPrices, gw, availableChips, lastFhGw, discount, beta, hitMargin,
    maxAlternatives = 4, maxPoolSize = 90, timeLimitSec = 3.0,
  } = params;
  const effChips = lastFhGw === gw - 1 ? availableChips.filter((c) => c !== 'freehit') : availableChips;
  const bankTenths = Math.max(0, toTenths(bank));
  const sellingPricesTenths = new Map<number, number>(
    squad.map((p) => [p.id, toTenths(sellPrices.get(p.id) ?? p.price)]),
  );

  const milpRes = solveFplMilpWithInstance(highs, {
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths,
    freeTransfers: fts,
    sellingPricesTenths,
    horizonGWs: 5,
    discount,
    bankValuePerMillion: beta,
    maxAlternatives,
    timeLimitSec,
    maxPoolSize,
    mode: 'normal',
  });

  if (milpRes.candidates.length === 0) {
    return { chip: null as FplChipName | null, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: squad, newBank: bank };
  }

  const decision = buildDecisionLayer({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths,
    freeTransfers: fts,
    nextGwNumber: gw,
    sellingPricesTenths,
    milpResult: milpRes,
    discount,
    bankValuePerMillion: beta,
    hitMargin,
    monteCarloDraws: 200,
  });

  const bestPkg = decision.recommendedPackage;

  // Check immediate chips with the same reserve logic as shipped
  const holdW0 = scoreSquadForWeek(squad, 0, 5, null);
  const totBudgetTenths = bankTenths + squad.reduce((s, p) => s + (sellingPricesTenths.get(p.id) ?? toTenths(p.price)), 0);
  const ownedSellMap = new Map<number, number>(squad.map((p) => [p.id, sellPrices.get(p.id) ?? p.price]));
  let bestChip: { chip: FplChipName; surplus: number; squad: PlayerPrediction[]; bank: number } | null = null;
  for (const chip of effChips) {
    if (chip === 'tcaptain') {
      const g = scoreSquadForWeek(squad, 0, 5, 'tcaptain') - holdW0;
      const surplus = g - computeChipOpportunityReserve('tcaptain', gw);
      if (surplus > 0 && (!bestChip || surplus > bestChip.surplus)) {
        bestChip = { chip, surplus, squad, bank };
      }
    } else if (chip === 'bboost') {
      const g = scoreSquadForWeek(squad, 0, 5, 'bboost') - holdW0;
      const surplus = g - computeChipOpportunityReserve('bboost', gw);
      if (surplus > 0 && (!bestChip || surplus > bestChip.surplus)) {
        bestChip = { chip, surplus, squad, bank };
      }
    } else if (chip === 'freehit' && lastFhGw !== gw - 1) {
      const fh = buildHeuristicChipSquad(pool, fromTenths(totBudgetTenths), 0, 5, true, ownedSellMap);
      if (fh) {
        const g = fh.score - holdW0;
        const surplus = g - computeChipOpportunityReserve('freehit', gw);
        if (surplus > 0 && (!bestChip || surplus > bestChip.surplus)) {
          bestChip = { chip, surplus, squad: fh.squad, bank };
        }
      }
    } else if (chip === 'wildcard') {
      const wc = buildHeuristicChipSquad(pool, fromTenths(totBudgetTenths), 0, 5, false, ownedSellMap);
      if (wc) {
        const holdSum = [0, 1, 2, 3, 4].reduce((s, w) => s + scoreSquadForWeek(squad, w, 5, null), 0);
        const g = wc.score - holdSum;
        const surplus = g - computeChipOpportunityReserve('wildcard', gw);
        if (surplus > 0 && (!bestChip || surplus > bestChip.surplus)) {
          bestChip = { chip, surplus, squad: wc.squad, bank: wc.bank };
        }
      }
    }
  }
  if (bestChip && bestChip.surplus > Math.max(0, bestPkg.gainVsRoll)) {
    return { chip: bestChip.chip, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: bestChip.squad, newBank: bestChip.bank };
  }

  if (bestPkg.buys.length === 0) {
    return { chip: null as FplChipName | null, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: squad, newBank: bank };
  }

  const byId = new Map(pool.map((p) => [p.id, p]));
  let curSq = [...squad];
  let curBankTenths = bankTenths;
  const applied: Array<{ outId: number; inP: PlayerPrediction }> = [];
  for (const s of bestPkg.sells) {
    curSq = curSq.filter((p) => p.id !== s.playerId);
    curBankTenths += sellingPricesTenths.get(s.playerId) ?? toTenths(s.sellPrice);
  }
  for (const b of bestPkg.buys) {
    const inP = byId.get(b.playerId);
    if (!inP) continue;
    curSq.push(inP);
    curBankTenths -= toTenths(inP.price);
  }
  const nb = fromTenths(curBankTenths);
  if (curBankTenths >= 0 && validateSquadLegality(curSq, nb).isLegal) {
    for (const mr of bestPkg.moveRoles) {
      const inP = byId.get(mr.inPlayerId);
      if (inP) applied.push({ outId: mr.outPlayerId, inP });
    }
    const hits = Math.max(0, bestPkg.buys.length - fts);
    return { chip: null as FplChipName | null, moves: applied, hits, newSquad: curSq, newBank: nb };
  }
  return { chip: null as FplChipName | null, moves: [] as Array<{ outId: number; inP: PlayerPrediction }>, hits: 0, newSquad: squad, newBank: bank };
}

interface ReplayFrame {
  gw: number;
  poolModel: PlayerPrediction[];
  poolRidge: PlayerPrediction[];
  priceById: Map<number, number>;
  actualById: Map<number, { pts: number; mins: number }>;
}

function buildSeasonFrames(params: {
  allMatches: HistoricalPlayerMatch[];
  fixtures: FixtureRecord[];
  teamIds: number[];
  maxGW: number;
  priorsById: Map<number, any>;
  defConDispersions: Record<Position, number>;
  priorStrengths?: Map<number, TeamStrengths>;
  seasonSlug?: '2324' | '2425' | '2526';
  codeByEl?: Map<number, number>;
  mode?: 'legacy_frames' | 'v5_avail' | 'v6';
  minutesModelPath?: string;
  horizonMinutesModelPath?: string;
  residualsModelPath?: string;
  cacheDir?: string;
}): ReplayFrame[] {
  const {
    allMatches, fixtures, teamIds, maxGW, priorsById, defConDispersions, priorStrengths,
    seasonSlug, codeByEl, mode = 'legacy_frames',
    minutesModelPath, horizonMinutesModelPath, residualsModelPath,
    cacheDir = DEFAULT_CACHE,
  } = params;
  const rules = FPL_2026_27_RULES;
  const useAvail = mode !== 'legacy_frames' && seasonSlug !== undefined;
  const availArchive = useAvail ? loadAvailabilityArchive(seasonSlug!, 'near', cacheDir) : null;
  if (useAvail && !availArchive) {
    throw new Error(
      `Missing pre-deadline availability archive (${path.join(cacheDir, `fplcache-avail-${seasonSlug}.json`)}). Run: python3 ml/fetch_fplcache.py`,
    );
  }
  const gbdtMin = mode !== 'legacy_frames' && minutesModelPath ? loadGbdtMinutesModel(minutesModelPath) : null;
  if (mode !== 'legacy_frames' && minutesModelPath && !gbdtMin) {
    throw new Error(`Missing requested minutes model for replay: ${minutesModelPath}`);
  }
  const gbdtHz = mode === 'v6' && horizonMinutesModelPath ? loadGbdtHorizonMinutesModel(horizonMinutesModelPath) : null;
  if (mode === 'v6' && horizonMinutesModelPath && !gbdtHz) {
    throw new Error(`Missing requested horizon minutes model for replay: ${horizonMinutesModelPath}`);
  }
  const gbdtRes = mode !== 'legacy_frames' && residualsModelPath ? loadGbdtResidualsModel(residualsModelPath) : null;
  if (mode !== 'legacy_frames' && residualsModelPath && !gbdtRes) {
    throw new Error(`Missing requested residual model for replay: ${residualsModelPath}`);
  }
  const fsIdx = gbdtMin || gbdtHz || gbdtRes ? buildFeatureStoreIndex(allMatches, fixtures) : null;
  let availHits = 0;
  let availLookups = 0;
  const lookupAvail = (snap: any, pid: number) => {
    if (!snap) return null;
    availLookups++;
    const code = codeByEl?.get(pid) ?? pid;
    const rec = snap.byCode[String(code)] ?? snap.byCode[String(pid)] ?? null;
    if (rec) availHits++;
    return rec;
  };
  const byPlayer = new Map<number, HistoricalPlayerMatch[]>();
  const byEvent = new Map<number, HistoricalPlayerMatch[]>();
  for (const m of allMatches) {
    if (!byPlayer.has(m.playerId)) byPlayer.set(m.playerId, []);
    byPlayer.get(m.playerId)!.push(m);
    if (!byEvent.has(m.event)) byEvent.set(m.event, []);
    byEvent.get(m.event)!.push(m);
  }
  const matchXGIndex = buildTeamMatchXGIndex(fixtures, allMatches);
  const teamRestCache = new Map();
  const bonusAcc: Record<Position, { predSum: number; actSum: number }> = {
    GKP: { predSum: 0, actSum: 0 }, DEF: { predSum: 0, actSum: 0 }, MID: { predSum: 0, actSum: 0 }, FWD: { predSum: 0, actSum: 0 },
  };
  const minRowsByB: Record<number, Array<{ targetGw: number; x: number[]; started: 0 | 1; played60: 0 | 1; played: 0 | 1 }>> = {
    1: [], 2: [], 3: [], 5: [],
  };
  const ridgeTrain: Array<Array<{ gw: number; x: number[]; y: number }>> = Array.from({ length: 6 }, () => []);
  const frames: ReplayFrame[] = [];

  for (let k = 2; k <= maxGW; k++) {
    const priorAll = allMatches.filter((m) => m.event < k);
    const scales = estimatePreDeadlineScales(priorAll, bonusAcc);
    const fitB = (b: number): MinutesLogisticModel | null => {
      const el = minRowsByB[b].filter((r) => r.targetGw < k);
      if (el.length < 150) return null;
      return fitMinutesLogisticModel(
        el.map((r) => ({ x: r.x, started: r.started, played60: r.played60, played: r.played, weight: Math.pow(0.95, Math.max(0, k - 1 - r.targetGw)) })),
        14,
      );
    };
    const mm = k >= 4 ? fitB(1) : null;
    if (mm) {
      const m2 = fitB(2), m3 = fitB(3), m5 = fitB(5);
      mm.byHorizon = { ...(m2 ? { 2: m2 } : {}), ...(m3 ? { 3: m3 } : {}), ...(m5 ? { 5: m5 } : {}) };
    }
    const strengths = computeTeamStrengthsPreDeadline(fixtures, k, teamIds, 0.95, priorStrengths, matchXGIndex, 0.65, true, true);
    const tMap = computeTeammatesAheadPosMap(allMatches, k);
    const models = {} as Record<Position, PositionRidgeModel>;
    for (const pos of POS) {
      models[pos] = {
        position: pos, weights: [], intercept: 0, lambda: 0, decay: 0.95, trainRows: 0,
        effectiveSampleSize: 0, mode: 'v5_physics', defConDispersion: defConDispersions[pos] ?? DEFAULT_DEFCON_DISPERSION[pos],
        goalConversion: scales.goalConversion[pos], assistConversion: scales.assistConversion[pos], bonusScale: scales.bonusScale[pos],
      };
    }
    const ridgeW = Array.from({ length: 6 }, (_, w) => {
      const tr = ridgeTrain[w].filter((r) => r.gw < k);
      return fitRidge(tr.map((r) => r.x), tr.map((r) => r.y), 60);
    });

    // Latest known price and team/pos for every player seen before GW k
    const playerMeta = new Map<number, { teamId: number; position: Position; price: number; priorDesc: HistoricalPlayerMatch[] }>();
    for (const [pid, hist] of byPlayer.entries()) {
      const prior = hist.filter((m) => m.event < k).sort((a, b) => b.event - a.event);
      if (prior.length === 0) continue;
      const last = prior[0];
      const fallbackPrice = last.position === 'GKP' ? 4.5 : last.position === 'DEF' ? 4.8 : last.position === 'MID' ? 6.0 : 6.5;
      playerMeta.set(pid, { teamId: last.teamId, position: last.position, price: last.value ?? fallbackPrice, priorDesc: prior });
    }

    const poolModel: PlayerPrediction[] = [];
    const poolRidge: PlayerPrediction[] = [];
    const priceById = new Map<number, number>();
    const actualById = new Map<number, { pts: number; mins: number }>();
    for (const m of byEvent.get(k) ?? []) {
      const prev = actualById.get(m.playerId);
      actualById.set(m.playerId, { pts: (prev?.pts ?? 0) + m.totalPoints, mins: (prev?.mins ?? 0) + m.minutes });
    }

    if (k >= 4) {
      // Collect per-week FVs across offsets 0..5 (horizon 6, matching live fplService.ts)
      const fvByPlayer = new Map<number, { meta: any; weeks: FeatureVector[][]; availRec: any; availFactor: number; isReturning: boolean }>();
      const normGroups = new Map<string, Array<{ position: Position; fv: FeatureVector }>>();
      const availSnap = availArchive?.gws[String(k)] ?? null;
      const fxMetaByFv = new WeakMap<FeatureVector, { opponentId: number; wasHome: boolean; kickoffTime: string | null; horizon: number; horizonAvail: number }>();

      for (const [pid, meta] of playerMeta.entries()) {
        const isPlayable = meta.priorDesc.some((x) => x.event >= k - 4 && x.minutes > 0);
        const isReturning =
          mode === 'v6' && !isPlayable && meta.position !== 'GKP' && isReturningRegularPlayer(meta.priorDesc, k);
        priceById.set(pid, meta.price);
        if (!isPlayable && !isReturning) {
          poolModel.push(makePlayerPred({ id: pid, teamId: meta.teamId, position: meta.position, price: meta.price, gw: k, pPlay: 0, expectedMinutes: 0, horizonGwXPts: [0, 0, 0, 0, 0, 0], horizonPPlay: [0, 0, 0, 0, 0, 0] }));
          poolRidge.push(makePlayerPred({ id: pid, teamId: meta.teamId, position: meta.position, price: meta.price, gw: k, pPlay: 0, expectedMinutes: 0, horizonGwXPts: [0, 0, 0, 0, 0, 0], horizonPPlay: [0, 0, 0, 0, 0, 0] }));
          continue;
        }
        const availRec = lookupAvail(availSnap, pid);
        const availFactor = availArchive ? deriveAvailabilityFactorFromRecord(availRec) : 1.0;
        const weeks: FeatureVector[][] = [];
        for (let w = 0; w < 6; w++) {
          const targetGw = k + w;
          const h = w + 1;
          const gFx = fixtures.filter((f) => f.event === targetGw && (f.teamH === meta.teamId || f.teamA === meta.teamId));
          const wfvs: FeatureVector[] = [];
          for (const fx of gFx) {
            const wasHome = fx.teamH === meta.teamId;
            const oppId = wasHome ? fx.teamA : fx.teamH;
            const hAvail =
              w === 0 || !availArchive
                ? availFactor
                : deriveHorizonAvailabilityFactor(
                    { status: availRec?.status ?? 'a', news: availRec?.news ?? '' },
                    availFactor,
                    fx.kickoffTime,
                    w,
                    availSnap?.deadlineIso ?? null,
                  );
            const fv = extractPlayerFixtureFeatures({
              playerId: pid, teamId: meta.teamId, position: meta.position, opponentId: oppId, wasHome,
              cutoffEvent: k, targetKickoffTime: fx.kickoffTime, priorMatches: meta.priorDesc,
              teamStrengths: strengths, fixtures, window: 'season_ewma',
              multiSeasonPrior: priorsById.get(pid) ?? null, defConDispersions,
              physicsScales: scales, minutesModel: mm, teamRestCache,
              horizon: h, teammatesAheadPosMins: tMap.get(pid) ?? 0,
              liveAvailabilityFactor: hAvail,
              penaltiesOrder: availRec?.penOrder ?? null,
            });
            fxMetaByFv.set(fv, { opponentId: oppId, wasHome, kickoffTime: fx.kickoffTime, horizon: h, horizonAvail: hAvail });
            wfvs.push(fv);
            const nk = `${h}:${targetGw}:${meta.teamId}:${oppId}:${wasHome ? 1 : 0}`;
            if (!normGroups.has(nk)) normGroups.set(nk, []);
            normGroups.get(nk)!.push({ position: meta.position, fv });
          }
          weeks.push(wfvs);
        }
        fvByPlayer.set(pid, { meta, weeks, availRec, availFactor, isReturning });
      }

      const runGbdtBlendPass = () => {
        if (!fsIdx || (!gbdtMin && !gbdtHz)) return;
        for (const [pid, { meta, weeks, availRec, isReturning }] of fvByPlayer.entries()) {
          for (let w = 0; w < 6; w++) {
            const h = w + 1;
            for (const fv of weeks[w]) {
              const fm = fxMetaByFv.get(fv);
              if (!fm) continue;
              const lag = extractLagFeatures(fsIdx, {
                playerId: pid, teamId: meta.teamId, opponentId: fm.opponentId,
                wasHome: fm.wasHome, cutoffEvent: k, targetKickoffTime: fm.kickoffTime,
              });
              const avFeats = extractAvailabilityFeatureMap(availRec, availSnap?.totalPlayers ?? 0, lag.laggedValue);
              if (h === 1 && gbdtMin) {
                const mf = buildMinutesFeatureArray({
                  position: meta.position, wasHome: fm.wasHome,
                  logPStart: fv.pStart, logP60: fv.p60Plus, logPPlay: fv.pPlay,
                  expectedMinutes: fv.expectedMinutes, restDays: fv.restDays,
                  teammatesAheadPosMins: tMap.get(pid) ?? 0, lag,
                  availability: avFeats,
                  isReturningRegular: isReturning ? 1 : 0,
                  featureNames: gbdtMin.started?.model.featureNames,
                });
                const blended = applyGbdtMinutesBlend(
                  gbdtMin, mf, { pStart: fv.pStart, p60Plus: fv.p60Plus, pPlay: fv.pPlay },
                  meta.position === 'GKP' ? 0.95 : 0.93, fm.horizonAvail,
                );
                recomputeFromMinutes(fv, blended, rules);
              } else if (h >= 2 && gbdtHz) {
                const bk = horizonMinutesBucketOf(h);
                const hzB = bk ? gbdtHz[bk] : undefined;
                if (!hzB) continue;
                const hf = buildHorizonMinutesFeatureArray({
                  position: meta.position, wasHome: fm.wasHome, horizon: h,
                  logPStart: fv.pStart, logP60: fv.p60Plus, logPPlay: fv.pPlay,
                  expectedMinutes: fv.expectedMinutes,
                  targetKickoffIso: fm.kickoffTime,
                  referenceIso: availSnap?.deadlineIso ?? null,
                  horizonAvailFactor: fm.horizonAvail,
                  availability: avFeats,
                  news: String(availRec?.news ?? ''),
                  isReturningRegular: isReturning ? 1 : 0,
                  lag,
                });
                const blended = applyGbdtMinutesBlend(
                  hzB, hf, { pStart: fv.pStart, p60Plus: fv.p60Plus, pPlay: fv.pPlay },
                  meta.position === 'GKP' ? 0.95 : 0.93, fm.horizonAvail,
                );
                recomputeFromMinutes(fv, blended, rules);
              }
            }
          }
        }
      };

      if (mode === 'v6') {
        runGbdtBlendPass();
        for (const [nk, grp] of normGroups.entries()) normalizeClubStartProbs(grp, rules, Number(nk.split(':')[0]));
      } else {
        for (const [nk, grp] of normGroups.entries()) normalizeClubStartProbs(grp, rules, Number(nk.split(':')[0]));
        if (mode === 'v5_avail') runGbdtBlendPass();
      }

      for (const [pid, { meta, weeks }] of fvByPlayer.entries()) {
        const mPts: number[] = [], rPts: number[] = [], hPlay: number[] = [];
        const mPos = meta.position as Position;
        const last5 = meta.priorDesc.slice(0, 5);
        const recentPts5 = last5.length ? mean(last5.map((x: any) => x.totalPoints)) : 0;
        const last4 = meta.priorDesc.filter((x: any) => x.event >= k - 4);
        const recentMins4 = last4.length ? mean(last4.map((x: any) => x.minutes / 90)) : 0;
        const recentStarts4 = last4.length ? mean(last4.map((x: any) => (x.starts > 0 ? 1 : 0))) : 0;
        for (let w = 0; w < 6; w++) {
          let wp = 0, wr = 0, pMiss = 1;
          for (const fv of weeks[w]) {
            let pPred = predictFromModel(models[mPos], fv).expectedPoints;
            if (gbdtRes && fsIdx && w === 0) {
              const fm = fxMetaByFv.get(fv);
              if (fm) {
                const lag = extractLagFeatures(fsIdx, {
                  playerId: pid, teamId: meta.teamId, opponentId: fm.opponentId,
                  wasHome: fm.wasHome, cutoffEvent: k, targetKickoffTime: fm.kickoffTime,
                });
                const rf = buildResidualFeatureArray({
                  wasHome: fm.wasHome, nFx: weeks[w].length || 1, yPhysics: pPred, fv, lag,
                });
                pPred = applyGbdtResidualAdjustment(gbdtRes, mPos, pPred, rf, fm.horizonAvail);
              }
            }
            wp += pPred;
            pMiss *= 1 - Math.max(0, Math.min(1, fv.pPlay));
            const rx = [1, recentPts5, recentMins4, recentStarts4, fv.xGPer90, fv.xAPer90, fv.xGCPer90, fv.bpsPer90 / 20, fv.savesPer90 / 3, 0.5, fv.expectedTeamGA, fv.attackMatchupMult, meta.position === 'GKP' ? 1 : 0, meta.position === 'DEF' ? 1 : 0, meta.position === 'FWD' ? 1 : 0];
            wr += ridgeW[w].length ? Math.max(0, dot(ridgeW[w], rx)) : recentPts5;
          }
          const combinedPlay = weeks[w].length > 0 ? 1 - pMiss : 0;
          mPts.push(r2(wp)); rPts.push(r2(wr)); hPlay.push(r2(combinedPlay));
        }
        const f0 = weeks[0]?.[0];
        poolModel.push(makePlayerPred({ id: pid, teamId: meta.teamId, position: meta.position, price: meta.price, gw: k, pPlay: hPlay[0], expectedMinutes: f0?.expectedMinutes ?? 0, horizonGwXPts: mPts, horizonPPlay: hPlay }));
        poolRidge.push(makePlayerPred({ id: pid, teamId: meta.teamId, position: meta.position, price: meta.price, gw: k, pPlay: hPlay[0], expectedMinutes: f0?.expectedMinutes ?? 0, horizonGwXPts: rPts, horizonPPlay: hPlay }));
      }
      frames.push({ gw: k, poolModel, poolRidge, priceById, actualById });
    }

    // Advance training sets strictly with GW k..k+4 completed matches (tagged by targetGw)
    for (const m of byEvent.get(k) ?? []) {
      const meta = playerMeta.get(m.playerId);
      if (!meta) continue;
      if (!meta.priorDesc.some((x) => x.event >= k - 4 && x.minutes > 0)) continue;
      const fv1 = extractPlayerFixtureFeatures({
        playerId: m.playerId, teamId: m.teamId, position: m.position, opponentId: m.opponentId, wasHome: m.wasHome,
        cutoffEvent: k, targetKickoffTime: m.kickoffTime, priorMatches: meta.priorDesc,
        teamStrengths: strengths, fixtures, window: 'season_ewma',
        multiSeasonPrior: priorsById.get(m.playerId) ?? null, defConDispersions,
        physicsScales: scales, minutesModel: mm, teamRestCache,
        horizon: 1, teammatesAheadPosMins: tMap.get(m.playerId) ?? 0,
      });
      bonusAcc[m.position].predSum += fv1.rawBonusExpected;
      bonusAcc[m.position].actSum += Math.min(3, Math.max(0, m.bonus));
      const xLog = extractMinutesLogisticFeatures({
        historyDesc: meta.priorDesc, cutoffEvent: k, position: m.position, wasHome: m.wasHome,
        restDays: fv1.restDays, multiSeasonPrior: priorsById.get(m.playerId) ?? null,
        teammatesAheadPosMins: tMap.get(m.playerId) ?? 0,
      });
      minRowsByB[1].push({ targetGw: k, x: xLog, started: m.starts > 0 ? 1 : 0, played60: m.minutes >= 60 ? 1 : 0, played: m.minutes > 0 ? 1 : 0 });
      const last5 = meta.priorDesc.slice(0, 5);
      const recentPts5 = last5.length ? mean(last5.map((x) => x.totalPoints)) : 0;
      const last4 = meta.priorDesc.filter((x) => x.event >= k - 4);
      const recentMins4 = last4.length ? mean(last4.map((x) => x.minutes / 90)) : 0;
      const recentStarts4 = last4.length ? mean(last4.map((x) => (x.starts > 0 ? 1 : 0))) : 0;
      const rx = [1, recentPts5, recentMins4, recentStarts4, fv1.xGPer90, fv1.xAPer90, fv1.xGCPer90, fv1.bpsPer90 / 20, fv1.savesPer90 / 3, m.wasHome ? 1 : 0, fv1.expectedTeamGA, fv1.attackMatchupMult, m.position === 'GKP' ? 1 : 0, m.position === 'DEF' ? 1 : 0, m.position === 'FWD' ? 1 : 0];
      ridgeTrain[0].push({ gw: k, x: rx, y: m.totalPoints });
      for (let w = 1; w < 6; w++) {
        const tgw = k + w;
        if (tgw > maxGW) continue;
        const tm = (byEvent.get(tgw) ?? []).find((x) => x.playerId === m.playerId);
        if (!tm) continue;
        minRowsByB[horizonBucketOf(w + 1)].push({ targetGw: tgw, x: xLog, started: tm.starts > 0 ? 1 : 0, played60: tm.minutes >= 60 ? 1 : 0, played: tm.minutes > 0 ? 1 : 0 });
        ridgeTrain[w].push({ gw: tgw, x: rx, y: tm.totalPoints });
      }
    }
  }
  if (useAvail && availLookups > 0) {
    console.log(`  [avail-${seasonSlug}-${mode}] hit rate: ${availHits}/${availLookups} (${((availHits / availLookups) * 100).toFixed(1)}%)`);
  }
  return frames;
}

function makeMulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randGauss(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Deterministically builds `count` legal, <= £100m, pairwise-distinct (>= 3 differing
 * players) GW4 starting squads using strictly pre-GW4 predictions.
 */
export function buildDiverseStartingSquads(
  firstPool: PlayerPrediction[],
  count = 12,
): Array<{ name: string; squad: PlayerPrediction[]; bank: number }> {
  const diffCount = (a: PlayerPrediction[], b: PlayerPrediction[]) => {
    const ids = new Set(a.map((p) => p.id));
    let d = 0;
    for (const p of b) if (!ids.has(p.id)) d++;
    return d;
  };
  const scaleHorizon = (p: PlayerPrediction, fn: (p: PlayerPrediction, w: number, v: number) => number): PlayerPrediction => {
    const base = p.horizonGwXPts && p.horizonGwXPts.length > 0 ? p.horizonGwXPts : [p.nextGwXPts, p.nextGwXPts, p.nextGwXPts, p.nextGwXPts, p.nextGwXPts, p.nextGwXPts];
    const scaled = base.map((v, w) => Math.max(0, fn(p, w, v)));
    return {
      ...p,
      horizonGwXPts: scaled,
      nextGwXPts: r2(scaled[0] ?? 0),
      fiveGwXPts: r2(scaled.slice(0, 5).reduce((s, v) => s + v, 0)),
    };
  };
  const byId = new Map(firstPool.map((p) => [p.id, p]));
  const materialize = (built: { squad: PlayerPrediction[]; bank: number } | null) => {
    if (!built) return null;
    const realSquad = built.squad.map((p) => byId.get(p.id) ?? p);
    const spentTenths = realSquad.reduce((s, p) => s + toTenths(p.price), 0);
    const bank = fromTenths(1000 - spentTenths);
    if (realSquad.length !== 15 || bank < 0 || !validateSquadLegality(realSquad, bank).isLegal) return null;
    return { squad: realSquad, bank };
  };

  const specs: Array<{ name: string; poolFn: (pool: PlayerPrediction[]) => PlayerPrediction[]; H: number }> = [
    { name: 'balanced', poolFn: (pool) => pool, H: 6 },
    { name: 'mid_heavy', poolFn: (pool) => pool.map((p) => scaleHorizon(p, (pl, _w, v) => v * (pl.position === 'MID' ? 1.18 : 1.0))), H: 6 },
    { name: 'fwd_heavy', poolFn: (pool) => pool.map((p) => scaleHorizon(p, (pl, _w, v) => v * (pl.position === 'FWD' ? 1.18 : 1.0))), H: 6 },
    { name: 'def_heavy', poolFn: (pool) => pool.map((p) => scaleHorizon(p, (pl, _w, v) => v * (pl.position === 'DEF' ? 1.18 : 1.0))), H: 6 },
    { name: 'threemium', poolFn: (pool) => pool.map((p) => scaleHorizon(p, (pl, _w, v) => v * (pl.price >= 9.0 ? 1.25 : pl.price >= 6.0 && pl.price <= 8.5 ? 0.92 : 1.0))), H: 6 },
    { name: 'spread_value', poolFn: (pool) => pool.filter((p) => p.price <= 10.5).map((p) => scaleHorizon(p, (pl, _w, v) => v * (pl.price <= 7.5 ? 1.25 : 1.0))), H: 6 },
    { name: 'short_horizon', poolFn: (pool) => pool.map((p) => scaleHorizon(p, (_pl, w, v) => v * (w === 0 ? 2.0 : 0.7))), H: 6 },
    { name: 'long_horizon', poolFn: (pool) => pool.map((p) => scaleHorizon(p, (_pl, w, v) => v * (w >= 2 ? 1.5 : 0.7))), H: 6 },
  ];

  const out: Array<{ name: string; squad: PlayerPrediction[]; bank: number }> = [];
  const tryAccept = (name: string, built: { squad: PlayerPrediction[]; bank: number } | null): boolean => {
    const mat = materialize(built);
    if (!mat) return false;
    if (out.some((prev) => diffCount(prev.squad, mat.squad) < 3)) return false;
    out.push({ name, squad: mat.squad, bank: mat.bank });
    return true;
  };

  for (const spec of specs) {
    if (out.length >= count) break;
    const modPool = spec.poolFn(firstPool);
    const built = buildHeuristicChipSquad(modPool, 100.0, 0, spec.H, false);
    if (!tryAccept(spec.name, built)) {
      // Fallback: deterministic jitter seeded from spec name if heuristic collides with a prior archetype
      let seed = 1000 + out.length * 97;
      for (let attempt = 0; attempt < 40; attempt++, seed += 31) {
        const rng = makeMulberry32(seed);
        const jp = modPool.map((p) => {
          const factor = Math.max(0.2, 1 + randGauss(rng) * 0.22);
          return scaleHorizon(p, (_pl, _w, v) => v * factor);
        });
        if (tryAccept(spec.name, buildHeuristicChipSquad(jp, 100.0, 0, spec.H, false))) break;
      }
    }
  }

  let jitterIdx = 1;
  let jitterSeed = 202627;
  while (out.length < count && jitterSeed < 205000) {
    const rng = makeMulberry32(jitterSeed++);
    const sigma = 0.25 + Math.floor((jitterSeed - 202627) / 20) * 0.05;
    const jp = firstPool.map((p) => {
      const mult = Math.max(0.15, 1 + randGauss(rng) * sigma);
      return scaleHorizon(p, (_pl, _w, v) => v * mult);
    });
    if (tryAccept(`jitter_${jitterIdx}`, buildHeuristicChipSquad(jp, 100.0, 0, 6, false))) {
      jitterIdx++;
    }
  }

  if (out.length < count) {
    throw new Error(`Could only build ${out.length}/${count} distinct legal starting squads (>= 3 differing players).`);
  }
  return out;
}

interface ReplaySummary {
  totalPts: number;
  totalHits: number;
  totalCapPts: number;
  totalTransfers: number;
  usedChips: string[];
  chipCounts: Record<FplChipName, number>;
  gwNetPts: Array<{ gw: number; netPts: number; hits: number; capPts: number; chip: FplChipName | null; transfers: number; solveMs: number; fallback: boolean }>;
  solveMs: number[];
  fallbackCount: number;
  curseMeanPred: number | null;
  curseMeanAct: number | null;
}

async function runReplay(
  frames: ReplayFrame[],
  useModel: 'model' | 'ridge',
  policy: 'never' | 'legacy' | 'upgraded' | 'shipped' | 'milp' | 'canonical',
  withChips: boolean,
  customInitSquad?: PlayerPrediction[],
  customInitBank?: number,
  milpOpts?: { highs: Highs; discount: number; beta: number; hitMargin: number; maxAlternatives?: number; maxPoolSize?: number; timeLimitSec?: number },
  canonicalOpts?: { highs: Highs; seedBase?: number; discount?: number; hitMargin?: number; ftTable?: number[] },
): Promise<ReplaySummary> {
  const firstPool = useModel === 'model' ? frames[0].poolModel : frames[0].poolRidge;
  const init = customInitSquad
    ? { squad: customInitSquad, bank: customInitBank ?? 0 }
    : buildHeuristicChipSquad(firstPool, 100.0, 0, 5, false);
  if (!init) throw new Error('Failed to build initial £100m squad');
  let squad = init.squad;
  let bank = init.bank;
  const buyPrices = new Map<number, number>(squad.map((p) => [p.id, p.price]));
  let fts = 1;
  let totalPts = 0, totalHits = 0, totalCapPts = 0, totalTransfers = 0, fallbackCount = 0;
  let chips1: FplChipName[] = ['wildcard', 'freehit', 'bboost', 'tcaptain'];
  let chips2: FplChipName[] = ['wildcard', 'freehit', 'bboost', 'tcaptain'];
  let lastFhGw: number | null = null;
  const usedChips: string[] = [];
  const chipCounts: Record<FplChipName, number> = { wildcard: 0, freehit: 0, bboost: 0, tcaptain: 0 };
  const gwNetPts: ReplaySummary['gwNetPts'] = [];
  const solveMsArr: number[] = [];
  const cursePred: number[] = [];
  const curseAct: number[] = [];

  for (const fr of frames) {
    const pool = useModel === 'model' ? fr.poolModel : fr.poolRidge;
    const poolById = new Map(pool.map((p) => [p.id, p]));
    // Sync held squad to latest pre-deadline prices & predictions
    const curSquad = squad.map((p) => poolById.get(p.id) ?? { ...p, nextGwXPts: 0, fiveGwXPts: 0, horizonGwXPts: [0, 0, 0, 0, 0, 0], pPlay: 0 });
    const sellPrices = new Map<number, number>();
    for (const p of curSquad) {
      sellPrices.set(p.id, sellPriceOf(buyPrices.get(p.id) ?? p.price, p.price));
    }

    const availChips = withChips ? (fr.gw <= 19 ? chips1 : chips2) : [];
    let playedChip: FplChipName | null = null;
    let activeSquad = curSquad;
    let hits = 0;
    let gwTransfers = 0;
    let solveMs = 0;
    let usedFallback = false;

    if (policy !== 'never') {
      const tSolve0 = Date.now();
      let dec: { chip: FplChipName | null; moves: Array<{ outId: number; inP: PlayerPrediction }>; hits: number; newSquad: PlayerPrediction[]; newBank: number };

      if (policy === 'canonical') {
        if (!canonicalOpts?.highs) {
          throw new Error('runReplay policy="canonical" requires canonicalOpts.highs.');
        }
        const planRes = await planGameweekDecision({
          squadPlayers: curSquad,
          allPlayers: pool,
          bank,
          freeTransfers: fts,
          sellingPrices: sellPrices,
          nextGwNumber: fr.gw,
          availableChips: availChips,
          lastFreeHitGw: lastFhGw,
          useWorker: false,
          highsInstance: canonicalOpts.highs,
          includeSensitivity: false,
          discount: canonicalOpts.discount,
          hitMargin: canonicalOpts.hitMargin,
          ftTable: canonicalOpts.ftTable,
          seed: (canonicalOpts.seedBase ?? 1000) + fr.gw * 17,
        });
        usedFallback = planRes.action.solverEngine === 'heuristic_fallback';
        if (usedFallback) fallbackCount++;
        dec = {
          chip: planRes.action.chip,
          moves: planRes.action.moves.map((m) => ({ outId: m.outPlayer.id, inP: m.inPlayer })),
          hits: planRes.action.hits,
          newSquad: planRes.action.newSquad,
          newBank: planRes.action.newBank,
        };
      } else {
        dec =
          policy === 'legacy'
            ? decideLegacy({ squad: curSquad, pool, bank, fts, sellPrices, gw: fr.gw, availableChips: availChips, lastFhGw })
            : policy === 'shipped'
              ? decideShipped({ squad: curSquad, pool, bank, fts, sellPrices, gw: fr.gw, availableChips: availChips, lastFhGw })
              : policy === 'milp' && milpOpts
                ? decideMilp({
                    highs: milpOpts.highs, squad: curSquad, pool, bank, fts, sellPrices, gw: fr.gw,
                    availableChips: availChips, lastFhGw, discount: milpOpts.discount, beta: milpOpts.beta,
                    hitMargin: milpOpts.hitMargin, maxAlternatives: milpOpts.maxAlternatives,
                    maxPoolSize: milpOpts.maxPoolSize, timeLimitSec: milpOpts.timeLimitSec,
                  })
                : decideUpgraded({ squad: curSquad, pool, bank, fts, sellPrices, gw: fr.gw, availableChips: availChips, lastFhGw });
      }
      solveMs = Date.now() - tSolve0;
      solveMsArr.push(solveMs);

      playedChip = dec.chip;
      activeSquad = dec.newSquad;
      hits = dec.hits;

      if (playedChip) {
        if (fr.gw <= 19) chips1 = chips1.filter((c) => c !== playedChip);
        else chips2 = chips2.filter((c) => c !== playedChip);
        usedChips.push(`${playedChip}@GW${fr.gw}`);
        chipCounts[playedChip]++;
        if (playedChip === 'freehit') {
          lastFhGw = fr.gw;
          // FTs unchanged through Free Hit; squad reverts next GW
        } else if (playedChip === 'wildcard') {
          const prevBuy = new Map(buyPrices);
          squad = activeSquad;
          bank = dec.newBank;
          buyPrices.clear();
          for (const p of squad) buyPrices.set(p.id, prevBuy.get(p.id) ?? p.price);
          // FTs unchanged through Wildcard
        } else {
          // bboost or tcaptain: apply any week-0 moves if returned (Phase 2 Finding #1 ready)
          if (dec.moves.length > 0) {
            for (const mv of dec.moves) {
              buyPrices.delete(mv.outId);
              buyPrices.set(mv.inP.id, mv.inP.price);
              totalTransfers++;
              gwTransfers++;
            }
            squad = dec.newSquad;
            bank = dec.newBank;
            fts = Math.min(5, Math.max(0, fts - dec.moves.length) + 1);
          } else {
            squad = curSquad;
            fts = Math.min(5, fts + 1);
          }
        }
      } else {
        if (dec.moves.length > 0) {
          for (const mv of dec.moves) {
            buyPrices.delete(mv.outId);
            buyPrices.set(mv.inP.id, mv.inP.price);
            totalTransfers++;
            gwTransfers++;
          }
          squad = dec.newSquad;
          bank = dec.newBank;
          fts = Math.min(5, Math.max(0, fts - dec.moves.length) + 1);
        } else {
          squad = curSquad;
          fts = Math.min(5, fts + 1);
        }
      }

      // Optimizer's Curse check on top-15 single-move EV predictions (Model + Upgraded only)
      if (useModel === 'model' && policy === 'upgraded' && !withChips) {
        const pareto = paretoPruneCandidates(pool, new Set(curSquad.map((p) => p.id)), 1, 0);
        const topMoves: Array<{ predDelta: number; actDelta: number }> = [];
        for (const outP of curSquad) {
          const sp = sellPrices.get(outP.id) ?? outP.price;
          const outAct = fr.actualById.get(outP.id)?.pts ?? 0;
          for (const inP of (pareto.get(outP.position) ?? []).slice(0, 12)) {
            if (sp + bank < inP.price) continue;
            const inAct = fr.actualById.get(inP.id)?.pts ?? 0;
            topMoves.push({ predDelta: inP.nextGwXPts - outP.nextGwXPts, actDelta: inAct - outAct });
          }
        }
        topMoves.sort((a, b) => b.predDelta - a.predDelta);
        for (const tm of topMoves.slice(0, 15)) {
          cursePred.push(tm.predDelta);
          curseAct.push(tm.actDelta);
        }
      }
    } else {
      squad = curSquad;
    }

    const res = realizeSquadScore(activeSquad, fr.actualById, playedChip);
    const netPts = res.total - hits * 4;
    totalPts += netPts;
    totalHits += hits;
    totalCapPts += res.capPts;
    gwNetPts.push({
      gw: fr.gw,
      netPts,
      hits,
      capPts: res.capPts,
      chip: playedChip,
      transfers: gwTransfers,
      solveMs,
      fallback: usedFallback,
    });
  }

  return {
    totalPts,
    totalHits,
    totalCapPts,
    totalTransfers,
    usedChips,
    chipCounts,
    gwNetPts,
    solveMs: solveMsArr,
    fallbackCount,
    curseMeanPred: cursePred.length ? r2(mean(cursePred)) : null,
    curseMeanAct: curseAct.length ? r2(mean(curseAct)) : null,
  };
}

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

function stdDev(values: number[]): number {
  if (values.length < 2) return 0;
  const m = mean(values);
  return Math.sqrt(values.reduce((s, v) => s + (v - m) ** 2, 0) / (values.length - 1));
}

/** Optimality gap check vs. brute-force exhaustive search on a synthetic 20-player pool */
function runOptimalityGapCheck() {
  const mk = (id: number, pos: Position, team: number, price: number, xPts: number) =>
    makePlayerPred({ id, teamId: team, position: pos, price, gw: 10, pPlay: 0.9, expectedMinutes: 80, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts], horizonPPlay: [0.9, 0.9, 0.9, 0.9, 0.9] });
  const squad = [
    mk(1, 'GKP', 1, 5.0, 4.0), mk(2, 'GKP', 2, 4.0, 2.0),
    mk(3, 'DEF', 3, 5.5, 4.5), mk(4, 'DEF', 4, 5.0, 4.0), mk(5, 'DEF', 5, 4.5, 3.5), mk(6, 'DEF', 6, 4.5, 3.0), mk(7, 'DEF', 7, 4.0, 2.0),
    mk(8, 'MID', 8, 9.0, 6.5), mk(9, 'MID', 9, 7.5, 5.5), mk(10, 'MID', 10, 6.5, 4.8), mk(11, 'MID', 11, 5.5, 3.8), mk(12, 'MID', 12, 4.5, 2.0),
    mk(13, 'FWD', 13, 8.5, 6.0), mk(14, 'FWD', 14, 6.5, 4.5), mk(15, 'FWD', 15, 4.5, 2.0),
  ];
  const extras = [
    mk(16, 'DEF', 16, 5.5, 5.6), mk(17, 'DEF', 17, 4.5, 4.2),
    mk(18, 'MID', 18, 9.5, 7.6), mk(19, 'MID', 19, 6.5, 5.9),
    mk(20, 'FWD', 20, 9.0, 7.1), mk(21, 'FWD', 1, 5.5, 4.6),
  ];
  const pool = [...squad, ...extras];
  const bank = 1.5;
  const solved = solveMultiGwTransferPlans({ squadPlayers: squad, allPlayers: pool, bank, freeTransfers: 2, horizonGWs: 5, nextGwNumber: 10 });
  const hold = [0, 1, 2, 3, 4].reduce((s, w) => s + scoreSquadForWeek(squad, w, 5, null), 0);

  let bruteBest = 0;
  for (let i = 0; i < squad.length; i++) {
    for (let j = i + 1; j < squad.length; j++) {
      const oA = squad[i], oB = squad[j];
      for (const iA of extras.filter((p) => p.position === oA.position)) {
        for (const iB of extras.filter((p) => p.position === oB.position && p.id !== iA.id)) {
          const nb = r1(oA.price + oB.price + bank - iA.price - iB.price);
          if (nb < 0) continue;
          const nsq = squad.map((p) => (p.id === oA.id ? iA : p.id === oB.id ? iB : p));
          if (!validateSquadLegality(nsq, nb).isLegal) continue;
          const sc = [0, 1, 2, 3, 4].reduce((s, w) => s + scoreSquadForWeek(nsq, w, 5, null), 0) - hold;
          if (sc > bruteBest) bruteBest = sc;
        }
      }
    }
  }
  const solverPair = solved.plans.find((p) => p.moves.length === 2)?.netGain5GW ?? 0;
  const gap = r2(bruteBest - solverPair);
  console.log(`\n### Optimality Gap Check (2-FT synthetic pool, 21 players)`);
  console.log(`Exhaustive 2-FT optimum: +${bruteBest.toFixed(2)} | Upgraded solver: +${solverPair.toFixed(2)} | Gap: ${gap.toFixed(2)} pts`);
}

async function main() {
  const args = process.argv.slice(2);
  const requireFlagValue = (flag: string): string | null => {
    const idx = args.indexOf(flag);
    if (idx < 0) return null;
    const val = args[idx + 1];
    if (!val || val.startsWith('--')) {
      throw new Error(`Flag ${flag} requires a value.`);
    }
    return val;
  };
  const cacheDirArg = requireFlagValue('--cache-dir');
  const cacheDir = cacheDirArg ? path.resolve(process.cwd(), cacheDirArg) : DEFAULT_CACHE;
  const seasonFilterPre = requireFlagValue('--season');
  const requiredSlugs = resolveRequestedReplaySeasons(seasonFilterPre);
  const isV6Compare = args.includes('--v6-compare');
  assertRequiredReplayFiles(cacheDir, requiredSlugs, { includeV5Base: isV6Compare });

  console.log('# Stage 5 — Headless GW-by-GW Manager Replay (GW4–38)');
  runOptimalityGapCheck();

  const seasons: Array<{ label: string; slug: '2425' | '2526'; csv: any; priorsById: Map<number, any>; priorStrengths?: Map<number, TeamStrengths> }> = [];
  const t23 = readCache('vaastav-2324-gw.csv', cacheDir);
  const p23 = readCache('vaastav-2324-players.csv', cacheDir);
  const f23 = readCache('vaastav-2324-fixtures.csv', cacheDir);
  const tm23 = readCache('vaastav-2324-teams.csv', cacheDir);
  const t24 = readCache('vaastav-2425-gw.csv', cacheDir);
  const p24 = readCache('vaastav-2425-players.csv', cacheDir);
  const f24 = readCache('vaastav-2425-fixtures.csv', cacheDir);
  const tm24 = readCache('vaastav-2425-teams.csv', cacheDir);
  const tm25 = readCache('vaastav-2526-teams.csv', cacheDir);

  const mapPriorsById = (bundle: any, codeByEl: Map<number, number>) => {
    const out = new Map<number, any>();
    for (const [id, code] of codeByEl.entries()) {
      const pr = bundle.priorsByCode.get(code);
      if (pr) out.set(id, pr);
    }
    return out;
  };
  const mapTeamStr = (bundle: any, teamsCsv: string | null) => {
    const out = new Map<number, TeamStrengths>();
    if (!teamsCsv || !bundle.priorSeasonTeamStrengthsByCode) return out;
    const lines = teamsCsv.split(/\r?\n/);
    const h = lines[0].split(',');
    const iId = h.indexOf('id'), iCode = h.indexOf('code');
    for (const line of lines.slice(1)) {
      if (!line) continue;
      const c = line.split(',');
      const s = bundle.priorSeasonTeamStrengthsByCode.get(Number(c[iCode]));
      if (s) out.set(Number(c[iId]), s);
    }
    return out;
  };

  if (requiredSlugs.includes('2526')) {
    const csv25 = loadCsvSeason('vaastav-2526-gw.csv', 'vaastav-2526-players.csv', 'vaastav-2526-fixtures.csv', cacheDir);
    if (!csv25 || !t23 || !p23 || !t24 || !p24 || !f24 || !tm24 || !tm25) {
      throw new Error('Failed to load required 2025/26 replay CSV inputs.');
    }
    const b25 = buildMultiSeasonBundleFromTexts([
      { season: '2024/25', seasonWeight: 1.0, gwText: t24, playersText: p24, fixturesText: f24, teamsText: tm24, computeTeamStrengths: true },
      { season: '2023/24', seasonWeight: 0.55, gwText: t23, playersText: p23 },
    ]);
    seasons.push({
      label: '2025/26',
      slug: '2526',
      csv: csv25,
      priorsById: mapPriorsById(b25, csv25.codeByEl),
      priorStrengths: mapTeamStr(b25, tm25),
    });
  }
  if (requiredSlugs.includes('2425')) {
    const csv24 = loadCsvSeason('vaastav-2425-gw.csv', 'vaastav-2425-players.csv', 'vaastav-2425-fixtures.csv', cacheDir);
    if (!csv24 || !t23 || !p23 || !f23 || !tm23 || !tm24) {
      throw new Error('Failed to load required 2024/25 replay CSV inputs.');
    }
    const b24 = buildMultiSeasonBundleFromTexts([
      { season: '2023/24', seasonWeight: 1.0, gwText: t23, playersText: p23, fixturesText: f23, teamsText: tm23, computeTeamStrengths: true },
    ]);
    seasons.push({
      label: '2024/25',
      slug: '2425',
      csv: csv24,
      priorsById: mapPriorsById(b24, csv24.codeByEl),
      priorStrengths: mapTeamStr(b24, tm24),
    });
  }

  if (isV6Compare) {
    console.log('\n## v6 vs v5-avail GW4–38 Replay (Shipped Solver, Noisy Evidence — NOT a gate)');
    console.log('| Season | Variant | Net Pts | Hits | Transfers | Cap Pts | Chips Used |');
    console.log('| :--- | :--- | ---: | ---: | ---: | ---: | :--- |');
    for (const s of seasons) {
      const slug = s.slug;
      const tag = slug === '2425' ? 'eval2425' : 'eval2526';
      const beforeFrames = buildSeasonFrames({
        allMatches: s.csv.allMatches, fixtures: s.csv.fixtures, teamIds: s.csv.teamIds, maxGW: s.csv.maxGW,
        priorsById: s.priorsById, defConDispersions: DEFAULT_DEFCON_DISPERSION, priorStrengths: s.priorStrengths,
        seasonSlug: slug, codeByEl: s.csv.codeByEl, mode: 'v5_avail', cacheDir,
        minutesModelPath: path.join(cacheDir, `ml-minutes-v5base-${tag}.json`),
        residualsModelPath: path.join(cacheDir, `ml-residuals-${tag}.json`),
      });
      const afterFrames = buildSeasonFrames({
        allMatches: s.csv.allMatches, fixtures: s.csv.fixtures, teamIds: s.csv.teamIds, maxGW: s.csv.maxGW,
        priorsById: s.priorsById, defConDispersions: DEFAULT_DEFCON_DISPERSION, priorStrengths: s.priorStrengths,
        seasonSlug: slug, codeByEl: s.csv.codeByEl, mode: 'v6', cacheDir,
        minutesModelPath: path.join(cacheDir, `ml-minutes-eval${slug}.json`),
        horizonMinutesModelPath: path.join(cacheDir, `ml-horizon-eval${slug}.json`),
        residualsModelPath: path.join(cacheDir, `ml-residuals-eval${slug}.json`),
      });
      const bRes = await runReplay(beforeFrames, 'model', 'shipped', true);
      const aRes = await runReplay(afterFrames, 'model', 'shipped', true);
      console.log(`| ${s.label} | Before (v5-base + avail + MID res) | ${bRes.totalPts} | ${bRes.totalHits} | ${bRes.totalTransfers} | ${bRes.totalCapPts} | ${bRes.usedChips.join(', ') || '—'} |`);
      console.log(`| ${s.label} | After (v6 SetA + ret + h56 + MID res) | **${aRes.totalPts}** (${aRes.totalPts - bRes.totalPts >= 0 ? '+' : ''}${aRes.totalPts - bRes.totalPts}) | ${aRes.totalHits} | ${aRes.totalTransfers} | ${aRes.totalCapPts} | ${aRes.usedChips.join(', ') || '—'} |`);
    }
    return;
  }
  const seasonFilter = seasonFilterPre;
  const numArg = (flag: string, def: number) => {
    const i = args.indexOf(flag);
    const v = i >= 0 ? Number(args[i + 1]) : NaN;
    return Number.isFinite(v) ? v : def;
  };
  const milpDiscount = numArg('--discount', 0.9);
  const milpBeta = numArg('--beta', 0.1);
  const milpHitMargin = numArg('--hit-margin', 2.0);
  const ftTableArg = requireFlagValue('--ft-table');
  const parsedFtTable = ftTableArg
    ? ftTableArg.split(',').map((v) => {
        const n = Number(v.trim());
        if (!Number.isFinite(n) || n < 0) throw new Error(`Invalid --ft-table entry "${v}"`);
        return n;
      })
    : undefined;
  const milpMaxAlts = Math.max(1, Math.round(numArg('--alts', 4)));
  const milpMaxPool = Math.max(40, Math.round(numArg('--pool', 90)));
  const milpTimeLimit = Math.max(0.5, numArg('--time-limit', 3.0));
  const useCache = !args.includes('--no-cache');
  const chipModes: boolean[] = args.includes('--no-chips')
    ? [false]
    : args.includes('--with-chips')
      ? [true]
      : [false, true];
  const onlyIdx = args.indexOf('--only');
  const onlySet = onlyIdx >= 0 && args[onlyIdx + 1]
    ? new Set(args[onlyIdx + 1].split(',').map((x) => x.trim().toLowerCase()))
    : null;
  const want = (k: string) => !onlySet || onlySet.has(k);

  const workerSliceArg = requireFlagValue('--worker-slice');
  if (workerSliceArg) {
    // Internal worker mode: runs one (season, chipMode, squadIdx) slice using cached frames and canonical planner
    const [seasonLabel, chipModeStr, squadIdxStr, squadCountStr, outPath] = workerSliceArg.split('|');
    const s = seasons.find((x) => x.label === seasonLabel);
    if (!s) throw new Error(`Worker slice unknown season: ${seasonLabel}`);
    const squadIdx = Number(squadIdxStr);
    const squadCount = Number(squadCountStr);
    const withChips = chipModeStr === 'with_chips';
    if (!Number.isInteger(squadIdx) || !Number.isInteger(squadCount) || squadIdx < 0 || squadIdx >= squadCount || !outPath) {
      throw new Error(`Invalid --worker-slice specification: ${workerSliceArg}`);
    }
    const cacheSlug = s.label.replace('/', '-');
    const seasonModelHash = computeSeasonModelHash(cacheDir, s.slug);
    const dataHash = crypto
      .createHash('sha1')
      .update(`${cacheSlug}|${s.csv.maxGW}|${s.csv.allMatches.length}|${s.csv.fixtures.length}|${s.priorsById.size}|${seasonModelHash}`)
      .digest('hex')
      .slice(0, 10);
    const cacheFile = path.join(cacheDir, `replay-frames-${cacheSlug}-${dataHash}.json`);
    if (!fs.existsSync(cacheFile)) {
      throw new Error(`Worker slice missing cached frames: ${cacheFile}`);
    }
    const raw = JSON.parse(fs.readFileSync(cacheFile, 'utf8'));
    const frames: ReplayFrame[] = raw.map((fr: any) => ({
      gw: fr.gw,
      poolModel: fr.poolModel,
      poolRidge: fr.poolRidge,
      priceById: new Map<number, number>(fr.priceEntries),
      actualById: new Map<number, { pts: number; mins: number }>(fr.actualEntries),
    }));
    const initSquads = buildDiverseStartingSquads(frames[0].poolModel, squadCount);
    const chosen = initSquads[squadIdx];
    const highsSlice = await getHighsInstance();
    const res = await runReplay(
      frames,
      'model',
      'canonical',
      withChips,
      chosen.squad,
      chosen.bank,
      undefined,
      {
        highs: highsSlice,
        seedBase: 5000 + squadIdx * 1000 + (withChips ? 500 : 0),
        discount: milpDiscount,
        hitMargin: milpHitMargin,
        ftTable: parsedFtTable,
      },
    );
    fs.writeFileSync(
      outPath,
      JSON.stringify({
        season: s.label,
        chipMode: chipModeStr,
        squadIdx,
        squadName: chosen.name,
        initBank: chosen.bank,
        ...res,
      }),
    );
    return;
  }

  if (args.includes('--baseline')) {
    const squadCount = Math.max(1, Math.round(numArg('--squads', 12)));
    const workerCount = Math.max(1, Math.min(9, Math.round(numArg('--workers', 8))));
    const skipSensSample = args.includes('--skip-sensitivity-sample');
    const outFile = path.resolve(
      process.cwd(),
      requireFlagValue('--out') ?? '.cache/planner-phase1-baseline.json',
    );
    const sliceDir = path.resolve(
      process.cwd(),
      requireFlagValue('--slice-dir') ?? path.join(cacheDir, 'planner-phase1-slices'),
    );
    fs.mkdirSync(sliceDir, { recursive: true });
    console.log(`\n## Phase 1 Canonical Planner Baseline (${squadCount} squads × ${seasons.length} seasons × ${chipModes.length} chip modes, ${workerCount} workers)`);
    console.log(`Canonical defaults: ${JSON.stringify(CANONICAL_PLANNER_DEFAULTS)}`);
    console.log(`Checkpoint slice dir: ${sliceDir}`);

    // Ensure every season's v6-h6 frame cache exists on disk before spawning workers
    const cachedBySeason = new Map<string, ReplayFrame[]>();
    for (const s of seasons) {
      const slug = s.label.replace('/', '-');
      const seasonModelHash = computeSeasonModelHash(cacheDir, s.slug);
      const dataHash = crypto
        .createHash('sha1')
        .update(`${slug}|${s.csv.maxGW}|${s.csv.allMatches.length}|${s.csv.fixtures.length}|${s.priorsById.size}|${seasonModelHash}`)
        .digest('hex')
        .slice(0, 10);
      const cacheFile = path.join(cacheDir, `replay-frames-${slug}-${dataHash}.json`);
      let frames: ReplayFrame[];
      if (!useCache || !fs.existsSync(cacheFile)) {
        const tf0 = Date.now();
        frames = buildSeasonFrames({
          allMatches: s.csv.allMatches,
          fixtures: s.csv.fixtures,
          teamIds: s.csv.teamIds,
          maxGW: s.csv.maxGW,
          priorsById: s.priorsById,
          defConDispersions: DEFAULT_DEFCON_DISPERSION,
          priorStrengths: s.priorStrengths,
          seasonSlug: s.slug,
          codeByEl: s.csv.codeByEl,
          mode: 'v6',
          cacheDir,
          minutesModelPath: path.join(cacheDir, `ml-minutes-eval${s.slug}.json`),
          horizonMinutesModelPath: path.join(cacheDir, `ml-horizon-eval${s.slug}.json`),
          residualsModelPath: path.join(cacheDir, `ml-residuals-eval${s.slug}.json`),
        });
        fs.writeFileSync(
          cacheFile,
          JSON.stringify(
            frames.map((fr) => ({
              gw: fr.gw,
              poolModel: fr.poolModel,
              poolRidge: fr.poolRidge,
              priceEntries: Array.from(fr.priceById.entries()),
              actualEntries: Array.from(fr.actualById.entries()),
            })),
          ),
        );
        console.log(`Built & cached ${frames.length} v6-h6 frames for ${s.label} in ${((Date.now() - tf0) / 1000).toFixed(1)}s`);
      } else {
        const raw = JSON.parse(fs.readFileSync(cacheFile, 'utf8'));
        if (!Array.isArray(raw)) throw new Error(`Corrupt replay frame cache: ${cacheFile}`);
        frames = raw.map((fr: any) => ({
          gw: fr.gw,
          poolModel: fr.poolModel,
          poolRidge: fr.poolRidge,
          priceById: new Map<number, number>(fr.priceEntries),
          actualById: new Map<number, { pts: number; mins: number }>(fr.actualEntries),
        }));
        console.log(`Loaded ${frames.length} cached v6-h6 frames for ${s.label}`);
      }
      cachedBySeason.set(s.label, frames);
    }

    const tasks: Array<{ season: string; chipMode: string; squadIdx: number; outPath: string }> = [];
    for (const s of seasons) {
      for (const withChips of chipModes) {
        const chipMode = withChips ? 'with_chips' : 'no_chips';
        for (let i = 0; i < squadCount; i++) {
          tasks.push({
            season: s.label,
            chipMode,
            squadIdx: i,
            outPath: path.join(sliceDir, `${s.slug}-${chipMode}-${i}.json`),
          });
        }
      }
    }

    const tAll0 = Date.now();
    const pendingTasks: typeof tasks = [];
    let reusedCount = 0;
    for (const t of tasks) {
      if (useCache && fs.existsSync(t.outPath)) {
        const parsed = JSON.parse(fs.readFileSync(t.outPath, 'utf8'));
        if (parsed && Number.isFinite(parsed.totalPts) && Array.isArray(parsed.solveMs)) {
          reusedCount++;
          continue;
        }
      }
      pendingTasks.push(t);
    }
    if (reusedCount > 0) {
      console.log(`  Reusing ${reusedCount}/${tasks.length} checkpointed slices; running ${pendingTasks.length} remaining`);
    }

    let nextTask = 0;
    let doneCount = reusedCount;
    const scriptPath = path.resolve(process.cwd(), 'scripts/replay-manager.ts');
    const tsxBin = path.resolve(process.cwd(), 'node_modules/.bin/tsx');
    const runOne = (task: (typeof tasks)[number]) =>
      new Promise<void>((resolve, reject) => {
        const tSlice0 = Date.now();
        const spec = `${task.season}|${task.chipMode}|${task.squadIdx}|${squadCount}|${task.outPath}`;
        const childArgs = [
          scriptPath,
          '--cache-dir', cacheDir,
          '--season', task.season,
          '--worker-slice', spec,
          '--discount', String(milpDiscount),
          '--hit-margin', String(milpHitMargin),
        ];
        if (ftTableArg) childArgs.push('--ft-table', ftTableArg);
        const child = spawn(tsxBin, childArgs, { stdio: ['ignore', 'pipe', 'pipe'] });
        let stderr = '';
        child.stderr.on('data', (chunk) => {
          stderr += String(chunk);
        });
        child.on('error', reject);
        child.on('close', (code) => {
          if (code !== 0) {
            reject(new Error(`Worker slice failed (${spec}, exit ${code}): ${stderr.slice(-600)}`));
          } else {
            doneCount++;
            const sl = JSON.parse(fs.readFileSync(task.outPath, 'utf8'));
            console.log(
              `  [${doneCount}/${tasks.length}] ${task.season} ${task.chipMode} #${task.squadIdx}(${sl.squadName}): ${sl.totalPts} pts (${((Date.now() - tSlice0) / 1000).toFixed(1)}s slice, ${((Date.now() - tAll0) / 1000).toFixed(1)}s elapsed)`,
            );
            resolve();
          }
        });
      });

    const workers = Array.from({ length: Math.min(workerCount, pendingTasks.length) }, async () => {
      while (nextTask < pendingTasks.length) {
        const t = pendingTasks[nextTask++];
        await runOne(t);
      }
    });
    await Promise.all(workers);

    const results = tasks.map((t) => JSON.parse(fs.readFileSync(t.outPath, 'utf8')));

    // Live-with-sensitivity end-to-end timing sample (12 GWs: 6 per season, half with chips, half without)
    const sampleGws = [6, 12, 18, 24, 30, 36];
    const sensSamples: Array<{ season: string; gw: number; withChips: boolean; totalMs: number; sensitivityMs: number; normalMilpMs: number; jointChipMilpMs: number }> = [];
    if (!skipSensSample) {
      const highsSens = await getHighsInstance();
      for (const s of seasons) {
        const frames = cachedBySeason.get(s.label)!;
        const initSq = buildDiverseStartingSquads(frames[0].poolModel, 1)[0];
        for (let idx = 0; idx < sampleGws.length; idx++) {
          const fr = frames.find((f) => f.gw === sampleGws[idx]);
          if (!fr) continue;
          const withChips = idx % 2 === 1;
          const planRes = await planGameweekDecision({
            squadPlayers: initSq.squad.map((p) => fr.poolModel.find((x) => x.id === p.id) ?? p),
            allPlayers: fr.poolModel,
            bank: initSq.bank,
            freeTransfers: 1,
            nextGwNumber: fr.gw,
            availableChips: withChips ? ['wildcard', 'freehit', 'bboost', 'tcaptain'] : [],
            useWorker: false,
            highsInstance: highsSens,
            includeSensitivity: true,
            seed: 9000 + fr.gw,
          });
          sensSamples.push({
            season: s.label,
            gw: fr.gw,
            withChips,
            totalMs: planRes.timingsMs.totalMs,
            sensitivityMs: planRes.timingsMs.sensitivityMs,
            normalMilpMs: planRes.timingsMs.normalMilpMs,
            jointChipMilpMs: planRes.timingsMs.jointChipMilpMs,
          });
        }
      }
    }

    console.log('\n| Season | Mode | Squads | Mean Pts | Median | SD | Min–Max | Mean Hits | Mean Xfers | Mean Cap | Fallbacks | p50 (ms) | p95 (ms) | Max (ms) |');
    console.log('| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
    const summaries: Record<string, any> = {};
    const pooledSolveMs: number[] = [];
    for (const s of seasons) {
      for (const withChips of chipModes) {
        const chipMode = withChips ? 'with_chips' : 'no_chips';
        const grp = results.filter((r) => r.season === s.label && r.chipMode === chipMode);
        const pts = grp.map((r) => r.totalPts);
        const ms = grp.flatMap((r) => r.solveMs as number[]);
        pooledSolveMs.push(...ms);
        const fallbacks = grp.reduce((sum, r) => sum + (r.fallbackCount ?? 0), 0);
        const key = `${s.slug}_${chipMode}`;
        const summary = {
          season: s.label,
          chipMode,
          squads: grp.length,
          meanPts: r2(mean(pts)),
          medianPts: r2(percentile(pts, 50)),
          sdPts: r2(stdDev(pts)),
          minPts: Math.min(...pts),
          maxPts: Math.max(...pts),
          meanHits: r2(mean(grp.map((r) => r.totalHits))),
          meanTransfers: r2(mean(grp.map((r) => r.totalTransfers))),
          meanCapPts: r2(mean(grp.map((r) => r.totalCapPts))),
          fallbacks,
          chipTotals: {
            wildcard: grp.reduce((sum, r) => sum + (r.chipCounts?.wildcard ?? 0), 0),
            freehit: grp.reduce((sum, r) => sum + (r.chipCounts?.freehit ?? 0), 0),
            bboost: grp.reduce((sum, r) => sum + (r.chipCounts?.bboost ?? 0), 0),
            tcaptain: grp.reduce((sum, r) => sum + (r.chipCounts?.tcaptain ?? 0), 0),
          },
          solveMsP50: percentile(ms, 50),
          solveMsP95: percentile(ms, 95),
          solveMsMean: r2(mean(ms)),
          solveMsMax: Math.max(...ms),
        };
        summaries[key] = summary;
        console.log(
          `| ${s.label} | ${chipMode} | ${summary.squads} | **${summary.meanPts}** | ${summary.medianPts} | ${summary.sdPts} | ${summary.minPts}–${summary.maxPts} | ${summary.meanHits} | ${summary.meanTransfers} | ${summary.meanCapPts} | ${summary.fallbacks} | ${summary.solveMsP50} | ${summary.solveMsP95} | ${summary.solveMsMax} |`,
        );
      }
    }
    const sensTotals = sensSamples.map((x) => x.totalMs);
    console.log(
      `\nPooled core solve time (n=${pooledSolveMs.length}): p50=${percentile(pooledSolveMs, 50)}ms, p95=${percentile(pooledSolveMs, 95)}ms, mean=${r2(mean(pooledSolveMs))}ms, max=${Math.max(...pooledSolveMs)}ms`,
    );
    console.log(
      `Live-with-sensitivity sample (n=${sensSamples.length}): p50=${percentile(sensTotals, 50)}ms, p95=${percentile(sensTotals, 95)}ms, mean=${r2(mean(sensTotals))}ms, max=${Math.max(...sensTotals)}ms`,
    );
    fs.writeFileSync(
      outFile,
      JSON.stringify(
        {
          generatedAt: new Date().toISOString(),
          canonicalDefaults: CANONICAL_PLANNER_DEFAULTS,
          summaries,
          pooledCoreSolveMs: {
            n: pooledSolveMs.length,
            p50: percentile(pooledSolveMs, 50),
            p95: percentile(pooledSolveMs, 95),
            mean: r2(mean(pooledSolveMs)),
            max: Math.max(...pooledSolveMs),
          },
          sensitivitySample: {
            n: sensSamples.length,
            p50: percentile(sensTotals, 50),
            p95: percentile(sensTotals, 95),
            mean: r2(mean(sensTotals)),
            max: Math.max(...sensTotals),
            samples: sensSamples,
          },
          slices: results,
        },
        null,
        2,
      ),
    );
    console.log(`Saved full baseline results to ${outFile}`);
    return;
  }

  const highs = want('milp') ? await getHighsInstance() : null;

  const frameCacheFile = (seasonLabel: string, seasonSlug: '2425' | '2526', csv: any, priorsCount: number): string => {
    const slug = seasonLabel.replace('/', '-');
    const seasonModelHash = computeSeasonModelHash(cacheDir, seasonSlug);
    const dataHash = crypto
      .createHash('sha1')
      .update(`${slug}|${csv.maxGW}|${csv.allMatches.length}|${csv.fixtures.length}|${priorsCount}|${seasonModelHash}`)
      .digest('hex')
      .slice(0, 10);
    return path.join(cacheDir, `replay-frames-${slug}-${dataHash}.json`);
  };

  const loadCachedFrames = (seasonLabel: string, seasonSlug: '2425' | '2526', csv: any, priorsCount: number): ReplayFrame[] | null => {
    if (!useCache) return null;
    const cacheFile = frameCacheFile(seasonLabel, seasonSlug, csv, priorsCount);
    if (!fs.existsSync(cacheFile)) return null;
    const raw = JSON.parse(fs.readFileSync(cacheFile, 'utf8'));
    if (!Array.isArray(raw)) {
      throw new Error(`Corrupt replay frame cache (expected array): ${cacheFile}. Re-run with --no-cache.`);
    }
    return raw.map((fr: any) => ({
      gw: fr.gw,
      poolModel: fr.poolModel,
      poolRidge: fr.poolRidge,
      priceById: new Map<number, number>(fr.priceEntries),
      actualById: new Map<number, { pts: number; mins: number }>(fr.actualEntries),
    }));
  };

  const saveCachedFrames = (seasonLabel: string, seasonSlug: '2425' | '2526', csv: any, priorsCount: number, frames: ReplayFrame[]) => {
    const cacheFile = frameCacheFile(seasonLabel, seasonSlug, csv, priorsCount);
    const payload = frames.map((fr) => ({
      gw: fr.gw,
      poolModel: fr.poolModel,
      poolRidge: fr.poolRidge,
      priceEntries: Array.from(fr.priceById.entries()),
      actualEntries: Array.from(fr.actualById.entries()),
    }));
    fs.writeFileSync(cacheFile, JSON.stringify(payload));
  };

  for (const s of seasons) {
    console.log(`\n## ${s.label} (GW4–${s.csv.maxGW})`);
    const tf0 = Date.now();
    let frames = loadCachedFrames(s.label, s.slug, s.csv, s.priorsById.size);
    if (frames) {
      console.log(`Loaded ${frames.length} cached frames in ${((Date.now() - tf0) / 1000).toFixed(2)}s`);
    } else {
      frames = buildSeasonFrames({
        allMatches: s.csv.allMatches,
        fixtures: s.csv.fixtures,
        teamIds: s.csv.teamIds,
        maxGW: s.csv.maxGW,
        priorsById: s.priorsById,
        defConDispersions: DEFAULT_DEFCON_DISPERSION,
        priorStrengths: s.priorStrengths,
        seasonSlug: s.slug,
        codeByEl: s.csv.codeByEl,
        mode: 'v6',
        cacheDir,
        minutesModelPath: path.join(cacheDir, `ml-minutes-eval${s.slug}.json`),
        horizonMinutesModelPath: path.join(cacheDir, `ml-horizon-eval${s.slug}.json`),
        residualsModelPath: path.join(cacheDir, `ml-residuals-eval${s.slug}.json`),
      });
      saveCachedFrames(s.label, s.slug, s.csv, s.priorsById.size, frames);
      console.log(`Built & cached ${frames.length} v6 frames in ${((Date.now() - tf0) / 1000).toFixed(1)}s`);
    }
    for (const withChips of chipModes) {
      console.log(`\n### ${withChips ? 'WITH CHIPS (WC/FH/BB/TC, GW19 & GW38 expiry)' : 'NO CHIPS (Pure Transfers + Captaincy)'}`);
      console.log(`| Strategy | Net Pts | Hits | Transfers | Cap Pts | Chips Used | Time |`);
      console.log(`| :--- | ---: | ---: | ---: | ---: | :--- | ---: |`);
      let mShip: ReplaySummary | null = null;
      let mMilp: ReplaySummary | null = null;
      let mUpg: ReplaySummary | null = null;
      let mLeg: ReplaySummary | null = null;
      let rShip: ReplaySummary | null = null;
      let never: ReplaySummary | null = null;
      if (want('shipped')) {
        const t0 = Date.now();
        mShip = await runReplay(frames, 'model', 'shipped', withChips);
        console.log(`| **Stage 4 Model + SHIPPED solveMultiGwTransferPlans** | **${mShip.totalPts}** | ${mShip.totalHits} | ${mShip.totalTransfers} | ${mShip.totalCapPts} | ${mShip.usedChips.join(', ') || '—'} | ${((Date.now() - t0) / 1000).toFixed(1)}s |`);
      }
      if (want('milp') && highs) {
        const t0 = Date.now();
        mMilp = await runReplay(frames, 'model', 'milp', withChips, undefined, undefined, {
          highs,
          discount: milpDiscount,
          beta: milpBeta,
          hitMargin: milpHitMargin,
          maxAlternatives: milpMaxAlts,
          maxPoolSize: milpMaxPool,
          timeLimitSec: milpTimeLimit,
        });
        console.log(`| **Stage 4 Model + NEW HiGHS MILP (δ=${milpDiscount}, β=${milpBeta}, hit=${milpHitMargin})** | **${mMilp.totalPts}** | ${mMilp.totalHits} | ${mMilp.totalTransfers} | ${mMilp.totalCapPts} | ${mMilp.usedChips.join(', ') || '—'} | ${((Date.now() - t0) / 1000).toFixed(1)}s |`);
      }
      if (want('upgraded')) {
        const t0 = Date.now();
        mUpg = await runReplay(frames, 'model', 'upgraded', withChips);
        console.log(`| Stage 4 Model + decideUpgraded (proxy) | ${mUpg.totalPts} | ${mUpg.totalHits} | ${mUpg.totalTransfers} | ${mUpg.totalCapPts} | ${mUpg.usedChips.join(', ') || '—'} | ${((Date.now() - t0) / 1000).toFixed(1)}s |`);
      }
      if (want('legacy')) {
        const t0 = Date.now();
        mLeg = await runReplay(frames, 'model', 'legacy', withChips);
        console.log(`| Stage 4 Model + Legacy Solver | ${mLeg.totalPts} | ${mLeg.totalHits} | ${mLeg.totalTransfers} | ${mLeg.totalCapPts} | ${mLeg.usedChips.join(', ') || '—'} | ${((Date.now() - t0) / 1000).toFixed(1)}s |`);
      }
      if (want('ridge')) {
        const t0 = Date.now();
        rShip = await runReplay(frames, 'ridge', 'shipped', withChips);
        console.log(`| Stage 2 Ridge + SHIPPED Solver | ${rShip.totalPts} | ${rShip.totalHits} | ${rShip.totalTransfers} | ${rShip.totalCapPts} | ${rShip.usedChips.join(', ') || '—'} | ${((Date.now() - t0) / 1000).toFixed(1)}s |`);
      }
      if (want('never')) {
        const t0 = Date.now();
        never = await runReplay(frames, 'model', 'never', false);
        console.log(`| Never-Transfer Baseline | ${never.totalPts} | 0 | 0 | ${never.totalCapPts} | — | ${((Date.now() - t0) / 1000).toFixed(1)}s |`);
      }
      if (mMilp && mShip) console.log(`- **MILP vs SHIPPED heuristic:** ${mMilp.totalPts - mShip.totalPts >= 0 ? '+' : ''}${mMilp.totalPts - mShip.totalPts} pts`);
      if (mShip && rShip) console.log(`- **Model gain (same SHIPPED Solver):** ${mShip.totalPts - rShip.totalPts >= 0 ? '+' : ''}${mShip.totalPts - rShip.totalPts} vs Ridge`);
      if (mShip && never) console.log(`- **Net vs Never-Transfer:** ${mShip.totalPts - never.totalPts >= 0 ? '+' : ''}${mShip.totalPts - never.totalPts}`);
      if (mShip && mLeg) console.log(`- **SHIPPED Solver gain (same Stage 4 Model):** ${mShip.totalPts - mLeg.totalPts >= 0 ? '+' : ''}${mShip.totalPts - mLeg.totalPts} vs Legacy`);
      if (mShip && mUpg) console.log(`- **SHIPPED vs decideUpgraded proxy:** ${mShip.totalPts - mUpg.totalPts >= 0 ? '+' : ''}${mShip.totalPts - mUpg.totalPts}`);
      if (!withChips && mUpg && mUpg.curseMeanPred !== null) {
        console.log(`- **Optimizer's Curse (top-15 moves/GW):** pred Δ \`+${mUpg.curseMeanPred}\` vs realized Δ \`${mUpg.curseMeanAct! >= 0 ? '+' : ''}${mUpg.curseMeanAct}\` (gap = \`${r2(mUpg.curseMeanPred - mUpg.curseMeanAct!)}\` pts/move)`);
      }
    }
  }
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  main().catch((e) => { console.error(e); process.exit(1); });
}
