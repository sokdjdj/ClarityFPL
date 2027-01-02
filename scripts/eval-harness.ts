/**
 * Unified Multi-Horizon Leak-Free Offline Evaluation Harness (Stage 2 Locked Benchmark).
 *
 * Evaluates BOTH 2024/25 (priors from 2023/24 only) and 2025/26 (priors from 2023/24 + 2024/25 only):
 *   - Multi-horizon h = 1..6 + cumulative 1-5 (strictly pre-deadline at deadline k)
 *   - Two model-independent pre-deadline observable populations: `All` and `Playable` (mins > 0 in [k-4, k-1])
 *   - Two baselines on strictly identical rows: `Last5` and pre-deadline `Ridge` (live-available features ONLY)
 *     with GW-clustered 95% bootstrap CIs (`pairedGwBootstrapRmseDiff`)
 *   - Oracle-Minutes diagnostic (full minutes-dependent component chain recomputed from actual minutes)
 *   - h = 1 analytic scenario-mixture distributional metrics ([p10, p90] coverage & CRPS)
 *   - Optional 50-fixture Analytic vs. 10k MC parity audit (skipped with --fast)
 *
 * Usage:
 *   npx tsx scripts/eval-harness.ts [--fast] [--label name] [--out path.json] [--md path.md] [--seasons 2425,2526]
 */
import fs from 'fs';
import path from 'path';
import { buildMultiSeasonBundleFromTexts, getSeason202526WalkForwardDataset } from '../server/historyArchive';
import {
  buildTeamMatchXGIndex,
  computeAnalyticPointDistribution,
  computeExpectedGkpSaves90,
  computeFixtureGoalLambdas,
  computeTeammatesAheadPosMap,
  computeTeamStrengthsPreDeadline,
  DEFAULT_DEFCON_DISPERSION,
  estimateDixonColesRho,
  estimatePreDeadlineScales,
  extractMinutesLogisticFeatures,
  extractPlayerFixtureFeatures,
  fitMinutesLogisticModel,
  horizonBucketOf,
  isFixtureOfficial,
  isReturningRegularPlayer,
  negBinTailProb,
  normalizeClubStartProbs,
  pairedGwBootstrapRmseDiff,
  poissonFloorDiv,
  predictFromModel,
  recomputeFromMinutes,
  scoreFixturePrediction,
  simulateMatchFixture10k,
  spearmanCorrelation,
  type FeatureVector,
  type FixtureRecord,
  type HistoricalPlayerMatch,
  type MatchSimPlayerInput,
  type MinutesLogisticModel,
  type PhysicsScales,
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
import type { Position, TimeWindow } from '../src/types/fpl';

const args = process.argv.slice(2);
const hasFlag = (k: string) => args.includes(k);
const argVal = (k: string, d: string) => {
  const i = args.indexOf(k);
  return i >= 0 && args[i + 1] ? args[i + 1] : d;
};
const isFast = hasFlag('--fast');
const useGbdtMinutes = hasFlag('--gbdt-minutes');
const useGbdtHorizonMinutes = hasFlag('--gbdt-horizon-minutes');
const useGbdtResiduals = hasFlag('--gbdt-residuals');
const useAvail48h = hasFlag('--avail-48h');
const disableAvail = hasFlag('--no-avail');
const minutesBeforeNorm = !hasFlag('--minutes-after-norm');
const minutesFileOverride = argVal('--minutes-file', '');
const horizonMinutesFileOverride = argVal('--horizon-minutes-file', '');
const residualsFileOverride = argVal('--residuals-file', '');
const disableReturningNorm = hasFlag('--disable-returning-norm');
const label = argVal('--label', 'eval');
const outPath = argVal('--out', '');
const mdPath = argVal('--md', '');
const windowArg = argVal('--window', 'season_ewma') as TimeWindow;
const baselinePath = argVal('--baseline', '');
const seasonsFilter = new Set(argVal('--seasons', '2425,2526').split(','));

const CACHE = path.resolve(process.cwd(), '.cache');
const readCache = (f: string) => {
  const p = path.join(CACHE, f);
  return fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : null;
};

const POS: Position[] = ['GKP', 'DEF', 'MID', 'FWD'];
const r3 = (v: number) => Number(v.toFixed(3));
const r4 = (v: number) => Number(v.toFixed(4));
const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
const rmseOf = (p: number[], y: number[]) => Math.sqrt(mean(p.map((v, i) => (v - y[i]) ** 2)));

function calSlope(p: number[], y: number[]): number {
  if (p.length < 20) return 1;
  const mp = mean(p), my = mean(y);
  let num = 0, den = 0;
  for (let i = 0; i < p.length; i++) {
    num += (p[i] - mp) * (y[i] - my);
    den += (p[i] - mp) ** 2;
  }
  return den > 1e-8 ? r3(num / den) : 1;
}

function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const diag = M[col][col];
    if (Math.abs(diag) < 1e-10) continue;
    for (let r = col + 1; r < n; r++) {
      const f = M[r][col] / diag;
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

function fitRidge(X: number[][], y: number[], lambda = 50): number[] {
  const d = X[0]?.length ?? 1;
  if (X.length < 40) return new Array<number>(d).fill(0);
  const A: number[][] = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  const b: number[] = new Array<number>(d).fill(0);
  for (let i = 0; i < X.length; i++) {
    const xi = X[i];
    const yi = y[i];
    for (let j = 0; j < d; j++) {
      b[j] += xi[j] * yi;
      for (let k = j; k < d; k++) A[j][k] += xi[j] * xi[k];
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

function loadCsvSeason(gwFile: string, playersFile: string, fixturesFile: string) {
  const pText = readCache(playersFile);
  const fText = readCache(fixturesFile);
  const gText = readCache(gwFile);
  if (!pText || !fText || !gText) return null;

  const pLines = pText.split(/\r?\n/);
  const ph = parseCsvLine(pLines[0]).map((s) => s.trim());
  const codeByEl = new Map<number, { code: number; name: string }>();
  for (let i = 1; i < pLines.length; i++) {
    if (!pLines[i]) continue;
    const c = parseCsvLine(pLines[i]);
    const id = Number(c[ph.indexOf('id')]);
    const code = Number(c[ph.indexOf('code')]);
    if (Number.isFinite(id) && Number.isFinite(code)) {
      codeByEl.set(id, { code, name: `${c[ph.indexOf('first_name')] ?? ''} ${c[ph.indexOf('second_name')] ?? ''}`.trim() });
    }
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
    teamSet.add(teamH);
    teamSet.add(teamA);
    const fx: FixtureRecord = {
      id,
      event: c[fh.indexOf('event')] ? Number(c[fh.indexOf('event')]) : null,
      teamH,
      teamA,
      teamHScore: c[fh.indexOf('team_h_score')] !== '' ? Number(c[fh.indexOf('team_h_score')]) : null,
      teamAScore: c[fh.indexOf('team_a_score')] !== '' ? Number(c[fh.indexOf('team_a_score')]) : null,
      teamHDifficulty: Number(c[fh.indexOf('team_h_difficulty')] || 3),
      teamADifficulty: Number(c[fh.indexOf('team_a_difficulty')] || 3),
      finished: c[fh.indexOf('finished')].toLowerCase() === 'true',
      started: c[fh.indexOf('started')].toLowerCase() === 'true',
      kickoffTime: c[fh.indexOf('kickoff_time')] || null,
    };
    fixtures.push(fx);
    fxById.set(id, fx);
  }
  const gLines = gText.split(/\r?\n/);
  const gh = parseCsvLine(gLines[0]).map((s) => s.trim());
  const col = (n: string) => gh.indexOf(n);
  const allMatches: HistoricalPlayerMatch[] = [];
  const playerNamesByCode = new Map<number, string>();
  const seen = new Set<string>();
  let maxGW = 0;
  for (let i = 1; i < gLines.length; i++) {
    if (!gLines[i]) continue;
    const c = parseCsvLine(gLines[i]);
    const rawPos = (c[col('position')] || '').toUpperCase();
    const pos: Position | null = rawPos === 'GK' || rawPos === 'GKP' ? 'GKP' : rawPos === 'DEF' || rawPos === 'MID' || rawPos === 'FWD' ? rawPos : null;
    if (!pos) continue;
    const elId = Number(c[col('element')]);
    const fxId = Number(c[col('fixture')]);
    const dk = `${elId}:${fxId}`;
    if (seen.has(dk)) continue;
    seen.add(dk);
    const info = codeByEl.get(elId);
    const fx = fxById.get(fxId);
    if (!info || !fx) continue;
    const gw = Number(c[col('GW')]);
    if (gw > maxGW) maxGW = gw;
    const wasHome = c[col('was_home')].toLowerCase() === 'true';
    playerNamesByCode.set(info.code, c[col('name')] || info.name);
    allMatches.push({
      playerId: info.code,
      teamId: wasHome ? fx.teamH : fx.teamA,
      opponentId: wasHome ? fx.teamA : fx.teamH,
      position: pos,
      event: gw,
      wasHome,
      minutes: Number(c[col('minutes')] || 0),
      starts: Number(c[col('starts')] || 0) > 0 ? 1 : 0,
      totalPoints: Number(c[col('total_points')] || 0),
      goalsScored: Number(c[col('goals_scored')] || 0),
      assists: Number(c[col('assists')] || 0),
      cleanSheets: Number(c[col('clean_sheets')] || 0) > 0 ? 1 : 0,
      goalsConceded: Number(c[col('goals_conceded')] || 0),
      saves: Number(c[col('saves')] || 0),
      yellowCards: Number(c[col('yellow_cards')] || 0),
      redCards: Number(c[col('red_cards')] || 0),
      bonus: Number(c[col('bonus')] || 0),
      bps: Number(c[col('bps')] || 0),
      creativity: Number(c[col('creativity')] || 0),
      threat: Number(c[col('threat')] || 0),
      influence: Number(c[col('influence')] || 0),
      defCon: 0,
      xG: Number(c[col('expected_goals')] || 0),
      xA: Number(c[col('expected_assists')] || 0),
      xGC: Number(c[col('expected_goals_conceded')] || 0),
      ownGoals: Number(c[col('own_goals')] || 0),
      penaltiesSaved: Number(c[col('penalties_saved')] || 0),
      penaltiesMissed: Number(c[col('penalties_missed')] || 0),
      value: col('value') >= 0 && c[col('value')] !== '' ? Number(c[col('value')]) / 10 : undefined,
      kickoffTime: fx.kickoffTime,
    });
  }
  return { teamIds: [...teamSet].sort((a, b) => a - b), fixtures, allMatches, playerNamesByCode, maxGW };
}

interface HorizonEvalSample {
  deadlineGW: number;
  targetGW: number;
  horizon: number; // 1..6
  playerId: number;
  position: Position;
  isPlayable: boolean; // strictly pre-deadline observable: minutes > 0 in [k-4, k-1]
  isAllAvailable: boolean; // prior.length > 0 && availFactor > 0
  isReturningRegular: boolean; // Task 1 slice
  availFactor: number;
  pred: number;
  last5: number;
  ridgeX: number[];
  actual: number;
  fv: FeatureVector;
  match: HistoricalPlayerMatch;
}

function buildRidgeFeatures(fv: FeatureVector, priorDesc: HistoricalPlayerMatch[], cutoffEvent: number, wasHome: boolean): number[] {
  const last5 = priorDesc.slice(0, 5);
  const recentPts5 = last5.length > 0 ? mean(last5.map((m) => m.totalPoints)) : 0;
  const last4 = priorDesc.filter((m) => m.event >= cutoffEvent - 4);
  const recentMins4 = last4.length > 0 ? mean(last4.map((m) => m.minutes / 90)) : 0;
  const recentStarts4 = last4.length > 0 ? mean(last4.map((m) => (m.starts > 0 ? 1 : 0))) : 0;
  return [
    1,
    recentPts5,
    recentMins4,
    recentStarts4,
    fv.xGPer90,
    fv.xAPer90,
    fv.xGCPer90,
    fv.bpsPer90 / 20,
    fv.savesPer90 / 3,
    wasHome ? 1 : 0,
    fv.expectedTeamGA,
    fv.attackMatchupMult,
    fv.position === 'GKP' ? 1 : 0,
    fv.position === 'DEF' ? 1 : 0,
    fv.position === 'FWD' ? 1 : 0,
  ];
}

function oracleMinutesPred(fv: FeatureVector, actualMins: number): number {
  const rules = FPL_2026_27_RULES;
  if (actualMins <= 0) return 0;
  const pos = fv.position;
  const is60 = actualMins >= 60 ? 1 : 0;
  const frac = actualMins / 90;
  const app = is60 ? rules.appearance60Plus : rules.appearanceUnder60;
  const xG = fv.xGPer90 * frac * rules.goalPoints[pos] * fv.attackMatchupMult * (fv.finishingMult ?? 1) * (fv.goalMult ?? 1);
  const xA = fv.xAPer90 * frac * rules.assistPoints * fv.attackMatchupMult * fv.assistMult;
  const csProb = is60 ? Math.exp(-Math.max(0.15, Math.min(4.2, fv.expectedTeamGA * frac))) : 0;
  const gcStep = rules.goalsConcededPerPenalty[pos];
  const gcPen = gcStep > 0 ? -poissonFloorDiv(fv.expectedTeamGA * frac, gcStep) : 0;
  const xCS = csProb * rules.cleanSheetPoints[pos] + gcPen;
  const dcProb = pos !== 'GKP' ? negBinTailProb(fv.defConPer90 * frac * (fv.oppDcMult ?? 1), rules.defConThreshold[pos], fv.dcAlpha) : 0;
  const defCon = dcProb * rules.defConPoints;
  const condSaves = computeExpectedGkpSaves90(fv.savesPer90, fv.expectedTeamGA);
  const saves = pos === 'GKP' ? poissonFloorDiv(condSaves * frac, rules.savesPerPoint) + (is60 ? 0.055 : 0) : 0;
  let rawBonus = 0;
  if (pos === 'GKP') rawBonus = csProb * (0.22 + 0.36 * Math.max(0, condSaves - 1.4)) + is60 * 0.025;
  else if (pos === 'DEF') {
    const bpsRel = Math.min(1.55, Math.max(0.55, 1 + (fv.bpsPer90 - 17.0) / 14.0));
    rawBonus = csProb * 0.48 * bpsRel + (xG / 6) * 1.2 + (xA / 3) * 0.65 + frac * 0.01;
  } else {
    const openBase = Math.min(1.15, Math.max(0, ((fv.bpsPer90 - 12.5) / 18.5) * frac));
    rawBonus = openBase * 0.65 + (xG / rules.goalPoints[pos]) * (pos === 'MID' ? 0.48 : 0.44) + (xA / 3) * 0.14;
  }
  const bonus = Math.min(1.45, Math.max(0, rawBonus)) * fv.bonusMult;
  const cards = -Math.abs(frac * (fv.yellowPer90 * 1 + fv.redPer90 * 3));
  const ogW = pos === 'DEF' ? 4.0 : pos === 'GKP' ? 1.5 : pos === 'MID' ? 1.5 : 0.3;
  const otherEv = -Math.abs(
    frac * 0.028 * fv.expectedTeamGA * (ogW / 25.5) * rules.ownGoalPoints +
    (pos === 'GKP' ? 0 : frac * 0.022 * Math.min(0.38, Math.max(0, fv.xGPer90 / 1.35)) * rules.penaltyMissPoints),
  );
  return Math.max(0, app + xG + xA + xCS + defCon + saves + bonus + cards + otherEv);
}

function evaluateSeason(params: {
  seasonLabel: string;
  allMatches: HistoricalPlayerMatch[];
  fixtures: FixtureRecord[];
  teamIds: number[];
  maxGW: number;
  priorsById: Map<number, any>;
  defConDispersions: Record<Position, number>;
  priorStrengths?: Map<number, TeamStrengths>;
  hasDefCon: boolean;
  runSimParity: boolean;
}) {
  const { seasonLabel, allMatches, fixtures, teamIds, maxGW, priorsById, defConDispersions, priorStrengths, hasDefCon, runSimParity } = params;
  const t0 = Date.now();
  const rules = FPL_2026_27_RULES;
  const seasonSlug: '2425' | '2526' = seasonLabel === '2024/25' ? '2425' : '2526';
  const availArchive = disableAvail ? null : loadAvailabilityArchive(seasonSlug, useAvail48h ? '48h' : 'near');
  if (!disableAvail && !availArchive) {
    throw new Error(
      `Missing pre-deadline availability archive for ${seasonLabel} (.cache/fplcache-avail-${seasonSlug}${useAvail48h ? '-48h' : ''}.json). ` +
        `Rebuild it with: python3 ml/fetch_fplcache.py (or pass --no-avail explicitly for an unflagged run).`,
    );
  }
  const gbdtTag = seasonLabel === '2024/25' ? 'eval2425' : 'eval2526';
  const gbdtMinPath = minutesFileOverride
    ? minutesFileOverride.replace('{tag}', gbdtTag)
    : path.join(CACHE, `ml-minutes-${gbdtTag}.json`);
  const gbdtHzPath = horizonMinutesFileOverride
    ? horizonMinutesFileOverride.replace('{tag}', gbdtTag)
    : path.join(CACHE, `ml-horizon-${gbdtTag}.json`);
  const gbdtResPath = residualsFileOverride
    ? residualsFileOverride.replace('{tag}', gbdtTag)
    : path.join(CACHE, `ml-residuals-${gbdtTag}.json`);
  const gbdtMin = useGbdtMinutes ? loadGbdtMinutesModel(gbdtMinPath) : null;
  if (useGbdtMinutes && !gbdtMin) {
    throw new Error(
      `Missing out-of-season GBDT minutes model: ${gbdtMinPath}. ` +
        `Rebuild with: npx tsx scripts/export-ml-dataset.ts --out-suffix -v6 && python3 ml/train_models.py --feature-set setA --dataset-tag v6 --out-tag setA --minutes-only`,
    );
  }
  const gbdtHz = useGbdtHorizonMinutes ? loadGbdtHorizonMinutesModel(gbdtHzPath) : null;
  if (useGbdtHorizonMinutes && !gbdtHz) {
    throw new Error(
      `Missing out-of-season GBDT horizon minutes model: ${gbdtHzPath}. ` +
        `Rebuild with: npx tsx scripts/export-horizon-minutes.ts && python3 ml/train_horizon_minutes.py --alpha 0.75 --buckets h56`,
    );
  }
  const gbdtRes = useGbdtResiduals ? loadGbdtResidualsModel(gbdtResPath) : null;
  if (useGbdtResiduals && !gbdtRes) {
    throw new Error(
      `Missing out-of-season GBDT residual model: ${gbdtResPath}. ` +
        `Rebuild with: npx tsx scripts/export-ml-dataset.ts --out-suffix -v6-res && python3 ml/train_models.py --dataset-tag v6-res --out-tag v6res --residuals-only`,
    );
  }
  const fsIdx = gbdtMin || gbdtHz || gbdtRes ? buildFeatureStoreIndex(allMatches, fixtures) : null;

  const byPlayer = new Map<number, HistoricalPlayerMatch[]>();
  const byEvent = new Map<number, HistoricalPlayerMatch[]>();
  for (const m of allMatches) {
    const pArr = byPlayer.get(m.playerId);
    if (pArr) pArr.push(m); else byPlayer.set(m.playerId, [m]);
    const eArr = byEvent.get(m.event);
    if (eArr) eArr.push(m); else byEvent.set(m.event, [m]);
  }
  const fixturesByEvent = new Map<number, FixtureRecord[]>();
  for (const f of fixtures) {
    if (f.event === null) continue;
    const arr = fixturesByEvent.get(f.event);
    if (arr) arr.push(f); else fixturesByEvent.set(f.event, [f]);
  }
  const matchXGIndex = buildTeamMatchXGIndex(fixtures, allMatches);
  const teamRestCache = new Map();

  // Chronological pre-deadline training state (strictly < deadlineGW)
  const bonusAcc: Record<Position, { predSum: number; actSum: number }> = {
    GKP: { predSum: 0, actSum: 0 }, DEF: { predSum: 0, actSum: 0 }, MID: { predSum: 0, actSum: 0 }, FWD: { predSum: 0, actSum: 0 },
  };
  const minLogRowsByBucket: Record<number, Array<{ targetGw: number; x: number[]; started: 0 | 1; played60: 0 | 1; played: 0 | 1 }>> = {
    1: [],
    2: [],
    3: [],
    5: [],
  };
  const ridgeTrainByH = new Map<number, Array<{ gw: number; x: number[]; y: number }>>();
  for (let h = 1; h <= 6; h++) ridgeTrainByH.set(h, []);

  const samplesByH = new Map<number, HorizonEvalSample[]>();
  for (let h = 1; h <= 6; h++) samplesByH.set(h, []);
  const ridgePredsBySample = new WeakMap<HorizonEvalSample, number>();

  // Cumulative 1-5 tracking per (deadlineGW, playerId)
  const cum15: Array<{ gw: number; isPlayable: boolean; isAllAvailable: boolean; pred: number; last5: number; ridge: number; actual: number }> = [];

  const maxH = 6;
  let lastMinutesModel: MinutesLogisticModel | null = null;
  let lastScales: PhysicsScales | null = null;
  let lastStrengths: Map<number, TeamStrengths> | null = null;

  for (let k = 2; k <= maxGW; k++) {
    const priorAll = allMatches.filter((m) => m.event < k);
    const scales = estimatePreDeadlineScales(priorAll, bonusAcc);
    lastScales = scales;
    const fitBucket = (bucket: number): MinutesLogisticModel | null => {
      const eligible = minLogRowsByBucket[bucket].filter((r) => r.targetGw < k);
      if (eligible.length < 150) return null;
      return fitMinutesLogisticModel(
        eligible.map((r) => ({
          x: r.x, started: r.started, played60: r.played60, played: r.played,
          weight: Math.pow(0.95, Math.max(0, k - 1 - r.targetGw)),
        })),
        14,
      );
    };
    const minutesModel = k >= 4 ? fitBucket(1) : null;
    if (minutesModel) {
      const m2 = fitBucket(2);
      const m3 = fitBucket(3);
      const m5 = fitBucket(5);
      minutesModel.byHorizon = {
        ...(m2 ? { 2: m2 } : {}),
        ...(m3 ? { 3: m3 } : {}),
        ...(m5 ? { 5: m5 } : {}),
      };
    }
    lastMinutesModel = minutesModel;
    const teammatesAheadMap = computeTeammatesAheadPosMap(allMatches, k);
    const strengths = computeTeamStrengthsPreDeadline(fixtures, k, teamIds, 0.95, priorStrengths, matchXGIndex, 0.65, true, true);
    lastStrengths = strengths;

    const models = {} as Record<Position, PositionRidgeModel>;
    for (const pos of POS) {
      models[pos] = {
        position: pos, weights: [], intercept: 0, lambda: 0, decay: 0.95,
        trainRows: 0, effectiveSampleSize: 0, mode: 'v5_physics',
        defConDispersion: defConDispersions[pos] ?? DEFAULT_DEFCON_DISPERSION[pos],
        goalConversion: scales.goalConversion[pos],
        assistConversion: scales.assistConversion[pos],
        bonusScale: scales.bonusScale[pos],
      };
    }

    const prevGwCompleted = (fixturesByEvent.get(k - 1) ?? []).filter((f) => isFixtureOfficial(f));
    const teamsPlayedPrev = new Set<number>();
    for (const f of prevGwCompleted) { teamsPlayedPrev.add(f.teamH); teamsPlayedPrev.add(f.teamA); }

    const shouldEvalK = k >= 4 && (!isFast || (k - 4) % 3 === 0);
    // Fit Ridge per horizon strictly on completed rows whose targetGW < k (zero leakage!)
    const ridgeWByH = new Map<number, number[]>();
    if (shouldEvalK) {
      for (let h = 1; h <= maxH; h++) {
        const tr = (ridgeTrainByH.get(h) ?? []).filter((r) => r.gw < k);
        ridgeWByH.set(h, fitRidge(tr.map((r) => r.x), tr.map((r) => r.y), 60));
      }
    }

    // Always build h=1..6 training pairs for horizon minutes models (targetGW < future deadlines only)
    const hMaxThisK = Math.min(maxH, maxGW - k + 1);
    const perPlayerCum = new Map<number, { isPlayable: boolean; isAllAvailable: boolean; pred: number; last5: number; ridge: number; actual: number; count: number }>();
    const availSnap = availArchive?.gws[String(k)] ?? null;

    for (let h = 1; h <= hMaxThisK; h++) {
      const targetGW = k + h - 1;
      const targetMatches = byEvent.get(targetGW) ?? [];
      const built: Array<{ sample: HorizonEvalSample; priorDesc: HistoricalPlayerMatch[]; availRec: any; baseFvProbs: { pStart: number; p60Plus: number; pPlay: number; expectedMinutes: number } }> = [];
      const normGroups = new Map<string, Array<{ position: Position; fv: FeatureVector }>>();

      for (const m of targetMatches) {
        const pHist = byPlayer.get(m.playerId) ?? [];
        const prior = pHist.filter((x) => x.event < k);
        if (prior.length === 0) continue;
        const isPlayable = prior.some((x) => x.event >= k - 4 && x.minutes > 0);
        const isReturning = !isPlayable && m.position !== 'GKP' && isReturningRegularPlayer(prior, k);
        const availRec = availSnap?.byCode[String(m.playerId)] ?? null;
        const availFactor = availArchive ? deriveAvailabilityFactorFromRecord(availRec) : 1.0;
        const horizonAvail =
          h === 1
            ? availFactor
            : availArchive
              ? deriveHorizonAvailabilityFactor(
                  { status: availRec?.status ?? 'a', news: availRec?.news ?? '' },
                  availFactor,
                  m.kickoffTime,
                  h - 1,
                  availSnap?.deadlineIso ?? null,
                )
              : 1.0;
        const isAllAvailable = horizonAvail > 0;
        // For training-only GWs (k < 4 or skipped in --fast), only process playable rows
        if (!shouldEvalK && !isPlayable) continue;

        const fv = extractPlayerFixtureFeatures({
          playerId: m.playerId, teamId: m.teamId, position: m.position, opponentId: m.opponentId,
          wasHome: m.wasHome, cutoffEvent: k, targetKickoffTime: m.kickoffTime,
          priorMatches: prior, teamStrengths: strengths, fixtures, window: windowArg,
          multiSeasonPrior: priorsById.get(m.playerId) ?? null,
          defConDispersions, physicsScales: scales, minutesModel, teamRestCache,
          horizon: h, teammatesAheadPosMins: teammatesAheadMap.get(m.playerId) ?? 0,
          liveAvailabilityFactor: horizonAvail,
          penaltiesOrder: availRec?.penOrder ?? null,
        });
        const baseFvProbs = { pStart: fv.pStart, p60Plus: fv.p60Plus, pPlay: fv.pPlay, expectedMinutes: fv.expectedMinutes };
        const priorDesc = [...prior].sort((a, b) => b.event - a.event);
        const recent5 = priorDesc.slice(0, 5);
        const last5 = recent5.length > 0 ? mean(recent5.map((x) => x.totalPoints)) : 0;
        const ridgeX = buildRidgeFeatures(fv, priorDesc, k, m.wasHome);

        const sample: HorizonEvalSample = {
          deadlineGW: k, targetGW, horizon: h, playerId: m.playerId, position: m.position,
          isPlayable, isAllAvailable, isReturningRegular: isReturning, availFactor: horizonAvail,
          pred: 0, last5, ridgeX, actual: m.totalPoints, fv, match: m,
        };
        built.push({ sample, priorDesc, availRec, baseFvProbs });
        const includeInNorm = disableReturningNorm ? isPlayable : (isPlayable || isReturning);
        if (includeInNorm) {
          const nk = `${m.teamId}:${m.opponentId}:${m.wasHome ? 1 : 0}`;
          const grp = normGroups.get(nk);
          if (grp) grp.push({ position: m.position, fv }); else normGroups.set(nk, [{ position: m.position, fv }]);
        }
      }

      const runGbdtMinutesPass = () => {
        if (!fsIdx) return;
        if (h === 1 && gbdtMin) {
          for (const { sample, availRec } of built) {
            const inGate = disableReturningNorm ? sample.isPlayable : (sample.isPlayable || sample.isReturningRegular);
            if (!inGate) continue;
            const lag = extractLagFeatures(fsIdx, {
              playerId: sample.playerId, teamId: sample.match.teamId, opponentId: sample.match.opponentId,
              wasHome: sample.match.wasHome, cutoffEvent: k, targetKickoffTime: sample.match.kickoffTime,
            });
            const avFeats = extractAvailabilityFeatureMap(availRec, availSnap?.totalPlayers ?? 0, lag.laggedValue);
            const mf = buildMinutesFeatureArray({
              position: sample.position, wasHome: sample.match.wasHome,
              logPStart: sample.fv.pStart, logP60: sample.fv.p60Plus, logPPlay: sample.fv.pPlay,
              expectedMinutes: sample.fv.expectedMinutes, restDays: sample.fv.restDays,
              teammatesAheadPosMins: teammatesAheadMap.get(sample.playerId) ?? 0, lag,
              availability: avFeats,
              isReturningRegular: sample.isReturningRegular ? 1 : 0,
              featureNames: gbdtMin.started?.model.featureNames,
            });
            const blended = applyGbdtMinutesBlend(
              gbdtMin,
              mf,
              { pStart: sample.fv.pStart, p60Plus: sample.fv.p60Plus, pPlay: sample.fv.pPlay },
              sample.position === 'GKP' ? 0.95 : 0.93,
              sample.availFactor,
            );
            recomputeFromMinutes(sample.fv, blended, rules);
          }
        } else if (h >= 2 && gbdtHz) {
          const bk = horizonMinutesBucketOf(h);
          const hzBundle = bk ? gbdtHz[bk] : undefined;
          if (!hzBundle) return;
          for (const { sample, availRec } of built) {
            const inGate = disableReturningNorm ? sample.isPlayable : (sample.isPlayable || sample.isReturningRegular);
            if (!inGate) continue;
            const lag = extractLagFeatures(fsIdx, {
              playerId: sample.playerId, teamId: sample.match.teamId, opponentId: sample.match.opponentId,
              wasHome: sample.match.wasHome, cutoffEvent: k, targetKickoffTime: sample.match.kickoffTime,
            });
            const avFeats = extractAvailabilityFeatureMap(availRec, availSnap?.totalPlayers ?? 0, lag.laggedValue);
            const hf = buildHorizonMinutesFeatureArray({
              position: sample.position, wasHome: sample.match.wasHome, horizon: h,
              logPStart: sample.fv.pStart, logP60: sample.fv.p60Plus, logPPlay: sample.fv.pPlay,
              expectedMinutes: sample.fv.expectedMinutes,
              targetKickoffIso: sample.match.kickoffTime,
              referenceIso: availSnap?.deadlineIso ?? null,
              horizonAvailFactor: sample.availFactor,
              availability: avFeats,
              news: String(availRec?.news ?? ''),
              isReturningRegular: sample.isReturningRegular ? 1 : 0,
              lag,
            });
            const blended = applyGbdtMinutesBlend(
              hzBundle,
              hf,
              { pStart: sample.fv.pStart, p60Plus: sample.fv.p60Plus, pPlay: sample.fv.pPlay },
              sample.position === 'GKP' ? 0.95 : 0.93,
              sample.availFactor,
            );
            recomputeFromMinutes(sample.fv, blended, rules);
          }
        }
      };

      if (minutesBeforeNorm) {
        runGbdtMinutesPass();
        for (const grp of normGroups.values()) normalizeClubStartProbs(grp, rules, h);
      } else {
        for (const grp of normGroups.values()) normalizeClubStartProbs(grp, rules, h);
        runGbdtMinutesPass();
      }

      const wRidge = ridgeWByH.get(h) ?? [];
      for (const { sample, priorDesc } of built) {
        let pred = predictFromModel(models[sample.position], sample.fv).expectedPoints;
        if (gbdtRes && fsIdx && h === 1 && (sample.isPlayable || (!disableReturningNorm && sample.isReturningRegular))) {
          const lag = extractLagFeatures(fsIdx, {
            playerId: sample.playerId, teamId: sample.match.teamId, opponentId: sample.match.opponentId,
            wasHome: sample.match.wasHome, cutoffEvent: k, targetKickoffTime: sample.match.kickoffTime,
          });
          const nFx = targetMatches.filter((x) => x.playerId === sample.playerId).length || 1;
          const rf = buildResidualFeatureArray({ wasHome: sample.match.wasHome, nFx, yPhysics: pred, fv: sample.fv, lag });
          pred = applyGbdtResidualAdjustment(gbdtRes, sample.position, pred, rf, sample.availFactor);
        }
        sample.pred = pred;
        const rPred = wRidge.length > 0 ? Math.max(0, dot(wRidge, sample.ridgeX)) : sample.last5;
        ridgePredsBySample.set(sample, rPred);

        if (shouldEvalK) {
          samplesByH.get(h)!.push(sample);
          if (h <= 5 && k + 4 <= maxGW) {
            const cur = perPlayerCum.get(sample.playerId) ?? { isPlayable: sample.isPlayable, isAllAvailable: sample.isAllAvailable, pred: 0, last5: 0, ridge: 0, actual: 0, count: 0 };
            cur.pred += sample.pred;
            cur.last5 += sample.last5;
            cur.ridge += rPred;
            cur.actual += sample.actual;
            cur.count++;
            perPlayerCum.set(sample.playerId, cur);
          }
        }

        // Accumulate Ridge training rows strictly tagged by targetGW (only usable once deadline > targetGW)
        if (sample.isPlayable) {
          ridgeTrainByH.get(h)!.push({ gw: targetGW, x: sample.ridgeX, y: sample.actual });
        }

        // Advance training accumulators (strictly tagged by targetGW so only targetGW < futureDeadline is visible)
        if (sample.isPlayable) {
          if (h === 1) {
            bonusAcc[sample.position].predSum += sample.fv.rawBonusExpected;
            bonusAcc[sample.position].actSum += Math.min(3, Math.max(0, sample.match.bonus));
          }
          const teamPlayedPrev = prevGwCompleted.length > 0 ? teamsPlayedPrev.has(sample.match.teamId) : true;
          const xLog = extractMinutesLogisticFeatures({
            historyDesc: priorDesc, cutoffEvent: k, position: sample.position, wasHome: sample.match.wasHome,
            restDays: sample.fv.restDays, multiSeasonPrior: priorsById.get(sample.playerId) ?? null,
            teamPlayedPrevGW: teamPlayedPrev,
            teammatesAheadPosMins: teammatesAheadMap.get(sample.playerId) ?? 0,
          });
          minLogRowsByBucket[horizonBucketOf(h)].push({
            targetGw: targetGW, x: xLog,
            started: sample.match.starts > 0 ? 1 : 0,
            played60: sample.match.minutes >= 60 ? 1 : 0,
            played: sample.match.minutes > 0 ? 1 : 0,
          });
        }
      }
    }

    if (shouldEvalK && k + 4 <= maxGW) {
      for (const v of perPlayerCum.values()) {
        if (v.count >= 4) cum15.push({ gw: k, isPlayable: v.isPlayable, isAllAvailable: v.isAllAvailable, pred: v.pred, last5: v.last5, ridge: v.ridge, actual: v.actual });
      }
    }
  }

  // Summarize metrics helper
  const summarizeGroup = (rows: HorizonEvalSample[]) => {
    const p = rows.map((r) => r.pred);
    const y = rows.map((r) => r.actual);
    const b5 = rows.map((r) => r.last5);
    const br = rows.map((r) => ridgePredsBySample.get(r) ?? r.last5);
    const byGw = new Map<number, { sqM: number[]; sqL5: number[]; sqR: number[] }>();
    for (let i = 0; i < rows.length; i++) {
      const g = rows[i].deadlineGW;
      const e = byGw.get(g) ?? { sqM: [], sqL5: [], sqR: [] };
      e.sqM.push((p[i] - y[i]) ** 2);
      e.sqL5.push((b5[i] - y[i]) ** 2);
      e.sqR.push((br[i] - y[i]) ** 2);
      byGw.set(g, e);
    }
    const gwList = Array.from(byGw.values());
    const ciVsLast5 = pairedGwBootstrapRmseDiff(gwList.map((g) => ({ sqErrA: g.sqM, sqErrB: g.sqL5 })));
    const ciVsRidge = pairedGwBootstrapRmseDiff(gwList.map((g) => ({ sqErrA: g.sqM, sqErrB: g.sqR })));
    const gwStats = Array.from(byGw.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([gw, g]) => ({ gw, n: g.sqM.length, sumSq: g.sqM.reduce((s, v) => s + v, 0), sqErrs: g.sqM.map((v) => Number(v.toFixed(4))) }));
    return {
      n: rows.length,
      rmse: r4(rmseOf(p, y)),
      rmseLast5: r4(rmseOf(b5, y)),
      rmseRidge: r4(rmseOf(br, y)),
      ciVsLast5,
      ciVsRidge,
      bias: r3(mean(p) - mean(y)),
      slope: calSlope(p, y),
      spearman: spearmanCorrelation(p, y),
      gwStats,
    };
  };

  const horizons: Record<string, Record<string, unknown>> = { Playable: {}, AllAvailable: {}, All: {} };
  for (const pop of ['Playable', 'AllAvailable', 'All'] as const) {
    for (let h = 1; h <= maxH; h++) {
      const sub = (samplesByH.get(h) ?? []).filter((r) =>
        pop === 'Playable' ? r.isPlayable : pop === 'AllAvailable' ? r.isAllAvailable : true,
      );
      horizons[pop][`h${h}`] = summarizeGroup(sub);
    }
    // Also report h1 summed per (deadlineGW, playerId) so DGW fixtures are combined into a single FPL gameweek score
    const h1PopRows = (samplesByH.get(1) ?? []).filter((r) =>
      pop === 'Playable' ? r.isPlayable : pop === 'AllAvailable' ? r.isAllAvailable : true,
    );
    const sumMap = new Map<string, { gw: number; pred: number; last5: number; ridge: number; actual: number }>();
    for (const r of h1PopRows) {
      const key = `${r.deadlineGW}:${r.playerId}`;
      const rp = ridgePredsBySample.get(r) ?? r.last5;
      const cur = sumMap.get(key);
      if (cur) {
        cur.pred += r.pred;
        cur.last5 += r.last5;
        cur.ridge += rp;
        cur.actual += r.actual;
      } else {
        sumMap.set(key, { gw: r.deadlineGW, pred: r.pred, last5: r.last5, ridge: rp, actual: r.actual });
      }
    }
    const sRows = Array.from(sumMap.values());
    const sByGw = new Map<number, { sqM: number[]; sqL5: number[]; sqR: number[] }>();
    for (const sr of sRows) {
      const g = sByGw.get(sr.gw) ?? { sqM: [], sqL5: [], sqR: [] };
      g.sqM.push((sr.pred - sr.actual) ** 2);
      g.sqL5.push((sr.last5 - sr.actual) ** 2);
      g.sqR.push((sr.ridge - sr.actual) ** 2);
      sByGw.set(sr.gw, g);
    }
    const sGwList = Array.from(sByGw.values());
    horizons[pop].h1_gw_sum = {
      n: sRows.length,
      rmse: r4(rmseOf(sRows.map((x) => x.pred), sRows.map((x) => x.actual))),
      rmseLast5: r4(rmseOf(sRows.map((x) => x.last5), sRows.map((x) => x.actual))),
      rmseRidge: r4(rmseOf(sRows.map((x) => x.ridge), sRows.map((x) => x.actual))),
      ciVsLast5: pairedGwBootstrapRmseDiff(sGwList.map((g) => ({ sqErrA: g.sqM, sqErrB: g.sqL5 }))),
      ciVsRidge: pairedGwBootstrapRmseDiff(sGwList.map((g) => ({ sqErrA: g.sqM, sqErrB: g.sqR }))),
      bias: r3(mean(sRows.map((x) => x.pred)) - mean(sRows.map((x) => x.actual))),
      slope: calSlope(sRows.map((x) => x.pred), sRows.map((x) => x.actual)),
      spearman: spearmanCorrelation(sRows.map((x) => x.pred), sRows.map((x) => x.actual)),
      gwStats: Array.from(sByGw.entries())
        .sort((a, b) => a[0] - b[0])
        .map(([gw, g]) => ({ gw, n: g.sqM.length, sumSq: g.sqM.reduce((s, v) => s + v, 0), sqErrs: g.sqM.map((v) => Number(v.toFixed(4))) })),
    };
    const cSub = cum15.filter((c) =>
      pop === 'Playable' ? c.isPlayable : pop === 'AllAvailable' ? c.isAllAvailable : true,
    );
    const cByGw = new Map<number, { sqM: number[]; sqR: number[] }>();
    for (const c of cSub) {
      const g = cByGw.get(c.gw) ?? { sqM: [], sqR: [] };
      g.sqM.push((c.pred - c.actual) ** 2);
      g.sqR.push((c.ridge - c.actual) ** 2);
      cByGw.set(c.gw, g);
    }
    horizons[pop].cum1_5 = {
      n: cSub.length,
      rmse: r4(rmseOf(cSub.map((c) => c.pred), cSub.map((c) => c.actual))),
      rmseLast5: r4(rmseOf(cSub.map((c) => c.last5), cSub.map((c) => c.actual))),
      rmseRidge: r4(rmseOf(cSub.map((c) => c.ridge), cSub.map((c) => c.actual))),
      ciVsRidge: pairedGwBootstrapRmseDiff(Array.from(cByGw.values()).map((g) => ({ sqErrA: g.sqM, sqErrB: g.sqR }))),
      bias: r3(mean(cSub.map((c) => c.pred)) - mean(cSub.map((c) => c.actual))),
      slope: calSlope(cSub.map((c) => c.pred), cSub.map((c) => c.actual)),
      gwStats: Array.from(cByGw.entries())
        .sort((a, b) => a[0] - b[0])
        .map(([gw, g]) => ({ gw, n: g.sqM.length, sumSq: g.sqM.reduce((s, v) => s + v, 0) })),
    };
  }

  // h=1 per-position accuracy, Oracle-Minutes, probability Brier, and analytic [p10, p90] coverage + CRPS
  const h1Playable = (samplesByH.get(1) ?? []).filter((r) => r.isPlayable);
  const h1All = samplesByH.get(1) ?? [];
  const byPosH1: Record<string, unknown> = {};
  const oracleByPos: Record<string, unknown> = {};
  const distByPos: Record<string, unknown> = {};

  const evalOracleAndDist = (rows: HorizonEvalSample[], key: string) => {
    const fullP = rows.map((r) => r.pred);
    const y = rows.map((r) => r.actual);
    const oP = rows.map((r) => oracleMinutesPred(r.fv, r.match.minutes));
    const fR = rmseOf(fullP, y);
    const oR = rmseOf(oP, y);
    oracleByPos[key] = { n: rows.length, fullRmse: r4(fR), oracleMinsRmse: r4(oR), minutesGap: r4(fR - oR) };

    let covHits = 0;
    let crpsSum = 0;
    for (const r of rows) {
      const dist = computeAnalyticPointDistribution(r.fv, rules);
      if (r.actual >= dist.p10 && r.actual <= dist.p90) covHits++;
      crpsSum += dist.crps(r.actual);
    }
    distByPos[key] = {
      n: rows.length,
      coverageP10P90: r3(rows.length > 0 ? covHits / rows.length : 0),
      meanCrps: r4(rows.length > 0 ? crpsSum / rows.length : 0),
    };
  };

  evalOracleAndDist(h1Playable, 'Playable_ALL');
  evalOracleAndDist(h1All, 'All_ALL');
  for (const pos of POS) {
    const sub = h1Playable.filter((r) => r.position === pos);
    byPosH1[pos] = summarizeGroup(sub);
    evalOracleAndDist(sub, pos);
  }

  // Probability Brier scores on h=1 Playable
  const brier = (rows: HorizonEvalSample[], pFn: (r: HorizonEvalSample) => number, yFn: (r: HorizonEvalSample) => number) => {
    if (rows.length === 0) return { n: 0, brier: 0, skill: 0 };
    const bs = mean(rows.map((r) => (pFn(r) - yFn(r)) ** 2));
    const br = mean(rows.map(yFn));
    const ref = br * (1 - br);
    return { n: rows.length, brier: r4(bs), baseRate: r3(br), skill: ref > 1e-6 ? r3(1 - bs / ref) : 0 };
  };
  const probMetrics = {
    pStart: brier(h1Playable, (r) => r.fv.pStart, (r) => (r.match.starts > 0 ? 1 : 0)),
    p60Plus: brier(h1Playable, (r) => r.fv.p60Plus, (r) => (r.match.minutes >= 60 ? 1 : 0)),
    pPlay: brier(h1Playable, (r) => r.fv.pPlay, (r) => (r.match.minutes > 0 ? 1 : 0)),
    cleanSheetDefGkp: brier(
      h1Playable.filter((r) => r.position === 'GKP' || r.position === 'DEF'),
      (r) => r.fv.cleanSheetProb,
      (r) => (r.match.minutes >= 60 && r.match.cleanSheets > 0 ? 1 : 0),
    ),
    defConDef: hasDefCon
      ? brier(
          h1Playable.filter((r) => r.position === 'DEF'),
          (r) => r.fv.defConProb,
          (r) => (r.match.defCon >= 10 ? 1 : 0),
        )
      : null,
  };

  // Optional 50-fixture Analytic vs MC parity audit
  let simParity: Record<string, { n: number; meanAna: number; meanSim: number; diff: number; mcSE: number }> | null = null;
  if (runSimParity && !isFast && lastScales && lastStrengths) {
    const diffs: Record<Position, { ana: number[]; sim: number[] }> = {
      GKP: { ana: [], sim: [] }, DEF: { ana: [], sim: [] }, MID: { ana: [], sim: [] }, FWD: { ana: [], sim: [] },
    };
    const activeByTeam = new Map<number, number[]>();
    for (const [pid, ms] of byPlayer.entries()) {
      const tid = ms[ms.length - 1].teamId;
      const arr = activeByTeam.get(tid) ?? [];
      arr.push(pid);
      activeByTeam.set(tid, arr);
    }
    const simFixtures = fixtures.filter((f) => f.event !== null && f.event >= 15 && f.event <= 20 && f.finished).slice(0, 50);
    const rho = estimateDixonColesRho(fixtures, 21, lastStrengths, true);
    const simModels = {} as Record<Position, PositionRidgeModel>;
    for (const pos of POS) {
      simModels[pos] = {
        position: pos, weights: [], intercept: 0, lambda: 0, decay: 0.95,
        trainRows: 0, effectiveSampleSize: 0, mode: 'v5_physics',
        defConDispersion: defConDispersions[pos],
        goalConversion: lastScales.goalConversion[pos],
        assistConversion: lastScales.assistConversion[pos],
        bonusScale: lastScales.bonusScale[pos],
      };
    }
    const strByGw = new Map<number, Map<number, TeamStrengths>>();
    for (const fx of simFixtures) {
      const gw = fx.event!;
      let str = strByGw.get(gw);
      if (!str) {
        str = computeTeamStrengthsPreDeadline(fixtures, gw, teamIds, 0.95, priorStrengths, allMatches.filter((m) => m.event < gw), 0.65, true);
        strByGw.set(gw, str);
      }
      const { lambdaHome, lambdaAway } = computeFixtureGoalLambdas(str.get(fx.teamH), str.get(fx.teamA));
      const buildTeam = (tid: number, oid: number, isHome: boolean): MatchSimPlayerInput[] => {
        const out: MatchSimPlayerInput[] = [];
        const normGrp: Array<{ position: Position; fv: FeatureVector }> = [];
        for (const pid of activeByTeam.get(tid) ?? []) {
          const hist = (byPlayer.get(pid) ?? []).filter((m) => m.event < gw);
          if (hist.length === 0) continue;
          const pos = hist[hist.length - 1].position;
          const fv = extractPlayerFixtureFeatures({
            playerId: pid, teamId: tid, position: pos, opponentId: oid, wasHome: isHome,
            cutoffEvent: gw, targetKickoffTime: fx.kickoffTime, priorMatches: hist,
            teamStrengths: str!, fixtures, window: windowArg, multiSeasonPrior: priorsById.get(pid) ?? null,
            defConDispersions, physicsScales: lastScales!, minutesModel: lastMinutesModel,
          });
          if (hist.some((m) => m.event >= gw - 4 && m.minutes > 0)) normGrp.push({ position: pos, fv });
          out.push({ playerId: pid, teamId: tid, position: pos, fv });
        }
        normalizeClubStartProbs(normGrp, rules);
        for (const inp of out) inp.analyticalExpectedPoints = scoreFixturePrediction(simModels[inp.position], inp.fv).expectedPoints;
        return out;
      };
      const hIn = buildTeam(fx.teamH, fx.teamA, true);
      const aIn = buildTeam(fx.teamA, fx.teamH, false);
      const draws = 2000;
      const sim = simulateMatchFixture10k({
        fixtureId: fx.id, homeTeamId: fx.teamH, awayTeamId: fx.teamA,
        homePlayers: hIn, awayPlayers: aIn, lambdaHome, lambdaAway,
        dixonColesRho: rho, draws, seed: 2026 + fx.id * 31,
      });
      for (const inp of [...hIn, ...aIn]) {
        if (inp.fv.pStart < 0.7) continue;
        const d = sim.players.get(inp.playerId);
        if (!d) continue;
        diffs[inp.position].ana.push(inp.analyticalExpectedPoints ?? 0);
        diffs[inp.position].sim.push(d.summary.mean);
      }
    }
    simParity = {};
    for (const pos of POS) {
      const ma = mean(diffs[pos].ana);
      const ms = mean(diffs[pos].sim);
      const n = Math.max(1, diffs[pos].ana.length);
      simParity[pos] = { n: diffs[pos].ana.length, meanAna: r3(ma), meanSim: r3(ms), diff: r3(ms - ma), mcSE: r4(3.0 / Math.sqrt(2000 * n)) };
    }
  }

  // Phase 1.1: Decision-aligned scoreboard — Top-30 per position, DGW/SGW, price tiers (lagged t-1), return tiers, captain & Top-11
  const h1ByGwPlayer = new Map<string, { gw: number; playerId: number; position: Position; pred: number; ridge: number; last5: number; actual: number; nFx: number; laggedValue: number }>();
  for (const r of h1Playable) {
    const key = `${r.deadlineGW}:${r.playerId}`;
    const existing = h1ByGwPlayer.get(key);
    const pHist = byPlayer.get(r.playerId) ?? [];
    let laggedVal = 0;
    for (let i = pHist.length - 1; i >= 0; i--) {
      if (pHist[i].event < r.deadlineGW && pHist[i].value && pHist[i].value! > 0) {
        laggedVal = pHist[i].value!;
        break;
      }
    }
    const rPred = ridgePredsBySample.get(r) ?? r.last5;
    if (existing) {
      existing.pred += r.pred;
      existing.ridge += rPred;
      existing.last5 += r.last5;
      existing.actual += r.actual;
      existing.nFx += 1;
    } else {
      h1ByGwPlayer.set(key, {
        gw: r.deadlineGW, playerId: r.playerId, position: r.position,
        pred: r.pred, ridge: rPred, last5: r.last5, actual: r.actual, nFx: 1, laggedValue: laggedVal,
      });
    }
  }
  const summedH1 = Array.from(h1ByGwPlayer.values());
  const byGwSummed = new Map<number, typeof summedH1>();
  for (const row of summedH1) {
    const arr = byGwSummed.get(row.gw) ?? [];
    arr.push(row);
    byGwSummed.set(row.gw, arr);
  }

  // Top-30 predicted players per position per GW (pooled & per position)
  const top30Rows: typeof summedH1 = [];
  const top30ByPos: Record<Position, typeof summedH1> = { GKP: [], DEF: [], MID: [], FWD: [] };
  const capPtsList: number[] = [];
  const oracleCapList: number[] = [];
  const top11PtsList: number[] = [];
  const oracleTop11List: number[] = [];

  for (const [_gw, rows] of Array.from(byGwSummed.entries()).sort((a, b) => a[0] - b[0])) {
    for (const pos of POS) {
      const top = rows.filter((x) => x.position === pos).sort((a, b) => b.pred - a.pred).slice(0, 30);
      for (const t of top) { top30Rows.push(t); top30ByPos[pos].push(t); }
    }
    const byPred = [...rows].sort((a, b) => b.pred - a.pred);
    const byAct = [...rows].sort((a, b) => b.actual - a.actual);
    if (byPred.length > 0) {
      capPtsList.push(byPred[0].actual);
      oracleCapList.push(byAct[0].actual);
      top11PtsList.push(byPred.slice(0, 11).reduce((s, x) => s + x.actual, 0));
      oracleTop11List.push(byAct.slice(0, 11).reduce((s, x) => s + x.actual, 0));
    }
  }

  const summarizeSummedSlice = (rows: typeof summedH1) => {
    if (rows.length === 0) return { n: 0, meanPred: 0, meanAct: 0, bias: 0, slope: 0, rmse: 0, spearman: 0, rmseRidge: 0, ciVsRidge: [0, 0] as [number, number] };
    const p = rows.map((x) => x.pred);
    const y = rows.map((x) => x.actual);
    const rg = rows.map((x) => x.ridge);
    const gMap = new Map<number, { sqM: number[]; sqR: number[] }>();
    for (const x of rows) {
      const g = gMap.get(x.gw) ?? { sqM: [], sqR: [] };
      g.sqM.push((x.pred - x.actual) ** 2);
      g.sqR.push((x.ridge - x.actual) ** 2);
      gMap.set(x.gw, g);
    }
    return {
      n: rows.length,
      meanPred: r3(mean(p)),
      meanAct: r3(mean(y)),
      bias: r3(mean(p) - mean(y)),
      slope: calSlope(p, y),
      rmse: r4(rmseOf(p, y)),
      rmseRidge: r4(rmseOf(rg, y)),
      spearman: r3(spearmanCorrelation(p, y)),
      ciVsRidge: pairedGwBootstrapRmseDiff(Array.from(gMap.values()).map((g) => ({ sqErrA: g.sqM, sqErrB: g.sqR }))),
    };
  };

  // Top-30 cum1_5 per GW (pooled top-120 across 4 positions = proxy for top-30/pos)
  const top30CumRows: Array<{ gw: number; pred: number; ridge: number; actual: number }> = [];
  const cumByGw = new Map<number, typeof cum15>();
  for (const c of cum15.filter((x) => x.isPlayable)) {
    const arr = cumByGw.get(c.gw) ?? [];
    arr.push(c);
    cumByGw.set(c.gw, arr);
  }
  for (const rows of cumByGw.values()) {
    const top = [...rows].sort((a, b) => b.pred - a.pred).slice(0, 120);
    for (const t of top) top30CumRows.push(t);
  }

  const scoreboard = {
    top30H1: summarizeSummedSlice(top30Rows),
    top30H1ByPos: Object.fromEntries(POS.map((pos) => [pos, summarizeSummedSlice(top30ByPos[pos])])),
    top30Cum15: {
      n: top30CumRows.length,
      rmse: r4(rmseOf(top30CumRows.map((x) => x.pred), top30CumRows.map((x) => x.actual))),
      rmseRidge: r4(rmseOf(top30CumRows.map((x) => x.ridge), top30CumRows.map((x) => x.actual))),
      spearman: r3(spearmanCorrelation(top30CumRows.map((x) => x.pred), top30CumRows.map((x) => x.actual))),
      bias: r3(mean(top30CumRows.map((x) => x.pred)) - mean(top30CumRows.map((x) => x.actual))),
    },
    fixtureType: {
      SGW: summarizeSummedSlice(summedH1.filter((x) => x.nFx === 1)),
      DGW: summarizeSummedSlice(summedH1.filter((x) => x.nFx >= 2)),
    },
    priceTiers: {
      under5: summarizeSummedSlice(summedH1.filter((x) => x.laggedValue > 0 && x.laggedValue < 5.0)),
      mid5to69: summarizeSummedSlice(summedH1.filter((x) => x.laggedValue >= 5.0 && x.laggedValue < 7.0)),
      semi7to99: summarizeSummedSlice(summedH1.filter((x) => x.laggedValue >= 7.0 && x.laggedValue < 10.0)),
      prem10plus: summarizeSummedSlice(summedH1.filter((x) => x.laggedValue >= 10.0)),
    },
    returnTiers: {
      zeros: summarizeSummedSlice(summedH1.filter((x) => x.actual <= 0)),
      blanks1to2: summarizeSummedSlice(summedH1.filter((x) => x.actual >= 1 && x.actual <= 2)),
      tickers3to5: summarizeSummedSlice(summedH1.filter((x) => x.actual >= 3 && x.actual <= 5)),
      haulers6plus: summarizeSummedSlice(summedH1.filter((x) => x.actual >= 6)),
    },
    decisions: {
      gws: capPtsList.length,
      captainPtsPerGw: r3(mean(capPtsList)),
      captainPtsSum: capPtsList.reduce((s, v) => s + v, 0),
      oracleCaptainPtsPerGw: r3(mean(oracleCapList)),
      top11PtsPerGw: r3(mean(top11PtsList)),
      top11PtsSum: top11PtsList.reduce((s, v) => s + v, 0),
      oracleTop11PtsPerGw: r3(mean(oracleTop11List)),
    },
  };

  const h1AllAvailable = h1All.filter((r) => r.isAllAvailable);
  const h1Returning = h1All.filter((r) => r.isReturningRegular && r.availFactor > 0);
  const returningSlice = {
    n: h1Returning.length,
    rmse: r4(rmseOf(h1Returning.map((r) => r.pred), h1Returning.map((r) => r.actual))),
    bias: r3(mean(h1Returning.map((r) => r.pred)) - mean(h1Returning.map((r) => r.actual))),
    pStartBrier: brier(h1Returning, (r) => r.fv.pStart, (r) => (r.match.starts > 0 ? 1 : 0)),
    pPlayBrier: brier(h1Returning, (r) => r.fv.pPlay, (r) => (r.match.minutes > 0 ? 1 : 0)),
    actualStartRate: r3(mean(h1Returning.map((r) => (r.match.starts > 0 ? 1 : 0)))),
    actualPlayRate: r3(mean(h1Returning.map((r) => (r.match.minutes > 0 ? 1 : 0)))),
  };
  const allAvailProbMetrics = {
    pStart: brier(h1AllAvailable, (r) => r.fv.pStart, (r) => (r.match.starts > 0 ? 1 : 0)),
    p60Plus: brier(h1AllAvailable, (r) => r.fv.p60Plus, (r) => (r.match.minutes >= 60 ? 1 : 0)),
    pPlay: brier(h1AllAvailable, (r) => r.fv.pPlay, (r) => (r.match.minutes > 0 ? 1 : 0)),
  };

  return {
    season: seasonLabel,
    reconstructionStatus: availArchive
      ? `pre-deadline fplcache (${useAvail48h ? 'T-48h' : 'near-deadline'}, ${availArchive.gwCount} GWs)`
      : 'no availability archive (flags off)',
    runtimeSec: r3((Date.now() - t0) / 1000),
    horizons,
    h1ByPositionPlayable: byPosH1,
    oracleMinutes: oracleByPos,
    h1Distributional: distByPos,
    probabilityMetrics: probMetrics,
    allAvailProbabilityMetrics: allAvailProbMetrics,
    returningSlice,
    scoreboard,
    simParityLikelyStarters: simParity,
  };
}

function buildMarkdown(report: any): string {
  const lines: string[] = [`# Eval Harness Report — \`${report.label}\` (${report.fast ? 'FAST' : 'FULL'})`, ''];
  for (const key of ['season202526', 'season202425']) {
    const s = report[key];
    if (!s) continue;
    lines.push(`## ${s.season} (${s.runtimeSec}s — ${s.reconstructionStatus})`, '');
    lines.push('### Multi-Horizon RMSE (`Playable` — `h1..h6` are per-fixture rows; `h1_gw_sum` sums DGW fixtures per player-GW)');
    lines.push('| Horizon | n | Model RMSE | Ridge RMSE | Last-5 RMSE | 95% CI vs Ridge | Bias | Slope |');
    lines.push('| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |');
    for (const h of ['h1', 'h1_gw_sum', 'h2', 'h3', 'h4', 'h5', 'h6', 'cum1_5']) {
      const r = s.horizons.Playable[h];
      if (!r) continue;
      lines.push(`| ${h} | ${r.n} | ${r.rmse} | ${r.rmseRidge} | ${r.rmseLast5} | [${r.ciVsRidge[0]}, ${r.ciVsRidge[1]}] | ${r.bias} | ${r.slope} |`);
    }
    lines.push('', '### Oracle-Minutes & h=1 Distributional (`Playable`)');
    lines.push('| Group | Full RMSE | Oracle-Mins RMSE | Minutes Gap | [p10,p90] Cov | Mean CRPS |');
    lines.push('| :--- | ---: | ---: | ---: | ---: | ---: |');
    for (const g of ['Playable_ALL', 'All_ALL', 'GKP', 'DEF', 'MID', 'FWD']) {
      const o = s.oracleMinutes[g];
      const d = s.h1Distributional[g];
      lines.push(`| ${g} | ${o.fullRmse} | ${o.oracleMinsRmse} | ${o.minutesGap} | ${(d.coverageP10P90 * 100).toFixed(1)}% | ${d.meanCrps} |`);
    }
    if (s.scoreboard) {
      const sb = s.scoreboard;
      lines.push('', '### Decision-Aligned Scoreboard (Top-30/pos, Slices, Decisions)');
      lines.push(`- **Top-30/pos h1:** RMSE \`${sb.top30H1.rmse}\` (Ridge \`${sb.top30H1.rmseRidge}\`, CI \`[${sb.top30H1.ciVsRidge[0]}, ${sb.top30H1.ciVsRidge[1]}]\`), Spearman \`${sb.top30H1.spearman}\`, Bias \`${sb.top30H1.bias}\`, Slope \`${sb.top30H1.slope}\``);
      lines.push(`- **Top-30/pos cum1_5:** RMSE \`${sb.top30Cum15.rmse}\` (Ridge \`${sb.top30Cum15.rmseRidge}\`), Spearman \`${sb.top30Cum15.spearman}\`, Bias \`${sb.top30Cum15.bias}\``);
      lines.push(`- **Captain:** \`${sb.decisions.captainPtsPerGw}\`/GW (sum \`${sb.decisions.captainPtsSum}\` across ${sb.decisions.gws} GWs vs Oracle \`${sb.decisions.oracleCaptainPtsPerGw}\`/GW)`);
      lines.push(`- **Top-11:** \`${sb.decisions.top11PtsPerGw}\`/GW (sum \`${sb.decisions.top11PtsSum}\` vs Oracle \`${sb.decisions.oracleTop11PtsPerGw}\`/GW)`);
      lines.push('', '| Slice | n | Mean Pred | Mean Act | Bias | Slope | RMSE | Spearman |');
      lines.push('| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
      for (const [name, sl] of [
        ['SGW (1 fx)', sb.fixtureType.SGW],
        ['DGW (2+ fx)', sb.fixtureType.DGW],
        ['Price < £5.0', sb.priceTiers.under5],
        ['Price £5.0–6.9', sb.priceTiers.mid5to69],
        ['Price £7.0–9.9', sb.priceTiers.semi7to99],
        ['Price >= £10.0', sb.priceTiers.prem10plus],
        ['Zeros (<=0)', sb.returnTiers.zeros],
        ['Blanks (1–2)', sb.returnTiers.blanks1to2],
        ['Tickers (3–5)', sb.returnTiers.tickers3to5],
        ['Haulers (6+)', sb.returnTiers.haulers6plus],
      ] as Array<[string, any]>) {
        lines.push(`| ${name} | ${sl.n} | ${sl.meanPred} | ${sl.meanAct} | ${sl.bias} | ${sl.slope} | ${sl.rmse} | ${sl.spearman} |`);
      }
      if (s.probabilityMetrics) {
        const pm = s.probabilityMetrics;
        lines.push('', `- **Brier (Playable):** pStart \`${pm.pStart.brier}\` (skill \`${pm.pStart.skill}\`), p60+ \`${pm.p60Plus.brier}\` (skill \`${pm.p60Plus.skill}\`), pPlay \`${pm.pPlay.brier}\` (skill \`${pm.pPlay.skill}\`), CS(GKP/DEF) \`${pm.cleanSheetDefGkp.brier}\` (skill \`${pm.cleanSheetDefGkp.skill}\`)`);
      }
      if (s.horizons?.AllAvailable?.h1) {
        const aa = s.horizons.AllAvailable.h1;
        const ap = s.allAvailProbabilityMetrics;
        lines.push(`- **AllAvailable h1:** n=\`${aa.n}\`, RMSE \`${aa.rmse}\`, Bias \`${aa.bias}\`, pStart Brier \`${ap.pStart.brier}\`, p60+ \`${ap.p60Plus.brier}\`, pPlay \`${ap.pPlay.brier}\``);
      }
      if (s.returningSlice && s.returningSlice.n > 0) {
        const rs = s.returningSlice;
        lines.push(`- **ReturningRegular (fit):** n=\`${rs.n}\`, RMSE \`${rs.rmse}\`, Bias \`${rs.bias}\`, pStart Brier \`${rs.pStartBrier.brier}\` (act \`${rs.actualStartRate}\`), pPlay Brier \`${rs.pPlayBrier.brier}\` (act \`${rs.actualPlayRate}\`)`);
      }
    }
    if (report.baselineDiff?.[key]) {
      const bd = report.baselineDiff[key];
      lines.push('', `### Paired Δ vs Baseline (\`${report.baselineLabel}\`)`);
      lines.push(`- Playable h1 RMSE Δ: \`${bd.h1Delta}\` ${bd.h1CI ? `(95% GW-CI \`[${bd.h1CI[0]}, ${bd.h1CI[1]}]\`)` : ''} | cum1_5 Δ: \`${bd.cum15Delta}\``);
      if (bd.horizonDeltas) {
        const parts = Object.entries(bd.horizonDeltas).map(
          ([hk, hv]: [string, any]) => `${hk}: \`${hv.delta}\` ${hv.ci ? `\`[${hv.ci[0]}, ${hv.ci[1]}]\`` : ''}`,
        );
        lines.push(`- Horizon RMSE Δ (Playable): ${parts.join(' | ')}`);
      }
      if (bd.allAvailH1Delta !== undefined) {
        lines.push(`- AllAvailable h1 RMSE Δ: \`${bd.allAvailH1Delta}\` ${bd.allAvailH1CI ? `(95% GW-CI \`[${bd.allAvailH1CI[0]}, ${bd.allAvailH1CI[1]}]\`)` : ''}`);
      }
      lines.push(`- Top-30 h1 RMSE Δ: \`${bd.top30Delta}\` | Spearman Δ: \`${bd.top30SpearmanDelta}\` | Captain/GW Δ: \`${bd.captainDelta}\``);
    }
    lines.push('');
  }
  return lines.join('\n');
}

async function main() {
  const report: any = { label, fast: isFast, window: windowArg };

  if (seasonsFilter.has('2526')) {
    const ds2526 = await getSeason202526WalkForwardDataset();
    if (!ds2526) throw new Error('2025/26 walk-forward dataset missing');
    const archive2526 = buildMultiSeasonBundleFromTexts([
      {
        season: '2024/25', seasonWeight: 1.0,
        gwText: readCache('vaastav-2425-gw.csv'), playersText: readCache('vaastav-2425-players.csv'),
        fixturesText: readCache('vaastav-2425-fixtures.csv'), teamsText: readCache('vaastav-2425-teams.csv'),
        computeTeamStrengths: true,
      },
      { season: '2023/24', seasonWeight: 0.55, gwText: readCache('vaastav-2324-gw.csv'), playersText: readCache('vaastav-2324-players.csv') },
    ]);
    const priorStr = new Map<number, TeamStrengths>();
    const teamsText = readCache('vaastav-2526-teams.csv');
    if (teamsText && archive2526.priorSeasonTeamStrengthsByCode) {
      const lines = teamsText.split(/\r?\n/);
      const h = lines[0].split(',');
      for (const line of lines.slice(1)) {
        if (!line) continue;
        const c = line.split(',');
        const s = archive2526.priorSeasonTeamStrengthsByCode.get(Number(c[h.indexOf('code')]));
        if (s) priorStr.set(Number(c[h.indexOf('id')]), s);
      }
    }
    report.season202526 = evaluateSeason({
      seasonLabel: '2025/26',
      allMatches: ds2526.allMatches, fixtures: ds2526.fixtures, teamIds: ds2526.teamIds, maxGW: ds2526.maxGW,
      priorsById: new Map(Array.from(archive2526.priorsByCode.entries())),
      defConDispersions: DEFAULT_DEFCON_DISPERSION,
      priorStrengths: priorStr,
      hasDefCon: true,
      runSimParity: true,
    });
  }

  if (seasonsFilter.has('2425')) {
    const ds2425 = loadCsvSeason('vaastav-2425-gw.csv', 'vaastav-2425-players.csv', 'vaastav-2425-fixtures.csv');
    if (ds2425) {
      const archive2425 = buildMultiSeasonBundleFromTexts([
        {
          season: '2023/24', seasonWeight: 1.0,
          gwText: readCache('vaastav-2324-gw.csv'), playersText: readCache('vaastav-2324-players.csv'),
          fixturesText: readCache('vaastav-2324-fixtures.csv'), teamsText: readCache('vaastav-2324-teams.csv'),
          computeTeamStrengths: true,
        },
      ]);
      const priorStr = new Map<number, TeamStrengths>();
      const teamsText = readCache('vaastav-2425-teams.csv');
      if (teamsText && archive2425.priorSeasonTeamStrengthsByCode) {
        const lines = teamsText.split(/\r?\n/);
        const h = lines[0].split(',');
        for (const line of lines.slice(1)) {
          if (!line) continue;
          const c = line.split(',');
          const s = archive2425.priorSeasonTeamStrengthsByCode.get(Number(c[h.indexOf('code')]));
          if (s) priorStr.set(Number(c[h.indexOf('id')]), s);
        }
      }
      report.season202425 = evaluateSeason({
        seasonLabel: '2024/25',
        allMatches: ds2425.allMatches, fixtures: ds2425.fixtures, teamIds: ds2425.teamIds, maxGW: ds2425.maxGW,
        priorsById: new Map(Array.from(archive2425.priorsByCode.entries())),
        defConDispersions: DEFAULT_DEFCON_DISPERSION,
        priorStrengths: priorStr,
        hasDefCon: false,
        runSimParity: false,
      });
    }
  }

  if (baselinePath && fs.existsSync(baselinePath)) {
    const base = JSON.parse(fs.readFileSync(baselinePath, 'utf8'));
    report.baselineLabel = base.label ?? baselinePath;
    report.baselineDiff = {};
    const pairedCi = (curStats: any[], baseStats: any[]): [number, number] | null => {
      if (!Array.isArray(curStats) || !Array.isArray(baseStats)) return null;
      const bMap = new Map(baseStats.map((g) => [g.gw, g]));
      const groups: Array<{ sqErrA: number[]; sqErrB: number[] }> = [];
      for (const cg of curStats) {
        const bg = bMap.get(cg.gw);
        if (!bg || !Array.isArray(cg.sqErrs) || !Array.isArray(bg.sqErrs) || cg.sqErrs.length !== bg.sqErrs.length) continue;
        groups.push({ sqErrA: cg.sqErrs, sqErrB: bg.sqErrs });
      }
      if (groups.length < 3) return null;
      return pairedGwBootstrapRmseDiff(groups);
    };
    for (const key of ['season202526', 'season202425']) {
      if (!report[key] || !base[key]) continue;
      const horizonDeltas: Record<string, { delta: number; ci: [number, number] | null }> = {};
      for (const hk of ['h2', 'h3', 'h4', 'h5', 'h6', 'cum1_5']) {
        const curH = report[key].horizons.Playable[hk];
        const baseH = base[key].horizons.Playable[hk];
        if (curH && baseH) {
          horizonDeltas[hk] = {
            delta: r4(curH.rmse - baseH.rmse),
            ci: pairedCi(curH.gwStats, baseH.gwStats),
          };
        }
      }
      report.baselineDiff[key] = {
        h1Delta: r4(report[key].horizons.Playable.h1.rmse - base[key].horizons.Playable.h1.rmse),
        h1CI: pairedCi(report[key].horizons.Playable.h1.gwStats, base[key].horizons.Playable.h1.gwStats),
        horizonDeltas,
        allAvailH1Delta:
          report[key].horizons.AllAvailable?.h1 && base[key].horizons.AllAvailable?.h1
            ? r4(report[key].horizons.AllAvailable.h1.rmse - base[key].horizons.AllAvailable.h1.rmse)
            : undefined,
        allAvailH1CI:
          report[key].horizons.AllAvailable?.h1 && base[key].horizons.AllAvailable?.h1
            ? pairedCi(report[key].horizons.AllAvailable.h1.gwStats, base[key].horizons.AllAvailable.h1.gwStats)
            : null,
        cum15Delta: r4(report[key].horizons.Playable.cum1_5.rmse - base[key].horizons.Playable.cum1_5.rmse),
        top30Delta: r4(report[key].scoreboard.top30H1.rmse - base[key].scoreboard.top30H1.rmse),
        top30SpearmanDelta: r3(report[key].scoreboard.top30H1.spearman - base[key].scoreboard.top30H1.spearman),
        captainDelta: r3(report[key].scoreboard.decisions.captainPtsPerGw - base[key].scoreboard.decisions.captainPtsPerGw),
      };
    }
  }

  const md = buildMarkdown(report);
  if (outPath) fs.writeFileSync(outPath, JSON.stringify(report, null, 2));
  if (mdPath) fs.writeFileSync(mdPath, md);
  console.log(md);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
