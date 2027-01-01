import type {
  BrierMetricDetail,
  CalibrationBandRow,
  CaptainCandidate,
  CaptainRecommendationBundle,
  ComponentBiasRow,
  GameweekAuditRow,
  PlayerPrediction,
  PointBreakdown,
  Position,
  PositionCalibrationRow,
  PositionModelFactors,
  SquadRecommendation,
  TimeWindow,
  UpcomingFixture,
} from '../src/types/fpl';
import { FPL_2026_27_RULES, type SeasonScoringRules } from './scoringConfig';
import type { MultiSeasonPlayerPrior } from './historyArchive';
import { computeExactAutoSubEV, computeFtOptionValue, solveMultiGwTransferPlans, type FplChipName } from './transferSolver';
export type { Position };

export interface HistoricalPlayerMatch {
  playerId: number;
  teamId: number;
  opponentId: number;
  position: Position;
  event: number;
  wasHome: boolean;
  minutes: number;
  starts: number;
  totalPoints: number;
  goalsScored: number;
  assists: number;
  cleanSheets: number;
  goalsConceded: number;
  saves: number;
  yellowCards: number;
  redCards: number;
  bonus: number;
  bps: number;
  creativity: number;
  threat: number;
  influence: number;
  defCon: number;
  xG: number;
  xA: number;
  xGC: number;
  ownGoals?: number;
  penaltiesSaved?: number;
  penaltiesMissed?: number;
  /** Player price in £m at match deadline (available in historical CSVs for Stage 5 replay). */
  value?: number;
  kickoffTime: string | null;
}

export interface FixtureRecord {
  id: number;
  event: number | null;
  teamH: number;
  teamA: number;
  teamHScore: number | null;
  teamAScore: number | null;
  teamHDifficulty: number;
  teamADifficulty: number;
  finished: boolean;
  finishedProvisional?: boolean;
  started: boolean;
  minutes?: number;
  kickoffTime: string | null;
}

export function isFixtureComplete(f: Pick<FixtureRecord, 'finished' | 'finishedProvisional'>): boolean {
  return Boolean(f.finished || f.finishedProvisional);
}

/**
 * Official post-Opta-lockdown fixture finality check used to gate training/calibration rows
 * so provisional BPS/bonus/DefCon never contaminate model fitting.
 */
export function isFixtureOfficial(f: Pick<FixtureRecord, 'finished'>): boolean {
  return Boolean(f.finished);
}

export interface TeamStrengths {
  attackHome: number;
  attackAway: number;
  defenceHome: number;
  defenceAway: number;
  leagueAvgGoals: number;
  homeAdv?: number;
  awayAdv?: number;
}

export interface FeatureVector {
  position: Position;
  pPlay: number;
  pStart: number;
  p60Plus: number;
  expectedMinutes: number;
  avgMinsWhenPlaying: number;
  avgMinsWhen60Plus: number;
  appExpected: number;
  xGExpected: number;
  xAExpected: number;
  xCSExpected: number;
  expectedGCPenalty: number;
  defConExpected: number;
  defConProb: number;
  savesExpected: number;
  savesOnlyExpected?: number;
  gkpPenSaveEv?: number;
  rawBonusExpected: number;
  bonusExpected: number;
  bonusSavesExpected: number;
  consistencyPct: number;
  cardsExpected: number; // strictly <= 0
  otherEv?: number; // strictly <= 0 (analytic own-goal + penalty-miss tail EV)
  componentSum: number;
  xGPer90: number;
  xAPer90: number;
  xGCPer90: number;
  expectedTeamGA: number;
  cleanSheetProb: number;
  defConPer90: number;
  bpsPer90: number;
  savesPer90: number;
  yellowPer90: number;
  redPer90: number;
  oppAttackFactor: number;
  attackMatchupMult: number;
  restDays: number;
  matchesLast14Days: number;
  hasMultiSeasonPrior: boolean;
  dcAlpha: number;
  oppDcMult?: number;
  goalMult?: number;
  assistMult: number;
  bonusMult: number;
  finishingMult?: number;
  /** Pre-deadline FPL availability factor in [0, 1] used to lock flagged players during club normalization. */
  liveAvailabilityFactor?: number;
}

export interface PhysicsScales {
  goalConversion: Record<Position, number>;
  assistConversion: Record<Position, number>;
  bonusScale: Record<Position, number>;
}

export interface PositionRidgeModel {
  position: Position;
  weights: number[];
  intercept: number;
  lambda: number;
  decay: number;
  trainRows: number;
  effectiveSampleSize: number;
  mode: 'v5_physics';
  defConDispersion: number;
  goalConversion?: number;
  assistConversion: number;
  bonusScale: number;
}

export const DEFAULT_DEFCON_DISPERSION: Record<Position, number> = {
  GKP: 0.01,
  DEF: 0.054,
  MID: 0.051,
  FWD: 0.05,
};

export const UNIT_SCALES: PhysicsScales = {
  goalConversion: { GKP: 1, DEF: 1, MID: 1, FWD: 1 },
  assistConversion: { GKP: 1, DEF: 1, MID: 1, FWD: 1 },
  bonusScale: { GKP: 1, DEF: 1, MID: 1, FWD: 1 },
};

export function windowConfig(window: TimeWindow): {
  lookback: number;
  decay: number;
  ridgeLambda: number;
  residualLambda: number;
  fitDecay: number;
} {
  switch (window) {
    case 'recent_3':
      return { lookback: 3, decay: 0.72, ridgeLambda: 22, residualLambda: 140, fitDecay: 0.9 };
    case 'recent_5':
      return { lookback: 5, decay: 0.82, ridgeLambda: 18, residualLambda: 120, fitDecay: 0.92 };
    case 'recent_8':
      return { lookback: 8, decay: 0.88, ridgeLambda: 16, residualLambda: 110, fitDecay: 0.94 };
    case 'season_ewma':
      return { lookback: 38, decay: 0.9, ridgeLambda: 14, residualLambda: 100, fitDecay: 0.95 };
  }
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const DEFAULT_DIXON_COLES_RHO = -0.065;

export function poissonCleanSheetProb(expectedGoalsAgainst: number): number {
  const clamped = Math.max(0.15, Math.min(4.2, expectedGoalsAgainst));
  return Math.exp(-clamped);
}

/**
 * Dixon-Coles low-score correlation adjustment tau(x, y; lambdaH, lambdaA, rho)
 * for scorelines (0,0), (1,0), (0,1), (1,1). Preserves marginal Poisson means while
 * increasing 0-0 / 1-1 draw mass and reducing 1-0 / 0-1 mass when rho < 0.
 */
export function dixonColesTau(x: number, y: number, lambdaH: number, lambdaA: number, rho: number): number {
  if (x === 0 && y === 0) return Math.max(0.05, 1 - lambdaH * lambdaA * rho);
  if (x === 1 && y === 0) return Math.max(0.05, 1 + lambdaA * rho);
  if (x === 0 && y === 1) return Math.max(0.05, 1 + lambdaH * rho);
  if (x === 1 && y === 1) return Math.max(0.05, 1 - rho);
  return 1;
}

/**
 * Strictly pre-deadline regularized MLE for Dixon-Coles rho on completed matches (event < cutoffEvent).
 * Regularized with Gaussian prior N(-0.06, 0.035^2) and clamped to [-0.12, 0.02].
 */
export function estimateDixonColesRho(
  fixtures: FixtureRecord[],
  cutoffEvent: number,
  teamStrengths: Map<number, TeamStrengths>,
  officialOnly = false,
): number {
  const useOfficial = officialOnly && fixtures.some((f) => isFixtureOfficial(f));
  const completed = fixtures.filter(
    (f) =>
      (useOfficial ? isFixtureOfficial(f) : isFixtureComplete(f)) &&
      f.event !== null &&
      f.event < cutoffEvent &&
      f.teamHScore !== null &&
      f.teamAScore !== null,
  );
  if (completed.length < 30) return DEFAULT_DIXON_COLES_RHO;

  const lowScoreCells: Array<{ x: number; y: number; lh: number; la: number }> = [];
  for (const f of completed) {
    const x = f.teamHScore ?? 0;
    const y = f.teamAScore ?? 0;
    if (x <= 1 && y <= 1) {
      const { lambdaHome, lambdaAway } = computeFixtureGoalLambdas(teamStrengths.get(f.teamH), teamStrengths.get(f.teamA));
      lowScoreCells.push({ x, y, lh: lambdaHome, la: lambdaAway });
    }
  }
  if (lowScoreCells.length < 10) return DEFAULT_DIXON_COLES_RHO;

  let bestRho = DEFAULT_DIXON_COLES_RHO;
  let bestObj = -Infinity;
  const priorMean = -0.06;
  const priorInvVar = 1 / (0.035 * 0.035);

  for (let rho = -0.12; rho <= 0.0201; rho += 0.005) {
    let ll = -0.5 * priorInvVar * (rho - priorMean) ** 2;
    for (const c of lowScoreCells) {
      ll += Math.log(dixonColesTau(c.x, c.y, c.lh, c.la, rho));
    }
    if (ll > bestObj) {
      bestObj = ll;
      bestRho = rho;
    }
  }
  return round3(clamp(bestRho, -0.12, 0.02));
}

/**
 * Precomputes exact normalized bivariate Dixon-Coles CDF table over [0..maxG] x [0..maxG]
 * for fast O(log n) scoreline sampling inside 10k match simulation.
 */
export function buildDixonColesCdf(lambdaH: number, lambdaA: number, rho: number, maxG = 12): Float64Array {
  const dim = maxG + 1;
  const cdf = new Float64Array(dim * dim);
  const pH = new Float64Array(dim);
  const pA = new Float64Array(dim);
  pH[0] = Math.exp(-lambdaH);
  pA[0] = Math.exp(-lambdaA);
  for (let k = 1; k <= maxG; k++) {
    pH[k] = (pH[k - 1] * lambdaH) / k;
    pA[k] = (pA[k - 1] * lambdaA) / k;
  }
  // Keep rho inside strict feasibility bounds so tau >= 0.05 on all 4 low-score cells
  const maxAbsRho = 0.9 / Math.max(1, lambdaH * lambdaA, lambdaH, lambdaA);
  const safeRho = clamp(rho, -Math.min(0.14, maxAbsRho), Math.min(0.05, maxAbsRho));

  let total = 0;
  for (let x = 0; x <= maxG; x++) {
    for (let y = 0; y <= maxG; y++) {
      const p = pH[x] * pA[y] * dixonColesTau(x, y, lambdaH, lambdaA, safeRho);
      total += p;
      cdf[x * dim + y] = total;
    }
  }
  if (total > 0) {
    for (let i = 0; i < cdf.length; i++) cdf[i] /= total;
    cdf[cdf.length - 1] = 1;
  }
  return cdf;
}

export function sampleDixonColesScoreline(cdf: Float64Array, maxG: number, rand: () => number): [number, number] {
  const u = rand();
  let lo = 0;
  let hi = cdf.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (cdf[mid] < u) lo = mid + 1;
    else hi = mid;
  }
  const dim = maxG + 1;
  return [Math.floor(lo / dim), lo % dim];
}

/**
 * Single shared clean sheet probability function used identically by live xCSExpected
 * and backtest clean-sheet Brier evaluation.
 */
export function computeCleanSheetProb(fv: Pick<FeatureVector, 'p60Plus' | 'expectedTeamGA'>): number {
  return fv.p60Plus * poissonCleanSheetProb(fv.expectedTeamGA);
}

/**
 * Exact discrete expectation E[floor(X / step)] for X ~ Poisson(mu).
 * Eliminates Jensen's inequality bias for Goals Conceded (-E[floor(G/2)]) and GKP Saves (E[floor(S/3)]).
 */
export function poissonFloorDiv(mu: number, step: number, maxK = 18): number {
  if (mu <= 1e-6 || step <= 0) return 0;
  const m = Math.min(12, mu);
  let expVal = 0;
  let logP = -m;
  for (let k = 0; k <= maxK; k++) {
    if (k > 0) logP += Math.log(m / k);
    const fl = Math.floor(k / step);
    if (fl > 0) expVal += Math.exp(logP) * fl;
  }
  return expVal;
}

export function negBinTailProb(mu: number, threshold: number, overdispersionAlpha = 0.12): number {
  if (mu <= 0.05 || threshold >= 100) return 0;
  if (threshold <= 0) return 1;
  const r = overdispersionAlpha > 1e-4 ? 1 / overdispersionAlpha : 1e6;
  const p = r / (r + mu);
  const q = 1 - p;
  let cdf = 0;
  let logPmf = r * Math.log(p);
  for (let k = 0; k < threshold; k++) {
    cdf += Math.exp(logPmf);
    if (cdf >= 1) return 0;
    logPmf += Math.log((k + r) / (k + 1)) + Math.log(q);
  }
  return Math.max(0, Math.min(1, 1 - cdf));
}

function samplePoisson(lambda: number, rand: () => number): number {
  if (lambda <= 0) return 0;
  if (lambda < 30) {
    const L = Math.exp(-lambda);
    let k = 0;
    let p = 1;
    do {
      k++;
      p *= rand();
    } while (p > L);
    return k - 1;
  }
  // Normal approximation for very large lambda (rarely used in FPL)
  const u1 = Math.max(1e-9, rand());
  const u2 = rand();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return Math.max(0, Math.round(lambda + Math.sqrt(lambda) * z));
}

function sampleGamma(shape: number, scale: number, rand: () => number): number {
  // Marsaglia-Tsang for shape >= 1 (alpha <= 0.65 => r = 1/alpha >= 1.54!)
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (let iter = 0; iter < 12; iter++) {
    const u1 = Math.max(1e-9, rand());
    const u2 = rand();
    const x = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    const v = Math.pow(1 + c * x, 3);
    if (v <= 0) continue;
    const u = rand();
    if (u < 1 - 0.0331 * Math.pow(x, 4)) return d * v * scale;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v * scale;
  }
  return shape * scale;
}

function sampleNegBin(mu: number, alpha: number, rand: () => number): number {
  if (mu <= 0.01) return 0;
  if (alpha < 0.015) return samplePoisson(mu, rand);
  const r = Math.max(1.2, 1 / alpha);
  const lam = sampleGamma(r, mu / r, rand);
  return samplePoisson(lam, rand);
}

export interface SimulationOutcome {
  mean: number;
  p10: number;
  p90: number;
  pBlank2OrLess: number;
  pHaul10Plus: number;
}

export interface MatchSimPlayerInput {
  playerId: number;
  teamId: number;
  position: Position;
  fv: FeatureVector;
  analyticalExpectedPoints?: number;
  penaltiesOrder?: number | null;
}

export interface PlayerDrawDistribution {
  playerId: number;
  ptsDraws: Int16Array;
  minsDraws: Uint8Array;
  goalsDraws: Uint8Array;
  assistsDraws: Uint8Array;
  ownGoalsDraws: Uint8Array;
  cleanSheetDraws: Uint8Array;
  bonusDraws: Uint8Array;
  summary: SimulationOutcome;
}

export interface MatchFixtureSimulation {
  fixtureId: number;
  homeTeamId: number;
  awayTeamId: number;
  draws: number;
  homeScoreDraws: Uint8Array;
  awayScoreDraws: Uint8Array;
  players: Map<number, PlayerDrawDistribution>;
}

/**
 * Official FPL Bonus Points allocation by BPS score with exact tie-breaking rules:
 * - Tie for 1st (>=3): all tied get 3 pts; no 2 or 1 awarded.
 * - Tie for 1st (2): both get 3 pts; next highest group gets 1 pt.
 * - Single 1st, tie for 2nd (>=2): 1st gets 3 pts, all tied for 2nd get 2 pts; no 1 awarded.
 * - Single 1st, single 2nd, tie for 3rd (>=1): 3, 2, 1 (all tied for 3rd get 1 pt).
 */
export function allocateFplBonusByBps(
  rows: Array<{ id: number; bps: number; minutes: number }>,
): Map<number, number> {
  const out = new Map<number, number>();
  for (const r of rows) out.set(r.id, 0);
  const eligible = rows
    .filter((r) => r.minutes > 0 && r.bps > 0)
    .sort((a, b) => b.bps - a.bps);
  if (eligible.length === 0) return out;

  const groups: Array<Array<{ id: number; bps: number }>> = [];
  for (const r of eligible) {
    const last = groups[groups.length - 1];
    if (last && last[0].bps === r.bps) last.push(r);
    else groups.push([r]);
  }

  const g0 = groups[0];
  for (const p of g0) out.set(p.id, 3);
  if (g0.length >= 3) return out;

  const g1 = groups[1];
  if (!g1) return out;
  if (g0.length === 2) {
    for (const p of g1) out.set(p.id, 1);
    return out;
  }

  // g0.length === 1
  for (const p of g1) out.set(p.id, 2);
  if (g1.length >= 2) return out;

  const g2 = groups[2];
  if (g2) {
    for (const p of g2) out.set(p.id, 1);
  }
  return out;
}

function summarizeDraws(ptsDraws: ArrayLike<number>): SimulationOutcome {
  const n = ptsDraws.length;
  if (n === 0) return { mean: 0, p10: 0, p90: 0, pBlank2OrLess: 1, pHaul10Plus: 0 };
  let sum = 0;
  let blank = 0;
  let haul = 0;
  const sorted = new Int16Array(n);
  for (let i = 0; i < n; i++) {
    const v = ptsDraws[i];
    sorted[i] = v;
    sum += v;
    if (v <= 2) blank++;
    if (v >= 10) haul++;
  }
  sorted.sort();
  const p10 = sorted[Math.min(n - 1, Math.floor(n * 0.1))];
  const p90 = sorted[Math.min(n - 1, Math.floor(n * 0.9))];
  return {
    mean: round2(clamp(sum / n, 0, 25)),
    p10: round1(p10),
    p90: round1(Math.max(p10, p90)),
    pBlank2OrLess: round3(blank / n),
    pHaul10Plus: round3(haul / n),
  };
}

/**
 * Sums DGW draws draw-by-draw across fixtures for the same player (no adding percentiles, no multiplying blank probs).
 */
export function aggregatePlayerDraws(fixtures: PlayerDrawDistribution[]): SimulationOutcome {
  if (fixtures.length === 0) {
    return { mean: 0, p10: 0, p90: 0, pBlank2OrLess: 1, pHaul10Plus: 0 };
  }
  if (fixtures.length === 1) {
    return fixtures[0].summary;
  }
  const n = fixtures[0].ptsDraws.length;
  const combined = new Int16Array(n);
  for (let f = 0; f < fixtures.length; f++) {
    const arr = fixtures[f].ptsDraws;
    const len = Math.min(n, arr.length);
    for (let d = 0; d < len; d++) combined[d] += arr[d];
  }
  return summarizeDraws(combined);
}

function sampleStandardNormal(rand: () => number): number {
  const u1 = Math.max(1e-9, rand());
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

interface SimPlayerState {
  idx: number;
  input: MatchSimPlayerInput;
  condGoal90: number;
  condAssist90: number;
  condSaves90: number;
  condDc90: number;
  baseOpenPlayBps90: number;
  pEarlySub: number;
  pFull90: number;
  startWeight: number;
  pCameoCond: number;
  posOrd: number; // 0=GKP, 1=DEF, 2=MID, 3=FWD
}

/**
 * Shared fixture-driven GKP saves/90 expectation used identically in analytical scoring
 * and Monte Carlo simulation. Saves carry a strong positive intercept (~1.45 + 1.0 * lambda),
 * and fixture lambda holds ~2x the predictive rank signal of noisy player savesPer90.
 */
export function computeExpectedGkpSaves90(savesPer90: number, expectedTeamGA: number): number {
  const fixtureSaves = 1.45 + 1.0 * expectedTeamGA;
  return clamp(fixtureSaves * 0.65 + savesPer90 * 0.35, 1.0, 5.4);
}

interface CpsLineupPlan {
  k: number;
  m: number;
  weights: Float64Array;
  suffixDp: Float64Array; // flattened (m + 1) x (k + 1)
  sumPosStart: [number, number, number, number];
}

/**
 * Exact Conditional Poisson Sampling (CPS) planner for outfield starters.
 * Solves positive weights w_i so exact inclusion probabilities under fixed-size K=10 sampling
 * match target pStart_i (padding virtual slots whenever sum(pStart) < 10).
 */
function buildCpsLineupPlan(outfield: SimPlayerState[], kTarget = 10): CpsLineupPlan {
  const outN = outfield.length;
  const sumPosStart: [number, number, number, number] = [0, 0, 0, 0];
  let sumReal = 0;
  for (let i = 0; i < outN; i++) {
    const ps = clamp(outfield[i].input.fv.pStart, 0.002, 0.985);
    sumReal += ps;
    sumPosStart[outfield[i].posOrd] += ps;
  }

  let vCount = 0;
  const targets: number[] = [];
  if (sumReal < kTarget - 0.005) {
    for (let i = 0; i < outN; i++) targets.push(clamp(outfield[i].input.fv.pStart, 0.002, 0.985));
    vCount = Math.max(1, Math.ceil(kTarget - sumReal));
    const vP = clamp((kTarget - sumReal) / vCount, 0.002, 0.985);
    for (let v = 0; v < vCount; v++) targets.push(vP);
  } else {
    const scale = kTarget / Math.max(1e-6, sumReal);
    for (let i = 0; i < outN; i++) {
      targets.push(clamp(outfield[i].input.fv.pStart * scale, 0.002, 0.99));
    }
    // Re-normalize any clamped entries so sum(targets) == kTarget
    for (let pass = 0; pass < 4; pass++) {
      const s = targets.reduce((acc, v) => acc + v, 0);
      if (Math.abs(s - kTarget) < 1e-4) break;
      const adj = kTarget / s;
      for (let i = 0; i < targets.length; i++) targets[i] = clamp(targets[i] * adj, 0.002, 0.992);
    }
  }

  const m = targets.length;
  const k = Math.min(kTarget, m);
  const w = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    const t = clamp(targets[i], 0.002, 0.992);
    w[i] = t / (1 - t);
  }

  const stride = k + 1;
  const pref = new Float64Array((m + 1) * stride);
  const suff = new Float64Array((m + 1) * stride);

  const fillDps = () => {
    // Scale w so mean(w) == 1 (prevents float64 overflow/underflow in elementary symmetric polynomials)
    let wMean = 0;
    for (let i = 0; i < m; i++) wMean += w[i];
    wMean = Math.max(1e-12, wMean / Math.max(1, m));
    for (let i = 0; i < m; i++) w[i] /= wMean;

    pref.fill(0);
    suff.fill(0);
    pref[0] = 1;
    for (let i = 0; i < m; i++) {
      const wi = w[i];
      const base = i * stride;
      const next = (i + 1) * stride;
      pref[next] = 1;
      const lim = Math.min(i + 1, k);
      for (let c = 1; c <= lim; c++) {
        pref[next + c] = pref[base + c] + wi * pref[base + c - 1];
      }
    }
    suff[m * stride] = 1;
    for (let i = m - 1; i >= 0; i--) {
      const wi = w[i];
      const cur = i * stride;
      const nxt = (i + 1) * stride;
      suff[cur] = 1;
      const lim = Math.min(m - i, k);
      for (let c = 1; c <= lim; c++) {
        suff[cur + c] = suff[nxt + c] + wi * suff[nxt + c - 1];
      }
    }
  };

  if (k > 0 && k < m) {
    for (let iter = 0; iter < 14; iter++) {
      fillDps();
      const totalEk = suff[k];
      if (totalEk <= 1e-300) break;
      let maxErr = 0;
      for (let i = 0; i < m; i++) {
        let eMinus = 0;
        const pOff = i * stride;
        const sOff = (i + 1) * stride;
        for (let a = 0; a < k; a++) {
          eMinus += pref[pOff + a] * suff[sOff + (k - 1 - a)];
        }
        const pi = (w[i] * eMinus) / totalEk;
        const ti = targets[i];
        maxErr = Math.max(maxErr, Math.abs(pi - ti));
        if (pi > 1e-9) {
          w[i] *= Math.pow(ti / pi, 0.85);
        }
      }
      if (maxErr < 5e-4) break;
    }
  }
  fillDps();

  return { k, m, weights: w, suffixDp: suff, sumPosStart };
}

function prepareSimTeam(players: MatchSimPlayerInput[], rules: SeasonScoringRules = FPL_2026_27_RULES): {
  all: SimPlayerState[];
  gkps: SimPlayerState[];
  outfield: SimPlayerState[];
  virtualStarterCount: number;
  totalAssist90: number;
  totalGoal90: number;
  penTakerOrder: SimPlayerState[];
  cpsPlan: CpsLineupPlan;
} {
  const all: SimPlayerState[] = [];
  const gkps: SimPlayerState[] = [];
  const outfield: SimPlayerState[] = [];
  let sumOutStart = 0;
  let totalAssist90 = 0;
  let totalGoal90 = 0;

  for (let i = 0; i < players.length; i++) {
    const inp = players[i];
    const fv = inp.fv;
    const pos = inp.position;
    const posOrd = pos === 'GKP' ? 0 : pos === 'DEF' ? 1 : pos === 'MID' ? 2 : 3;
    const condGoal90 = Math.max(0, fv.xGPer90 * fv.attackMatchupMult * (fv.finishingMult ?? 1) * (fv.goalMult ?? 1));
    const condAssist90 = Math.max(0, fv.xAPer90 * fv.attackMatchupMult * fv.assistMult);
    const condSaves90 = pos === 'GKP' ? computeExpectedGkpSaves90(fv.savesPer90, fv.expectedTeamGA) : 0;
    const condDc90 = pos === 'GKP' ? 0 : Math.max(0, fv.defConPer90 * (fv.oppDcMult ?? clamp(fv.oppAttackFactor, 0.82, 1.25)));

    // Estimate expected event BPS per 90 so base open-play BPS doesn't double-count goals/assists/CS/saves/cards
    const pPlay = clamp(fv.pPlay, 0, 0.99);
    const pStart = clamp(fv.pStart, 0, pPlay);
    const p60 = clamp(fv.p60Plus, 0, pStart);
    const cond60 = pPlay > 0.05 ? p60 / pPlay : 0.75;
    const bw = rules.bpsWeights;
    const goalBps = bw.goal[pos];
    const csExpProb = cond60 * Math.exp(-clamp(fv.expectedTeamGA, 0.15, 4.2));
    const expectedEventBps90 =
      bw.playUnder60 +
      (bw.play60Plus - bw.playUnder60) * cond60 +
      condGoal90 * goalBps +
      condAssist90 * bw.assist +
      (pos === 'GKP' || pos === 'DEF' ? csExpProb * bw.cleanSheetGkpDef + fv.expectedTeamGA * bw.goalConcededGkpDef : 0) +
      (pos === 'GKP' ? condSaves90 * bw.save : 0) +
      fv.yellowPer90 * bw.yellowCard +
      fv.redPer90 * bw.redCard;
    const baseOpenPlayBps90 = clamp(fv.bpsPer90 - expectedEventBps90, 1.0, 22);
    const pEarlySub = pStart > 0.02 ? clamp((pStart - p60) / pStart, 0.01, 0.42) : 0.15;
    // Calibrated so E[mins | started & 60+] = 74.5 + 15.5 * pFull90 === fv.avgMinsWhen60Plus
    const pFull90 = clamp((fv.avgMinsWhen60Plus - 74.5) / 15.5, 0.05, 0.98);
    const startClamped = clamp(pStart, 0.002, 0.97);
    const startWeight = startClamped / (1 - startClamped);
    const pCameoCond = pPlay > pStart ? clamp((pPlay - pStart) / Math.max(0.05, 1 - pStart), 0, 0.85) : 0;

    if (pos !== 'GKP' && pPlay > 0.001) {
      sumOutStart += pStart;
    }
    const minsFracExp = clamp(fv.expectedMinutes / 90, 0, 1);
    totalGoal90 += minsFracExp * condGoal90;
    totalAssist90 += minsFracExp * condAssist90;

    const st: SimPlayerState = {
      idx: i,
      input: inp,
      condGoal90,
      condAssist90,
      condSaves90,
      condDc90,
      baseOpenPlayBps90,
      pEarlySub,
      pFull90,
      startWeight,
      pCameoCond,
      posOrd,
    };
    all.push(st);
    if (pPlay > 0.001) {
      if (pos === 'GKP') gkps.push(st);
      else outfield.push(st);
    }
  }

  const virtualStarterCount = Math.max(0, Math.round(10 - sumOutStart));
  const cpsPlan = buildCpsLineupPlan(outfield, 10);
  const penTakerOrder = [...outfield].sort((a, b) => {
    const pa = a.input.penaltiesOrder === 1 ? 1 : a.input.penaltiesOrder === 2 ? 0.5 : 0;
    const pb = b.input.penaltiesOrder === 1 ? 1 : b.input.penaltiesOrder === 2 ? 0.5 : 0;
    return pb - pa || b.condGoal90 - a.condGoal90;
  });

  return { all, gkps, outfield, virtualStarterCount, totalAssist90, totalGoal90, penTakerOrder, cpsPlan };
}

/**
 * Stage 1: Unified match-level 10,000-draw simulation per fixture.
 * Jointly draws legal whole-team lineups/subs/minutes, a single match scoreline,
 * pitch-time goals/assists/own-goals/non-scored penalties, shared clean sheets & goals conceded,
 * match-correlated saves/cards/Def-Con, and rank-based BPS bonus with official FPL tie rules.
 */
export function simulateMatchFixture10k(params: {
  fixtureId: number;
  homeTeamId: number;
  awayTeamId: number;
  homePlayers: MatchSimPlayerInput[];
  awayPlayers: MatchSimPlayerInput[];
  lambdaHome: number;
  lambdaAway: number;
  draws?: number;
  seed?: number;
  rules?: SeasonScoringRules;
  dixonColesRho?: number;
}): MatchFixtureSimulation {
  const {
    fixtureId,
    homeTeamId,
    awayTeamId,
    homePlayers,
    awayPlayers,
    lambdaHome,
    lambdaAway,
    draws = 10_000,
    seed = 20261227 + fixtureId * 97,
    rules = FPL_2026_27_RULES,
    dixonColesRho = DEFAULT_DIXON_COLES_RHO,
  } = params;

  const rand = mulberry32(seed);
  const homePool = prepareSimTeam(homePlayers, rules);
  const awayPool = prepareSimTeam(awayPlayers, rules);
  const teams = [homePool, awayPool];
  const lambdas = [clamp(lambdaHome, 0.2, 4.5), clamp(lambdaAway, 0.2, 4.5)];
  const dcMaxG = 12;
  const dcScoreCdf = buildDixonColesCdf(lambdas[0], lambdas[1], dixonColesRho, dcMaxG);

  // Pre-allocate draw output buffers per player
  const makeBufs = (n: number) =>
    Array.from({ length: n }, () => ({
      pts: new Int16Array(draws),
      mins: new Uint8Array(draws),
      goals: new Uint8Array(draws),
      assists: new Uint8Array(draws),
      ownGoals: new Uint8Array(draws),
      cleanSheet: new Uint8Array(draws),
      bonus: new Uint8Array(draws),
    }));
  const teamBufs = [makeBufs(homePlayers.length), makeBufs(awayPlayers.length)];
  const homeScoreDraws = new Uint8Array(draws);
  const awayScoreDraws = new Uint8Array(draws);

  // Reusable per-draw scratch state (avoids GC inside 10k loop)
  const makeScratch = (n: number) => ({
    subIn: new Int16Array(n),
    subOut: new Int16Array(n),
    actEnd: new Int16Array(n),
    mins: new Int16Array(n),
    goals: new Int16Array(n),
    assists: new Int16Array(n),
    og: new Int16Array(n),
    penSaved: new Int16Array(n),
    penMissed: new Int16Array(n),
    yc: new Int16Array(n),
    rc: new Int16Array(n),
    gc: new Int16Array(n),
    keptCS: new Int16Array(n),
    saves: new Int16Array(n),
    dcPts: new Int16Array(n),
    bps: new Int16Array(n),
    bonus: new Int16Array(n),
    started: new Uint8Array(n),
    keys: new Float64Array(n),
  });
  const scratch = [makeScratch(homePlayers.length), makeScratch(awayPlayers.length)];
  const goalMinutes = [new Int16Array(16), new Int16Array(16)];

  // Pre-compute assist ratio per non-OG goal per team so E[sim assists] matches team sum(E[analytic assists])
  const pAssistTeam = [
    clamp(homePool.totalAssist90 / Math.max(0.25, lambdas[0] * 0.972), 0.35, 0.95),
    clamp(awayPool.totalAssist90 / Math.max(0.25, lambdas[1] * 0.972), 0.35, 0.95),
  ];

  const maxTeamLen = Math.max(homePlayers.length, awayPlayers.length);
  const rankBuf = new Int32Array(maxTeamLen + 12);
  const keyBuf = new Float64Array(maxTeamLen + 12);
  const starterBuf = new Int32Array(12);
  const benchBuf = new Int32Array(maxTeamLen + 4);
  const earlySubBuf = new Int32Array(12);
  const lateSubBuf = new Int32Array(12);
  const subPickedBuf = new Int32Array(8);

  // Helper to draw whole-team legal lineup & minutes into scratch[t]
  const drawTeamLineup = (t: number) => {
    const pool = teams[t];
    const sc = scratch[t];
    sc.subIn.fill(-1);
    sc.subOut.fill(0);
    sc.actEnd.fill(0);
    sc.mins.fill(0);
    sc.goals.fill(0);
    sc.assists.fill(0);
    sc.og.fill(0);
    sc.penSaved.fill(0);
    sc.penMissed.fill(0);
    sc.yc.fill(0);
    sc.rc.fill(0);
    sc.gc.fill(0);
    sc.keptCS.fill(0);
    sc.saves.fill(0);
    sc.dcPts.fill(0);
    sc.bps.fill(0);
    sc.bonus.fill(0);
    sc.started.fill(0);

    // 1) GKP: pick 1 starter proportionally to pStart (pad virtual if sum < 1)
    if (pool.gkps.length > 0) {
      let sumGk = 0;
      for (let gi = 0; gi < pool.gkps.length; gi++) sumGk += pool.gkps[gi].input.fv.pStart;
      const denom = Math.max(1, sumGk);
      let u = rand() * denom;
      let starterGk: SimPlayerState | null = null;
      for (let gi = 0; gi < pool.gkps.length; gi++) {
        u -= pool.gkps[gi].input.fv.pStart;
        if (u <= 0) {
          starterGk = pool.gkps[gi];
          break;
        }
      }
      if (starterGk) {
        const idx = starterGk.idx;
        sc.started[idx] = 1;
        sc.subIn[idx] = 0;
        sc.subOut[idx] = 90;
        sc.actEnd[idx] = 90;
        sc.mins[idx] = 90;
        if (pool.gkps.length > 1 && rand() < 0.008) {
          const backup = pool.gkps[0].idx !== idx ? pool.gkps[0] : pool.gkps[1];
          if (backup) {
            const subM = 45 + Math.floor(rand() * 35);
            sc.subOut[idx] = subM;
            sc.actEnd[idx] = subM;
            sc.mins[idx] = subM;
            sc.subIn[backup.idx] = subM;
            sc.subOut[backup.idx] = 90;
            sc.actEnd[backup.idx] = 90;
            sc.mins[backup.idx] = 90 - subM;
          }
        }
      }
    }

    // 2) Outfield: exact Conditional Poisson Sampling (O(M) linear scan, exact marginal pStart)
    const outList = pool.outfield;
    const outN = outList.length;
    if (outN === 0) return;

    const plan = pool.cpsPlan;
    const stride = plan.k + 1;
    let rem = plan.k;
    let starterCnt = 0;
    let benchCnt = 0;
    let cDef = 0, cMid = 0, cFwd = 0;
    for (let i = 0; i < plan.m; i++) {
      let picked = false;
      if (rem > 0) {
        if (plan.m - i <= rem) {
          picked = true;
        } else {
          const denom = plan.suffixDp[i * stride + rem];
          const num = plan.weights[i] * plan.suffixDp[(i + 1) * stride + (rem - 1)];
          if (denom > 1e-300 && rand() < num / denom) picked = true;
        }
      }
      if (picked) {
        rem--;
        if (i < outN) {
          starterBuf[starterCnt++] = i;
          const po = outList[i].posOrd;
          if (po === 1) cDef++;
          else if (po === 2) cMid++;
          else if (po === 3) cFwd++;
        }
      } else if (i < outN) {
        benchBuf[benchCnt++] = i;
      }
    }

    // Enforce legal outfield positional minimums (3 DEF, 2 MID, 1 FWD) ONLY when club's positional
    // pStart sum supports the requirement (prevents forcing a single doubtful FWD to ~95% starts).
    const ensureMinPos = (reqPos: number, reqCnt: number, getCur: () => number, adj: (p: number, d: number) => void) => {
      while (getCur() < reqCnt) {
        let bSlot = -1;
        for (let b = 0; b < benchCnt; b++) {
          if (outList[benchBuf[b]].posOrd === reqPos) { bSlot = b; break; }
        }
        if (bSlot < 0) break;
        let dropSlot = -1;
        for (let s = starterCnt - 1; s >= 0; s--) {
          const po = outList[starterBuf[s]].posOrd;
          const curP = po === 1 ? cDef : po === 2 ? cMid : cFwd;
          const minP = po === 1 ? 3 : po === 2 ? 2 : 1;
          if (curP > minP) { dropSlot = s; break; }
        }
        if (dropSlot < 0) break;
        const promoted = benchBuf[bSlot];
        const demoted = starterBuf[dropSlot];
        starterBuf[dropSlot] = promoted;
        benchBuf[bSlot] = demoted;
        adj(reqPos, 1);
        adj(outList[demoted].posOrd, -1);
      }
    };
    const adjCounts = (p: number, d: number) => {
      if (p === 1) cDef += d;
      else if (p === 2) cMid += d;
      else if (p === 3) cFwd += d;
    };
    if (cDef < 3 && plan.sumPosStart[1] >= 3.15) ensureMinPos(1, 3, () => cDef, adjCounts);
    if (cMid < 2 && plan.sumPosStart[2] >= 2.15) ensureMinPos(2, 2, () => cMid, adjCounts);
    if (cFwd < 1 && plan.sumPosStart[3] >= 1.15) ensureMinPos(3, 1, () => cFwd, adjCounts);

    let earlyCnt = 0;
    let lateCnt = 0;
    for (let s = 0; s < starterCnt; s++) {
      const st = outList[starterBuf[s]];
      const i = st.idx;
      sc.started[i] = 1;
      sc.subIn[i] = 0;
      if (rand() < st.pEarlySub) {
        const m = 46 + Math.floor(rand() * 14);
        sc.subOut[i] = m;
        sc.actEnd[i] = m;
        sc.mins[i] = m;
        earlySubBuf[earlyCnt++] = i;
      } else if (rand() < st.pFull90) {
        sc.subOut[i] = 90;
        sc.actEnd[i] = 90;
        sc.mins[i] = 90;
      } else {
        const m = 61 + Math.floor(rand() * 28);
        sc.subOut[i] = m;
        sc.actEnd[i] = m;
        sc.mins[i] = m;
        lateSubBuf[lateCnt++] = i;
      }
    }

    // Up to 5 substitutions paired cleanly with starters leaving < 90' (preferring same-position swaps)
    let subCnt = 0;
    for (let b = 0; b < benchCnt && subCnt < 5; b++) {
      const st = outList[benchBuf[b]];
      if (st.pCameoCond > 0.002 && rand() < st.pCameoCond) subPickedBuf[subCnt++] = st.idx;
    }
    const usedEarly = new Uint8Array(earlyCnt);
    const usedLate = new Uint8Array(lateCnt);
    for (let k = 0; k < subCnt; k++) {
      const subIdx = subPickedBuf[k];
      const subPos = pool.all[subIdx]?.posOrd ?? 2;
      let subInMin = -1;

      // 1) Prefer unused early-subbed starter of same position, then any unused early-subbed starter
      let pickE = -1;
      for (let e = 0; e < earlyCnt; e++) {
        if (!usedEarly[e] && pool.all[earlySubBuf[e]]?.posOrd === subPos) { pickE = e; break; }
      }
      if (pickE < 0) {
        for (let e = 0; e < earlyCnt; e++) { if (!usedEarly[e]) { pickE = e; break; } }
      }
      if (pickE >= 0) {
        usedEarly[pickE] = 1;
        subInMin = sc.subOut[earlySubBuf[pickE]];
      } else {
        // 2) Prefer unused late-subbed starter of same position, then any unused late-subbed starter
        let pickL = -1;
        for (let l = 0; l < lateCnt; l++) {
          if (!usedLate[l] && pool.all[lateSubBuf[l]]?.posOrd === subPos) { pickL = l; break; }
        }
        if (pickL < 0) {
          for (let l = 0; l < lateCnt; l++) { if (!usedLate[l]) { pickL = l; break; } }
        }
        if (pickL >= 0) {
          usedLate[pickL] = 1;
          subInMin = sc.subOut[lateSubBuf[pickL]];
        } else {
          // 3) Trim a full-90 starter (prefer same position)
          let pickFull = -1;
          for (let s = 0; s < starterCnt; s++) {
            const st = outList[starterBuf[s]];
            if (sc.subOut[st.idx] === 90 && st.posOrd === subPos) { pickFull = st.idx; break; }
          }
          if (pickFull < 0) {
            for (let s = 0; s < starterCnt; s++) {
              const stIdx = outList[starterBuf[s]].idx;
              if (sc.subOut[stIdx] === 90) { pickFull = stIdx; break; }
            }
          }
          if (pickFull >= 0) {
            subInMin = 68 + Math.floor(rand() * 20);
            sc.subOut[pickFull] = subInMin;
            sc.actEnd[pickFull] = subInMin;
            sc.mins[pickFull] = subInMin;
          }
        }
      }
      if (subInMin < 0) break;
      sc.subIn[subIdx] = subInMin;
      sc.subOut[subIdx] = 90;
      sc.actEnd[subIdx] = 90;
      sc.mins[subIdx] = 90 - subInMin;
    }
  };

  const participantOrder = new Int32Array(homePlayers.length + awayPlayers.length);

  for (let d = 0; d < draws; d++) {
    drawTeamLineup(0);
    drawTeamLineup(1);

    // 2) Sample cards first so red-card dismissals restrict on-pitch attacking/defending after t_red
    for (let t = 0; t < 2; t++) {
      const pool = teams[t];
      const sc = scratch[t];
      for (const st of pool.all) {
        const i = st.idx;
        const m = sc.mins[i];
        if (m <= 0) continue;
        const frac = m / 90;
        const fv = st.input.fv;
        if (rand() < Math.min(0.95, fv.yellowPer90 * frac)) sc.yc[i] = 1;
        if (rand() < Math.min(0.25, fv.redPer90 * frac)) {
          sc.rc[i] = 1;
          const tRed = sc.subIn[i] + Math.max(5, Math.floor((0.15 + rand() * 0.85) * m));
          const cappedRed = Math.min(sc.subOut[i], tRed);
          sc.actEnd[i] = cappedRed;
          sc.mins[i] = cappedRed - sc.subIn[i];
          // Official FPL rule: dismissed player stays liable for team goals conceded until match end
          sc.subOut[i] = 90;
        }
      }
    }

    // 3) Draw single Dixon-Coles correlated match scoreline & allocate every goal to on-pitch scorer or opponent own goal
    const [goalsH, goalsA] = sampleDixonColesScoreline(dcScoreCdf, dcMaxG, rand);
    homeScoreDraws[d] = goalsH;
    awayScoreDraws[d] = goalsA;
    const matchGoals = [goalsH, goalsA];

    for (let atkTeam = 0; atkTeam < 2; atkTeam++) {
      const defTeam = 1 - atkTeam;
      const gCnt = matchGoals[atkTeam];
      const atkPool = teams[atkTeam];
      const defPool = teams[defTeam];
      const atkSc = scratch[atkTeam];
      const defSc = scratch[defTeam];
      const gMins = goalMinutes[atkTeam];

      for (let g = 0; g < gCnt; g++) {
        const tG = 1 + Math.floor(rand() * 90);
        gMins[g] = tG;

        // Check if opponent own goal (~2.8% of team goals)
        let assignedOG = false;
        if (defPool.all.length > 0 && rand() < 0.028) {
          let wSum = 0;
          for (const st of defPool.all) {
            const i = st.idx;
            if (defSc.mins[i] > 0 && defSc.subIn[i] < tG && tG <= defSc.actEnd[i]) {
              wSum += st.posOrd === 1 ? 4.0 : st.posOrd === 0 ? 1.5 : st.posOrd === 2 ? 1.5 : 0.3;
            }
          }
          if (wSum > 0) {
            let u = rand() * wSum;
            for (const st of defPool.all) {
              const i = st.idx;
              if (defSc.mins[i] > 0 && defSc.subIn[i] < tG && tG <= defSc.actEnd[i]) {
                u -= st.posOrd === 1 ? 4.0 : st.posOrd === 0 ? 1.5 : st.posOrd === 2 ? 1.5 : 0.3;
                if (u <= 0) {
                  defSc.og[i]++;
                  assignedOG = true;
                  break;
                }
              }
            }
          }
        }
        if (assignedOG) continue;

        // Allocate goal to an outfield attacking player on the pitch at tG weighted by xGPer90 (GKP = 0)
        let gWSum = 0;
        for (const st of atkPool.all) {
          const i = st.idx;
          if (st.posOrd > 0 && atkSc.mins[i] > 0 && atkSc.subIn[i] < tG && tG <= atkSc.actEnd[i]) {
            gWSum += Math.max(0.006, st.condGoal90);
          }
        }
        let scorerIdx = -1;
        if (gWSum > 0) {
          let u = rand() * gWSum;
          for (const st of atkPool.all) {
            const i = st.idx;
            if (st.posOrd > 0 && atkSc.mins[i] > 0 && atkSc.subIn[i] < tG && tG <= atkSc.actEnd[i]) {
              u -= Math.max(0.006, st.condGoal90);
              if (u <= 0) {
                scorerIdx = i;
                atkSc.goals[i]++;
                break;
              }
            }
          }
        }
        if (scorerIdx < 0) {
          const fallback = atkPool.all.find((st) => st.posOrd > 0 && atkSc.mins[st.idx] > 0);
          if (fallback) {
            scorerIdx = fallback.idx;
            atkSc.goals[scorerIdx]++;
          }
        }

        // Allocate assist to a DISTINCT teammate on pitch at tG
        if (scorerIdx >= 0 && rand() < pAssistTeam[atkTeam]) {
          let aWSum = 0;
          for (const st of atkPool.all) {
            const i = st.idx;
            if (i !== scorerIdx && atkSc.mins[i] > 0 && atkSc.subIn[i] < tG && tG <= atkSc.actEnd[i]) {
              aWSum += Math.max(0.008, st.condAssist90);
            }
          }
          if (aWSum > 0) {
            let u = rand() * aWSum;
            for (const st of atkPool.all) {
              const i = st.idx;
              if (i !== scorerIdx && atkSc.mins[i] > 0 && atkSc.subIn[i] < tG && tG <= atkSc.actEnd[i]) {
                u -= Math.max(0.008, st.condAssist90);
                if (u <= 0) {
                  atkSc.assists[i]++;
                  break;
                }
              }
            }
          }
        }
      }

      // Rare non-scored penalty event (missed/saved ~0.022/team/match, never double-counting scored pens!)
      if (rand() < 0.022) {
        const taker = atkPool.penTakerOrder.find((st) => atkSc.mins[st.idx] > 0);
        if (taker) {
          atkSc.penMissed[taker.idx]++;
          if (rand() < 0.72) {
            const defGk = defPool.gkps.find((g) => defSc.mins[g.idx] > 0);
            if (defGk) defSc.penSaved[defGk.idx]++;
          }
        }
      }
    }

    // 4) Compute Goals Conceded & Clean Sheets from shared goalMinutes, plus GKP Saves, Def-Con, and BPS
    let pCount = 0;
    for (let t = 0; t < 2; t++) {
      const oppTeam = 1 - t;
      const pool = teams[t];
      const sc = scratch[t];
      const oppGoals = matchGoals[oppTeam];
      const oppGMins = goalMinutes[oppTeam];
      const oppLambda = lambdas[oppTeam];
      const matchIntensity = 0.72 + 0.28 * (oppGoals / Math.max(0.5, oppLambda));
      const dcIntensity = 0.88 + 0.12 * (oppGoals / Math.max(0.5, oppLambda));

      for (const st of pool.all) {
        const i = st.idx;
        const m = sc.mins[i];
        if (m <= 0) continue;

        let gc = 0;
        for (let g = 0; g < oppGoals; g++) {
          const tG = oppGMins[g];
          if (sc.subIn[i] < tG && tG <= sc.subOut[i]) gc++;
        }
        sc.gc[i] = gc;
        const keptCS = m >= 60 && gc === 0 ? 1 : 0;
        sc.keptCS[i] = keptCS;

        const frac = m / 90;
        let saves = 0;
        if (st.posOrd === 0) {
          saves = samplePoisson(st.condSaves90 * frac * matchIntensity, rand);
          sc.saves[i] = saves;
        } else {
          const dc = sampleNegBin(st.condDc90 * frac * dcIntensity, st.input.fv.dcAlpha, rand);
          const dcThresh = rules.defConThreshold[st.input.position];
          if (dc >= dcThresh) sc.dcPts[i] = rules.defConPoints;
        }

        // Official FPL BPS calculation sourced from centralized scoringConfig.ts rules
        const bw = rules.bpsWeights;
        const goalBps = bw.goal[st.input.position];
        const openBpsSd = st.posOrd === 0 ? 4.5 : st.posOrd === 1 ? 6.2 : st.posOrd === 2 ? 6.8 : 6.5;
        const openBps = Math.round(st.baseOpenPlayBps90 * frac + sampleStandardNormal(rand) * openBpsSd * Math.sqrt(frac));
        const evBps =
          (m >= 60 ? bw.play60Plus : bw.playUnder60) +
          sc.goals[i] * goalBps +
          sc.assists[i] * bw.assist +
          (keptCS && st.posOrd <= 1 ? bw.cleanSheetGkpDef : 0) +
          saves * bw.save +
          sc.penSaved[i] * (bw.penaltySave + bw.bigChanceSave) +
          sc.penMissed[i] * bw.penaltyMiss +
          sc.og[i] * bw.ownGoal +
          sc.yc[i] * bw.yellowCard +
          sc.rc[i] * bw.redCard +
          (st.posOrd <= 1 ? gc * bw.goalConcededGkpDef : 0);
        sc.bps[i] = Math.max(1, openBps + evBps);
        participantOrder[pCount++] = (t << 12) | i;
      }
    }

    // 5) Rank participating players in-place via fast insertion sort and award official tie-broken bonus (3, 2, 1)
    if (pCount > 0) {
      for (let i = 1; i < pCount; i++) {
        const packed = participantOrder[i];
        const bVal = scratch[packed >>> 12].bps[packed & 0xfff];
        let j = i - 1;
        while (j >= 0) {
          const pj = participantOrder[j];
          if (scratch[pj >>> 12].bps[pj & 0xfff] >= bVal) break;
          participantOrder[j + 1] = pj;
          j--;
        }
        participantOrder[j + 1] = packed;
      }
      const getBps = (packed: number) => scratch[packed >>> 12].bps[packed & 0xfff];
      const setBonus = (packed: number, bVal: number) => {
        scratch[packed >>> 12].bonus[packed & 0xfff] = bVal;
      };
      const firstBps = getBps(participantOrder[0]);
      if (firstBps > 0) {
        let g0End = 1;
        while (g0End < pCount && getBps(participantOrder[g0End]) === firstBps) g0End++;
        for (let k = 0; k < g0End; k++) setBonus(participantOrder[k], 3);
        if (g0End < 3 && g0End < pCount) {
          const secondBps = getBps(participantOrder[g0End]);
          if (secondBps > 0) {
            let g1End = g0End + 1;
            while (g1End < pCount && getBps(participantOrder[g1End]) === secondBps) g1End++;
            const val2 = g0End === 2 ? 1 : 2;
            for (let k = g0End; k < g1End; k++) setBonus(participantOrder[k], val2);
            if (g0End === 1 && g1End - g0End === 1 && g1End < pCount) {
              const thirdBps = getBps(participantOrder[g1End]);
              if (thirdBps > 0) {
                let g2End = g1End + 1;
                while (g2End < pCount && getBps(participantOrder[g2End]) === thirdBps) g2End++;
                for (let k = g1End; k < g2End; k++) setBonus(participantOrder[k], 1);
              }
            }
          }
        }
      }
    }

    // 6) Finalize exact FPL points per player for draw d
    for (let t = 0; t < 2; t++) {
      const pool = teams[t];
      const sc = scratch[t];
      const bufs = teamBufs[t];
      for (const st of pool.all) {
        const i = st.idx;
        const m = sc.mins[i];
        if (m <= 0) continue;
        const pos = st.input.position;
        let pts = m >= 60 ? rules.appearance60Plus : rules.appearanceUnder60;
        pts += sc.goals[i] * rules.goalPoints[pos];
        pts += sc.assists[i] * rules.assistPoints;
        if (sc.keptCS[i]) pts += rules.cleanSheetPoints[pos];
        if (pos === 'GKP') pts += Math.floor(sc.saves[i] / rules.savesPerPoint);
        pts += sc.penSaved[i] * rules.penaltySavePoints;
        const gcStep = rules.goalsConcededPerPenalty[pos];
        if (gcStep > 0 && sc.gc[i] >= gcStep) pts -= Math.floor(sc.gc[i] / gcStep);
        pts += sc.penMissed[i] * rules.penaltyMissPoints;
        pts += sc.og[i] * rules.ownGoalPoints;
        pts += sc.yc[i] * rules.yellowCardPoints;
        pts += sc.rc[i] * rules.redCardPoints;
        pts += sc.bonus[i];
        pts += sc.dcPts[i];

        bufs[i].pts[d] = pts;
        bufs[i].mins[d] = m;
        bufs[i].goals[d] = sc.goals[i];
        bufs[i].assists[d] = sc.assists[i];
        bufs[i].ownGoals[d] = sc.og[i];
        bufs[i].cleanSheet[d] = sc.keptCS[i];
        bufs[i].bonus[d] = sc.bonus[i];
      }
    }
  }

  const playersMap = new Map<number, PlayerDrawDistribution>();
  const recordTeam = (list: MatchSimPlayerInput[], t: number) => {
    for (let i = 0; i < list.length; i++) {
      const b = teamBufs[t][i];
      playersMap.set(list[i].playerId, {
        playerId: list[i].playerId,
        ptsDraws: b.pts,
        minsDraws: b.mins,
        goalsDraws: b.goals,
        assistsDraws: b.assists,
        ownGoalsDraws: b.ownGoals,
        cleanSheetDraws: b.cleanSheet,
        bonusDraws: b.bonus,
        summary: summarizeDraws(b.pts),
      });
    }
  };
  recordTeam(homePlayers, 0);
  recordTeam(awayPlayers, 1);

  return {
    fixtureId,
    homeTeamId,
    awayTeamId,
    draws,
    homeScoreDraws,
    awayScoreDraws,
    players: playersMap,
  };
}

export interface PrecomputedTeamMatchXG {
  teamEventXG: Map<string, number>;
  teamEventXGC: Map<string, number>;
}

export function buildTeamMatchXGIndex(
  _fixtures: FixtureRecord[],
  allMatches: HistoricalPlayerMatch[],
): PrecomputedTeamMatchXG {
  const teamEventXG = new Map<string, number>();
  const teamEventXGC = new Map<string, number>();
  for (const m of allMatches) {
    // Fixture-specific key keeps Double Gameweek matches distinct instead of dropping DGW data
    const k = `${m.event}:${m.teamId}:${m.opponentId}:${m.wasHome ? 1 : 0}`;
    teamEventXG.set(k, (teamEventXG.get(k) ?? 0) + m.xG);
    const curXGC = teamEventXGC.get(k) ?? 0;
    if (m.xGC > curXGC) teamEventXGC.set(k, m.xGC);
  }
  return { teamEventXG, teamEventXGC };
}

export function computeTeamStrengthsPreDeadline(
  fixtures: FixtureRecord[],
  cutoffEvent: number,
  teamIds: number[],
  decay = 0.92,
  priorSeasonStrengths?: Map<number, TeamStrengths>,
  allMatchesOrIndex?: HistoricalPlayerMatch[] | PrecomputedTeamMatchXG,
  xgWeight = 0.65,
  officialOnly = false,
  pooledHaSplit = true,
): Map<number, TeamStrengths> {
  const useOfficial = officialOnly && fixtures.some((f) => isFixtureOfficial(f));
  const completed = fixtures.filter(
    (f) =>
      (useOfficial ? isFixtureOfficial(f) : isFixtureComplete(f)) &&
      f.event !== null &&
      f.event < cutoffEvent &&
      f.teamHScore !== null &&
      f.teamAScore !== null,
  );

  const xgIndex: PrecomputedTeamMatchXG | null =
    xgWeight > 0 && allMatchesOrIndex
      ? Array.isArray(allMatchesOrIndex)
        ? buildTeamMatchXGIndex(
            completed,
            allMatchesOrIndex.filter((m) => m.event < cutoffEvent),
          )
        : allMatchesOrIndex
      : null;

  let wTotal = 0;
  let wGoalsH = 0;
  let wGoalsA = 0;
  let wEffAtkH = 0;
  let wEffAtkA = 0;
  let wEffDefH = 0;
  let wEffDefA = 0;

  interface MatchObs {
    h: number;
    a: number;
    w: number;
    effHAtk: number;
    effAAtk: number;
    effHDef: number;
    effADef: number;
  }
  const obs: MatchObs[] = [];

  for (const f of completed) {
    const age = Math.max(0, cutoffEvent - 1 - (f.event ?? 0));
    const w = Math.pow(decay, age);
    const gh = f.teamHScore ?? 0;
    const ga = f.teamAScore ?? 0;
    const hXG = xgIndex?.teamEventXG.get(`${f.event}:${f.teamH}:${f.teamA}:1`);
    const aXG = xgIndex?.teamEventXG.get(`${f.event}:${f.teamA}:${f.teamH}:0`);
    const hXGC = xgIndex?.teamEventXGC.get(`${f.event}:${f.teamH}:${f.teamA}:1`);
    const aXGC = xgIndex?.teamEventXGC.get(`${f.event}:${f.teamA}:${f.teamH}:0`);

    // Blend actual goals with strictly pre-deadline team xG/xGC to suppress single-match finishing noise
    const effHAtk = hXG !== undefined ? (1 - xgWeight) * gh + xgWeight * hXG : gh;
    const effAAtk = aXG !== undefined ? (1 - xgWeight) * ga + xgWeight * aXG : ga;
    const effHDef = hXGC !== undefined ? (1 - xgWeight) * ga + xgWeight * hXGC : effAAtk;
    const effADef = aXGC !== undefined ? (1 - xgWeight) * gh + xgWeight * aXGC : effHAtk;

    wTotal += w;
    wGoalsH += w * gh;
    wGoalsA += w * ga;
    wEffAtkH += w * effHAtk;
    wEffAtkA += w * effAAtk;
    wEffDefH += w * effHDef;
    wEffDefA += w * effADef;
    obs.push({ h: f.teamH, a: f.teamA, w, effHAtk, effAAtk, effHDef, effADef });
  }

  // Regularized iterative Poisson MAP ratings (opponent-adjusted attack & defence + empirical home advantage)
  const muH = (wGoalsH + 14 * 1.52) / (wTotal + 14);
  const muA = (wGoalsA + 14 * 1.24) / (wTotal + 14);
  const muAvg = (muH + muA) / 2;
  const homeAdv = clamp(muH / Math.max(0.5, muAvg), 1.0, 1.18);
  const awayAdv = clamp(muA / Math.max(0.5, muAvg), 0.82, 1.0);
  const refAtkH = wTotal > 0 ? Math.max(0.4, wEffAtkH / wTotal) : 1.52;
  const refAtkA = wTotal > 0 ? Math.max(0.4, wEffAtkA / wTotal) : 1.24;
  const refDefH = wTotal > 0 ? Math.max(0.4, wEffDefH / wTotal) : 1.24;
  const refDefA = wTotal > 0 ? Math.max(0.4, wEffDefA / wTotal) : 1.52;
  const sAtkH = muH / refAtkH;
  const sAtkA = muA / refAtkA;
  const sDefH = muA / refDefH;
  const sDefA = muH / refDefA;

  const hasPriorMap = Boolean(priorSeasonStrengths && priorSeasonStrengths.size > 0);
  const priorK = 6.5;
  const pAtk = new Map<number, number>();
  const pDef = new Map<number, number>();
  const atk = new Map<number, number>();
  const def = new Map<number, number>();
  for (const id of teamIds) {
    const ps = hasPriorMap ? priorSeasonStrengths!.get(id) : undefined;
    const pa = ps ? 0.55 * ((ps.attackHome + ps.attackAway) / 2) + 0.45 : hasPriorMap ? 0.9 : 1.0;
    const pd = ps ? 0.55 * ((ps.defenceHome + ps.defenceAway) / 2) + 0.45 : hasPriorMap ? 1.1 : 1.0;
    pAtk.set(id, pa);
    pDef.set(id, pd);
    atk.set(id, pa);
    def.set(id, pd);
  }

  for (let iter = 0; iter < 14; iter++) {
    const aNum = new Map<number, number>();
    const aExp = new Map<number, number>();
    const dNum = new Map<number, number>();
    const dExp = new Map<number, number>();
    for (const id of teamIds) {
      aNum.set(id, priorK * muAvg * (pAtk.get(id) ?? 1));
      aExp.set(id, priorK * muAvg);
      dNum.set(id, priorK * muAvg * (pDef.get(id) ?? 1));
      dExp.set(id, priorK * muAvg);
    }
    for (const m of obs) {
      const aH = atk.get(m.h) ?? 1;
      const aA = atk.get(m.a) ?? 1;
      const dH = def.get(m.h) ?? 1;
      const dA = def.get(m.a) ?? 1;
      aNum.set(m.h, (aNum.get(m.h) ?? 0) + m.w * m.effHAtk * sAtkH);
      aExp.set(m.h, (aExp.get(m.h) ?? 0) + m.w * muH * dA);
      aNum.set(m.a, (aNum.get(m.a) ?? 0) + m.w * m.effAAtk * sAtkA);
      aExp.set(m.a, (aExp.get(m.a) ?? 0) + m.w * muA * dH);

      dNum.set(m.h, (dNum.get(m.h) ?? 0) + m.w * m.effHDef * sDefH);
      dExp.set(m.h, (dExp.get(m.h) ?? 0) + m.w * muA * aA);
      dNum.set(m.a, (dNum.get(m.a) ?? 0) + m.w * m.effADef * sDefA);
      dExp.set(m.a, (dExp.get(m.a) ?? 0) + m.w * muH * aH);
    }
    let sumA = 0;
    let sumD = 0;
    for (const id of teamIds) {
      const na = clamp((aNum.get(id) ?? 1) / Math.max(0.01, aExp.get(id) ?? 1), 0.55, 1.85);
      const nd = clamp((dNum.get(id) ?? 1) / Math.max(0.01, dExp.get(id) ?? 1), 0.55, 1.75);
      atk.set(id, na);
      def.set(id, nd);
      sumA += na;
      sumD += nd;
    }
    const meanA = teamIds.length > 0 ? sumA / teamIds.length : 1;
    const meanD = teamIds.length > 0 ? sumD / teamIds.length : 1;
    for (const id of teamIds) {
      atk.set(id, clamp((atk.get(id) ?? 1) / meanA, 0.55, 1.85));
      def.set(id, clamp((def.get(id) ?? 1) / meanD, 0.55, 1.75));
    }
  }

  const result = new Map<number, TeamStrengths>();
  if (pooledHaSplit) {
    // Exp 4.4: Heavily pooled club-specific home/away splits shrunk toward club overall (K_ha = 16 matches)
    const kHa = 16;
    const hAtkNum = new Map<number, number>(), hAtkExp = new Map<number, number>();
    const aAtkNum = new Map<number, number>(), aAtkExp = new Map<number, number>();
    const hDefNum = new Map<number, number>(), hDefExp = new Map<number, number>();
    const aDefNum = new Map<number, number>(), aDefExp = new Map<number, number>();
    for (const m of obs) {
      const aH = atk.get(m.h) ?? 1, aA = atk.get(m.a) ?? 1, dH = def.get(m.h) ?? 1, dA = def.get(m.a) ?? 1;
      hAtkNum.set(m.h, (hAtkNum.get(m.h) ?? 0) + m.w * m.effHAtk * sAtkH);
      hAtkExp.set(m.h, (hAtkExp.get(m.h) ?? 0) + m.w * muH * dA);
      aAtkNum.set(m.a, (aAtkNum.get(m.a) ?? 0) + m.w * m.effAAtk * sAtkA);
      aAtkExp.set(m.a, (aAtkExp.get(m.a) ?? 0) + m.w * muA * dH);
      hDefNum.set(m.h, (hDefNum.get(m.h) ?? 0) + m.w * m.effHDef * sDefH);
      hDefExp.set(m.h, (hDefExp.get(m.h) ?? 0) + m.w * muA * aA);
      aDefNum.set(m.a, (aDefNum.get(m.a) ?? 0) + m.w * m.effADef * sDefA);
      aDefExp.set(m.a, (aDefExp.get(m.a) ?? 0) + m.w * muH * aH);
    }
    for (const id of teamIds) {
      const aVal = atk.get(id) ?? 1;
      const dVal = def.get(id) ?? 1;
      const ah = clamp(((hAtkNum.get(id) ?? 0) + kHa * muH * aVal) / Math.max(0.1, (hAtkExp.get(id) ?? 0) + kHa * muH), 0.55, 1.85);
      const aa = clamp(((aAtkNum.get(id) ?? 0) + kHa * muA * aVal) / Math.max(0.1, (aAtkExp.get(id) ?? 0) + kHa * muA), 0.55, 1.85);
      const dh = clamp(((hDefNum.get(id) ?? 0) + kHa * muA * dVal) / Math.max(0.1, (hDefExp.get(id) ?? 0) + kHa * muA), 0.55, 1.75);
      const da = clamp(((aDefNum.get(id) ?? 0) + kHa * muH * dVal) / Math.max(0.1, (aDefExp.get(id) ?? 0) + kHa * muH), 0.55, 1.75);
      result.set(id, { attackHome: ah, attackAway: aa, defenceHome: dh, defenceAway: da, leagueAvgGoals: muAvg, homeAdv, awayAdv });
    }
    return result;
  }
  for (const id of teamIds) {
    const aVal = atk.get(id) ?? 1;
    const dVal = def.get(id) ?? 1;
    result.set(id, {
      attackHome: aVal,
      attackAway: aVal,
      defenceHome: dVal,
      defenceAway: dVal,
      leagueAvgGoals: muAvg,
      homeAdv,
      awayAdv,
    });
  }
  return result;
}

export interface MinutesLogisticModel {
  startWeights: number[];
  p60Weights: number[];
  cameoWeights: number[];
  trainRows: number;
  /** Optional horizon-specific logistic models (keys: 2 for h=2, 3 for h=3..4, 5 for h=5..6). */
  byHorizon?: Partial<Record<number, MinutesLogisticModel>>;
}

export function horizonBucketOf(horizon: number): number {
  if (horizon <= 1) return 1;
  if (horizon === 2) return 2;
  if (horizon <= 4) return 3;
  return 5;
}

export function resolveHorizonMinutesModel(
  model: MinutesLogisticModel | null | undefined,
  horizon = 1,
): MinutesLogisticModel | null {
  if (!model) return null;
  if (horizon <= 1 || !model.byHorizon) return model;
  const bucket = horizonBucketOf(horizon);
  if (bucket === 5) return model.byHorizon[5] ?? model.byHorizon[3] ?? model.byHorizon[2] ?? model;
  if (bucket === 3) return model.byHorizon[3] ?? model.byHorizon[2] ?? model;
  return model.byHorizon[2] ?? model;
}

/**
 * Strictly pre-deadline club-position competition signal:
 * returns normalized [0, 1] count of same-club, same-position teammates with strictly more
 * minutes in [cutoffEvent - 4, cutoffEvent - 1].
 */
export function computeTeammatesAheadPosMap(
  allMatches: HistoricalPlayerMatch[],
  cutoffEvent: number,
): Map<number, number> {
  const recentMins = new Map<number, { teamId: number; position: Position; mins: number; lastEv: number }>();
  const minEv = cutoffEvent - 4;
  for (const m of allMatches) {
    if (m.event >= cutoffEvent) continue;
    let rec = recentMins.get(m.playerId);
    if (!rec) {
      rec = { teamId: m.teamId, position: m.position, mins: 0, lastEv: m.event };
      recentMins.set(m.playerId, rec);
    } else if (m.event >= rec.lastEv) {
      rec.teamId = m.teamId;
      rec.position = m.position;
      rec.lastEv = m.event;
    }
    if (m.event >= minEv) rec.mins += m.minutes;
  }
  const byGroup = new Map<string, Array<{ pid: number; mins: number }>>();
  for (const [pid, rec] of recentMins.entries()) {
    const key = `${rec.teamId}:${rec.position}`;
    const arr = byGroup.get(key);
    if (arr) arr.push({ pid, mins: rec.mins });
    else byGroup.set(key, [{ pid, mins: rec.mins }]);
  }
  const out = new Map<number, number>();
  for (const arr of byGroup.values()) {
    for (let i = 0; i < arr.length; i++) {
      let ahead = 0;
      const mi = arr[i].mins;
      for (let j = 0; j < arr.length; j++) {
        if (arr[j].mins > mi + 15) ahead++;
      }
      out.set(arr[i].pid, clamp(ahead / 4, 0, 1));
    }
  }
  return out;
}

export interface V5FeatureOptions {
  tieredShrinkage?: boolean;
  finishingSkill?: boolean;
  logisticMinutes?: boolean;
}

function sigmoid(z: number): number {
  if (z >= 30) return 1 - 1e-13;
  if (z <= -30) return 1e-13;
  return 1 / (1 + Math.exp(-z));
}

function solveDenseLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const diag = M[col][col];
    if (Math.abs(diag) < 1e-10) continue;
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / diag;
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }
  const sol = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let sum = M[r][n];
    for (let c = r + 1; c < n; c++) sum -= M[r][c] * sol[c];
    sol[r] = Math.abs(M[r][r]) > 1e-10 ? sum / M[r][r] : 0;
  }
  return sol;
}

function fitWeightedLogisticIRLS(
  X: number[][],
  y: Array<0 | 1>,
  sampleWeights: number[],
  l2Lambda = 12,
  maxIter = 8,
): number[] {
  const d = X[0]?.length ?? 12;
  const w = new Array<number>(d).fill(0);
  if (X.length < 30) return w;

  for (let iter = 0; iter < maxIter; iter++) {
    const H: number[][] = Array.from({ length: d }, () => new Array(d).fill(0));
    const g: number[] = new Array(d).fill(0);

    for (let i = 0; i < X.length; i++) {
      const xi = X[i];
      let z = 0;
      for (let j = 0; j < d; j++) z += w[j] * xi[j];
      const p = sigmoid(z);
      const sw = sampleWeights[i];
      const err = sw * (y[i] - p);
      const v = sw * Math.max(1e-5, p * (1 - p));
      for (let j = 0; j < d; j++) {
        g[j] += err * xi[j];
        for (let k = j; k < d; k++) H[j][k] += v * xi[j] * xi[k];
      }
    }
    for (let j = 0; j < d; j++) {
      for (let k = 0; k < j; k++) H[j][k] = H[k][j];
      const pen = j === 0 ? 0.05 : l2Lambda;
      H[j][j] += pen;
      g[j] -= pen * w[j];
    }
    const step = solveDenseLinear(H, g);
    let maxStep = 0;
    for (let j = 0; j < d; j++) {
      const s = clamp(step[j], -2.5, 2.5);
      w[j] += s;
      if (Math.abs(s) > maxStep) maxStep = Math.abs(s);
    }
    if (maxStep < 1e-4) break;
  }
  return w.map((v) => Number(clamp(v, -6, 6).toFixed(4)));
}

/**
 * Builds 21-dimensional strictly pre-deadline feature vector for regularized logistic minutes modeling:
 * [1, recentStart8, recentStart3, startedPrev, prevMinsFrac, recent60GivenStart, histStartRate,
 *  isShortRest, wasHome, isGKP, isDEF, isFWD, missedPrev, isGKP*startedPrev, isGKP*recentStart8,
 *  startStreak5, cameoPrev, recentPlay8, recentMinsAvg4, recentEarlySubRate, teammatesAheadPosMins]
 */
export function extractMinutesLogisticFeatures(params: {
  historyDesc: HistoricalPlayerMatch[];
  cutoffEvent: number;
  position: Position;
  wasHome: boolean;
  restDays: number;
  multiSeasonPrior: MultiSeasonPlayerPrior | null;
  teamPlayedPrevGW?: boolean;
  teammatesAheadPosMins?: number;
}): number[] {
  const {
    historyDesc,
    cutoffEvent,
    position,
    wasHome,
    restDays,
    multiSeasonPrior,
    teamPlayedPrevGW = true,
    teammatesAheadPosMins = 0,
  } = params;
  const minsWindow = historyDesc.slice(0, 8);
  let mWSum = 0, mWStarts = 0, mW60 = 0, mWPlay = 0;
  for (const m of minsWindow) {
    const w = Math.pow(0.86, Math.max(0, cutoffEvent - 1 - m.event));
    mWSum += w;
    mWStarts += w * (m.starts > 0 ? 1 : 0);
    mW60 += w * (m.minutes >= 60 ? 1 : 0);
    mWPlay += w * (m.minutes > 0 ? 1 : 0);
  }
  const recentStart8 = mWSum > 0 ? mWStarts / mWSum : 0.1;
  const recentPlay8 = mWSum > 0 ? mWPlay / mWSum : 0.15;
  const last3 = historyDesc.slice(0, 3);
  const recentStart3 = last3.length > 0 ? last3.reduce((s, m) => s + (m.starts > 0 ? 1 : 0), 0) / last3.length : recentStart8;
  const last4 = historyDesc.filter((m) => m.event >= cutoffEvent - 4);
  const recentMinsAvg4 = last4.length > 0 ? clamp(last4.reduce((s, m) => s + m.minutes, 0) / (4 * 90), 0, 1) : 0;
  const recentEarlySubRate = clamp((mWStarts - mW60) / (mWStarts + 1.5), 0, 0.7);
  // Exact immediately preceding GW check (or last played team match if the club had a blank GW)
  const prevMatch = teamPlayedPrevGW ? historyDesc.find((m) => m.event === cutoffEvent - 1) : historyDesc[0];
  const startedPrev = prevMatch && prevMatch.starts > 0 ? 1 : 0;
  const prevMinsFrac = prevMatch ? clamp(prevMatch.minutes / 90, 0, 1) : 0;
  const missedPrev = prevMatch ? (prevMatch.minutes === 0 ? 1 : 0) : (teamPlayedPrevGW && historyDesc.length > 0 ? 1 : 0);
  const cameoPrev = prevMatch && prevMatch.starts === 0 && prevMatch.minutes > 0 ? 1 : 0;
  const posDefault60GivenStart = position === 'GKP' ? 0.97 : position === 'DEF' ? 0.91 : position === 'MID' ? 0.82 : 0.78;
  const recent60GivenStart = (mW60 + 1.5 * posDefault60GivenStart) / (mWStarts + 1.5);

  const posDefaultStart = position === 'GKP' ? 0.5 : position === 'DEF' ? 0.52 : position === 'MID' ? 0.46 : 0.42;
  const histStartRate =
    multiSeasonPrior && multiSeasonPrior.matches >= 5
      ? clamp(multiSeasonPrior.starts / multiSeasonPrior.matches, 0.05, 0.96)
      : posDefaultStart;
  const isShortRest = restDays < 4.5 ? 1 : 0;
  const isGKP = position === 'GKP' ? 1 : 0;

  let streak = 0;
  for (let i = 0; i < Math.min(5, historyDesc.length); i++) {
    if (historyDesc[i].starts > 0) streak++;
    else break;
  }

  return [
    1,
    recentStart8,
    recentStart3,
    startedPrev,
    prevMinsFrac,
    clamp(recent60GivenStart, 0.2, 0.99),
    histStartRate,
    isShortRest,
    wasHome ? 1 : 0,
    isGKP,
    position === 'DEF' ? 1 : 0,
    position === 'FWD' ? 1 : 0,
    missedPrev,
    isGKP * startedPrev,
    isGKP * recentStart8,
    streak / 5,
    cameoPrev,
    recentPlay8,
    recentMinsAvg4,
    recentEarlySubRate,
    clamp(teammatesAheadPosMins, 0, 1),
  ];
}

export function fitMinutesLogisticModel(
  rows: Array<{ x: number[]; started: 0 | 1; played60: 0 | 1; played: 0 | 1; weight: number }>,
  l2Lambda = 14,
): MinutesLogisticModel | null {
  if (rows.length < 150) return null;
  const startWeights = fitWeightedLogisticIRLS(
    rows.map((r) => r.x),
    rows.map((r) => r.started),
    rows.map((r) => r.weight),
    l2Lambda,
  );
  const starters = rows.filter((r) => r.started === 1);
  const p60Weights = fitWeightedLogisticIRLS(
    starters.map((r) => r.x),
    starters.map((r) => r.played60),
    starters.map((r) => r.weight),
    l2Lambda,
  );
  const bench = rows.filter((r) => r.started === 0);
  const cameoWeights = fitWeightedLogisticIRLS(
    bench.map((r) => r.x),
    bench.map((r) => r.played),
    bench.map((r) => r.weight),
    l2Lambda,
  );
  return { startWeights, p60Weights, cameoWeights, trainRows: rows.length };
}

export function predictMinutesLogistic(
  model: MinutesLogisticModel,
  x: number[],
  position: Position,
): { pStart: number; p60Plus: number; pPlay: number } {
  let zS = 0, z60 = 0, zC = 0;
  for (let j = 0; j < x.length; j++) {
    zS += (model.startWeights[j] ?? 0) * x[j];
    z60 += (model.p60Weights[j] ?? 0) * x[j];
    zC += (model.cameoWeights[j] ?? 0) * x[j];
  }
  const pStart = clamp(sigmoid(zS), 0.005, position === 'GKP' ? 0.985 : 0.97);
  const p60GivenStart = clamp(sigmoid(z60), 0.25, position === 'GKP' ? 0.992 : 0.975);
  const pCameoGivenBench = position === 'GKP' ? 0.006 : clamp(sigmoid(zC), 0.01, 0.85);
  const p60Plus = clamp(pStart * p60GivenStart, 0, position === 'GKP' ? 0.985 : 0.96);
  const pPlay = clamp(pStart + (1 - pStart) * pCameoGivenBench, pStart, 0.99);
  return { pStart, p60Plus, pPlay };
}

/**
 * Single shared fixture goal-rate builder used identically by live simulation,
 * analytical feature extraction, and walk-forward / unseen backtests (Task 2 #5 parity).
 */
export function computeFixtureGoalLambdas(
  homeStr: TeamStrengths | undefined,
  awayStr: TeamStrengths | undefined,
): { lambdaHome: number; lambdaAway: number } {
  const h = homeStr ?? { attackHome: 1, attackAway: 1, defenceHome: 1, defenceAway: 1, leagueAvgGoals: 1.38 };
  const a = awayStr ?? { attackHome: 1, attackAway: 1, defenceHome: 1, defenceAway: 1, leagueAvgGoals: 1.38 };
  const leagueAvg = (h.leagueAvgGoals + a.leagueAvgGoals) / 2;
  const homeMult = h.homeAdv ?? 1.06;
  const awayMult = a.awayAdv ?? 0.94;
  const lambdaHome = clamp(leagueAvg * h.attackHome * a.defenceAway * homeMult, 0.45, 3.1);
  const lambdaAway = clamp(leagueAvg * a.attackAway * h.defenceHome * awayMult, 0.45, 3.1);
  return { lambdaHome, lambdaAway };
}

export function computeTeamRestStats(
  fixtures: FixtureRecord[],
  teamId: number,
  targetKickoffIso: string | null,
  cutoffEvent: number,
): { restDays: number; matchesLast7Days: number; matchesLast14Days: number; fitnessScore: number } {
  const prior = fixtures
    .filter((f) => (f.teamH === teamId || f.teamA === teamId) && f.event !== null && f.event < cutoffEvent && f.kickoffTime !== null)
    .sort((a, b) => new Date(b.kickoffTime!).getTime() - new Date(a.kickoffTime!).getTime());

  if (!targetKickoffIso || prior.length === 0) {
    return { restDays: 7, matchesLast7Days: 1, matchesLast14Days: 2, fitnessScore: 84 };
  }

  const targetMs = new Date(targetKickoffIso).getTime();
  let lastMs: number | null = null;
  let m7 = 0;
  let m14 = 0;
  for (const f of prior) {
    const ms = new Date(f.kickoffTime!).getTime();
    if (ms >= targetMs) continue;
    const days = (targetMs - ms) / 86_400_000;
    if (lastMs === null) lastMs = ms;
    if (days <= 7.2) m7++;
    if (days <= 14.2) m14++;
  }

  const restDays = lastMs !== null ? clamp((targetMs - lastMs) / 86_400_000, 2, 18) : 7;
  const restBonus = clamp((restDays - 3) * 3.8, -12, 14);
  const loadPenalty = Math.max(0, m14 - 2) * 5.5 + Math.max(0, m7 - 1) * 4;
  return {
    restDays: Number(restDays.toFixed(1)),
    matchesLast7Days: m7,
    matchesLast14Days: m14,
    fitnessScore: Math.round(clamp(82 + restBonus - loadPenalty, 52, 97)),
  };
}

/**
 * Re-bases historical pre-2026/27 bpsPer90 priors to the 2026/27 BPS scoring regime:
 *   - CBI reduced from 1 BPS per 2 actions -> 1 BPS per 3 (lowers CBI-heavy DEF priors slightly)
 *   - -1 BPS tackled deduction removed (lifts dribblers/attackers in MID/FWD slightly)
 *   - Saves raised from flat 2 -> 3 inside-box / 2 outside-box / +1 big-chance save (lifts GKP slightly)
 *
 * Explicit historical data approximation: vaastav/FPL historical CSVs do not expose
 * inside- vs outside-box saves, big-chance saves, raw tackled counts, or isolated CBI split.
 * Adjustments are conservative positional shifts anchored to PL aggregate rates.
 */
export function rebaseHistoricalBpsPer90(
  rawBps90: number,
  position: Position,
  bpsRuleEra: '2026_27' | 'legacy' = '2026_27',
): number {
  if (bpsRuleEra === 'legacy' || !Number.isFinite(rawBps90) || rawBps90 <= 0) return rawBps90;
  const shift =
    position === 'DEF'
      ? -1.1
      : position === 'GKP'
        ? 1.75
        : position === 'MID'
          ? 0.9
          : 1.05;
  return round2(Math.max(0, rawBps90 + shift));
}

export function extractPlayerFixtureFeatures(params: {
  playerId: number;
  teamId: number;
  position: Position;
  opponentId: number;
  wasHome: boolean;
  cutoffEvent: number;
  targetKickoffTime: string | null;
  priorMatches: HistoricalPlayerMatch[];
  teamStrengths: Map<number, TeamStrengths>;
  fixtures: FixtureRecord[];
  window: TimeWindow;
  rules?: SeasonScoringRules;
  liveAvailabilityFactor?: number | null;
  multiSeasonPrior?: MultiSeasonPlayerPrior | null;
  defConDispersions?: Record<Position, number>;
  physicsScales?: PhysicsScales;
  minutesModel?: MinutesLogisticModel | null;
  v5Options?: V5FeatureOptions;
  teamRestCache?: Map<string, ReturnType<typeof computeTeamRestStats>>;
  /** Horizon offset (1 = next GW, 2..6 = future GWs). Selects horizon-specific minutes model & schedule rest. */
  horizon?: number;
  /** Pre-deadline club-position competition signal [0..1] from computeTeammatesAheadPosMap. */
  teammatesAheadPosMins?: number;
  /** BPS scoring era for re-basing pre-2026/27 historical priors ('legacy' for historical evals, '2026_27' for live serving). */
  bpsRuleEra?: '2026_27' | 'legacy';
  /** Optional strictly pre-deadline penalty taker order (live FPL API only; never end-of-season CSV in backtests). */
  penaltiesOrder?: number | null;
  /** Optional pre-deadline bookmaker market-implied fixture lambdas (applied strictly at horizon === 1 only). */
  marketFixtureLambdas?: { lambdaHome: number; lambdaAway: number } | null;
  /** Market blend weight w in [0, 1]: lambda_blend = (1 - w) * model + w * market. Ignored when horizon >= 2. */
  marketBlendWeight?: number;
}): FeatureVector {
  const {
    teamId,
    position,
    opponentId,
    wasHome,
    cutoffEvent,
    targetKickoffTime,
    priorMatches,
    teamStrengths,
    fixtures,
    window,
    rules = FPL_2026_27_RULES,
    liveAvailabilityFactor = null,
    multiSeasonPrior = null,
    defConDispersions = DEFAULT_DEFCON_DISPERSION,
    physicsScales = UNIT_SCALES,
    minutesModel = null,
    v5Options,
    bpsRuleEra = 'legacy',
    penaltiesOrder = null,
    marketFixtureLambdas = null,
    marketBlendWeight = 0,
    teamRestCache,
    horizon = 1,
    teammatesAheadPosMins = 0,
  } = params;

  const useTieredShrinkage = v5Options?.tieredShrinkage ?? true;
  const useFinishingSkill = v5Options?.finishingSkill ?? true;
  const useLogisticMinutes = (v5Options?.logisticMinutes ?? true) && Boolean(minutesModel);

  const cfg = windowConfig(window);
  const history = priorMatches.filter((m) => m.event < cutoffEvent).sort((a, b) => b.event - a.event);

  // Full-season metric-specific EWMA (no hard 5-match truncation cliff):
  // slower decay for noisy finishing/creativity/saves/cards, slightly faster for stable defCon/BPS/xGC
  const [decaySlow, decayMed]: [number, number] =
    window === 'recent_3'
      ? [0.85, 0.82]
      : window === 'recent_5'
        ? [0.91, 0.88]
        : window === 'recent_8'
          ? [0.935, 0.91]
          : [0.955, 0.935];

  let wMinMassSlow = 0, wMinMassMed = 0;
  let wXG = 0, wXA = 0, wXGC = 0, wDefCon = 0, wBPS = 0, wSaves = 0, wYellow = 0, wRed = 0;

  for (const m of history) {
    if (m.minutes <= 0) continue;
    const age = Math.max(0, cutoffEvent - 1 - m.event);
    const wS = Math.pow(decaySlow, age);
    const wM = Math.pow(decayMed, age);
    const frac = m.minutes / 90;
    wMinMassSlow += wS * frac;
    wMinMassMed += wM * frac;

    // Single-match xG outlier/penalty-spike soft damping + opponent-adjusted historical xG/xA
    let effXG = m.xG > 1.05 ? 1.05 + 0.55 * (m.xG - 1.05) : m.xG;
    let effXA = m.xA;
    const pOppStr = teamStrengths.get(m.opponentId);
    if (pOppStr) {
      const pDef = m.wasHome ? pOppStr.defenceAway : pOppStr.defenceHome;
      const pVenue = m.wasHome ? (pOppStr.homeAdv ?? 1.06) : (pOppStr.awayAdv ?? 0.94);
      const adj = Math.pow(clamp(pDef * pVenue, 0.72, 1.38), 0.75);
      effXG /= adj;
      effXA /= adj;
    }

    wXG += wS * effXG;
    wXA += wS * effXA;
    wSaves += wS * m.saves;
    wYellow += wS * m.yellowCards;
    wRed += wS * m.redCards;

    wXGC += wM * m.xGC;
    wDefCon += wM * m.defCon;
    wBPS += wM * m.bps;
  }

  const minsWindow = history.slice(0, Math.max(cfg.lookback, 8));
  let mWSum = 0, mWPlayed = 0, mWStarts = 0, mW60 = 0, mWMins = 0;
  let m60Sum = 0, m60Cnt = 0;
  for (const m of minsWindow) {
    const w = Math.pow(0.86, Math.max(0, cutoffEvent - 1 - m.event));
    mWSum += w;
    mWMins += w * m.minutes;
    mWPlayed += w * (m.minutes > 0 ? 1 : 0);
    mWStarts += w * (m.starts > 0 ? 1 : 0);
    mW60 += w * (m.minutes >= 60 ? 1 : 0);
    if (m.minutes >= 60) { m60Sum += m.minutes; m60Cnt++; }
  }

  const scheduleEvent = cutoffEvent + Math.max(0, horizon - 1);
  const restCacheKey = `${teamId}:${scheduleEvent}:${targetKickoffTime ?? ''}`;
  let teamRest = teamRestCache?.get(restCacheKey);
  if (!teamRest) {
    teamRest = computeTeamRestStats(fixtures, teamId, targetKickoffTime, scheduleEvent);
    teamRestCache?.set(restCacheKey, teamRest);
  }

  const empStart = mWSum > 0 ? mWStarts / mWSum : 0;
  const posDefaultStart =
    position === 'GKP' ? (empStart >= 0.7 ? 0.86 : 0.45) : position === 'DEF' ? 0.52 : position === 'MID' ? 0.46 : 0.42;
  const posDefault60 =
    position === 'GKP' ? (empStart >= 0.7 ? 0.85 : 0.44) : position === 'DEF' ? 0.49 : position === 'MID' ? 0.41 : 0.38;

  const priorCount = 0.5;
  const maxRate = position === 'GKP' ? 0.95 : 0.93;
  const histStartRate =
    multiSeasonPrior && multiSeasonPrior.matches >= 5
      ? clamp(multiSeasonPrior.starts / multiSeasonPrior.matches, 0.1, maxRate)
      : posDefaultStart;
  const hist60Rate =
    multiSeasonPrior && multiSeasonPrior.matches >= 5
      ? clamp(multiSeasonPrior.played60Plus / multiSeasonPrior.matches, 0.08, maxRate)
      : posDefault60;

  let basePlayed = mWSum > 0 ? (mWPlayed + priorCount * Math.max(histStartRate, position === 'GKP' && empStart >= 0.7 ? 0.88 : 0.44)) / (mWSum + priorCount) : 0.14;
  let baseStart = mWSum > 0 ? (mWStarts + priorCount * histStartRate) / (mWSum + priorCount) : 0.09;
  let base60 = mWSum > 0 ? (mW60 + priorCount * hist60Rate) / (mWSum + priorCount) : 0.07;

  const hasPrevGwFixtures = fixtures.some((f) => f.event === cutoffEvent - 1 && isFixtureComplete(f));
  const teamPlayedPrevGW = hasPrevGwFixtures
    ? fixtures.some((f) => f.event === cutoffEvent - 1 && (f.teamH === teamId || f.teamA === teamId) && isFixtureComplete(f))
    : true;

  const hasRecentMinutes = history.some((m) => m.event >= cutoffEvent - 4 && m.minutes > 0);

  const activeMinutesModel = resolveHorizonMinutesModel(minutesModel, horizon);
  if (useLogisticMinutes && activeMinutesModel && history.length > 0 && hasRecentMinutes) {
    const xLog = extractMinutesLogisticFeatures({
      historyDesc: history,
      cutoffEvent,
      position,
      wasHome,
      restDays: teamRest.restDays,
      multiSeasonPrior,
      teamPlayedPrevGW,
      teammatesAheadPosMins,
    });
    const predLog = predictMinutesLogistic(activeMinutesModel, xLog, position);
    baseStart = predLog.pStart;
    base60 = predLog.p60Plus;
    basePlayed = predLog.pPlay;
  } else if (cutoffEvent >= 3 && !hasRecentMinutes) {
    // Prevent out-of-distribution logistic extrapolation on players with 0 mins in the last 4 GWs
    // (especially backup GKPs, which otherwise inflate team GKP pStart sums > 1 and dilute starter sims).
    if (position === 'GKP') {
      baseStart = 0.012;
      base60 = 0.011;
      basePlayed = 0.014;
    } else if (isReturningRegularPlayer(history, cutoffEvent)) {
      // Task 1: Fit former outfield regulars returning after >=4 missed GWs start ~20% & play ~39% (n=506 in 23/24-25/26).
      // Existing `avail` multiplier below applies FPL chance-of-playing on top.
      baseStart = 0.20;
      basePlayed = 0.39;
      base60 = 0.85 * baseStart;
    } else if (history.length > 0) {
      baseStart = Math.min(baseStart, 0.035);
      base60 = Math.min(base60, 0.025);
      basePlayed = Math.min(basePlayed, 0.07);
    } else {
      baseStart = 0.02;
      base60 = 0.015;
      basePlayed = 0.04;
    }
  }

  const avgMinsWhenPlaying = mWPlayed > 0 ? clamp(mWMins / mWPlayed, 12, 90) : 50;
  const avgMinsWhen60Plus = m60Cnt > 0 ? clamp(m60Sum / m60Cnt, 68, 90) : 86;

  const avail = liveAvailabilityFactor !== null ? clamp(liveAvailabilityFactor, 0, 1) : 1.0;
  const pPlay = avail === 0 ? 0 : clamp(basePlayed * (avail < 1 ? avail : 1), 0, 0.99);
  const pStart = avail === 0 ? 0 : clamp(Math.min(pPlay, baseStart * (avail < 1 ? avail : 1)), 0, 0.985);
  const p60Plus = avail === 0 ? 0 : clamp(Math.min(pStart, base60 * (avail < 1 ? avail : 1)), 0, position === 'GKP' ? 0.985 : 0.96);
  const pCameo = Math.max(0, pPlay - p60Plus);
  const expectedMinutes = Number(
    (useLogisticMinutes
      ? p60Plus * avgMinsWhen60Plus + Math.max(0, pStart - p60Plus) * 52 + Math.max(0, pPlay - pStart) * 20
      : pPlay * avgMinsWhenPlaying
    ).toFixed(1),
  );

  const posPrior90 = {
    GKP: { xG: 0.0, xA: 0.01, xGC: 1.42, defCon: 0, bps: 17.8, saves: 2.9, yellow: 0.055, red: 0.004 },
    DEF: { xG: 0.052, xA: 0.065, xGC: 1.37, defCon: 7.6, bps: 17.2, saves: 0, yellow: 0.165, red: 0.008 },
    MID: { xG: 0.16, xA: 0.13, xGC: 1.37, defCon: 8.2, bps: 16.4, saves: 0, yellow: 0.155, red: 0.006 },
    FWD: { xG: 0.36, xA: 0.08, xGC: 1.37, defCon: 4.4, bps: 16.6, saves: 0, yellow: 0.125, red: 0.005 },
  }[position];

  const msTrust = multiSeasonPrior
    ? useTieredShrinkage
      ? clamp(multiSeasonPrior.minutes / (multiSeasonPrior.minutes + 600), 0, 0.92)
      : clamp(multiSeasonPrior.minutes / (multiSeasonPrior.minutes + 900), 0, 0.85)
    : 0;
  const pp = {
    xG: multiSeasonPrior ? posPrior90.xG * (1 - msTrust) + multiSeasonPrior.xGPer90 * msTrust : posPrior90.xG,
    xA: multiSeasonPrior ? posPrior90.xA * (1 - msTrust) + multiSeasonPrior.xAPer90 * msTrust : posPrior90.xA,
    xGC: multiSeasonPrior ? posPrior90.xGC * (1 - msTrust) + multiSeasonPrior.xGCPer90 * msTrust : posPrior90.xGC,
    defCon:
      position === 'GKP'
        ? 0
        : multiSeasonPrior && multiSeasonPrior.defConAvailable && multiSeasonPrior.defConPer90 !== null
          ? posPrior90.defCon * (1 - msTrust) + multiSeasonPrior.defConPer90 * msTrust
          : posPrior90.defCon,
    bps: multiSeasonPrior
      ? posPrior90.bps * (1 - msTrust) + rebaseHistoricalBpsPer90(multiSeasonPrior.bpsPer90, position, bpsRuleEra) * msTrust
      : posPrior90.bps,
    saves: position === 'GKP' && multiSeasonPrior ? posPrior90.saves * (1 - msTrust) + multiSeasonPrior.savesPer90 * msTrust : posPrior90.saves,
    yellow: multiSeasonPrior ? posPrior90.yellow * (1 - msTrust) + multiSeasonPrior.yellowPer90 * msTrust : posPrior90.yellow,
    red: multiSeasonPrior ? posPrior90.red * (1 - msTrust) + multiSeasonPrior.redPer90 * msTrust : posPrior90.red,
  };

  const shrink90 = multiSeasonPrior ? 3.8 : 3.0;
  const shrinkRate = useTieredShrinkage
    ? multiSeasonPrior && multiSeasonPrior.minutes >= 600
      ? 4.2
      : 3.2
    : multiSeasonPrior
      ? 5.2
      : 4.5;
  const shrinkXG = position === 'DEF' && !multiSeasonPrior ? 6.0 : shrinkRate;
  const xGPer90 = (wXG + shrinkXG * pp.xG) / (wMinMassSlow + shrinkXG);
  const xAPer90 = (wXA + shrinkRate * pp.xA) / (wMinMassSlow + shrinkRate);
  const xGCPer90 = (wXGC + shrink90 * pp.xGC) / (wMinMassMed + shrink90);
  const defConPer90 = position === 'GKP' ? 0 : (wDefCon + shrink90 * pp.defCon) / (wMinMassMed + shrink90);
  const bpsPer90 = (wBPS + shrinkRate * pp.bps) / (wMinMassMed + shrinkRate);
  const savesPer90 = position === 'GKP' ? (wSaves + 4.5 * pp.saves) / (wMinMassSlow + 4.5) : 0;
  const yellowPer90 = Math.max(0, (wYellow + 6.5 * pp.yellow) / (wMinMassSlow + 6.5));
  const redPer90 = Math.max(0, (wRed + 18.0 * pp.red) / (wMinMassSlow + 18.0));

  // Heavily shrunk finishing skill multiplier relative to positional goal conversion
  // (pseudo-count = 45 xG, bounded [0.92, 1.08]; avoids double-counting league goalMult).
  const goalMult = clamp(physicsScales.goalConversion?.[position] ?? 1.0, 0.72, 1.15);
  let finishingMult = 1.0;
  if (useFinishingSkill && position !== 'GKP') {
    let totGoals = multiSeasonPrior?.goals ?? multiSeasonPrior?.xG ?? 0;
    let totXG = multiSeasonPrior?.xG ?? 0;
    for (const m of history) {
      if (m.minutes > 0) {
        totGoals += m.goalsScored;
        totXG += m.xG;
      }
    }
    finishingMult = round3(clamp((totGoals + 45) / (totXG * goalMult + 45), 0.92, 1.08));
  }

  const teamStr = teamStrengths.get(teamId) ?? { attackHome: 1, attackAway: 1, defenceHome: 1, defenceAway: 1, leagueAvgGoals: 1.38 };
  const oppStr = teamStrengths.get(opponentId) ?? { attackHome: 1, attackAway: 1, defenceHome: 1, defenceAway: 1, leagueAvgGoals: 1.38 };
  const oppDefenceFactor = wasHome ? oppStr.defenceAway : oppStr.defenceHome;
  const oppAttackFactor = wasHome ? oppStr.attackAway : oppStr.attackHome;

  const venueMult = wasHome ? (teamStr.homeAdv ?? 1.06) : (teamStr.awayAdv ?? 0.94);
  const dcLambdas = wasHome
    ? computeFixtureGoalLambdas(teamStr, oppStr)
    : computeFixtureGoalLambdas(oppStr, teamStr);
  let fxLambdas = dcLambdas;
  let marketAttackRatio = 1.0;
  const effOddsWeight =
    horizon === 1 && marketFixtureLambdas && Number.isFinite(marketBlendWeight) && marketBlendWeight > 0
      ? clamp(marketBlendWeight, 0, 1)
      : 0;
  if (effOddsWeight > 0 && marketFixtureLambdas) {
    const bH = Math.max(0.05, (1 - effOddsWeight) * dcLambdas.lambdaHome + effOddsWeight * marketFixtureLambdas.lambdaHome);
    const bA = Math.max(0.05, (1 - effOddsWeight) * dcLambdas.lambdaAway + effOddsWeight * marketFixtureLambdas.lambdaAway);
    fxLambdas = { lambdaHome: bH, lambdaAway: bA };
    const dcTeamAtk = wasHome ? dcLambdas.lambdaHome : dcLambdas.lambdaAway;
    const blendTeamAtk = wasHome ? bH : bA;
    marketAttackRatio = clamp(blendTeamAtk / Math.max(0.25, dcTeamAtk), 0.65, 1.45);
  }
  const attackMatchupMult = clamp(
    oppDefenceFactor * venueMult * marketAttackRatio,
    effOddsWeight > 0 ? 0.55 : 0.65,
    effOddsWeight > 0 ? 1.95 : 1.52,
  );
  const expectedTeamGA = wasHome ? fxLambdas.lambdaAway : fxLambdas.lambdaHome;

  const minsFrac = expectedMinutes / 90;
  const minsFracWhenPlaying = pPlay > 0.01 ? clamp(expectedMinutes / (90 * pPlay), 0.13, 1.0) : avgMinsWhenPlaying / 90;

  // Phase 2.2: Explicit penalty decomposition in analytic model when pre-deadline taker order is known
  // (team avg pen rate ~0.125/match * taker share * 0.78 conversion; non-penalty xG blended cleanly).
  const appExpected = pPlay * rules.appearanceUnder60 + p60Plus * (rules.appearance60Plus - rules.appearanceUnder60);
  const penExpectedGoals =
    position !== 'GKP' && penaltiesOrder === 1
      ? 0.125 * 0.85 * 0.78 * minsFrac
      : position !== 'GKP' && penaltiesOrder === 2
        ? 0.125 * 0.15 * 0.78 * minsFrac
        : 0;
  // Slightly trim raw historical xGPer90 by 0.06 when explicitly adding taker pen xG to avoid double-counting past pens
  const nonPenXGPer90 =
    penaltiesOrder === 1 && xGPer90 > 0.15
      ? Math.max(0.05, xGPer90 - 0.06)
      : xGPer90;
  const xGExpected =
    (nonPenXGPer90 * minsFrac * attackMatchupMult * finishingMult * goalMult + penExpectedGoals) *
    rules.goalPoints[position];
  const assistMult = clamp(physicsScales.assistConversion[position] ?? 1.0, 0.85, 2.2);
  const xAExpected = xAPer90 * minsFrac * rules.assistPoints * attackMatchupMult * assistMult;

  const cleanSheetProb = computeCleanSheetProb({ p60Plus, expectedTeamGA });
  const m60Frac = clamp(avgMinsWhen60Plus / 90, 0.72, 1.0);
  const mCameoFrac = 20 / 90;
  const gcStep = rules.goalsConcededPerPenalty[position];
  const expectedGCPenalty =
    gcStep > 0
      ? -(p60Plus * poissonFloorDiv(expectedTeamGA * m60Frac, gcStep) + pCameo * poissonFloorDiv(expectedTeamGA * mCameoFrac, gcStep))
      : 0;
  const xCSExpected = cleanSheetProb * rules.cleanSheetPoints[position] + expectedGCPenalty;

  const dcThreshold = rules.defConThreshold[position];
  const baseDcAlpha = defConDispersions[position] ?? DEFAULT_DEFCON_DISPERSION[position];
  // Pad within-player dispersion modestly for parameter uncertainty on defConPer90
  const dcAlpha = baseDcAlpha + 0.025;
  const leagueAvgGoals = teamStr.leagueAvgGoals || 1.38;
  const venueDcMult = position === 'DEF' ? (wasHome ? 0.96 : 1.04) : (wasHome ? 0.975 : 1.025);
  const oppDcMult = clamp(
    venueDcMult * Math.pow(clamp(expectedTeamGA / leagueAvgGoals, 0.55, 1.85), 0.25),
    0.84,
    1.20,
  );
  let defConProb = 0;
  if (position !== 'GKP') {
    const mu60 = defConPer90 * m60Frac * oppDcMult;
    const muCameo = defConPer90 * mCameoFrac * oppDcMult;
    defConProb = p60Plus * negBinTailProb(mu60, dcThreshold, dcAlpha) + pCameo * negBinTailProb(muCameo, dcThreshold, dcAlpha);
  }
  const defConExpected = defConProb * rules.defConPoints;

  const condSavesMean = computeExpectedGkpSaves90(savesPer90, expectedTeamGA);
  // Multi-season empirical net GKP penalty-save minus own-goal EV is ~+0.055 pts per 60+ start
  const gkpPenSaveEv = position === 'GKP' ? p60Plus * 0.011 * rules.penaltySavePoints : 0;
  const savesOnlyExpected =
    position === 'GKP'
      ? p60Plus * poissonFloorDiv(condSavesMean * m60Frac, rules.savesPerPoint) +
        pCameo * poissonFloorDiv(condSavesMean * mCameoFrac, rules.savesPerPoint)
      : 0;
  const savesExpected = savesOnlyExpected + gkpPenSaveEv;

  // Event-driven bonus model for GKP & DEF (almost all GKP/DEF bonus comes in CS matches, scaled by saves/BPS);
  // keep open-play + scoring upside formula for MID/FWD.
  let rawBonusExpected: number;
  if (position === 'GKP') {
    rawBonusExpected = clamp(
      cleanSheetProb * (0.22 + 0.36 * Math.max(0, condSavesMean - 1.4)) + p60Plus * 0.025,
      0,
      pPlay * 1.45,
    );
  } else if (position === 'DEF') {
    const bpsRel = clamp(1 + (bpsPer90 - 17.0) / 14.0, 0.55, 1.55);
    const expDefGoals = xGExpected / Math.max(1, rules.goalPoints.DEF);
    const expDefAssists = xAExpected / Math.max(1, rules.assistPoints);
    rawBonusExpected = clamp(
      cleanSheetProb * 0.48 * bpsRel + expDefGoals * 1.2 + expDefAssists * 0.65 + pPlay * minsFracWhenPlaying * 0.01,
      0,
      pPlay * 1.45,
    );
  } else {
    const openPlayBonusBase = clamp(((bpsPer90 - 12.5) / 18.5) * minsFracWhenPlaying, 0, 1.15);
    const scoringBonusUpside =
      (xGExpected / Math.max(1, rules.goalPoints[position])) * (position === 'MID' ? 0.48 : 0.44) +
      (xAExpected / Math.max(1, rules.assistPoints)) * 0.14;
    rawBonusExpected = clamp(pPlay * openPlayBonusBase * 0.65 + scoringBonusUpside, 0, pPlay * 1.45);
  }
  const bonusMult = clamp(physicsScales.bonusScale[position] ?? 1.0, 0.65, 2.35);
  const bonusExpected = rawBonusExpected * bonusMult;
  const bonusSavesExpected = bonusExpected + savesExpected;

  const cardsExpected = -Math.abs(minsFrac * (yellowPer90 * Math.abs(rules.yellowCardPoints) + redPer90 * Math.abs(rules.redCardPoints)));
  // Analytic own-goal + non-scored penalty-miss tail EV (strictly <= 0, matching match simulator rates)
  const ogWeight = position === 'DEF' ? 4.0 : position === 'GKP' ? 1.5 : position === 'MID' ? 1.5 : 0.3;
  const ogEv = minsFrac * 0.028 * expectedTeamGA * (ogWeight / 25.5) * rules.ownGoalPoints;
  const penMissEv = position === 'GKP' ? 0 : minsFrac * 0.022 * clamp(xGPer90 / 1.35, 0, 0.38) * rules.penaltyMissPoints;
  const otherEv = -Math.abs(ogEv + penMissEv);

  const playedAll = history.filter((m) => m.minutes > 0);
  const consistencyPct = playedAll.length > 0 ? Math.round((playedAll.filter((m) => m.totalPoints >= 4).length / playedAll.length) * 100) : 28;

  const componentSum =
    appExpected + xGExpected + xAExpected + xCSExpected + defConExpected + savesExpected + bonusExpected + cardsExpected + otherEv;

  return {
    position, pPlay, pStart, p60Plus, expectedMinutes, avgMinsWhenPlaying, avgMinsWhen60Plus,
    appExpected, xGExpected, xAExpected, xCSExpected, expectedGCPenalty,
    defConExpected, defConProb, savesExpected, savesOnlyExpected, gkpPenSaveEv,
    rawBonusExpected, bonusExpected, bonusSavesExpected,
    consistencyPct, cardsExpected, otherEv, componentSum,
    xGPer90, xAPer90, xGCPer90, expectedTeamGA, cleanSheetProb, defConPer90, bpsPer90, savesPer90,
    yellowPer90, redPer90, oppAttackFactor, attackMatchupMult, restDays: teamRest.restDays,
    matchesLast14Days: teamRest.matchesLast14Days, hasMultiSeasonPrior: Boolean(multiSeasonPrior),
    dcAlpha, oppDcMult, goalMult, assistMult, bonusMult, finishingMult,
    liveAvailabilityFactor: avail,
  };
}

/**
 * Task 1: Identifies former regulars returning after missing the last 4 GWs:
 *   - No minutes in [cutoffEvent - 4, cutoffEvent - 1]
 *   - At least 4 earlier appearances (minutes > 0)
 *   - Started >= 75% of the matches in the 8 GWs ending at their last appearance (min 4 matches)
 */
export function isReturningRegularPlayer(
  priorMatches: HistoricalPlayerMatch[],
  cutoffEvent: number,
): boolean {
  let hasRecent = false;
  let totalApps = 0;
  let lastAppEv = -1;
  for (const m of priorMatches) {
    if (m.event >= cutoffEvent || m.minutes <= 0) continue;
    if (m.event >= cutoffEvent - 4) {
      hasRecent = true;
      break;
    }
    totalApps++;
    if (m.event > lastAppEv) lastAppEv = m.event;
  }
  if (hasRecent || totalApps < 4 || lastAppEv < 1) return false;
  let winCount = 0;
  let winStarts = 0;
  for (const m of priorMatches) {
    if (m.event >= cutoffEvent) continue;
    if (m.event >= lastAppEv - 7 && m.event <= lastAppEv) {
      winCount++;
      if (m.starts > 0) winStarts++;
    }
  }
  return winCount >= 4 && winStarts / winCount >= 0.75;
}

/**
 * Task 2: Single canonical minutes-to-points recomputation shared by normalizeClubStartProbs,
 * live serving (fplService.ts), eval-harness.ts, export-ml-dataset.ts, and replay-manager.ts.
 * Updates all minutes-dependent EV components consistently from (pPlay, pStart, p60Plus),
 * including clean recovery from old expectedMinutes === 0 without division-by-zero or NaN.
 */
export function recomputeFromMinutes(
  fv: FeatureVector,
  nextProbs: { pPlay: number; pStart: number; p60Plus: number },
  rules: SeasonScoringRules = FPL_2026_27_RULES,
): void {
  const position = fv.position;
  const maxStart = position === 'GKP' ? 0.985 : 0.97;
  const max60 = position === 'GKP' ? 0.985 : 0.96;

  const newPlay = clamp(nextProbs.pPlay, 0, 0.99);
  const newStart = clamp(Math.min(newPlay, nextProbs.pStart), 0, maxStart);
  const new60 = clamp(Math.min(newStart, nextProbs.p60Plus), 0, max60);
  const newCameo = Math.max(0, newPlay - new60);

  const oldMins = fv.expectedMinutes;
  const newMins =
    new60 * fv.avgMinsWhen60Plus +
    Math.max(0, newStart - new60) * 52 +
    Math.max(0, newPlay - newStart) * 20;

  fv.pPlay = newPlay;
  fv.pStart = newStart;
  fv.p60Plus = new60;
  fv.expectedMinutes = Number(newMins.toFixed(1));

  if (newPlay <= 1e-6 || newMins <= 1e-6) {
    fv.expectedMinutes = 0;
    fv.appExpected = 0;
    fv.xGExpected = 0;
    fv.xAExpected = 0;
    fv.cleanSheetProb = 0;
    fv.expectedGCPenalty = 0;
    fv.xCSExpected = 0;
    fv.defConProb = 0;
    fv.defConExpected = 0;
    fv.gkpPenSaveEv = 0;
    fv.savesOnlyExpected = 0;
    fv.savesExpected = 0;
    fv.rawBonusExpected = 0;
    fv.bonusExpected = 0;
    fv.bonusSavesExpected = 0;
    fv.cardsExpected = 0;
    fv.otherEv = 0;
    fv.componentSum = 0;
    return;
  }

  const minsFrac = newMins / 90;
  const m60Frac = clamp(fv.avgMinsWhen60Plus / 90, 0.72, 1.0);
  const mCameoFrac = 20 / 90;
  const minsFracWhenPlaying = clamp(newMins / (90 * newPlay), 0.13, 1.0);

  fv.appExpected = newPlay * rules.appearanceUnder60 + new60 * (rules.appearance60Plus - rules.appearanceUnder60);

  if (oldMins > 0.5) {
    const minsRatio = newMins / oldMins;
    fv.xGExpected *= minsRatio;
    fv.xAExpected *= minsRatio;
    fv.cardsExpected *= minsRatio;
    if (fv.otherEv !== undefined) fv.otherEv *= minsRatio;
  } else {
    // Clean physics recomputation when recovering from zeroed minutes (no NaN / zero-division)
    const finMult = fv.finishingMult ?? 1;
    const goalMult = fv.goalMult ?? 1;
    fv.xGExpected = fv.xGPer90 * minsFrac * rules.goalPoints[position] * fv.attackMatchupMult * finMult * goalMult;
    fv.xAExpected = fv.xAPer90 * minsFrac * rules.assistPoints * fv.attackMatchupMult * fv.assistMult;
    fv.cardsExpected =
      -Math.abs(minsFrac * (fv.yellowPer90 * Math.abs(rules.yellowCardPoints) + fv.redPer90 * Math.abs(rules.redCardPoints)));
    fv.otherEv = -Math.abs(minsFrac * 0.008 * Math.abs(rules.ownGoalPoints));
  }

  fv.cleanSheetProb = computeCleanSheetProb({ p60Plus: new60, expectedTeamGA: fv.expectedTeamGA });
  const gcStep = rules.goalsConcededPerPenalty[position];
  fv.expectedGCPenalty =
    gcStep > 0
      ? -(new60 * poissonFloorDiv(fv.expectedTeamGA * m60Frac, gcStep) + newCameo * poissonFloorDiv(fv.expectedTeamGA * mCameoFrac, gcStep))
      : 0;
  fv.xCSExpected = fv.cleanSheetProb * rules.cleanSheetPoints[position] + fv.expectedGCPenalty;

  const oppDcMult = fv.oppDcMult ?? clamp(fv.oppAttackFactor, 0.82, 1.25);
  fv.defConProb =
    position !== 'GKP'
      ? clamp(
          new60 * negBinTailProb(fv.defConPer90 * m60Frac * oppDcMult, rules.defConThreshold[position], fv.dcAlpha) +
            newCameo * negBinTailProb(fv.defConPer90 * mCameoFrac * oppDcMult, rules.defConThreshold[position], fv.dcAlpha),
          0,
          1,
        )
      : 0;
  fv.defConExpected = fv.defConProb * rules.defConPoints;

  const condSavesMean = computeExpectedGkpSaves90(fv.savesPer90, fv.expectedTeamGA);
  fv.gkpPenSaveEv = position === 'GKP' ? new60 * 0.011 * rules.penaltySavePoints : 0;
  fv.savesOnlyExpected =
    position === 'GKP'
      ? new60 * poissonFloorDiv(condSavesMean * m60Frac, rules.savesPerPoint) +
        newCameo * poissonFloorDiv(condSavesMean * mCameoFrac, rules.savesPerPoint)
      : 0;
  fv.savesExpected = fv.savesOnlyExpected + fv.gkpPenSaveEv;

  if (position === 'GKP') {
    fv.rawBonusExpected = clamp(
      fv.cleanSheetProb * (0.22 + 0.36 * Math.max(0, condSavesMean - 1.4)) + new60 * 0.025,
      0,
      newPlay * 1.45,
    );
  } else if (position === 'DEF') {
    const bpsRel = clamp(1 + (fv.bpsPer90 - 17.0) / 14.0, 0.55, 1.55);
    const expDefGoals = fv.xGExpected / Math.max(1, rules.goalPoints.DEF);
    const expDefAssists = fv.xAExpected / Math.max(1, rules.assistPoints);
    fv.rawBonusExpected = clamp(
      fv.cleanSheetProb * 0.48 * bpsRel + expDefGoals * 1.2 + expDefAssists * 0.65 + newPlay * minsFracWhenPlaying * 0.01,
      0,
      newPlay * 1.45,
    );
  } else {
    const openPlayBonusBase = clamp(((fv.bpsPer90 - 12.5) / 18.5) * minsFracWhenPlaying, 0, 1.15);
    const scoringBonusUpside =
      (fv.xGExpected / Math.max(1, rules.goalPoints[position])) * (position === 'MID' ? 0.48 : 0.44) +
      (fv.xAExpected / Math.max(1, rules.assistPoints)) * 0.14;
    fv.rawBonusExpected = clamp(newPlay * openPlayBonusBase * 0.65 + scoringBonusUpside, 0, newPlay * 1.45);
  }
  fv.bonusExpected = fv.rawBonusExpected * fv.bonusMult;
  fv.bonusSavesExpected = fv.bonusExpected + fv.savesExpected;
  fv.componentSum =
    fv.appExpected + fv.xGExpected + fv.xAExpected + fv.xCSExpected +
    fv.defConExpected + fv.savesExpected + fv.bonusExpected + fv.cardsExpected + (fv.otherEv ?? 0);
}

/**
 * Shared club-fixture pStart normalization used identically in BOTH walk-forward backtests
 * and live serving: softly rescales a club's outfield pStart sum toward 10 and GKP sum toward 1
 * (damped in [0.82, 1.18]), locking flagged players (liveAvailabilityFactor < 1) out of
 * upward rescaling so doubtful players are never inflated above their injury cap.
 */
export function normalizeClubStartProbs(
  entries: Array<{ position: Position; fv: FeatureVector }>,
  rules: SeasonScoringRules = FPL_2026_27_RULES,
  horizon = 1,
): void {
  const outList = entries.filter((e) => e.position !== 'GKP');
  const gkpList = entries.filter((e) => e.position === 'GKP');

  const rescale = (list: Array<{ position: Position; fv: FeatureVector }>, target: number) => {
    const active = list.filter((e) => e.fv.pStart > 1e-6 && e.fv.pPlay > 1e-6);
    const sumAll = active.reduce((s, e) => s + e.fv.pStart, 0);
    if (sumAll < target * 0.55 || active.length < target) return;
    // At horizon >= 2, do NOT inflate sumS < target back toward 10/1 (that undoes multi-week attrition).
    if (horizon >= 2 && sumAll <= target) return;

    const isFlagged = (fv: FeatureVector) => (fv.liveAvailabilityFactor ?? 1) < 0.99;
    const rescaleUp = sumAll < target;
    // When rescaling UP (sum < target), lock flagged players and redistribute only among healthy teammates.
    const pool = rescaleUp ? active.filter((e) => !isFlagged(e.fv)) : active;
    const lockedSum = rescaleUp ? active.filter((e) => isFlagged(e.fv)).reduce((s, e) => s + e.fv.pStart, 0) : 0;
    const poolSum = pool.reduce((s, e) => s + e.fv.pStart, 0);
    const effTarget = Math.max(0, target - lockedSum);
    if (pool.length === 0 || poolSum <= 1e-4) return;

    const rawRatio = effTarget / poolSum;
    const ratio = clamp(1 + 0.55 * (rawRatio - 1), 0.82, horizon >= 2 ? 1.0 : 1.18);
    if (Math.abs(ratio - 1) < 1e-4) return;

    for (const { position, fv } of pool) {
      const oldStart = Math.max(1e-4, fv.pStart);
      const newStart = clamp(fv.pStart * ratio, 0.005, position === 'GKP' ? 0.985 : 0.97);
      const scaleS = newStart / oldStart;
      const new60 = clamp(Math.min(newStart, fv.p60Plus * scaleS), 0, position === 'GKP' ? 0.985 : 0.96);
      const pCameoOld = Math.max(0, fv.pPlay - fv.pStart);
      const newPlay = clamp(newStart + pCameoOld, newStart, 0.99);
      recomputeFromMinutes(fv, { pPlay: newPlay, pStart: newStart, p60Plus: new60 }, rules);
    }
  };

  rescale(outList, 10);
  rescale(gkpList, 1);
}

export function effectiveSampleSize(weights: number[]): number {
  const sum = weights.reduce((s, w) => s + w, 0);
  const sumSq = weights.reduce((s, w) => s + w * w, 0);
  return sumSq > 1e-10 ? Math.round((sum * sum) / sumSq) : 0;
}

export function predictFromModel(model: PositionRidgeModel, fv: FeatureVector): { expectedPoints: number; breakdown: PointBreakdown } {
  if (fv.pPlay <= 0.001) {
    return {
      expectedPoints: 0,
      breakdown: { appearance: 0, xG: 0, xA: 0, xCS: 0, defCon: 0, bonusSaves: 0, cardsMomentum: 0 },
    };
  }

  return {
    expectedPoints: Number(clamp(fv.componentSum, 0, 25.0).toFixed(2)),
    breakdown: {
      appearance: round2(fv.appExpected),
      xG: round2(fv.xGExpected),
      xA: round2(fv.xAExpected),
      xCS: round2(fv.xCSExpected),
      defCon: round2(model.position === 'GKP' ? 0 : fv.defConExpected),
      bonusSaves: round2(fv.bonusSavesExpected),
      cardsMomentum: round2(fv.cardsExpected + (fv.otherEv ?? 0)),
    },
  };
}

export interface AnalyticPointDistribution {
  minPt: number;
  pmf: Float64Array;
  mean: number;
  p10: number;
  p90: number;
  pBlank2OrLess: number;
  pHaul10Plus: number;
  crps: (actual: number) => number;
}

function summarizeDiscretePmf(minPt: number, rawPmf: Float64Array): AnalyticPointDistribution {
  const len = rawPmf.length;
  const maxPt = minPt + len - 1;
  const pmf = new Float64Array(len);
  let total = 0;
  let mean = 0;
  for (let i = 0; i < len; i++) {
    const v = Math.max(0, rawPmf[i]);
    pmf[i] = v;
    total += v;
    mean += v * (i + minPt);
  }
  const cdf = new Float64Array(len);
  let run = 0;
  let p10 = 0;
  let p90 = 0;
  let pBlank2OrLess = 0;
  let pHaul10Plus = 0;
  let found10 = false;
  let found90 = false;
  for (let i = 0; i < len; i++) {
    if (total > 0) pmf[i] /= total;
    const x = i + minPt;
    if (x <= 2) pBlank2OrLess += pmf[i];
    if (x >= 10) pHaul10Plus += pmf[i];
    run += pmf[i];
    cdf[i] = run;
    if (!found10 && run >= 0.1) { p10 = x; found10 = true; }
    if (!found90 && run >= 0.9) { p90 = x; found90 = true; }
  }
  if (!found90) p90 = maxPt;
  mean = total > 0 ? mean / total : 0;

  const crps = (actual: number): number => {
    const actInt = Math.round(actual);
    let score = 0;
    for (let i = 0; i < len; i++) {
      const x = i + minPt;
      const diff = cdf[i] - (x >= actInt ? 1 : 0);
      score += diff * diff;
    }
    return score;
  };

  return {
    minPt,
    pmf,
    mean: round2(mean),
    p10,
    p90,
    pBlank2OrLess: round3(clamp(pBlank2OrLess, 0, 1)),
    pHaul10Plus: round3(clamp(pHaul10Plus, 0, 1)),
    crps,
  };
}

/**
 * Exact discrete PMF convolution for single, double, or blank gameweeks.
 */
export function convolveAnalyticDistributions(dists: AnalyticPointDistribution[]): AnalyticPointDistribution {
  if (dists.length === 0) {
    const zero = new Float64Array(1);
    zero[0] = 1;
    return summarizeDiscretePmf(0, zero);
  }
  if (dists.length === 1) return dists[0];

  let accMin = dists[0].minPt;
  let accPmf = dists[0].pmf;
  for (let d = 1; d < dists.length; d++) {
    const next = dists[d];
    const newMin = accMin + next.minPt;
    const newLen = accPmf.length + next.pmf.length - 1;
    const out = new Float64Array(newLen);
    for (let i = 0; i < accPmf.length; i++) {
      const pi = accPmf[i];
      if (pi <= 1e-12) continue;
      for (let j = 0; j < next.pmf.length; j++) {
        const pj = next.pmf[j];
        if (pj <= 1e-12) continue;
        out[i + j] += pi * pj;
      }
    }
    accMin = newMin;
    accPmf = out;
  }
  return summarizeDiscretePmf(accMin, accPmf);
}

/**
 * Fast h=1 analytic scenario-mixture discrete point distribution over [-4..28] pts.
 * Mixes 0-min, cameo (<60'), and 60+' minute scenarios with exact discrete Poisson/Bernoulli
 * convolutions (preserving CS/GC/bonus correlation on the 60+ scenario).
 */
export function computeAnalyticPointDistribution(
  fv: FeatureVector,
  rules: SeasonScoringRules = FPL_2026_27_RULES,
): AnalyticPointDistribution {
  const minPt = -4;
  const maxPt = 28;
  const len = maxPt - minPt + 1;
  const pmf = new Float64Array(len);
  const idxOf = (pt: number) => Math.max(0, Math.min(len - 1, pt - minPt));

  const pPlay = clamp(fv.pPlay, 0, 0.99);
  const p60 = clamp(fv.p60Plus, 0, pPlay);
  const pCameo = Math.max(0, pPlay - p60);
  const pZero = Math.max(0, 1 - pPlay);

  // Scenario 0: DNP (0 mins -> 0 pts)
  pmf[idxOf(0)] += pZero;

  const convolve = (dist: ArrayLike<number>, outcomes: Array<[number, number]>): Float64Array<ArrayBuffer> => {
    const out = new Float64Array(len);
    for (let i = 0; i < len; i++) {
      const pi = dist[i];
      if (pi <= 1e-12) continue;
      for (let k = 0; k < outcomes.length; k++) {
        const [delta, prob] = outcomes[k];
        if (prob <= 1e-12) continue;
        out[Math.max(0, Math.min(len - 1, i + delta))] += pi * prob;
      }
    }
    return out;
  };

  const poissonOutcomes = (lam: number, mult: number, maxK: number): Array<[number, number]> => {
    const m = Math.max(0, Math.min(10, lam));
    const out: Array<[number, number]> = [];
    let p = Math.exp(-m);
    let rem = 1;
    for (let k = 0; k < maxK; k++) {
      if (k > 0) p = (p * m) / k;
      out.push([k * mult, p]);
      rem -= p;
    }
    if (rem > 1e-9) out.push([maxK * mult, rem]);
    return out;
  };

  const pos = fv.position;
  const goalPts = rules.goalPoints[pos];
  const csPts = rules.cleanSheetPoints[pos];
  const gcStep = rules.goalsConcededPerPenalty[pos];
  const condGoal90 = Math.max(0, fv.xGPer90 * fv.attackMatchupMult * (fv.finishingMult ?? 1) * (fv.goalMult ?? 1));
  const condAssist90 = Math.max(0, fv.xAPer90 * fv.attackMatchupMult * fv.assistMult);
  const condSaves90 = pos === 'GKP' ? computeExpectedGkpSaves90(fv.savesPer90, fv.expectedTeamGA) : 0;
  const oppDcMult = fv.oppDcMult ?? clamp(fv.oppAttackFactor, 0.82, 1.25);

  const addScenario = (weight: number, is60: boolean, frac: number) => {
    if (weight <= 1e-6) return;
    let d = new Float64Array(len);
    d[idxOf(is60 ? rules.appearance60Plus : rules.appearanceUnder60)] = 1;

    // Goals & assists
    if (pos !== 'GKP' && condGoal90 * frac > 1e-4) {
      d = convolve(d, poissonOutcomes(condGoal90 * frac, goalPts, 4));
    }
    if (condAssist90 * frac > 1e-4) {
      d = convolve(d, poissonOutcomes(condAssist90 * frac, rules.assistPoints, 3));
    }

    // Correlated GA -> CS + GC penalty (+ CS-coupled GKP/DEF bonus)
    const lamGA = Math.max(0.05, Math.min(5.0, fv.expectedTeamGA * frac));
    const gaOut: Array<[number, number]> = [];
    let pGA = Math.exp(-lamGA);
    let remGA = 1;
    for (let k = 0; k <= 7; k++) {
      if (k > 0) pGA = (pGA * lamGA) / k;
      const prob = k === 7 ? Math.max(0, remGA) : pGA;
      remGA -= pGA;
      let delta = 0;
      if (is60 && k === 0) delta += csPts;
      if (gcStep > 0 && k >= gcStep) delta -= Math.floor(k / gcStep);
      gaOut.push([delta, prob]);
    }
    d = convolve(d, gaOut);

    // GKP saves (+1 per 3 saves) & penalty-save rare tail
    if (pos === 'GKP') {
      const lamS = Math.max(0.05, condSaves90 * frac);
      const sOut: Array<[number, number]> = [];
      let pS = Math.exp(-lamS);
      let remS = 1;
      for (let k = 0; k <= 12; k++) {
        if (k > 0) pS = (pS * lamS) / k;
        const prob = k === 12 ? Math.max(0, remS) : pS;
        remS -= pS;
        sOut.push([Math.floor(k / rules.savesPerPoint), prob]);
      }
      d = convolve(d, sOut);
      if (is60) d = convolve(d, [[0, 0.989], [rules.penaltySavePoints, 0.011]]);
    }

    // DefCon (+2 Bernoulli)
    if (pos !== 'GKP') {
      const pDc = negBinTailProb(fv.defConPer90 * frac * oppDcMult, rules.defConThreshold[pos], fv.dcAlpha);
      if (pDc > 1e-5) d = convolve(d, [[0, 1 - pDc], [rules.defConPoints, pDc]]);
    }

    // Yellow & red cards + analytic own-goal / penalty-miss tail
    const pY = clamp(fv.yellowPer90 * frac, 0, 0.9);
    const pR = clamp(fv.redPer90 * frac, 0, 0.2);
    if (pY > 1e-5) d = convolve(d, [[0, 1 - pY], [rules.yellowCardPoints, pY]]);
    if (pR > 1e-5) d = convolve(d, [[0, 1 - pR], [rules.redCardPoints, pR]]);
    const ogWeight = pos === 'DEF' ? 4.0 : pos === 'GKP' ? 1.5 : pos === 'MID' ? 1.5 : 0.3;
    const pOg = clamp(0.028 * fv.expectedTeamGA * (ogWeight / 25.5) * frac, 0, 0.1);
    if (pOg > 1e-5) d = convolve(d, [[0, 1 - pOg], [rules.ownGoalPoints, pOg]]);
    if (pos !== 'GKP') {
      const pPm = clamp(0.022 * clamp(fv.xGPer90 / 1.35, 0, 0.38) * frac, 0, 0.08);
      if (pPm > 1e-5) d = convolve(d, [[0, 1 - pPm], [rules.penaltyMissPoints, pPm]]);
    }

    // Bonus (0..3 discrete distribution matching expected bonus in this scenario)
    const expB = clamp(pPlay > 0.01 ? (fv.bonusExpected / pPlay) * (is60 ? 1.05 : 0.2) : 0, 0, 2.4);
    if (expB > 1e-4) {
      const p3 = clamp(expB * 0.18, 0, 0.45);
      const p2 = clamp(expB * 0.15, 0, 0.35);
      const p1 = clamp(expB - 3 * p3 - 2 * p2, 0, Math.max(0, 1 - p3 - p2));
      const p0 = Math.max(0, 1 - p1 - p2 - p3);
      d = convolve(d, [[0, p0], [1, p1], [2, p2], [3, p3]]);
    }

    for (let i = 0; i < len; i++) pmf[i] += weight * d[i];
  };

  addScenario(pCameo, false, 20 / 90);
  addScenario(p60, true, clamp(fv.avgMinsWhen60Plus / 90, 0.72, 1.0));

  // Normalize & build CDF for quantiles + exact discrete CRPS
  return summarizeDiscretePmf(minPt, pmf);
}

/**
 * Single shared fixture-level scoring entry point used identically by BOTH live predictions
 * and walk-forward backtests to guarantee exact parity from identical inputs.
 */
export function scoreFixturePrediction(
  model: PositionRidgeModel,
  fv: FeatureVector,
): { expectedPoints: number; breakdown: PointBreakdown; cleanSheetProb: number } {
  const { expectedPoints, breakdown } = predictFromModel(model, fv);
  return { expectedPoints, breakdown, cleanSheetProb: computeCleanSheetProb(fv) };
}

function linearCalibrationSlope(preds: number[], actuals: number[]): number {
  const n = preds.length;
  if (n < 20) return 1;
  const meanP = preds.reduce((s, v) => s + v, 0) / n;
  const meanY = actuals.reduce((s, v) => s + v, 0) / n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) {
    const dp = preds[i] - meanP;
    num += dp * (actuals[i] - meanY);
    den += dp * dp;
  }
  return den > 1e-6 ? round3(num / den) : 1;
}

export function spearmanCorrelation(a: number[], b: number[]): number {
  const n = a.length;
  if (n < 3) return 0;
  const rank = (arr: number[]) => {
    const indexed = arr.map((v, i) => ({ v, i })).sort((x, y) => x.v - y.v);
    const ranks = new Array<number>(n);
    let i = 0;
    while (i < n) {
      let j = i;
      while (j + 1 < n && indexed[j + 1].v === indexed[i].v) j++;
      const avg = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) ranks[indexed[k].i] = avg;
      i = j + 1;
    }
    return ranks;
  };
  const ra = rank(a);
  const rb = rank(b);
  const meanA = ra.reduce((s, v) => s + v, 0) / n;
  const meanB = rb.reduce((s, v) => s + v, 0) / n;
  let num = 0, denA = 0, denB = 0;
  for (let i = 0; i < n; i++) {
    const da = ra[i] - meanA;
    const db = rb[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  const den = Math.sqrt(denA * denB);
  return den > 1e-10 ? Number((num / den).toFixed(3)) : 0;
}

export function pairedGwBootstrapRmseDiff(
  gwGroups: Array<{ sqErrA: number[]; sqErrB: number[] }>,
  iterations = 400,
): [number, number] {
  const G = gwGroups.length;
  if (G < 3) return [0, 0];
  const rand = mulberry32(20261227);
  const diffs: number[] = [];
  for (let b = 0; b < iterations; b++) {
    let sumA = 0, sumB = 0, n = 0;
    for (let k = 0; k < G; k++) {
      const grp = gwGroups[Math.floor(rand() * G)];
      for (let i = 0; i < grp.sqErrA.length; i++) {
        sumA += grp.sqErrA[i];
        sumB += grp.sqErrB[i];
        n++;
      }
    }
    if (n > 0) diffs.push(Math.sqrt(sumA / n) - Math.sqrt(sumB / n));
  }
  diffs.sort((a, b) => a - b);
  return [round3(diffs[Math.floor(diffs.length * 0.025)] ?? 0), round3(diffs[Math.floor(diffs.length * 0.975)] ?? 0)];
}

function bootstrapBiasCI(gwGroups: Array<{ errs: number[] }>, iterations = 400): [number, number] {
  const G = gwGroups.length;
  if (G < 3) return [0, 0];
  const rand = mulberry32(20261228);
  const biases: number[] = [];
  for (let b = 0; b < iterations; b++) {
    let sum = 0, n = 0;
    for (let k = 0; k < G; k++) {
      const grp = gwGroups[Math.floor(rand() * G)];
      for (let i = 0; i < grp.errs.length; i++) { sum += grp.errs[i]; n++; }
    }
    if (n > 0) biases.push(sum / n);
  }
  biases.sort((a, b) => a - b);
  return [round3(biases[Math.floor(biases.length * 0.025)] ?? 0), round3(biases[Math.floor(biases.length * 0.975)] ?? 0)];
}

export interface WalkForwardEvalRow {
  event: number;
  playerId: number;
  position: Position;
  pred: number;
  baselineLast5: number;
  y: number;
  fv: FeatureVector;
  match: HistoricalPlayerMatch;
}

export interface WalkForwardResult {
  evalRows?: WalkForwardEvalRow[];
  models: Record<Position, PositionRidgeModel>;
  physicsScales: PhysicsScales;
  minutesModel: MinutesLogisticModel | null;
  dixonColesRho: number;
  auditRows: GameweekAuditRow[];
  positionFactors: Record<Position, PositionModelFactors>;
  positionCalibration: PositionCalibrationRow[];
  calibrationBands: CalibrationBandRow[];
  componentAudit: ComponentBiasRow[];
  summary: {
    modelName: string;
    selectedReason: string;
    rmse: number;
    exactRmse?: number;
    baselineRmse: number;
    rmseDelta: number;
    bootstrapVsBaseCI95: [number, number];
    bootstrapTopBandBiasCI95: [number, number];
    within2Pct: number;
    baselineWithin2Pct: number;
    medAE: number;
    mae: number;
    spearman: number;
    top5CapturePct: number;
    captainRawPtsAvg: number;
    captainBonusAvg: number;
    captainPtsAvg: number;
    calibrationBias: number;
    calibrationSlope: number;
    brierStart: number;
    brier60Plus: number;
    brierCleanSheet: number;
    brierHaul10: number;
    brierDefCon: number;
    brierDetails: BrierMetricDetail[];
    updateCount: number;
    evalRowCount: number;
  };
}

/**
 * Computes strictly pre-deadline assist conversion and bonus scaling (matching actual rawBonusExpected!)
 * from rows strictly before cutoffGW. Zero leakage.
 */
export function estimatePreDeadlineScales(
  priorMatches: HistoricalPlayerMatch[],
  priorRawBonusPredsByPos: Record<Position, { predSum: number; actSum: number }>,
): PhysicsScales {
  const positions: Position[] = ['GKP', 'DEF', 'MID', 'FWD'];
  const goalConversion: Record<Position, number> = { GKP: 1, DEF: 1, MID: 1, FWD: 1 };
  const assistConversion: Record<Position, number> = { GKP: 1, DEF: 1, MID: 1, FWD: 1 };
  const bonusScale: Record<Position, number> = { GKP: 1, DEF: 1, MID: 1, FWD: 1 };

  for (const pos of positions) {
    const posRows = priorMatches.filter((m) => m.position === pos && m.minutes > 0);
    if (pos !== 'GKP') {
      const actG = posRows.reduce((s, m) => s + m.goalsScored, 0);
      const xGS = posRows.reduce((s, m) => s + m.xG, 0);
      // Bayesian shrinkage toward 1.0 with pseudo-count 25 xG (corrects structural DEF G/xG < 1)
      goalConversion[pos] = round3(clamp((actG + 25) / (xGS + 25), 0.72, 1.15));
    }

    const actA = posRows.reduce((s, m) => s + m.assists, 0);
    const xAS = posRows.reduce((s, m) => s + m.xA, 0);
    // Bayesian shrinkage toward 1.0 with pseudo-count 15 xA
    assistConversion[pos] = round3(clamp((actA + 15) / (xAS + 15), 0.85, 2.2));

    const bAcc = priorRawBonusPredsByPos[pos];
    // Shrink bonus scale against ACTUAL model rawBonusExpected (smaller pseudo-count for GKP sample size)
    const bonusPrior = pos === 'GKP' ? 10 : 25;
    bonusScale[pos] = round3(clamp((bAcc.actSum + bonusPrior) / (bAcc.predSum + bonusPrior), 0.65, 2.35));
  }
  return { goalConversion, assistConversion, bonusScale };
}

export function runWalkForwardBacktest(params: {
  allMatches: HistoricalPlayerMatch[];
  fixtures: FixtureRecord[];
  playerNames: Map<number, string>;
  teamIds: number[];
  latestGW: number;
  isLiveGWInProgress: boolean;
  window: TimeWindow;
  multiSeasonPriorsByPlayerId?: Map<number, MultiSeasonPlayerPrior>;
  defConDispersions?: Record<Position, number>;
  priorSeasonTeamStrengths?: Map<number, TeamStrengths>;
  /** Offline evaluation only: return every out-of-sample row (prediction, features, outcome). */
  collectEvalRows?: boolean;
  /** Ongoing live GW to audit provisionally (started/finished fixtures only) without contaminating finalized fit or summary KPIs. */
  liveAuditGW?: number | null;
}): WalkForwardResult {
  const {
    allMatches, fixtures, playerNames, teamIds, latestGW, isLiveGWInProgress, window,
    multiSeasonPriorsByPlayerId, defConDispersions = DEFAULT_DEFCON_DISPERSION,
    priorSeasonTeamStrengths, collectEvalRows = false, liveAuditGW = null,
  } = params;
  const evalRowsOut: WalkForwardEvalRow[] = [];
  const cfg = windowConfig(window);
  const positions: Position[] = ['GKP', 'DEF', 'MID', 'FWD'];
  const rules = FPL_2026_27_RULES;

  const byPlayer = new Map<number, HistoricalPlayerMatch[]>();
  for (const m of allMatches) {
    const arr = byPlayer.get(m.playerId);
    if (arr) arr.push(m);
    else byPlayer.set(m.playerId, [m]);
  }
  const fixturesByEvent = new Map<number, FixtureRecord[]>();
  for (const f of fixtures) {
    if (f.event === null) continue;
    const arr = fixturesByEvent.get(f.event);
    if (arr) arr.push(f);
    else fixturesByEvent.set(f.event, [f]);
  }

  const hasOfficialFixtures = fixtures.some((f) => isFixtureOfficial(f));
  const matchXGIndex = buildTeamMatchXGIndex(fixtures, allMatches);
  const strengthsCacheV5 = new Map<number, Map<number, TeamStrengths>>();
  const getStrengthsV5 = (gw: number) => {
    const cached = strengthsCacheV5.get(gw);
    if (cached) return cached;
    // Strictly pre-deadline & official-finality gated when official fixtures exist
    const s = computeTeamStrengthsPreDeadline(
      fixtures, gw, teamIds, cfg.fitDecay, priorSeasonTeamStrengths, matchXGIndex, 0.65, hasOfficialFixtures,
    );
    strengthsCacheV5.set(gw, s);
    return s;
  };

  interface EvalRow {
    event: number;
    playerId: number;
    position: Position;
    fv5: FeatureVector;
    y: number;
    baselineLast5: number;
    match: HistoricalPlayerMatch;
  }

  // Track cumulative rawBonusExpected per position strictly pre-deadline
  const bonusPredAccV5: Record<Position, { predSum: number; actSum: number }> = {
    GKP: { predSum: 0, actSum: 0 }, DEF: { predSum: 0, actSum: 0 }, MID: { predSum: 0, actSum: 0 }, FWD: { predSum: 0, actSum: 0 },
  };
  const minLogRows: Array<{ gw: number; x: number[]; started: 0 | 1; played60: 0 | 1; played: 0 | 1 }> = [];
  const minLogRowsByBucket: Record<number, Array<{ targetGw: number; x: number[]; started: 0 | 1; played60: 0 | 1; played: 0 | 1 }>> = {
    2: [],
    3: [],
    5: [],
  };
  const byEventAll = new Map<number, HistoricalPlayerMatch[]>();
  const byEventPlayerMap = new Map<number, Map<number, HistoricalPlayerMatch>>();
  for (const m of allMatches) {
    const arr = byEventAll.get(m.event);
    if (arr) arr.push(m);
    else byEventAll.set(m.event, [m]);
    let pMap = byEventPlayerMap.get(m.event);
    if (!pMap) {
      pMap = new Map<number, HistoricalPlayerMatch>();
      byEventPlayerMap.set(m.event, pMap);
    }
    pMap.set(m.playerId, m);
  }

  const allRows: EvalRow[] = [];
  const scalesByGWV5 = new Map<number, PhysicsScales>();
  const teamRestCache = new Map<string, ReturnType<typeof computeTeamRestStats>>();
  const priorAll: HistoricalPlayerMatch[] = [...(byEventAll.get(1) ?? [])];

  for (let gw = 2; gw <= latestGW; gw++) {
    const scalesV5 = estimatePreDeadlineScales(priorAll, bonusPredAccV5);
    scalesByGWV5.set(gw, scalesV5);

    const minutesModelGW =
      gw >= 4 && minLogRows.length >= 150
        ? fitMinutesLogisticModel(
            minLogRows.map((r) => ({
              x: r.x,
              started: r.started,
              played60: r.played60,
              played: r.played,
              weight: Math.pow(cfg.fitDecay, Math.max(0, gw - 1 - r.gw)),
            })),
            14,
          )
        : null;

    const gwStrengths = getStrengthsV5(gw);
    const teammatesAheadMap = computeTeammatesAheadPosMap(priorAll, gw);
    const gwMatches = byEventAll.get(gw) ?? [];
    const prevGwCompleted = (fixturesByEvent.get(gw - 1) ?? []).filter((f) => isFixtureComplete(f));
    const teamsPlayedPrevGW = new Set<number>();
    for (const f of prevGwCompleted) {
      teamsPlayedPrevGW.add(f.teamH);
      teamsPlayedPrevGW.add(f.teamA);
    }

    const gwBuiltRows: EvalRow[] = [];
    for (const m of gwMatches) {
      const pHist = byPlayer.get(m.playerId) ?? [];
      const prior = pHist.filter((h) => h.event < m.event);
      if (prior.length === 0) continue;
      if (!prior.some((h) => h.event >= m.event - 4 && h.minutes > 0)) continue;

      const msPrior = multiSeasonPriorsByPlayerId?.get(m.playerId) ?? null;
      const fv5 = extractPlayerFixtureFeatures({
        playerId: m.playerId,
        teamId: m.teamId,
        position: m.position,
        opponentId: m.opponentId,
        wasHome: m.wasHome,
        cutoffEvent: m.event,
        targetKickoffTime: m.kickoffTime,
        priorMatches: prior,
        teamStrengths: gwStrengths,
        fixtures,
        window,
        multiSeasonPrior: msPrior,
        defConDispersions,
        physicsScales: scalesV5,
        minutesModel: minutesModelGW,
        teamRestCache,
        horizon: 1,
        teammatesAheadPosMins: teammatesAheadMap.get(m.playerId) ?? 0,
      });

      const priorDesc = [...prior].sort((a, b) => b.event - a.event);
      const recent5 = priorDesc.slice(0, 5);
      const baselineLast5 = recent5.reduce((s, h) => s + h.totalPoints, 0) / recent5.length;

      const row: EvalRow = {
        event: m.event,
        playerId: m.playerId,
        position: m.position,
        fv5,
        y: m.totalPoints,
        baselineLast5,
        match: m,
      };
      gwBuiltRows.push(row);

      const teamPlayedPrevGW = prevGwCompleted.length > 0 ? teamsPlayedPrevGW.has(m.teamId) : true;
      const xLog = extractMinutesLogisticFeatures({
        historyDesc: priorDesc,
        cutoffEvent: m.event,
        position: m.position,
        wasHome: m.wasHome,
        restDays: fv5.restDays,
        multiSeasonPrior: msPrior,
        teamPlayedPrevGW,
        teammatesAheadPosMins: teammatesAheadMap.get(m.playerId) ?? 0,
      });
      minLogRows.push({
        gw: m.event,
        x: xLog,
        started: m.starts > 0 ? 1 : 0,
        played60: m.minutes >= 60 ? 1 : 0,
        played: m.minutes > 0 ? 1 : 0,
      });
      // Populate multi-horizon minutes training buckets (h=2, h=3..4, h=5..6)
      for (const h of [2, 3, 4, 5, 6]) {
        const targetGw = m.event + h - 1;
        if (targetGw > latestGW) continue;
        const tm = byEventPlayerMap.get(targetGw)?.get(m.playerId);
        if (!tm) continue;
        const bucket = horizonBucketOf(h);
        minLogRowsByBucket[bucket]?.push({
          targetGw,
          x: xLog,
          started: tm.starts > 0 ? 1 : 0,
          played60: tm.minutes >= 60 ? 1 : 0,
          played: tm.minutes > 0 ? 1 : 0,
        });
      }
    }

    // Club-level pStart normalization (damped toward 1 GKP + 10 outfield per fixture, identical to live serving)
    if (gwBuiltRows.length > 0) {
      const byClubFx = new Map<string, Array<{ position: Position; fv: FeatureVector }>>();
      for (const r of gwBuiltRows) {
        const key = `${r.match.teamId}:${r.match.opponentId}:${r.match.wasHome ? 1 : 0}`;
        const arr = byClubFx.get(key);
        if (arr) arr.push({ position: r.position, fv: r.fv5 });
        else byClubFx.set(key, [{ position: r.position, fv: r.fv5 }]);
      }
      for (const clubEntries of byClubFx.values()) {
        normalizeClubStartProbs(clubEntries, rules);
      }
    }

    for (const r of gwBuiltRows) {
      bonusPredAccV5[r.position].predSum += r.fv5.rawBonusExpected;
      bonusPredAccV5[r.position].actSum += Math.min(3, Math.max(0, r.match.bonus));
      allRows.push(r);
    }
    for (const m of gwMatches) priorAll.push(m);
  }

  const finalScalesV5 = estimatePreDeadlineScales(priorAll, bonusPredAccV5);
  const finalMinutesModel =
    minLogRows.length >= 150
      ? fitMinutesLogisticModel(
          minLogRows.map((r) => ({
            x: r.x,
            started: r.started,
            played60: r.played60,
            played: r.played,
            weight: Math.pow(cfg.fitDecay, Math.max(0, latestGW - r.gw)),
          })),
          14,
        )
      : null;
  if (finalMinutesModel) {
    const fitH = (bucket: number) => {
      const eligible = minLogRowsByBucket[bucket].filter((r) => r.targetGw <= latestGW);
      if (eligible.length < 150) return null;
      return fitMinutesLogisticModel(
        eligible.map((r) => ({
          x: r.x, started: r.started, played60: r.played60, played: r.played,
          weight: Math.pow(cfg.fitDecay, Math.max(0, latestGW - r.targetGw)),
        })),
        14,
      );
    };
    const m2 = fitH(2);
    const m3 = fitH(3);
    const m5 = fitH(5);
    finalMinutesModel.byHorizon = {
      ...(m2 ? { 2: m2 } : {}),
      ...(m3 ? { 3: m3 } : {}),
      ...(m5 ? { 5: m5 } : {}),
    };
  }
  const finalStrengthsV5 = getStrengthsV5(latestGW + 1);
  const dixonColesRho = estimateDixonColesRho(fixtures, latestGW + 1, finalStrengthsV5, hasOfficialFixtures);

  const fitV5PhysicsModel = (cutoffGW: number): Record<Position, PositionRidgeModel> => {
    const out = {} as Record<Position, PositionRidgeModel>;
    const sc = scalesByGWV5.get(cutoffGW) ?? finalScalesV5;
    for (const pos of positions) {
      const subset = allRows.filter((r) => r.position === pos && r.event < cutoffGW);
      const ws = subset.map((r) => Math.pow(cfg.fitDecay, Math.max(0, cutoffGW - 1 - r.event)));
      out[pos] = {
        position: pos,
        weights: [],
        intercept: 0,
        lambda: 0,
        decay: cfg.fitDecay,
        trainRows: subset.length,
        effectiveSampleSize: effectiveSampleSize(ws),
        mode: 'v5_physics',
        defConDispersion: defConDispersions[pos] ?? DEFAULT_DEFCON_DISPERSION[pos],
        goalConversion: sc.goalConversion[pos],
        assistConversion: sc.assistConversion[pos],
        bonusScale: sc.bonusScale[pos],
      };
    }
    return out;
  };

  // Track primary v5 predictions and zero-cost Last-5 reference on identical walk-forward rows
  const allPredsV5: number[] = [];
  const allPredsBase: number[] = [];
  const allActuals: number[] = [];
  const gwCapV5: number[] = [];
  const gwBootVsBase: Array<{ sqErrA: number[]; sqErrB: number[] }> = [];
  const gwBootTopBand: Array<{ errs: number[] }> = [];

  const posStats: Record<Position, { preds: number[]; actuals: number[]; cardsSum: number; gcSum: number; defConSum: number; savesSum: number; bonusSum: number }> = {
    GKP: { preds: [], actuals: [], cardsSum: 0, gcSum: 0, defConSum: 0, savesSum: 0, bonusSum: 0 },
    DEF: { preds: [], actuals: [], cardsSum: 0, gcSum: 0, defConSum: 0, savesSum: 0, bonusSum: 0 },
    MID: { preds: [], actuals: [], cardsSum: 0, gcSum: 0, defConSum: 0, savesSum: 0, bonusSum: 0 },
    FWD: { preds: [], actuals: [], cardsSum: 0, gcSum: 0, defConSum: 0, savesSum: 0, bonusSum: 0 },
  };
  const compAcc: Record<string, { pred: number; act: number }> = {
    Appearance: { pred: 0, act: 0 },
    Goals: { pred: 0, act: 0 },
    Assists: { pred: 0, act: 0 },
    'Clean Sheet': { pred: 0, act: 0 },
    'Goals Conceded': { pred: 0, act: 0 },
    'Saves (GKP)': { pred: 0, act: 0 },
    'Pen/OG (Net)': { pred: 0, act: 0 },
    Bonus: { pred: 0, act: 0 },
    Cards: { pred: 0, act: 0 },
    'Def-Con': { pred: 0, act: 0 },
  };
  const brierAcc = { start: { sum: 0, pos: 0 }, min60: { sum: 0, pos: 0 }, cs: { sum: 0, pos: 0, n: 0 }, defCon: { sum: 0, pos: 0, n: 0 }, haul10: { sum: 0, pos: 0 } };
  const auditRows: GameweekAuditRow[] = [];
  let totalEval = 0;

  const startGW = Math.min(4, Math.max(2, latestGW));
  for (let gw = startGW; gw <= latestGW; gw++) {
    const gwRows = allRows.filter((r) => r.event === gw);
    const gwFixtures = fixturesByEvent.get(gw) ?? [];
    const fixturesFinished = gwFixtures.filter((f) => isFixtureComplete(f)).length;
    const postponedCount = gwFixtures.filter((f) => f.kickoffTime === null).length;
    if (gwRows.length < 20) continue;

    const mV5 = fitV5PhysicsModel(gw);
    const gPredV5: number[] = [];
    const gAct: number[] = [];
    const sqV5: number[] = [];
    const sqBase: number[] = [];
    const topErr: number[] = [];
    const scoredV5: Array<{ id: number; name: string; proj: number; nextGwXPts: number; pPlay: number; actual: number; mins: number }> = [];

    for (const r of gwRows) {
      const p5Phys = predictFromModel(mV5[r.position], r.fv5).expectedPoints;
      const pBase = r.baselineLast5;
      if (collectEvalRows) {
        evalRowsOut.push({ event: r.event, playerId: r.playerId, position: r.position, pred: p5Phys, baselineLast5: pBase, y: r.y, fv: r.fv5, match: r.match });
      }

      gPredV5.push(p5Phys);
      gAct.push(r.y);
      allPredsV5.push(p5Phys);
      allPredsBase.push(pBase);
      allActuals.push(r.y);

      sqV5.push((p5Phys - r.y) ** 2);
      sqBase.push((pBase - r.y) ** 2);
      if (p5Phys >= 4.5) topErr.push(p5Phys - r.y);
      posStats[r.position].preds.push(p5Phys);
      posStats[r.position].actuals.push(r.y);
      posStats[r.position].cardsSum += r.fv5.cardsExpected;
      posStats[r.position].gcSum += r.fv5.expectedGCPenalty;
      posStats[r.position].defConSum += r.fv5.defConExpected;
      posStats[r.position].savesSum += r.fv5.savesOnlyExpected ?? r.fv5.savesExpected;
      posStats[r.position].bonusSum += r.fv5.bonusExpected;

      // Component calibration audit (production v5 vs actual)
      const gcStep = rules.goalsConcededPerPenalty[r.position];
      const actApp = r.match.minutes >= 60 ? 2 : r.match.minutes > 0 ? 1 : 0;
      const actGoals = r.match.goalsScored * rules.goalPoints[r.position];
      const actAssists = r.match.assists * 3;
      const actCS = r.match.minutes >= 60 && r.match.cleanSheets > 0 ? rules.cleanSheetPoints[r.position] : 0;
      const actGC = gcStep > 0 ? -Math.floor(r.match.goalsConceded / gcStep) : 0;
      const actSaves = r.position === 'GKP' ? Math.floor(r.match.saves / 3) : 0;
      const actBonus = Math.min(3, Math.max(0, r.match.bonus));
      const actCards = -r.match.yellowCards - 3 * r.match.redCards;
      const actDefCon = r.match.defCon >= rules.defConThreshold[r.position] ? 2 : 0;
      const hasExactPenOg =
        r.match.penaltiesSaved !== undefined || r.match.ownGoals !== undefined || r.match.penaltiesMissed !== undefined;
      const actPenOg = hasExactPenOg
        ? (r.match.penaltiesSaved ?? 0) * rules.penaltySavePoints +
          (r.match.ownGoals ?? 0) * rules.ownGoalPoints +
          (r.match.penaltiesMissed ?? 0) * rules.penaltyMissPoints
        : r.y - (actApp + actGoals + actAssists + actCS + actGC + actSaves + actBonus + actCards + actDefCon);

      compAcc.Appearance.pred += r.fv5.appExpected;
      compAcc.Appearance.act += actApp;
      compAcc.Goals.pred += r.fv5.xGExpected;
      compAcc.Goals.act += actGoals;
      compAcc.Assists.pred += r.fv5.xAExpected;
      compAcc.Assists.act += actAssists;
      compAcc['Clean Sheet'].pred += r.fv5.cleanSheetProb * rules.cleanSheetPoints[r.position];
      compAcc['Clean Sheet'].act += actCS;
      compAcc['Goals Conceded'].pred += r.fv5.expectedGCPenalty;
      compAcc['Goals Conceded'].act += actGC;
      compAcc['Saves (GKP)'].pred += r.fv5.savesOnlyExpected ?? r.fv5.savesExpected;
      compAcc['Saves (GKP)'].act += actSaves;
      compAcc['Pen/OG (Net)'].pred += (r.fv5.gkpPenSaveEv ?? 0) + (r.fv5.otherEv ?? 0);
      compAcc['Pen/OG (Net)'].act += actPenOg;
      compAcc.Bonus.pred += r.fv5.bonusExpected;
      compAcc.Bonus.act += actBonus;
      compAcc.Cards.pred += r.fv5.cardsExpected;
      compAcc.Cards.act += actCards;
      compAcc['Def-Con'].pred += r.fv5.defConExpected;
      compAcc['Def-Con'].act += actDefCon;

      // Brier scoring using unified shared helpers on v5 primary
      const actStart = r.match.starts > 0 ? 1 : 0;
      const act60 = r.match.minutes >= 60 ? 1 : 0;
      const actHaul = r.y >= 10 ? 1 : 0;
      brierAcc.start.sum += (r.fv5.pStart - actStart) ** 2; brierAcc.start.pos += actStart;
      brierAcc.min60.sum += (r.fv5.p60Plus - act60) ** 2; brierAcc.min60.pos += act60;
      if (r.position === 'GKP' || r.position === 'DEF') {
        const pCs = r.fv5.cleanSheetProb;
        const actCs = r.match.cleanSheets > 0 && r.match.minutes >= 60 ? 1 : 0;
        brierAcc.cs.sum += (pCs - actCs) ** 2; brierAcc.cs.pos += actCs; brierAcc.cs.n++;
      }
      if (r.position !== 'GKP') {
        const actDc = r.match.defCon >= rules.defConThreshold[r.position] ? 1 : 0;
        brierAcc.defCon.sum += (r.fv5.defConProb - actDc) ** 2; brierAcc.defCon.pos += actDc; brierAcc.defCon.n++;
      }
      const pHaul = computeHaul10Prob(p5Phys, r.fv5.pPlay, r.position);
      brierAcc.haul10.sum += (pHaul - actHaul) ** 2; brierAcc.haul10.pos += actHaul;
      totalEval++;

      scoredV5.push({ id: r.playerId, name: playerNames.get(r.playerId) ?? `#${r.playerId}`, proj: p5Phys, nextGwXPts: p5Phys, pPlay: r.fv5.pPlay, actual: r.y, mins: r.match.minutes });
    }

    gwBootVsBase.push({ sqErrA: sqV5, sqErrB: sqBase });
    if (topErr.length > 0) gwBootTopBand.push({ errs: topErr });

    const byProj = [...scoredV5].sort((a, b) => b.proj - a.proj);
    const pair = selectAnalyticalCaptainPair(byProj);
    gwCapV5.push(pair ? (pair.captain.mins > 0 ? pair.captain.actual : pair.viceCaptain.actual) : 0);

    const absErr = gPredV5.map((p, i) => Math.abs(p - gAct[i]));
    const byActual = [...scoredV5].sort((a, b) => b.actual - a.actual);
    const actualTop15 = new Set(byActual.slice(0, 15).map((p) => p.name));
    const top5Hits = byProj.slice(0, 5).filter((p) => actualTop15.has(p.name)).length;
    const isLive = isLiveGWInProgress && fixturesFinished < gwFixtures.length && gw === latestGW;
    const gwWithin2 = round1((absErr.filter((e) => e <= 2).length / gwRows.length) * 100);
    const gwMedAE = round2(median(absErr));

    auditRows.push({
      gw, isLive, postponedCount, fixturesPlayed: fixturesFinished, fixturesTotal: gwFixtures.length,
      activePlayers: gwRows.length, totalSquadPlayers: allMatches.filter((m) => m.event === gw).length,
      preWithin2Pct: gwWithin2,
      preMedAE: gwMedAE,
      rmse: round2(Math.sqrt(sqV5.reduce((s, v) => s + v, 0) / gwRows.length)),
      baselineRmse: round2(Math.sqrt(sqBase.reduce((s, v) => s + v, 0) / gwRows.length)),
      mae: round2(absErr.reduce((s, v) => s + v, 0) / gwRows.length),
      spearman: spearmanCorrelation(gPredV5, gAct),
      bias: round2(gPredV5.reduce((s, p, i) => s + (p - gAct[i]), 0) / gwRows.length),
      topPickName: byProj[0]?.name ?? '—', topPickProj: round2(byProj[0]?.proj ?? 0), topPickActual: byProj[0]?.actual ?? 0,
      actualTopName: byActual[0]?.name ?? '—', actualTopPts: byActual[0]?.actual ?? 0,
      top5CapturePct: round1((top5Hits / 5) * 100),
      notes: isLive ? `Live (${fixturesFinished}/${gwFixtures.length} prov. FT)` : `v5 pure physics pre-GW${gw} (${mV5.MID.trainRows} MID rows)`,
      status: isLive ? 'live' : 'finalized',
    });
  }

  // Primary production model: v5-physics-logistic-dc
  const finalModels = fitV5PhysicsModel(latestGW + 1);

  // Provisional ongoing-GW walk-forward audit (e.g. GW18 while matches are in play):
  // Uses strictly finalized pre-GW models/scales/strengths (event <= latestGW) and evaluates ONLY
  // started/finished fixtures. Never pushes into allPredsV5, calibration, Brier, or model fitting.
  if (liveAuditGW !== null && liveAuditGW > latestGW) {
    const liveFixtures = fixturesByEvent.get(liveAuditGW) ?? [];
    const liveFixturesFinished = liveFixtures.filter((f) => isFixtureComplete(f)).length;
    const liveFixturesInPlay = liveFixtures.filter((f) => f.started && !isFixtureComplete(f)).length;
    const livePostponedCount = liveFixtures.filter((f) => f.kickoffTime === null).length;
    const liveActiveKeys = new Set<string>();
    for (const f of liveFixtures) {
      if (f.started || isFixtureComplete(f)) {
        liveActiveKeys.add(`${f.teamH}:${f.teamA}:1`);
        liveActiveKeys.add(`${f.teamA}:${f.teamH}:0`);
      }
    }

    if (liveActiveKeys.size > 0) {
      const liveMatches = allMatches.filter(
        (m) => m.event === liveAuditGW && liveActiveKeys.has(`${m.teamId}:${m.opponentId}:${m.wasHome ? 1 : 0}`),
      );
      const liveTeammatesAheadMap = computeTeammatesAheadPosMap(
        allMatches.filter((m) => m.event < liveAuditGW),
        liveAuditGW,
      );
      const liveStrengths = computeTeamStrengthsPreDeadline(
        fixtures, liveAuditGW, teamIds, cfg.fitDecay, priorSeasonTeamStrengths, matchXGIndex, 0.65, hasOfficialFixtures,
      );
      const liveBuilt: EvalRow[] = [];

      for (const m of liveMatches) {
        const pHist = byPlayer.get(m.playerId) ?? [];
        const prior = pHist.filter((h) => h.event < liveAuditGW);
        if (prior.length === 0) continue;
        if (!prior.some((h) => h.event >= liveAuditGW - 4 && h.minutes > 0)) continue;

        const msPrior = multiSeasonPriorsByPlayerId?.get(m.playerId) ?? null;
        const fv5 = extractPlayerFixtureFeatures({
          playerId: m.playerId,
          teamId: m.teamId,
          position: m.position,
          opponentId: m.opponentId,
          wasHome: m.wasHome,
          cutoffEvent: liveAuditGW,
          targetKickoffTime: m.kickoffTime,
          priorMatches: prior,
          teamStrengths: liveStrengths,
          fixtures,
          window,
          multiSeasonPrior: msPrior,
          defConDispersions,
          physicsScales: finalScalesV5,
          minutesModel: finalMinutesModel,
          teamRestCache,
          horizon: 1,
          teammatesAheadPosMins: liveTeammatesAheadMap.get(m.playerId) ?? 0,
        });
        const priorDesc = [...prior].sort((a, b) => b.event - a.event);
        const recent5 = priorDesc.slice(0, 5);
        const baselineLast5 = recent5.reduce((s, h) => s + h.totalPoints, 0) / recent5.length;
        liveBuilt.push({
          event: m.event,
          playerId: m.playerId,
          position: m.position,
          fv5,
          y: m.totalPoints,
          baselineLast5,
          match: m,
        });
      }

      if (liveBuilt.length >= 5) {
        const byClubFx = new Map<string, Array<{ position: Position; fv: FeatureVector }>>();
        for (const r of liveBuilt) {
          const key = `${r.match.teamId}:${r.match.opponentId}:${r.match.wasHome ? 1 : 0}`;
          const arr = byClubFx.get(key);
          if (arr) arr.push({ position: r.position, fv: r.fv5 });
          else byClubFx.set(key, [{ position: r.position, fv: r.fv5 }]);
        }
        for (const clubEntries of byClubFx.values()) {
          normalizeClubStartProbs(clubEntries, rules, 1);
        }

        const gPredV5: number[] = [];
        const gAct: number[] = [];
        const sqV5: number[] = [];
        const sqBase: number[] = [];
        const scoredV5: Array<{ id: number; name: string; proj: number; nextGwXPts: number; pPlay: number; actual: number; mins: number }> = [];

        for (const r of liveBuilt) {
          const p5Phys = predictFromModel(finalModels[r.position], r.fv5).expectedPoints;
          gPredV5.push(p5Phys);
          gAct.push(r.y);
          sqV5.push((p5Phys - r.y) ** 2);
          sqBase.push((r.baselineLast5 - r.y) ** 2);
          scoredV5.push({
            id: r.playerId,
            name: playerNames.get(r.playerId) ?? `#${r.playerId}`,
            proj: p5Phys,
            nextGwXPts: p5Phys,
            pPlay: r.fv5.pPlay,
            actual: r.y,
            mins: r.match.minutes,
          });
        }

        const byProj = [...scoredV5].sort((a, b) => b.proj - a.proj);
        const byActual = [...scoredV5].sort((a, b) => b.actual - a.actual);
        const actualTop15 = new Set(byActual.slice(0, 15).map((p) => p.name));
        const top5Hits = byProj.slice(0, 5).filter((p) => actualTop15.has(p.name)).length;
        const absErr = gPredV5.map((p, i) => Math.abs(p - gAct[i]));

        auditRows.push({
          gw: liveAuditGW,
          isLive: true,
          postponedCount: livePostponedCount,
          fixturesPlayed: liveFixturesFinished,
          fixturesTotal: liveFixtures.length,
          activePlayers: liveBuilt.length,
          totalSquadPlayers: liveMatches.length,
          preWithin2Pct: round1((absErr.filter((e) => e <= 2).length / liveBuilt.length) * 100),
          preMedAE: round2(median(absErr)),
          rmse: round2(Math.sqrt(sqV5.reduce((s, v) => s + v, 0) / liveBuilt.length)),
          baselineRmse: round2(Math.sqrt(sqBase.reduce((s, v) => s + v, 0) / liveBuilt.length)),
          mae: round2(absErr.reduce((s, v) => s + v, 0) / liveBuilt.length),
          spearman: spearmanCorrelation(gPredV5, gAct),
          bias: round2(gPredV5.reduce((s, p, i) => s + (p - gAct[i]), 0) / liveBuilt.length),
          topPickName: byProj[0]?.name ?? '—',
          topPickProj: round2(byProj[0]?.proj ?? 0),
          topPickActual: byProj[0]?.actual ?? 0,
          actualTopName: byActual[0]?.name ?? '—',
          actualTopPts: byActual[0]?.actual ?? 0,
          top5CapturePct: round1((top5Hits / 5) * 100),
          notes: `Provisional live (${liveFixturesFinished}/${liveFixtures.length} FT${liveFixturesInPlay > 0 ? `, ${liveFixturesInPlay} live` : ''}) — started/finished fixtures only; excluded from fit & finalized KPIs`,
          status: 'live',
        });
      }
    }
  }

  const rmseOf = (ps: number[]) => (ps.length > 0 ? Math.sqrt(ps.reduce((s, p, i) => s + (p - allActuals[i]) ** 2, 0) / ps.length) : 0);
  const v5Rmse = rmseOf(allPredsV5);
  const baseRmse = rmseOf(allPredsBase);

  const absAll = allPredsV5.map((p, i) => Math.abs(p - allActuals[i]));
  const within2Pct = allPredsV5.length > 0 ? (absAll.filter((e) => e <= 2).length / allPredsV5.length) * 100 : 0;
  const baseWithin2 = allPredsBase.length > 0 ? (allPredsBase.filter((p, i) => Math.abs(p - allActuals[i]) <= 2).length / allPredsBase.length) * 100 : 0;
  const mae = allPredsV5.length > 0 ? absAll.reduce((s, v) => s + v, 0) / allPredsV5.length : 0;
  const bias = allPredsV5.length > 0 ? allPredsV5.reduce((s, p, i) => s + (p - allActuals[i]), 0) / allPredsV5.length : 0;
  const capRawAvg = gwCapV5.length > 0 ? gwCapV5.reduce((s, v) => s + v, 0) / gwCapV5.length : 0;

  const makeBrier = (label: string, sum: number, pos: number, n: number): BrierMetricDetail => {
    const brier = n > 0 ? sum / n : 0;
    const baseRate = n > 0 ? pos / n : 0;
    const brierRef = baseRate * (1 - baseRate);
    return { label, brier: round3(brier), baseRate: round3(baseRate), brierRef: round3(brierRef), skillScore: brierRef > 1e-6 ? round3(1 - brier / brierRef) : 0 };
  };
  const brierDetails: BrierMetricDetail[] = [
    makeBrier('Start (Logistic)', brierAcc.start.sum, brierAcc.start.pos, totalEval),
    makeBrier('60+ Mins (Logistic)', brierAcc.min60.sum, brierAcc.min60.pos, totalEval),
    makeBrier('Clean Sheet (GKP/DEF)', brierAcc.cs.sum, brierAcc.cs.pos, brierAcc.cs.n),
    makeBrier('Def-Con (DEF/MID/FWD)', brierAcc.defCon.sum, brierAcc.defCon.pos, brierAcc.defCon.n),
    makeBrier('10+ Haul (Pos-Aware)', brierAcc.haul10.sum, brierAcc.haul10.pos, totalEval),
  ];

  const componentAudit: ComponentBiasRow[] = Object.entries(compAcc).map(([component, v]) => {
    const meanPred = totalEval > 0 ? v.pred / totalEval : 0;
    const meanActual = totalEval > 0 ? v.act / totalEval : 0;
    return {
      component,
      meanPred: Number(meanPred.toFixed(4)),
      meanActual: Number(meanActual.toFixed(4)),
      bias: Number((meanPred - meanActual).toFixed(4)),
    };
  });

  const bandDefs = [
    { label: '0.0 – 1.5', min: -99, max: 1.5 },
    { label: '1.5 – 2.5', min: 1.5, max: 2.5 },
    { label: '2.5 – 3.5', min: 2.5, max: 3.5 },
    { label: '3.5 – 4.5', min: 3.5, max: 4.5 },
    { label: '4.5+', min: 4.5, max: 99 },
  ];
  const calibrationBands: CalibrationBandRow[] = bandDefs.map((bd) => {
    const idxs: number[] = [];
    for (let i = 0; i < allPredsV5.length; i++) if (allPredsV5[i] >= bd.min && allPredsV5[i] < bd.max) idxs.push(i);
    if (idxs.length === 0) return { label: bd.label, n: 0, meanPred: 0, meanActual: 0, bias: 0, rmse: 0 };
    const meanPred = idxs.reduce((s, i) => s + allPredsV5[i], 0) / idxs.length;
    const meanActual = idxs.reduce((s, i) => s + allActuals[i], 0) / idxs.length;
    const rmse = Math.sqrt(idxs.reduce((s, i) => s + (allPredsV5[i] - allActuals[i]) ** 2, 0) / idxs.length);
    return { label: bd.label, n: idxs.length, meanPred: round2(meanPred), meanActual: round2(meanActual), bias: round2(meanPred - meanActual), rmse: round2(rmse) };
  });

  const positionFactors = {} as Record<Position, PositionModelFactors>;
  const positionCalibration: PositionCalibrationRow[] = [];
  for (const pos of positions) {
    const m = finalModels[pos];
    const ps = posStats[pos];
    const n = ps.preds.length;
    const errs = ps.preds.map((p, i) => Math.abs(p - ps.actuals[i]));
    const meanPred = n > 0 ? ps.preds.reduce((s, v) => s + v, 0) / n : 0;
    const meanActual = n > 0 ? ps.actuals.reduce((s, v) => s + v, 0) / n : 0;
    const rmse = n > 0 ? Math.sqrt(errs.reduce((s, e) => s + e * e, 0) / n) : 0;
    const within2 = n > 0 ? (errs.filter((e) => e <= 2).length / n) * 100 : 0;
    const rho = spearmanCorrelation(ps.preds, ps.actuals);
    const med = median(errs);
    positionCalibration.push({ position: pos, n, trainRows: m.trainRows, rmse: round2(rmse), within2Pct: round1(within2), medAE: round2(med), spearman: rho, meanPred: round2(meanPred), meanActual: round2(meanActual), bias: round2(meanPred - meanActual) });
    const meanCards = n > 0 ? ps.cardsSum / n : 0;
    const meanGC = n > 0 ? ps.gcSum / n : 0;
    const meanDefCon = n > 0 ? ps.defConSum / n : 0;
    const meanSaves = n > 0 ? ps.savesSum / n : 0;
    const meanBonus = n > 0 ? ps.bonusSum / n : 0;
    const posCoefficients: Record<string, number> = {
      'Goal xG→FPL Conv. (scale)': m.goalConversion ?? 1.0,
      'Assist xA→FPL Conv. (scale)': m.assistConversion,
      'Bonus Scale (pre-deadline)': m.bonusScale,
      'Bonus Avg (pts/GW)': round3(meanBonus),
      [pos === 'GKP' ? 'Poisson Saves Avg (pts/GW)' : 'Def-Con NegBin Avg (pts/GW)']: round3(pos === 'GKP' ? meanSaves : meanDefCon),
    };
    if (pos === 'GKP' || pos === 'DEF') {
      posCoefficients['GC Penalty Avg (pts/GW, ≤0)'] = -Math.abs(round3(meanGC));
    }
    posCoefficients['Card Penalty Avg (pts/GW, ≤0)'] = -Math.abs(round3(meanCards));
    posCoefficients['Dixon-Coles Low-Score ρ'] = dixonColesRho;
    posCoefficients['Pos. Out-of-Sample Bias'] = round3(meanPred - meanActual);

    positionFactors[pos] = {
      position: pos, trainRows: m.trainRows, effectiveSampleSize: m.effectiveSampleSize,
      ridgeLambda: m.lambda, decayFactor: m.decay, rmse: round2(rmse), within2Pct: round1(within2),
      medAE: round2(med), spearman: rho, meanPred: round2(meanPred), meanActual: round2(meanActual),
      bias: round2(meanPred - meanActual), defConDispersion: m.defConDispersion,
      assistConversion: m.assistConversion, bonusScale: m.bonusScale,
      coefficients: posCoefficients,
    };
  }

  const finalizedAuditRows = auditRows.filter((r) => r.status !== 'live');

  return {
    evalRows: collectEvalRows ? evalRowsOut : undefined,
    models: finalModels,
    physicsScales: finalScalesV5,
    minutesModel: finalMinutesModel,
    dixonColesRho,
    auditRows,
    positionFactors,
    positionCalibration,
    calibrationBands,
    componentAudit,
    summary: {
      modelName: 'v5-physics-logistic-dc',
      selectedReason: 'Pure discrete physics with opponent-adjusted iterative Poisson team ratings, 18-feature blank-GW-aware logistic minutes with club-level pStart normalization, full-season metric-specific EWMA with opponent-adjusted & spike-damped xG/xA, GKP penalty-save EV, and Dixon-Coles match simulation.',
      rmse: round2(v5Rmse),
      exactRmse: Number(v5Rmse.toFixed(4)),
      baselineRmse: round2(baseRmse),
      rmseDelta: round2(baseRmse - v5Rmse),
      bootstrapVsBaseCI95: pairedGwBootstrapRmseDiff(gwBootVsBase),
      bootstrapTopBandBiasCI95: bootstrapBiasCI(gwBootTopBand),
      within2Pct: round1(within2Pct),
      baselineWithin2Pct: round1(baseWithin2),
      medAE: round2(median(absAll)),
      mae: round2(mae),
      spearman: spearmanCorrelation(allPredsV5, allActuals),
      top5CapturePct: round1(finalizedAuditRows.length > 0 ? finalizedAuditRows.reduce((s, r) => s + r.top5CapturePct, 0) / finalizedAuditRows.length : 0),
      captainRawPtsAvg: round2(capRawAvg),
      captainBonusAvg: round2(capRawAvg),
      captainPtsAvg: round2(capRawAvg * 2),
      calibrationBias: round2(bias),
      calibrationSlope: linearCalibrationSlope(allPredsV5, allActuals),
      brierStart: brierDetails[0].brier,
      brier60Plus: brierDetails[1].brier,
      brierCleanSheet: brierDetails[2].brier,
      brierHaul10: brierDetails[4].brier,
      brierDefCon: brierDetails[3].brier,
      brierDetails,
      updateCount: finalizedAuditRows.length,
      evalRowCount: totalEval,
    },
  };
}

export function computeHaul10Prob(expectedPoints: number, pPlay: number, position: Position = 'MID'): number {
  if (pPlay <= 0.001) return 0;
  const posShift = position === 'GKP' ? -0.55 : position === 'DEF' ? -0.2 : position === 'FWD' ? 0.12 : 0;
  const z = -4.25 + 0.52 * expectedPoints + posShift;
  const p = 1 / (1 + Math.exp(-z));
  return round3(clamp(pPlay * p, 0, 0.55));
}

function buildCaptainReasons(p: PlayerPrediction): string[] {
  const parts: Array<{ label: string; score: number }> = [
    { label: `xG +${p.breakdown.xG.toFixed(1)}`, score: p.breakdown.xG },
    { label: `xA +${p.breakdown.xA.toFixed(1)}`, score: p.breakdown.xA },
    { label: `xCS +${p.breakdown.xCS.toFixed(1)}`, score: p.breakdown.xCS },
    { label: `Def-Con +${p.breakdown.defCon.toFixed(1)}`, score: p.breakdown.defCon },
    { label: `Bonus/Saves +${p.breakdown.bonusSaves.toFixed(1)}`, score: p.breakdown.bonusSaves },
  ].filter((x) => x.score >= 0.25);
  parts.sort((a, b) => b.score - a.score);
  const out = parts.slice(0, 3).map((x) => x.label);
  if (p.isDgwNext) out.unshift('Double GW');
  return out.length > 0 ? out.slice(0, 3) : [`Minutes ${Math.round(p.expectedMinutes)}'`];
}

export interface JointCaptainDrawSet {
  ptsDraws: Int16Array;
  minsDraws: Int16Array;
}

/**
 * Combines a player's per-fixture draw arrays within a single GW (supports BGW=0 and DGW=sum across fixtures).
 */
export function combinePlayerFixtureDraws(fixturesDraws: PlayerDrawDistribution[]): JointCaptainDrawSet {
  if (fixturesDraws.length === 0) {
    return { ptsDraws: new Int16Array(0), minsDraws: new Int16Array(0) };
  }
  const D = fixturesDraws[0].ptsDraws.length;
  const ptsDraws = new Int16Array(D);
  const minsDraws = new Int16Array(D);
  for (const fx of fixturesDraws) {
    const n = Math.min(D, fx.ptsDraws.length);
    for (let d = 0; d < n; d++) {
      ptsDraws[d] += fx.ptsDraws[d];
      minsDraws[d] += fx.minsDraws[d];
    }
  }
  return { ptsDraws, minsDraws };
}

/**
 * Single shared analytical (Captain, Vice-Captain) pair ranker used identically in live serving and backtests:
 * maximizes analytical C.nextGwXPts + (1 - C.pPlay) * VC.nextGwXPts over distinct pairs.
 */
export function selectAnalyticalCaptainPair<T extends { id: number; nextGwXPts: number; pPlay: number }>(
  eligible: T[],
): { captain: T; viceCaptain: T; pairExpectedPts: number } | null {
  if (eligible.length === 0) return null;
  const sorted = [...eligible].sort((a, b) => b.nextGwXPts - a.nextGwXPts);
  const topSlice = sorted.slice(0, Math.min(15, sorted.length));
  if (topSlice.length === 1) {
    return { captain: topSlice[0], viceCaptain: topSlice[0], pairExpectedPts: topSlice[0].nextGwXPts };
  }
  let bestC = topSlice[0];
  let bestVC = topSlice[1];
  let bestPairEV = -Infinity;
  for (const c of topSlice) {
    const pZero = clamp(1 - c.pPlay, 0, 1);
    for (const vc of topSlice) {
      if (vc.id === c.id) continue;
      const ev = c.nextGwXPts + pZero * vc.nextGwXPts;
      if (ev > bestPairEV) {
        bestPairEV = ev;
        bestC = c;
        bestVC = vc;
      }
    }
  }
  return { captain: bestC, viceCaptain: bestVC, pairExpectedPts: bestPairEV };
}

/**
 * Captain Recommender ("Who should I captain?").
 * Ranks distinct (C, VC) pairs strictly by analytical C.xPts + (1 - C.pPlay) * VC.xPts so live picks
 * match backtests identically; uses match simulation outputs strictly for risk columns (p10-p90, blank %, haul %).
 */
export function buildCaptainRecommendations(
  pool: PlayerPrediction[],
  scope: 'squad' | 'all',
  lastUpdated: string,
  uncertaintyThreshold = 0.35,
  _jointDraws?: Map<number, JointCaptainDrawSet>,
  differentialMode = false,
): CaptainRecommendationBundle {
  const eligible = pool
    .filter((p) => !p.isBlankNext && p.pPlay > 0.001 && p.nextGwXPts > 0)
    .sort((a, b) => b.nextGwXPts - a.nextGwXPts);

  let pair = selectAnalyticalCaptainPair(eligible);
  // Phase 3.2: Optional (off-by-default) differential tie-breaker strictly on close calls (delta <= uncertaintyThreshold)
  if (differentialMode && pair && eligible.length >= 2) {
    const baseBest = pair;
    let bestDiffCandidate = baseBest.captain;
    for (const c of eligible.slice(0, 8)) {
      if (c.id === baseBest.captain.id) continue;
      if (baseBest.captain.nextGwXPts - c.nextGwXPts <= uncertaintyThreshold && c.ownershipPct < bestDiffCandidate.ownershipPct - 5) {
        bestDiffCandidate = c;
      }
    }
    if (bestDiffCandidate.id !== baseBest.captain.id) {
      const vc = eligible.find((p) => p.id !== bestDiffCandidate.id) ?? baseBest.viceCaptain;
      const pairEV = bestDiffCandidate.nextGwXPts + clamp(1 - bestDiffCandidate.pPlay, 0, 1) * vc.nextGwXPts;
      pair = { captain: bestDiffCandidate, viceCaptain: vc, pairExpectedPts: round2(pairEV) };
    }
  }
  if (!pair) {
    return {
      scope, captain: null, viceCaptain: null, pairExpectedPts: 0,
      isCloseCall: false, closeCallDelta: 0, uncertaintyThreshold,
      tripleCaptainGain: 0, lastUpdated, candidates: [],
    };
  }
  const { captain: bestC, viceCaptain: bestVC, pairExpectedPts: bestPairEV } = pair;

  const maxXPts = eligible[0].nextGwXPts;
  const maxShow = scope === 'squad' ? eligible.length : Math.min(15, eligible.length);
  const candidates: CaptainCandidate[] = eligible.slice(0, maxShow).map((p, idx) => {
    const captainRating = maxXPts > 0 ? round1((10 * p.nextGwXPts) / maxXPts) : 0;
    const labels: CaptainCandidate['labels'] = [];
    if (p.id === bestC.id) labels.push('Captain');
    else if (p.id === bestVC.id) labels.push('Vice');
    const injuryWarning = p.status !== 'a' || p.chanceOfPlaying < 100 ? `${p.chanceOfPlaying}% fit${p.news ? ` · ${p.news}` : ''}` : null;
    return {
      rank: idx + 1,
      player: p,
      captainRating,
      expectedPts: round2(p.nextGwXPts),
      doubledPts: round2(p.nextGwXPts * 2),
      tripleCaptainGain: round2(p.nextGwXPts),
      gapToTop: round2(maxXPts - p.nextGwXPts),
      pPlay: round2(p.pPlay),
      p60Plus: round2(p.p60Plus),
      pBlank2OrLess: round2(p.pBlank2OrLess),
      pHaul10Plus: round2(p.pHaul10Plus),
      intervalLow: p.intervalLow,
      intervalHigh: p.intervalHigh,
      ownershipPct: p.ownershipPct,
      reasons: buildCaptainReasons(p),
      labels,
      injuryWarning,
    };
  });

  // Label Safer pick (lowest blank chance) & Differential (highest rated <10% ownership) ONLY among Rating >= 8
  const rated8 = candidates.filter((c) => c.captainRating >= 8.0);
  if (rated8.length > 0) {
    const safer = [...rated8].sort((a, b) => a.pBlank2OrLess - b.pBlank2OrLess || b.expectedPts - a.expectedPts)[0];
    if (safer && !safer.labels.includes('Safer pick')) safer.labels.push('Safer pick');
    const diff = rated8.filter((c) => c.ownershipPct < 10).sort((a, b) => b.expectedPts - a.expectedPts)[0];
    if (diff && !diff.labels.includes('Differential')) diff.labels.push('Differential');
  }

  // Compare best captain's optimal (C, VC) pair EV vs second-best DISTINCT captain's optimal (C, VC) pair EV
  const topSlice = eligible.slice(0, Math.min(15, eligible.length));
  let secondBestPairEV = -Infinity;
  if (topSlice.length >= 2) {
    for (const c of topSlice) {
      if (c.id === bestC.id) continue;
      const pZero = clamp(1 - c.pPlay, 0, 1);
      for (const vc of topSlice) {
        if (vc.id === c.id) continue;
        const ev = c.nextGwXPts + pZero * vc.nextGwXPts;
        if (ev > secondBestPairEV) secondBestPairEV = ev;
      }
    }
  }
  const closeCallDelta = secondBestPairEV > -Infinity ? round2(Math.max(0, bestPairEV - secondBestPairEV)) : 99;
  const isCloseCall = topSlice.length >= 2 && closeCallDelta <= uncertaintyThreshold;

  return {
    scope,
    captain: candidates.find((c) => c.player.id === bestC.id) ?? candidates[0],
    viceCaptain: candidates.find((c) => c.player.id === bestVC.id) ?? candidates[1] ?? null,
    pairExpectedPts: round2(bestPairEV),
    isCloseCall,
    closeCallDelta,
    uncertaintyThreshold,
    tripleCaptainGain: round2(bestPairEV),
    lastUpdated,
    candidates,
  };
}

/**
 * Stage 3: Multi-GW Constraint-Exact Squad, Transfer & Chip Planner (5–6 GW MIP / Branch-and-Bound).
 * Respects budget, bank, selling prices, 15-man squad, legal formations, 3/club, banked FTs (max 5),
 * -4 point hits, joint-draw captain/VC, bench order, automatic substitution EV, and FPL chips.
 */
export function analyzeSquad(params: {
  squadPlayers: PlayerPrediction[];
  allPlayers: PlayerPrediction[];
  bank: number;
  freeTransfers?: number;
  sellingPrices?: Map<number, number>;
  availableChips?: FplChipName[];
  horizonGWs?: number;
  jointDraws?: Map<number, JointCaptainDrawSet>;
  lastFreeHitGw?: number | null;
  nextGwNumber?: number;
  skipTransferSolver?: boolean;
}): SquadRecommendation {
  const {
    squadPlayers,
    allPlayers,
    bank,
    freeTransfers = 1,
    sellingPrices,
    availableChips = [],
    horizonGWs = 6,
    jointDraws,
    lastFreeHitGw = null,
    nextGwNumber,
    skipTransferSolver = false,
  } = params;
  const rules = FPL_2026_27_RULES;

  const byPos = (pos: Position) => squadPlayers.filter((p) => p.position === pos).sort((a, b) => b.nextGwXPts - a.nextGwXPts);
  const gkps = byPos('GKP'), defs = byPos('DEF'), mids = byPos('MID'), fwds = byPos('FWD');

  let bestXI: PlayerPrediction[] = [];
  let bestScore = -Infinity;
  let bestFormation = '4-4-2';
  for (const f of rules.squadLimits.legalFormations) {
    if (gkps.length < 1 || defs.length < f.def || mids.length < f.mid || fwds.length < f.fwd) continue;
    const xi = [...gkps.slice(0, 1), ...defs.slice(0, f.def), ...mids.slice(0, f.mid), ...fwds.slice(0, f.fwd)];
    const score = xi.reduce((s, p) => s + p.nextGwXPts, 0);
    if (score > bestScore) { bestScore = score; bestXI = xi; bestFormation = `${f.def}-${f.mid}-${f.fwd}`; }
  }
  if (bestXI.length === 0) bestXI = [...squadPlayers].sort((a, b) => b.nextGwXPts - a.nextGwXPts).slice(0, 11);

  const xiIds = new Set(bestXI.map((p) => p.id));
  const benchRaw = squadPlayers.filter((p) => !xiIds.has(p.id));
  const benchGkp = benchRaw.filter((p) => p.position === 'GKP').sort((a, b) => b.nextGwXPts - a.nextGwXPts);
  const benchOut = benchRaw.filter((p) => p.position !== 'GKP').sort((a, b) => b.nextGwXPts - a.nextGwXPts);
  const benchOrder = [...benchGkp.slice(0, 1), ...benchOut];

  // Exact bench-order auto-sub EV cascade (replaces flat 0.65 fudge)
  const autoSubExpectedPts = computeExactAutoSubEV(
    bestXI,
    benchGkp,
    benchOut,
    (p) => p.nextGwXPts,
    (p) => p.pPlay,
  );

  const capBundle = buildCaptainRecommendations(bestXI, 'squad', new Date().toISOString(), 0.35, jointDraws);
  const captainId = capBundle.captain?.player.id ?? bestXI[0]?.id ?? 0;
  const viceCaptainId = capBundle.viceCaptain?.player.id ?? captainId;
  const capBonus = capBundle.captain ? capBundle.pairExpectedPts : (bestXI.find((p) => p.id === captainId)?.nextGwXPts ?? 0);

  const totalNextGwXPts = round2(bestXI.reduce((s, p) => s + p.nextGwXPts, 0) + capBonus + autoSubExpectedPts);
  const totalFiveGwXPts = round2(bestXI.reduce((s, p) => s + p.fiveGwXPts, 0) + (bestXI.find((p) => p.id === captainId)?.fiveGwXPts ?? 0));
  const squadValue = round1(squadPlayers.reduce((s, p) => s + p.price, 0));
  const flaggedPlayers = squadPlayers.filter((p) => p.status !== 'a' || p.chanceOfPlaying < 100 || (p.news && p.news.trim().length > 0));

  const clampedFT = clamp(Math.round(freeTransfers), 0, rules.maxBankedFreeTransfers);
  if (skipTransferSolver) {
    return {
      formation: bestFormation,
      startingXI: bestXI,
      benchOrder,
      captainId,
      viceCaptainId,
      totalNextGwXPts,
      totalFiveGwXPts,
      autoSubExpectedPts,
      squadValue,
      bank: round1(bank),
      freeTransfers: clampedFT,
      flaggedPlayers,
      transferSuggestions: [],
      multiGwPlans: [],
      netGain5GW: 0,
      recommendRoll: true,
    };
  }

  const solved = solveMultiGwTransferPlans({
    squadPlayers,
    allPlayers,
    bank,
    freeTransfers: clampedFT,
    sellingPrices,
    horizonGWs,
    nextGwNumber,
    availableChips,
    lastFreeHitGw,
  });

  const netGain5GW = solved.plans[0]?.netGain5GW ?? 0;
  const ftOptionVal = computeFtOptionValue(clampedFT);
  const recommendRoll =
    solved.plans[0]?.moves.length === 0 ||
    (netGain5GW < ftOptionVal && flaggedPlayers.filter((p) => p.chanceOfPlaying < 50).length === 0);

  return {
    formation: bestFormation,
    startingXI: bestXI,
    benchOrder,
    captainId,
    viceCaptainId,
    totalNextGwXPts,
    totalFiveGwXPts,
    autoSubExpectedPts,
    squadValue,
    bank: round1(bank),
    freeTransfers: clampedFT,
    flaggedPlayers,
    transferSuggestions: solved.suggestions,
    multiGwPlans: solved.plans.slice(0, 4),
    netGain5GW: round2(netGain5GW),
    recommendRoll,
  };
}

export function clamp(val: number, min: number, max: number): number { return Math.max(min, Math.min(max, val)); }
export function round1(val: number): number { return Math.round(val * 10) / 10; }
export function round2(val: number): number { return Math.round(val * 100) / 100; }
export function round3(val: number): number { return Math.round(val * 1000) / 1000; }
function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? (s[mid - 1] + s[mid]) / 2 : s[mid];
}

export function buildRating10(nextGwXPts: number, fiveGwXPts: number, position: Position): number {
  const scale = position === 'GKP' ? 5.2 : position === 'DEF' ? 5.8 : position === 'MID' ? 6.8 : 6.6;
  return round1(clamp(((nextGwXPts * 0.65 + (fiveGwXPts / 5) * 0.35) / scale) * 9.4, 0.5, 9.9));
}

export function buildEmptyFixtures(): UpcomingFixture[] { return []; }
