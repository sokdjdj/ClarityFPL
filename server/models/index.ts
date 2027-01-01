/**
 * Zero-dependency loader & feature vector builders for validated production
 * HistGradientBoosting JSON ensembles (Phase 2.4 minutes & Phase 2.5 MID residual).
 *
 * Only models that passed Rule 3 (dual-season paired GW-clustered 95% bootstrap CI
 * excluding zero on both 2024/25 and 2025/26) are persisted here.
 */
import fs from 'node:fs';
import path from 'node:path';
import {
  predictGbdtBinary,
  predictGbdtRegression,
  type GbdtEnsembleJson,
} from '../gbdtInference';
import type { PlayerLagFeatures } from '../featureStore';
import {
  parseFplReturnDateMs,
  type AvailabilityFeatureMap,
} from '../availabilityArchive';
import type { FeatureVector } from '../predictionEngine';
import type { Position } from '../../src/types/fpl';

export interface GbdtMinutesBundle {
  started?: { alpha: number; model: GbdtEnsembleJson };
  played60?: { alpha: number; model: GbdtEnsembleJson };
  played?: { alpha: number; model: GbdtEnsembleJson };
}

export interface GbdtResidualsBundle {
  GKP?: { weight: number; model: GbdtEnsembleJson };
  DEF?: { weight: number; model: GbdtEnsembleJson };
  MID?: { weight: number; model: GbdtEnsembleJson };
  FWD?: { weight: number; model: GbdtEnsembleJson };
}

const posCodeOf = (p: Position) => (p === 'GKP' ? 0 : p === 'DEF' ? 1 : p === 'MID' ? 2 : 3);

export const MINUTES_BASE_FEATURES = [
  'posCode', 'wasHome', 'logPStart', 'logP60', 'logPPlay', 'expectedMinutes',
  'restDays', 'daysUntilNextMatch', 'teammatesAheadPosMins', 'teamManagerRotationIndex',
  'consecutiveGwsMissed', 'minutesSinceReturn', 'laggedValue', 'matchesPlayedPrior',
  'minsRoll1', 'minsRoll3', 'minsRoll5', 'minsRoll10', 'minsRoll38',
  'startsRoll3', 'startsRoll5', 'startsRoll10', 'played60Roll5', 'played60Roll10',
  'venueMinsAvg', 'ptsRoll5', 'bpsRoll5', 'bpsRoll10',
] as const;

export const MINUTES_SET_A_FEATURES = [
  ...MINUTES_BASE_FEATURES,
  'availChance', 'statusA', 'statusD', 'statusI', 'statusS', 'hasNews', 'isReturningRegular',
] as const;

export const MINUTES_SET_B_FEATURES = [
  ...MINUTES_SET_A_FEATURES,
  'selectedByPercent', 'netTransfersPerOwner', 'transfersOutPerOwner', 'penaltiesOrder', 'currentPrice',
] as const;

export function buildMinutesFeatureArray(params: {
  position: Position;
  wasHome: boolean;
  logPStart: number;
  logP60: number;
  logPPlay: number;
  expectedMinutes: number;
  restDays: number;
  teammatesAheadPosMins: number;
  lag: PlayerLagFeatures;
  availability?: AvailabilityFeatureMap;
  isReturningRegular?: number;
  featureNames?: readonly string[];
}): number[] {
  const { lag, availability } = params;
  const fMap: Record<string, number> = {
    posCode: posCodeOf(params.position),
    wasHome: params.wasHome ? 1 : 0,
    logPStart: params.logPStart,
    logP60: params.logP60,
    logPPlay: params.logPPlay,
    expectedMinutes: params.expectedMinutes,
    restDays: params.restDays,
    daysUntilNextMatch: lag.daysUntilNextMatch,
    teammatesAheadPosMins: params.teammatesAheadPosMins,
    teamManagerRotationIndex: lag.teamManagerRotationIndex,
    consecutiveGwsMissed: lag.consecutiveGwsMissed,
    minutesSinceReturn: lag.minutesSinceReturn,
    laggedValue: lag.laggedValue,
    matchesPlayedPrior: lag.matchesPlayedPrior,
    minsRoll1: lag.minsRoll1,
    minsRoll3: lag.minsRoll3,
    minsRoll5: lag.minsRoll5,
    minsRoll10: lag.minsRoll10,
    minsRoll38: lag.minsRoll38,
    startsRoll3: lag.startsRoll3,
    startsRoll5: lag.startsRoll5,
    startsRoll10: lag.startsRoll10,
    played60Roll5: lag.played60Roll5,
    played60Roll10: lag.played60Roll10,
    venueMinsAvg: lag.venueMinsAvg,
    ptsRoll5: lag.ptsRoll5,
    bpsRoll5: lag.bpsRoll5,
    bpsRoll10: lag.bpsRoll10,
    availChance: availability?.availChance ?? 1.0,
    statusA: availability?.statusA ?? 1,
    statusD: availability?.statusD ?? 0,
    statusI: availability?.statusI ?? 0,
    statusS: availability?.statusS ?? 0,
    hasNews: availability?.hasNews ?? 0,
    isReturningRegular: params.isReturningRegular ?? 0,
    selectedByPercent: availability?.selectedByPercent ?? 0,
    netTransfersPerOwner: availability?.netTransfersPerOwner ?? 0,
    transfersOutPerOwner: availability?.transfersOutPerOwner ?? 0,
    penaltiesOrder: availability?.penaltiesOrder ?? 0,
    currentPrice: availability?.currentPrice ?? lag.laggedValue,
  };
  const names = params.featureNames && params.featureNames.length > 0 ? params.featureNames : MINUTES_BASE_FEATURES;
  return names.map((n) => fMap[n] ?? 0);
}

export function buildResidualFeatureArray(params: {
  wasHome: boolean;
  nFx: number;
  yPhysics: number;
  fv: FeatureVector;
  lag: PlayerLagFeatures;
}): number[] {
  const { fv, lag } = params;
  return [
    params.wasHome ? 1 : 0,
    params.nFx,
    params.yPhysics,
    fv.pStart,
    fv.p60Plus,
    fv.pPlay,
    fv.expectedMinutes,
    fv.xGExpected,
    fv.xAExpected,
    fv.xCSExpected,
    fv.defConExpected,
    fv.bonusExpected,
    fv.attackMatchupMult,
    fv.expectedTeamGA,
    fv.restDays,
    lag.daysUntilNextMatch,
    lag.laggedValue,
    lag.matchesPlayedPrior,
    lag.consecutiveGwsMissed,
    lag.teamManagerRotationIndex,
    lag.ptsRoll1,
    lag.ptsRoll3,
    lag.ptsRoll5,
    lag.ptsRoll10,
    lag.ptsRoll38,
    lag.minsRoll3,
    lag.minsRoll5,
    lag.minsRoll10,
    lag.xGRoll3,
    lag.xGRoll5,
    lag.xGRoll10,
    lag.xGRoll38,
    lag.xARoll3,
    lag.xARoll5,
    lag.xARoll10,
    lag.xARoll38,
    lag.xGCRoll5,
    lag.xGCRoll10,
    lag.bpsRoll5,
    lag.bpsRoll10,
    lag.bpsRoll38,
    lag.defConRoll5,
    lag.defConRoll10,
    lag.threatRoll5,
    lag.creativityRoll5,
    lag.influenceRoll5,
    lag.goalsMinusXGRoll10,
    lag.assistsMinusXARoll10,
    lag.venuePtsAvg,
    lag.venueXGRate,
    lag.venueXARate,
    lag.teamXGRoll5,
    lag.teamXGARoll5,
    lag.oppXGRoll5,
    lag.oppXGARoll5,
  ];
}

export function applyGbdtMinutesBlend(
  bundle: GbdtMinutesBundle | null | undefined,
  feats: number[],
  base: { pStart: number; p60Plus: number; pPlay: number },
  maxRate: number,
  availFactor = 1,
): { pStart: number; p60Plus: number; pPlay: number } {
  const clampProb = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
  const af = Number.isFinite(availFactor) ? clampProb(availFactor, 0, 1) : 1;
  // Task 2: Hard-gate 0% availability to exact 0. Availability-aware GBDT models consume
  // availChance/status/hasNews directly, so do NOT divide-then-rescale or multiply twice.
  if (af <= 0) return { pStart: 0, p60Plus: 0, pPlay: 0 };
  if (!bundle) return base;

  let pPlay = base.pPlay;
  let pStart = base.pStart;
  let p60Plus = base.p60Plus;

  if (bundle.played) {
    const g = predictGbdtBinary(bundle.played.model, feats);
    pPlay = (1 - bundle.played.alpha) * pPlay + bundle.played.alpha * g;
  }
  if (bundle.started) {
    const g = predictGbdtBinary(bundle.started.model, feats);
    pStart = (1 - bundle.started.alpha) * pStart + bundle.started.alpha * g;
  }
  if (bundle.played60) {
    const g = predictGbdtBinary(bundle.played60.model, feats);
    p60Plus = (1 - bundle.played60.alpha) * p60Plus + bundle.played60.alpha * g;
  }
  pPlay = clampProb(pPlay, 0, 0.99);
  pStart = clampProb(Math.min(pPlay, pStart), 0, Math.min(0.985, maxRate + 0.05));
  p60Plus = clampProb(Math.min(pStart, p60Plus), 0, maxRate + 0.03);
  return { pStart, p60Plus, pPlay };
}

export function applyGbdtResidualAdjustment(
  bundle: GbdtResidualsBundle | null | undefined,
  position: Position,
  yPhysics: number,
  feats: number[],
  availFactor = 1,
): number {
  const entry = bundle?.[position];
  const af = Number.isFinite(availFactor) ? Math.max(0, Math.min(1, availFactor)) : 1;
  if (!entry || entry.weight <= 0 || yPhysics <= 0.001 || af <= 0) return yPhysics;
  const delta = predictGbdtRegression(entry.model, feats);
  return Math.max(0, Math.min(25.0, yPhysics + entry.weight * delta * af));
}

export interface GbdtHorizonMinutesBundle {
  h2?: GbdtMinutesBundle;
  h34?: GbdtMinutesBundle;
  h56?: GbdtMinutesBundle;
}

export const HORIZON_MINUTES_FEATURES = [
  'posCode', 'wasHome', 'horizonOffset', 'logPStart', 'logP60', 'logPPlay', 'expectedMinutes',
  'daysUntilMatch', 'horizonAvailFactor', 'availChance', 'statusA', 'statusD', 'statusI', 'statusS',
  'hasNews', 'hasUnknownReturn', 'hasReturnDate', 'daysAfterReturn', 'isReturningRegular',
  'consecutiveGwsMissed', 'minutesSinceReturn', 'matchesPlayedPrior', 'teamManagerRotationIndex',
  'minsRoll1', 'minsRoll3', 'minsRoll5', 'minsRoll10', 'minsRoll38',
  'startsRoll3', 'startsRoll5', 'startsRoll10', 'played60Roll5', 'played60Roll10',
  'laggedValue',
] as const;

export function horizonMinutesBucketOf(h: number): 'h2' | 'h34' | 'h56' | null {
  if (h === 2) return 'h2';
  if (h === 3 || h === 4) return 'h34';
  if (h === 5 || h === 6) return 'h56';
  return null;
}

export function buildHorizonMinutesFeatureArray(params: {
  position: Position;
  wasHome: boolean;
  horizon: number;
  logPStart: number;
  logP60: number;
  logPPlay: number;
  expectedMinutes: number;
  targetKickoffIso: string | null;
  referenceIso: string | null;
  horizonAvailFactor: number;
  availability: AvailabilityFeatureMap;
  news: string;
  isReturningRegular: number;
  lag: PlayerLagFeatures;
}): number[] {
  const { availability, lag, news, horizon } = params;
  const hasUnknownReturn = /unknown return date/i.test(news) ? 1 : 0;
  const koMs = params.targetKickoffIso ? Date.parse(params.targetKickoffIso) : NaN;
  const dlMs = params.referenceIso ? Date.parse(params.referenceIso) : NaN;
  const daysUntilMatch =
    Number.isFinite(koMs) && Number.isFinite(dlMs)
      ? Math.max(0, Math.min(120, (koMs - dlMs) / 86_400_000))
      : (horizon - 1) * 7;
  const dm = news.match(/(expected back|suspended until)\s+(\d{1,2})\s+([A-Za-z]{3,9})/i);
  let hasReturnDate = 0;
  let daysAfterReturn = 99;
  if (dm && Number.isFinite(koMs) && Number.isFinite(dlMs)) {
    const retMs = parseFplReturnDateMs(dm[2], dm[3], dlMs);
    if (retMs !== null) {
      hasReturnDate = 1;
      daysAfterReturn = Math.max(-180, Math.min(180, (koMs - retMs) / 86_400_000));
    }
  }
  const fMap: Record<string, number> = {
    posCode: posCodeOf(params.position),
    wasHome: params.wasHome ? 1 : 0,
    horizonOffset: horizon - 1,
    logPStart: params.logPStart,
    logP60: params.logP60,
    logPPlay: params.logPPlay,
    expectedMinutes: params.expectedMinutes,
    daysUntilMatch,
    horizonAvailFactor: params.horizonAvailFactor,
    availChance: availability.availChance,
    statusA: availability.statusA,
    statusD: availability.statusD,
    statusI: availability.statusI,
    statusS: availability.statusS,
    hasNews: availability.hasNews,
    hasUnknownReturn,
    hasReturnDate,
    daysAfterReturn,
    isReturningRegular: params.isReturningRegular,
    consecutiveGwsMissed: lag.consecutiveGwsMissed,
    minutesSinceReturn: lag.minutesSinceReturn,
    matchesPlayedPrior: lag.matchesPlayedPrior,
    teamManagerRotationIndex: lag.teamManagerRotationIndex,
    minsRoll1: lag.minsRoll1,
    minsRoll3: lag.minsRoll3,
    minsRoll5: lag.minsRoll5,
    minsRoll10: lag.minsRoll10,
    minsRoll38: lag.minsRoll38,
    startsRoll3: lag.startsRoll3,
    startsRoll5: lag.startsRoll5,
    startsRoll10: lag.startsRoll10,
    played60Roll5: lag.played60Roll5,
    played60Roll10: lag.played60Roll10,
    laggedValue: lag.laggedValue,
  };
  return HORIZON_MINUTES_FEATURES.map((f) => fMap[f] ?? 0);
}

const MODELS_DIR = path.resolve(process.cwd(), 'server', 'models');
let cachedMinutes: GbdtMinutesBundle | null | undefined;
let cachedHorizonMinutes: GbdtHorizonMinutesBundle | null | undefined;
let cachedResiduals: GbdtResidualsBundle | null | undefined;

export function loadGbdtMinutesModel(overridePath?: string): GbdtMinutesBundle | null {
  if (overridePath) {
    if (!fs.existsSync(overridePath)) return null;
    return JSON.parse(fs.readFileSync(overridePath, 'utf8')) as GbdtMinutesBundle;
  }
  if (cachedMinutes !== undefined) return cachedMinutes;
  const p = path.join(MODELS_DIR, 'gbdt-minutes.json');
  cachedMinutes = fs.existsSync(p) ? (JSON.parse(fs.readFileSync(p, 'utf8')) as GbdtMinutesBundle) : null;
  return cachedMinutes;
}

export function loadGbdtHorizonMinutesModel(overridePath?: string): GbdtHorizonMinutesBundle | null {
  if (overridePath) {
    if (!fs.existsSync(overridePath)) return null;
    return JSON.parse(fs.readFileSync(overridePath, 'utf8')) as GbdtHorizonMinutesBundle;
  }
  if (cachedHorizonMinutes !== undefined) return cachedHorizonMinutes;
  const p = path.join(MODELS_DIR, 'gbdt-horizon-minutes.json');
  cachedHorizonMinutes = fs.existsSync(p)
    ? (JSON.parse(fs.readFileSync(p, 'utf8')) as GbdtHorizonMinutesBundle)
    : null;
  return cachedHorizonMinutes;
}

export function loadGbdtResidualsModel(overridePath?: string): GbdtResidualsBundle | null {
  if (overridePath) {
    if (!fs.existsSync(overridePath)) return null;
    return JSON.parse(fs.readFileSync(overridePath, 'utf8')) as GbdtResidualsBundle;
  }
  if (cachedResiduals !== undefined) return cachedResiduals;
  const p = path.join(MODELS_DIR, 'gbdt-residuals.json');
  cachedResiduals = fs.existsSync(p) ? (JSON.parse(fs.readFileSync(p, 'utf8')) as GbdtResidualsBundle) : null;
  return cachedResiduals;
}
