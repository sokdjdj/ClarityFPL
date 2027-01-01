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
}): number[] {
  const { lag } = params;
  return [
    posCodeOf(params.position),
    params.wasHome ? 1 : 0,
    params.logPStart,
    params.logP60,
    params.logPPlay,
    params.expectedMinutes,
    params.restDays,
    lag.daysUntilNextMatch,
    params.teammatesAheadPosMins,
    lag.teamManagerRotationIndex,
    lag.consecutiveGwsMissed,
    lag.minutesSinceReturn,
    lag.laggedValue,
    lag.matchesPlayedPrior,
    lag.minsRoll1,
    lag.minsRoll3,
    lag.minsRoll5,
    lag.minsRoll10,
    lag.minsRoll38,
    lag.startsRoll3,
    lag.startsRoll5,
    lag.startsRoll10,
    lag.played60Roll5,
    lag.played60Roll10,
    lag.venueMinsAvg,
    lag.ptsRoll5,
    lag.bpsRoll5,
    lag.bpsRoll10,
  ];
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
  if (af <= 0) return { pStart: 0, p60Plus: 0, pPlay: 0 };
  if (!bundle) return base;

  const isScaled = af < 1 - 1e-6;
  const effFeats = isScaled ? [...feats] : feats;
  let pPlay = base.pPlay;
  let pStart = base.pStart;
  let p60Plus = base.p60Plus;

  if (isScaled) {
    // Reconstruct healthy-state probabilities & features so historical GBDT (trained without injury flags)
    // does not overwrite FPL doubtful/availability scaling.
    pPlay = clampProb(base.pPlay / af, 0, 0.99);
    pStart = clampProb(base.pStart / af, 0, 0.99);
    p60Plus = clampProb(base.p60Plus / af, 0, 0.99);
    effFeats[2] = clampProb(effFeats[2] / af, 0, 0.99); // logPStart
    effFeats[3] = clampProb(effFeats[3] / af, 0, 0.99); // logP60
    effFeats[4] = clampProb(effFeats[4] / af, 0, 0.99); // logPPlay
    effFeats[5] = Math.max(0, Math.min(90, effFeats[5] / af)); // expectedMinutes
  }

  if (bundle.played) {
    const g = predictGbdtBinary(bundle.played.model, effFeats);
    pPlay = (1 - bundle.played.alpha) * pPlay + bundle.played.alpha * g;
  }
  if (bundle.started) {
    const g = predictGbdtBinary(bundle.started.model, effFeats);
    pStart = (1 - bundle.started.alpha) * pStart + bundle.started.alpha * g;
  }
  if (bundle.played60) {
    const g = predictGbdtBinary(bundle.played60.model, effFeats);
    p60Plus = (1 - bundle.played60.alpha) * p60Plus + bundle.played60.alpha * g;
  }
  pPlay = clampProb(pPlay, 0, 0.99);
  pStart = clampProb(Math.min(pPlay, pStart), 0, Math.min(0.985, maxRate + 0.05));
  p60Plus = clampProb(Math.min(pStart, p60Plus), 0, maxRate + 0.03);

  if (isScaled) {
    return { pStart: pStart * af, p60Plus: p60Plus * af, pPlay: pPlay * af };
  }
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

const MODELS_DIR = path.resolve(process.cwd(), 'server', 'models');
let cachedMinutes: GbdtMinutesBundle | null | undefined;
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
