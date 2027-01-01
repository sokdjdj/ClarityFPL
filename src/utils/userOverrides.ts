import type {
  CaptainCandidate,
  CaptainRecommendationBundle,
  ManualPlayerOverride,
  PlayerPrediction,
  WhatIfScheduleMap,
} from '../types/fpl';

const MANUAL_OVERRIDES_KEY = 'pitchmetric_manual_overrides_v1';
const WHATIF_SCHEDULE_KEY = 'pitchmetric_whatif_schedule_v1';

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

export function loadManualOverrides(): Record<number, ManualPlayerOverride> {
  try {
    const raw = window.localStorage.getItem(MANUAL_OVERRIDES_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return {};
    const out: Record<number, ManualPlayerOverride> = {};
    for (const [k, v] of Object.entries(parsed)) {
      const id = Number(k);
      const obj = v as any;
      if (
        Number.isSafeInteger(id) &&
        id > 0 &&
        obj &&
        Number.isFinite(Number(obj.pStart)) &&
        Number.isFinite(Number(obj.expectedMinutes))
      ) {
        out[id] = {
          pStart: clamp(Number(obj.pStart), 0, 1),
          expectedMinutes: clamp(Number(obj.expectedMinutes), 0, 90),
          presetLabel: typeof obj.presetLabel === 'string' ? obj.presetLabel : undefined,
        };
      }
    }
    return out;
  } catch {
    return {};
  }
}

export function saveManualOverrides(overrides: Record<number, ManualPlayerOverride>): void {
  try {
    if (Object.keys(overrides).length === 0) {
      window.localStorage.removeItem(MANUAL_OVERRIDES_KEY);
    } else {
      window.localStorage.setItem(MANUAL_OVERRIDES_KEY, JSON.stringify(overrides));
    }
  } catch {
    // ignore storage errors
  }
}

export function clearManualOverrides(): void {
  try {
    window.localStorage.removeItem(MANUAL_OVERRIDES_KEY);
  } catch {
    // ignore
  }
}

export function loadWhatIfSchedule(): WhatIfScheduleMap {
  try {
    const raw = window.localStorage.getItem(WHATIF_SCHEDULE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return {};
    const out: WhatIfScheduleMap = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (/^\d+:\d+$/.test(k) && (v === 'blank' || v === 'double')) {
        out[k] = v;
      }
    }
    return out;
  } catch {
    return {};
  }
}

export function saveWhatIfSchedule(schedule: WhatIfScheduleMap): void {
  try {
    if (Object.keys(schedule).length === 0) {
      window.localStorage.removeItem(WHATIF_SCHEDULE_KEY);
    } else {
      window.localStorage.setItem(WHATIF_SCHEDULE_KEY, JSON.stringify(schedule));
    }
  } catch {
    // ignore
  }
}

export function clearWhatIfSchedule(): void {
  try {
    window.localStorage.removeItem(WHATIF_SCHEDULE_KEY);
  } catch {
    // ignore
  }
}

/**
 * Pure, strictly isolated client-side projection adjustment for late team news.
 * NEVER mutates input objects, model weights, training data, or accuracy logs.
 */
export function applySingleOverrideToPlayer(
  p: PlayerPrediction,
  ov: ManualPlayerOverride,
): PlayerPrediction {
  const targetPStart = clamp(ov.pStart, 0, 1);
  const targetMins = clamp(ov.expectedMinutes, 0, 90);

  if (targetPStart <= 0.001 && targetMins <= 0.5) {
    const zeroBreakdown = {
      appearance: 0,
      xG: 0,
      xA: 0,
      xCS: 0,
      defCon: 0,
      bonusSaves: 0,
      cardsMomentum: 0,
    };
    const origHorizon = p.horizonGwXPts ? [...p.horizonGwXPts] : [p.nextGwXPts];
    const origHorizonPPlay = p.horizonPPlay ? [...p.horizonPPlay] : [p.pPlay];
    const newHorizon = origHorizon.map((v, idx) => (idx === 0 ? 0 : v));
    const newHorizonPPlay = origHorizonPPlay.map((v, idx) => (idx === 0 ? 0 : v));
    const newFive = round2(Math.max(0, p.fiveGwXPts - p.nextGwXPts));
    return {
      ...p,
      pPlay: 0,
      pStart: 0,
      p60Plus: 0,
      expectedMinutes: 0,
      nextGwXPts: 0,
      fiveGwXPts: newFive,
      horizonGwXPts: newHorizon,
      horizonPPlay: newHorizonPPlay,
      simMeanXPts: 0,
      intervalLow: 0,
      intervalHigh: 0,
      pBlank2OrLess: 1,
      pHaul10Plus: 0,
      breakdown: zeroBreakdown,
      isManualOverride: true,
      originalNextGwXPts: p.nextGwXPts,
      originalExpectedMinutes: p.expectedMinutes,
      originalPStart: p.pStart,
    };
  }

  const baseMins = Math.max(8, p.expectedMinutes);
  const basePPlay = Math.max(0.08, p.pPlay);
  const targetPPlay = clamp(
    Math.max(targetPStart, targetMins >= 10 ? Math.min(0.98, targetPStart + 0.15) : targetMins / 25),
    0,
    0.99,
  );
  const targetP60 = clamp(
    targetPStart * (targetMins >= 60 ? clamp(targetMins / 84, 0.72, 0.96) : clamp(targetMins / 70, 0.15, 0.7)),
    0,
    p.position === 'GKP' ? 0.98 : 0.96,
  );

  // If the player originally had ~0 projection (e.g., previously injured, now declared fit),
  // compute a clean physics-consistent baseline from their per-90 rates & clean sheet prob.
  const isRecoveringFromZero = p.nextGwXPts <= 0.05 || p.expectedMinutes <= 2;
  const minsFrac = targetMins / 90;
  const csPts = p.position === 'GKP' || p.position === 'DEF' ? 4 : p.position === 'MID' ? 1 : 0;
  const condCsProb =
    p.p60Plus > 0.05
      ? clamp(p.cleanSheetProb / p.p60Plus, 0, 0.75)
      : clamp(Math.exp(-Math.max(0.6, p.xGCPer90 > 0 ? p.xGCPer90 : 1.35)), 0.08, 0.55);
  const defConThresh = p.position === 'DEF' ? 10 : 12;
  const condDcProb =
    p.position === 'GKP'
      ? 0
      : p.p60Plus > 0.05
        ? clamp(p.defConProb / p.p60Plus, 0, 0.9)
        : clamp((p.defConPer90 * minsFrac) / defConThresh * 0.45, 0, 0.75);

  let newNext = 0;
  let newBreakdown = { ...p.breakdown };

  if (isRecoveringFromZero && !p.isBlankNext) {
    const goalPts = p.position === 'FWD' ? 4 : p.position === 'MID' ? 5 : p.position === 'GKP' ? 10 : 6;
    const app = round2(targetPPlay * 1 + targetP60 * 1);
    const xg = round2(p.xGPer90 * minsFrac * goalPts);
    const xa = round2(p.xAPer90 * minsFrac * 3);
    const xcs = round2(targetP60 * condCsProb * csPts);
    const dc = p.position === 'GKP' ? 0 : round2(targetP60 * condDcProb * 2);
    const savesPer90 = p.position === 'GKP' && p.minutes > 90 ? (p.saves * 90) / p.minutes : p.position === 'GKP' ? 2.6 : 0;
    const savePts = p.position === 'GKP' ? savesPer90 * minsFrac * (1 / 3) : 0;
    const bon = round2(clamp((p.bpsPer90 / 28) * targetPPlay * 0.65 + savePts, 0, 2.2));
    const cards = round2(-0.12 * targetPPlay);
    newBreakdown = {
      appearance: app,
      xG: xg,
      xA: xa,
      xCS: xcs,
      defCon: dc,
      bonusSaves: bon,
      cardsMomentum: cards,
    };
    newNext = round2(clamp(app + xg + xa + xcs + dc + bon + cards, 0, 25.0));
  } else {
    const minsScaleCap = baseMins < 35 ? Math.min(6.0, 90 / baseMins) : 2.5;
    const minsScale = clamp(targetMins / baseMins, 0, minsScaleCap);
    const playScale = clamp(targetPPlay / basePPlay, 0, 2.2);
    const promotedFromCameo = p.p60Plus <= 0.05 && targetP60 > 0.15;
    const app = round2(targetPPlay * 1 + targetP60 * 1);
    const xCS = promotedFromCameo
      ? round2(targetP60 * condCsProb * csPts)
      : round2(p.breakdown.xCS * clamp(targetP60 / Math.max(0.08, p.p60Plus), 0, 2.2));
    const defCon = promotedFromCameo && p.position !== 'GKP'
      ? round2(targetP60 * condDcProb * 2)
      : round2(p.breakdown.defCon * minsScale);
    newBreakdown = {
      appearance: app,
      xG: round2(p.breakdown.xG * minsScale),
      xA: round2(p.breakdown.xA * minsScale),
      xCS,
      defCon,
      bonusSaves: round2(p.breakdown.bonusSaves * minsScale),
      cardsMomentum: round2(p.breakdown.cardsMomentum * playScale),
    };
    newNext = round2(
      clamp(
        newBreakdown.appearance +
          newBreakdown.xG +
          newBreakdown.xA +
          newBreakdown.xCS +
          newBreakdown.defCon +
          newBreakdown.bonusSaves +
          newBreakdown.cardsMomentum,
        0,
        25.0,
      ),
    );
  }

  const deltaGw1 = newNext - p.nextGwXPts;
  const newFive = round2(Math.max(0, p.fiveGwXPts + deltaGw1));
  const origHorizon = p.horizonGwXPts ? [...p.horizonGwXPts] : [p.nextGwXPts];
  const origHorizonPPlay = p.horizonPPlay ? [...p.horizonPPlay] : [p.pPlay];
  const newHorizon = origHorizon.map((v, idx) => (idx === 0 ? newNext : v));
  const newHorizonPPlay = origHorizonPPlay.map((v, idx) => (idx === 0 ? round2(targetPPlay) : v));
  const ratio = p.nextGwXPts > 0.1 ? clamp(newNext / p.nextGwXPts, 0, 2.2) : 1;

  return {
    ...p,
    pPlay: round2(targetPPlay),
    pStart: round2(targetPStart),
    p60Plus: round2(targetP60),
    expectedMinutes: round1(targetMins),
    nextGwXPts: newNext,
    fiveGwXPts: newFive,
    horizonGwXPts: newHorizon,
    horizonPPlay: newHorizonPPlay,
    simMeanXPts: round2(p.simMeanXPts > 0 ? p.simMeanXPts * ratio : newNext),
    intervalLow: round1(Math.max(0, p.intervalLow * ratio)),
    intervalHigh: round1(Math.max(newNext, p.intervalHigh * ratio)),
    pBlank2OrLess: round2(clamp(1 - (1 - p.pBlank2OrLess) * ratio, 0.05, 0.99)),
    pHaul10Plus: round2(clamp(p.pHaul10Plus * ratio, 0, 0.75)),
    breakdown: newBreakdown,
    isManualOverride: true,
    originalNextGwXPts: p.nextGwXPts,
    originalExpectedMinutes: p.expectedMinutes,
    originalPStart: p.pStart,
  };
}

export function applyManualOverridesToPlayers(
  players: PlayerPrediction[],
  overrides: Record<number, ManualPlayerOverride>,
): PlayerPrediction[] {
  if (!overrides || Object.keys(overrides).length === 0) return players;
  return players.map((p) => {
    const ov = overrides[p.id];
    return ov ? applySingleOverrideToPlayer(p, ov) : p;
  });
}

/**
 * Recomputes analytical (C, VC) recommendation bundle client-side when manual overrides are active.
 * Uses the exact same formula C.nextGwXPts + (1 - C.pPlay) * VC.nextGwXPts as the server engine.
 */
export function recomputeAnalyticalCaptainsClient(
  pool: PlayerPrediction[],
  baseBundle: CaptainRecommendationBundle,
): CaptainRecommendationBundle {
  const eligible = pool
    .filter((p) => !p.isBlankNext && p.pPlay > 0.05 && p.nextGwXPts > 0.1)
    .sort((a, b) => b.nextGwXPts - a.nextGwXPts);

  if (eligible.length === 0) return baseBundle;

  const topSlice = eligible.slice(0, Math.min(15, eligible.length));
  let bestC = topSlice[0];
  let bestVC = topSlice[1] ?? topSlice[0];
  let bestPairEV = -Infinity;

  if (topSlice.length === 1) {
    bestPairEV = topSlice[0].nextGwXPts;
  } else {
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
  }

  const topXPts = Math.max(0.1, eligible[0].nextGwXPts);
  const displayList = eligible.slice(0, Math.min(20, eligible.length));
  const candidates: CaptainCandidate[] = displayList.map((p, idx) => {
    const rating = round1(clamp((10 * p.nextGwXPts) / topXPts, 0, 10));
    const labels: CaptainCandidate['labels'] = [];
    if (p.id === bestC.id) labels.push('Captain');
    else if (p.id === bestVC.id) labels.push('Vice');
    if (rating >= 8.0 && p.pBlank2OrLess <= 0.36 && p.p60Plus >= 0.78) labels.push('Safer pick');
    if (rating >= 8.0 && p.ownershipPct <= 15) labels.push('Differential');

    const reasons: string[] = [];
    if (p.isManualOverride) reasons.push(`Manual override (${Math.round(p.pStart * 100)}% start)`);
    if (p.isDgwNext) reasons.push('Double GW');
    if (p.breakdown.xG >= 1.5) reasons.push(`+${p.breakdown.xG.toFixed(1)} xG pts`);
    if (p.breakdown.xA >= 0.8) reasons.push(`+${p.breakdown.xA.toFixed(1)} xA pts`);
    if (p.breakdown.xCS >= 1.2) reasons.push(`+${p.breakdown.xCS.toFixed(1)} CS pts`);
    if (reasons.length === 0) reasons.push(`${p.nextOpponentLabel} · ${p.expectedMinutes.toFixed(0)} xMins`);

    return {
      rank: idx + 1,
      player: p,
      captainRating: rating,
      expectedPts: round2(p.nextGwXPts),
      doubledPts: round2(p.nextGwXPts * 2),
      tripleCaptainGain: round2(p.nextGwXPts),
      gapToTop: round2(Math.max(0, topXPts - p.nextGwXPts)),
      pPlay: p.pPlay,
      p60Plus: p.p60Plus,
      pBlank2OrLess: p.pBlank2OrLess,
      pHaul10Plus: p.pHaul10Plus,
      intervalLow: p.intervalLow,
      intervalHigh: p.intervalHigh,
      ownershipPct: p.ownershipPct,
      reasons: reasons.slice(0, 3),
      labels,
      injuryWarning:
        p.status !== 'a' || p.chanceOfPlaying < 100
          ? p.news || `${p.chanceOfPlaying}% chance of playing`
          : null,
    };
  });

  const captain = candidates.find((c) => c.player.id === bestC.id) ?? candidates[0] ?? null;
  const viceCaptain = candidates.find((c) => c.player.id === bestVC.id) ?? candidates[1] ?? null;

  // Compute second-best DISTINCT captain's optimal (C, VC) pair EV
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
  const closeCallDelta =
    secondBestPairEV > -Infinity ? round2(Math.max(0, bestPairEV - secondBestPairEV)) : 99;

  return {
    ...baseBundle,
    captain,
    viceCaptain,
    pairExpectedPts: round2(bestPairEV),
    closeCallDelta,
    isCloseCall: topSlice.length >= 2 && closeCallDelta <= baseBundle.uncertaintyThreshold,
    tripleCaptainGain: round2(bestPairEV),
    candidates,
  };
}
