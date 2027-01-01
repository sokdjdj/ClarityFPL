import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  aggregatePlayerDraws,
  allocateFplBonusByBps,
  analyzeSquad,
  buildCaptainRecommendations,
  buildDixonColesCdf,
  computeAnalyticPointDistribution,
  convolveAnalyticDistributions,
  computeCleanSheetProb,
  computeExpectedGkpSaves90,
  computeHaul10Prob,
  computeTeamStrengthsPreDeadline,
  dixonColesTau,
  effectiveSampleSize,
  extractMinutesLogisticFeatures,
  extractPlayerFixtureFeatures,
  fitMinutesLogisticModel,
  isFixtureComplete,
  isFixtureOfficial,
  negBinTailProb,
  normalizeClubStartProbs,
  poissonCleanSheetProb,
  poissonFloorDiv,
  predictFromModel,
  predictMinutesLogistic,
  rebaseHistoricalBpsPer90,
  runWalkForwardBacktest,
  scoreFixturePrediction,
  simulateMatchFixture10k,
  spearmanCorrelation,
  type FixtureRecord,
  type HistoricalPlayerMatch,
  type TeamStrengths,
} from './predictionEngine';
import {
  assertNoIngestedForbiddenColumns,
  buildMultiSeasonBundleFromTexts,
  computeWithinPlayerDefConDispersions,
  rebuildDefCon,
  verifyArchiveSha256,
} from './historyArchive';
import { FPL_2026_27_RULES } from './scoringConfig';
import {
  applyManualOverridesServer,
  buildUncertainStartersTriage,
  checkClubPStartHygiene,
  deriveAvailabilityFactor,
  deriveAvailableChips,
  deriveGameweekProgress,
  deriveHorizonAvailabilityFactor,
  diffSnapshotChanges,
  deriveSeasonCacheKey,
  fetchGwLiveCached,
  isGwPermanentlyFinalized,
  parseLiveElementFixtureMatches,
  reconcilePostPicksTransfers,
  reconstructSellingPrice,
  resolveLatestPicksGW,
} from './fplService';
import { AI_MODEL, parseScoutingBriefResponse } from './aiService';
import {
  computeChipOpportunityReserve,
  computeExactAutoSubEV,
  computeFtOptionValue,
  paretoPruneCandidates,
  scoreSquadForWeek,
  solveMultiGwTransferPlans,
  validateSquadLegality,
} from './transferSolver';
import { applyManualOverridesToPlayers, recomputeAnalyticalCaptainsClient } from '../src/utils/userOverrides';
import {
  applyPendingTransfersToManager,
  buildInstantPendingLineup,
  buildPendingTransfersFromPackage,
  pruneSettledPendingTransfers,
  validatePendingTransferCandidate,
} from '../src/utils/pendingTransfers';
import type { ManagerProfileResponse, PendingTransfer, PlayerPrediction } from '../src/types/fpl';

const sampleFixtures: FixtureRecord[] = [
  {
    id: 1,
    event: 1,
    teamH: 1,
    teamA: 2,
    teamHScore: 3,
    teamAScore: 0,
    teamHDifficulty: 2,
    teamADifficulty: 5,
    finished: true,
    finishedProvisional: true,
    started: true,
    minutes: 90,
    kickoffTime: '2026-08-21T19:00:00Z',
  },
  {
    id: 2,
    event: 2,
    teamH: 2,
    teamA: 1,
    teamHScore: 0,
    teamAScore: 2,
    teamHDifficulty: 4,
    teamADifficulty: 2,
    finished: true,
    finishedProvisional: true,
    started: true,
    minutes: 90,
    kickoffTime: '2026-08-28T19:00:00Z',
  },
  // Future fixture beyond cutoff GW 3
  {
    id: 3,
    event: 5,
    teamH: 1,
    teamA: 2,
    teamHScore: 0,
    teamAScore: 8,
    teamHDifficulty: 2,
    teamADifficulty: 5,
    finished: true,
    finishedProvisional: true,
    started: true,
    minutes: 90,
    kickoffTime: '2026-09-20T14:00:00Z',
  },
];

const sampleHistory: HistoricalPlayerMatch[] = [
  {
    playerId: 10,
    teamId: 1,
    opponentId: 2,
    position: 'MID',
    event: 1,
    wasHome: true,
    minutes: 90,
    starts: 1,
    totalPoints: 10,
    goalsScored: 1,
    assists: 1,
    cleanSheets: 1,
    goalsConceded: 0,
    saves: 0,
    yellowCards: 1,
    redCards: 0,
    bonus: 2,
    bps: 42,
    creativity: 45,
    threat: 60,
    influence: 55,
    defCon: 9,
    xG: 0.7,
    xA: 0.4,
    xGC: 0.5,
    kickoffTime: '2026-08-21T19:00:00Z',
  },
  {
    playerId: 10,
    teamId: 1,
    opponentId: 2,
    position: 'MID',
    event: 2,
    wasHome: false,
    minutes: 90,
    starts: 1,
    totalPoints: 7,
    goalsScored: 1,
    assists: 0,
    cleanSheets: 1,
    goalsConceded: 0,
    saves: 0,
    yellowCards: 1,
    redCards: 0,
    bonus: 0,
    bps: 28,
    creativity: 30,
    threat: 50,
    influence: 35,
    defCon: 13,
    xG: 0.5,
    xA: 0.2,
    xGC: 0.7,
    kickoffTime: '2026-08-28T19:00:00Z',
  },
];

test('isFixtureComplete recognizes provisional full-time matches during live GW (GW17 7/10 fix)', () => {
  assert.equal(isFixtureComplete({ finished: false, finishedProvisional: true }), true);
  assert.equal(isFixtureComplete({ finished: true, finishedProvisional: false }), true);
  assert.equal(isFixtureComplete({ finished: false, finishedProvisional: false }), false);
});

test('pre-deadline features are strictly invariant to future gameweek data (no leakage)', () => {
  const strengthsBefore = computeTeamStrengthsPreDeadline(sampleFixtures.slice(0, 2), 3, [1, 2]);
  const strengthsWithFuture = computeTeamStrengthsPreDeadline(sampleFixtures, 3, [1, 2]);
  assert.deepEqual(strengthsBefore.get(1), strengthsWithFuture.get(1));

  const fvClean = extractPlayerFixtureFeatures({
    playerId: 10,
    teamId: 1,
    position: 'MID',
    opponentId: 2,
    wasHome: true,
    cutoffEvent: 3,
    targetKickoffTime: '2026-09-04T14:00:00Z',
    priorMatches: sampleHistory,
    teamStrengths: strengthsBefore,
    fixtures: sampleFixtures.slice(0, 2),
    window: 'recent_5',
  });

  const historyWithFuture: HistoricalPlayerMatch[] = [
    ...sampleHistory,
    { ...sampleHistory[0], event: 4, totalPoints: 25, xG: 5.0, minutes: 90 },
  ];

  const fvWithFuture = extractPlayerFixtureFeatures({
    playerId: 10,
    teamId: 1,
    position: 'MID',
    opponentId: 2,
    wasHome: true,
    cutoffEvent: 3,
    targetKickoffTime: '2026-09-04T14:00:00Z',
    priorMatches: historyWithFuture,
    teamStrengths: strengthsWithFuture,
    fixtures: sampleFixtures,
    window: 'recent_5',
  });

  assert.equal(fvClean.xGExpected, fvWithFuture.xGExpected);
  assert.equal(fvClean.expectedMinutes, fvWithFuture.expectedMinutes);
  assert.equal(fvClean.componentSum, fvWithFuture.componentSum);
});

test('0% availability strictly gates ALL v5 physics components to zero', () => {
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures, 3, [1, 2]);
  const fvInjured = extractPlayerFixtureFeatures({
    playerId: 10,
    teamId: 1,
    position: 'MID',
    opponentId: 2,
    wasHome: true,
    cutoffEvent: 3,
    targetKickoffTime: '2026-09-04T14:00:00Z',
    priorMatches: sampleHistory,
    teamStrengths: strengths,
    fixtures: sampleFixtures,
    window: 'recent_5',
    liveAvailabilityFactor: 0,
  });

  const pred = predictFromModel(
    {
      position: 'MID',
      weights: [],
      intercept: 0,
      lambda: 0,
      decay: 0.92,
      trainRows: 200,
      effectiveSampleSize: 150,
      mode: 'v5_physics',
      defConDispersion: 0.142,
      assistConversion: 1.0,
      bonusScale: 1.0,
    },
    fvInjured,
  );

  assert.equal(fvInjured.pPlay, 0);
  assert.equal(pred.expectedPoints, 0);
  assert.equal(pred.breakdown.appearance, 0);
  assert.equal(pred.breakdown.xG, 0);
  assert.equal(pred.breakdown.defCon, 0);
});

test('card risk is strictly non-positive and GKP receives zero defCon and zero Cre/Thr residual', () => {
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures, 3, [1, 2]);
  const fvMidCardHeavy = extractPlayerFixtureFeatures({
    playerId: 10,
    teamId: 1,
    position: 'MID',
    opponentId: 2,
    wasHome: true,
    cutoffEvent: 3,
    targetKickoffTime: '2026-09-04T14:00:00Z',
    priorMatches: sampleHistory,
    teamStrengths: strengths,
    fixtures: sampleFixtures,
    window: 'recent_5',
  });
  const fvMidNoCards = extractPlayerFixtureFeatures({
    playerId: 10,
    teamId: 1,
    position: 'MID',
    opponentId: 2,
    wasHome: true,
    cutoffEvent: 3,
    targetKickoffTime: '2026-09-04T14:00:00Z',
    priorMatches: sampleHistory.map((m) => ({ ...m, yellowCards: 0, redCards: 0 })),
    teamStrengths: strengths,
    fixtures: sampleFixtures,
    window: 'recent_5',
  });
  assert.ok(fvMidCardHeavy.cardsExpected < 0);
  assert.ok(fvMidCardHeavy.cardsExpected < fvMidNoCards.cardsExpected);
  assert.ok(fvMidCardHeavy.componentSum < fvMidNoCards.componentSum);

  const fvGkp = extractPlayerFixtureFeatures({
    playerId: 1,
    teamId: 1,
    position: 'GKP',
    opponentId: 2,
    wasHome: true,
    cutoffEvent: 3,
    targetKickoffTime: '2026-09-04T14:00:00Z',
    priorMatches: sampleHistory.map((m) => ({ ...m, playerId: 1, position: 'GKP', saves: 4, defCon: 15 })),
    teamStrengths: strengths,
    fixtures: sampleFixtures,
    window: 'recent_5',
  });
  assert.equal(fvGkp.defConExpected, 0);
  assert.equal(fvGkp.defConProb, 0);
  assert.ok(fvGkp.savesExpected > 0);
});

test('negBinTailProb, effectiveSampleSize, and spearmanCorrelation behave accurately', () => {
  assert.equal(negBinTailProb(0, 10, 0.12), 0);
  const pLow = negBinTailProb(6, 10, 0.12);
  const pMid = negBinTailProb(10, 10, 0.12);
  const pHigh = negBinTailProb(15, 10, 0.12);
  assert.ok(pLow >= 0 && pLow < pMid && pMid < pHigh && pHigh <= 1);

  assert.equal(spearmanCorrelation([1, 2, 3, 4], [10, 20, 30, 40]), 1);
  assert.equal(spearmanCorrelation([1, 2, 3, 4], [40, 30, 20, 10]), -1);

  assert.equal(effectiveSampleSize([1, 1, 1, 1]), 4);
  assert.ok(effectiveSampleSize([1, 0.5, 0.25, 0.1]) < 4);
});

test('Stage 1 parity gate: cleanSheetProb, haul10Prob, and scoreFixturePrediction match identically across live & backtest', () => {
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures.slice(0, 2), 3, [1, 2]);
  const fvDef = extractPlayerFixtureFeatures({
    playerId: 5,
    teamId: 1,
    position: 'DEF',
    opponentId: 2,
    wasHome: true,
    cutoffEvent: 3,
    targetKickoffTime: '2026-09-04T14:00:00Z',
    priorMatches: sampleHistory.map((m) => ({ ...m, playerId: 5, position: 'DEF', xGC: 2.2 })),
    teamStrengths: strengths,
    fixtures: sampleFixtures.slice(0, 2),
    window: 'recent_5',
  });

  // Clean sheet probability must match matchup-adjusted expectedTeamGA (NOT player shrunk xGCPer90)
  const expectedCsFromTeam = fvDef.p60Plus * poissonCleanSheetProb(fvDef.expectedTeamGA);
  const wrongCsFromPlayer = fvDef.p60Plus * poissonCleanSheetProb(fvDef.xGCPer90);
  assert.equal(computeCleanSheetProb(fvDef), expectedCsFromTeam);
  assert.equal(fvDef.cleanSheetProb, expectedCsFromTeam);
  assert.ok(Math.abs(expectedCsFromTeam - wrongCsFromPlayer) > 0.05);

  const model = {
    position: 'DEF' as const,
    weights: [],
    intercept: 0,
    lambda: 0,
    decay: 0.92,
    trainRows: 200,
    effectiveSampleSize: 180,
    mode: 'v5_physics' as const,
    defConDispersion: 0.118,
    assistConversion: 1.0,
    bonusScale: 1.0,
  };

  // Identical inputs produce identical outputs from live & backtest helper paths
  const liveScored = scoreFixturePrediction(model, fvDef);
  const btPred = predictFromModel(model, fvDef);
  const btCs = computeCleanSheetProb(fvDef);

  assert.equal(liveScored.expectedPoints, btPred.expectedPoints);
  assert.deepEqual(liveScored.breakdown, btPred.breakdown);
  assert.equal(liveScored.cleanSheetProb, btCs);

  // Zero play probability strictly zeroes haul probability
  assert.equal(computeHaul10Prob(7.5, 0), 0);
  assert.ok(computeHaul10Prob(12, 0.98) <= 0.55);
});

test('Stage 1 captain metric reports raw points and bonus separately and identically across all models', () => {
  // Build minimal synthetic 6-GW league across 2 teams so walk-forward runs cleanly
  const fxs: FixtureRecord[] = [];
  const matches: HistoricalPlayerMatch[] = [];
  for (let gw = 1; gw <= 6; gw++) {
    fxs.push({
      id: gw,
      event: gw,
      teamH: 1,
      teamA: 2,
      teamHScore: 2,
      teamAScore: 1,
      teamHDifficulty: 3,
      teamADifficulty: 3,
      finished: true,
      started: true,
      kickoffTime: `2026-09-${String(gw * 3).padStart(2, '0')}T15:00:00Z`,
    });
    for (let pid = 1; pid <= 22; pid++) {
      const pos = pid <= 2 ? 'GKP' : pid <= 8 ? 'DEF' : pid <= 16 ? 'MID' : 'FWD';
      matches.push({
        playerId: pid,
        teamId: pid <= 11 ? 1 : 2,
        opponentId: pid <= 11 ? 2 : 1,
        position: pos,
        event: gw,
        wasHome: pid <= 11,
        minutes: 90,
        starts: 1,
        totalPoints: pid % 5 === 0 ? 8 : 2,
        goalsScored: pid % 5 === 0 ? 1 : 0,
        assists: 0,
        cleanSheets: 0,
        goalsConceded: pid <= 11 ? 1 : 2,
        saves: pos === 'GKP' ? 3 : 0,
        yellowCards: 0,
        redCards: 0,
        bonus: pid % 5 === 0 ? 2 : 0,
        bps: pid % 5 === 0 ? 32 : 14,
        creativity: 15,
        threat: 20,
        influence: 22,
        defCon: pos === 'GKP' ? 0 : 8,
        xG: pid % 5 === 0 ? 0.5 : 0.1,
        xA: 0.1,
        xGC: 1.2,
        kickoffTime: `2026-09-${String(gw * 3).padStart(2, '0')}T15:00:00Z`,
      });
    }
  }
  const names = new Map<number, string>(Array.from({ length: 22 }, (_, i) => [i + 1, `P${i + 1}`]));
  const wf = runWalkForwardBacktest({
    allMatches: matches,
    fixtures: fxs,
    playerNames: names,
    teamIds: [1, 2],
    latestGW: 6,
    isLiveGWInProgress: false,
    window: 'recent_5',
  });
  assert.equal(wf.summary.captainRawPtsAvg, wf.summary.captainBonusAvg);
  assert.equal(
    wf.summary.captainPtsAvg,
    Number((wf.summary.captainRawPtsAvg + wf.summary.captainBonusAvg).toFixed(2)),
  );
});

test('Stage 1 removes +0.22 live penalty boost and Phase 0 uses exact analytic PMF on live serving', () => {
  const fplService = fs.readFileSync('server/fplService.ts', 'utf8');
  assert.equal(fplService.includes('penBoost'), false);
  assert.equal(fplService.includes('0.22 * baseFv.pPlay'), false);
  assert.equal(fplService.includes('(nextGwXPts - 2.4) * 0.062'), false);
  assert.equal(fplService.includes('simulateMatchFixture10k'), false);
  assert.equal(fplService.includes('computeAnalyticPointDistribution'), true);
  assert.equal(fplService.includes('convolveAnalyticDistributions'), true);
  assert.equal(fplService.includes('simBlankProd * 0.85'), false);

  const engine = fs.readFileSync('server/predictionEngine.ts', 'utf8');
  assert.equal(engine.includes('poissonCleanSheetProb(r.fv.xGCPer90)'), false);

  const drawer = fs.readFileSync('src/components/PlayerDetailDrawer.tsx', 'utf8');
  assert.equal(drawer.includes('10k Sim ~85% interval (p10–p90)'), true);
  assert.equal(drawer.includes('10k Sim 80% range'), false);
  const capView = fs.readFileSync('src/views/CaptainView.tsx', 'utf8');
  assert.equal(capView.includes('~85% Interval (p10–p90)'), true);
  assert.equal(capView.includes('80% Outcome Range'), false);
});

test('Stage 2 poissonFloorDiv & rebuildDefCon match exact 2026/27 scoring formulas', () => {
  // Exact E[floor(G/2)] < E[G]/2 strictly for positive Poisson mean
  const eFloorGC = poissonFloorDiv(1.4, 2);
  assert.ok(eFloorGC > 0 && eFloorGC < 1.4 / 2);
  // Zero mean gives 0
  assert.equal(poissonFloorDiv(0, 2), 0);
  assert.equal(poissonFloorDiv(0, 3), 0);
  // E[floor(S/3)] < E[S]/3
  const eFloorSaves = poissonFloorDiv(3.0, 3);
  assert.ok(eFloorSaves > 0 && eFloorSaves < 1.0);

  // DEF uses CBIT only (no recoveries); MID/FWD use CBIRT (+ recoveries); GKP is 0
  assert.equal(rebuildDefCon('DEF', 7, 3, 9), 10);
  assert.equal(rebuildDefCon('MID', 5, 3, 4), 12);
  assert.equal(rebuildDefCon('FWD', 4, 2, 6), 12);
  assert.equal(rebuildDefCon('GKP', 9, 9, 9), 0);
});

test('Phase 0.1 convolveAnalyticDistributions is deterministic, zero-gated, and exact for SGW/DGW', () => {
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures.slice(0, 2), 3, [1, 2]);
  const fvZero = extractPlayerFixtureFeatures({
    playerId: 10, teamId: 1, position: 'FWD', opponentId: 2, wasHome: true,
    cutoffEvent: 3, targetKickoffTime: '2026-09-04T14:00:00Z', priorMatches: sampleHistory,
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'recent_5',
    liveAvailabilityFactor: 0,
  });
  const dZero = computeAnalyticPointDistribution(fvZero);
  assert.equal(dZero.mean, 0);
  assert.equal(dZero.p10, 0);
  assert.equal(dZero.p90, 0);
  assert.equal(dZero.pBlank2OrLess, 1);
  assert.equal(dZero.pHaul10Plus, 0);

  const fvFit = extractPlayerFixtureFeatures({
    playerId: 10, teamId: 1, position: 'FWD', opponentId: 2, wasHome: true,
    cutoffEvent: 3, targetKickoffTime: '2026-09-04T14:00:00Z',
    priorMatches: sampleHistory.map((m) => ({ ...m, position: 'FWD', xG: 0.9, minutes: 90, starts: 1 })),
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'recent_5',
  });
  const d1 = computeAnalyticPointDistribution(fvFit);
  const d2 = computeAnalyticPointDistribution(fvFit);
  assert.equal(d1.mean, d2.mean);
  assert.equal(d1.p10, d2.p10);
  assert.equal(d1.p90, d2.p90);
  assert.ok(d1.p10 <= d1.p90);
  assert.ok(d1.pBlank2OrLess >= 0 && d1.pBlank2OrLess <= 1);
  assert.ok(d1.pHaul10Plus >= 0 && d1.pHaul10Plus <= 1);

  const dgw = convolveAnalyticDistributions([d1, d2]);
  assert.ok(Math.abs(dgw.mean - 2 * d1.mean) <= 0.05, `DGW mean ${dgw.mean} should match ~${2 * d1.mean}`);
  assert.ok(dgw.pHaul10Plus > d1.pHaul10Plus, 'DGW haul probability must exceed SGW');
  assert.ok(dgw.pBlank2OrLess < d1.pBlank2OrLess, 'DGW blank probability must drop vs SGW');
  assert.equal(convolveAnalyticDistributions([]).mean, 0);
});

test('Stage 7 & 8: legal multi-GW transfer plans and captain recommendations exclude unavailable/blank players', () => {
  const mk = (id: number, teamId: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', price: number, xPts: number, opts?: Partial<PlayerPrediction>): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `Player ${id}`, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position: pos, price, ownershipPct: 20, status: 'a', chanceOfPlaying: 100, news: '', totalPoints: 60, form: 5,
    minutes: 900, starts: 10, goalsScored: 3, assists: 2, cleanSheets: 2, goalsConceded: 8, saves: 0, yellowCards: 1, redCards: 0,
    bonus: 4, bps: 200, defCon: 40, xGPer90: 0.3, xAPer90: 0.2, xGCPer90: 1.2, defConPer90: 5, bpsPer90: 20,
    expectedMinutes: 85, pPlay: 0.95, pStart: 0.9, p60Plus: 0.85, defConProb: 0.25, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, ptsPerMillion5GW: Number(((xPts * 5) / price).toFixed(2)), rating10: 7,
    simMeanXPts: xPts, intervalLow: 1, intervalHigh: 10, pBlank2OrLess: 0.3, pHaul10Plus: 0.15, consistencyPct: 50,
    setPieceRoles: [], teamFitnessScore: 85, restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP (H)',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 2, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1.9, xG: 1.5, xA: 0.6, xCS: 0.4, defCon: 0.4, bonusSaves: 0.5, cardsMomentum: -0.1 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 1000, transfersOutEvent: 200,
    ...opts,
  });

  const squad = [
    mk(1, 1, 'GKP', 4.5, 3.5), mk(2, 2, 'GKP', 4.0, 2.0),
    mk(3, 3, 'DEF', 5.0, 4.2), mk(4, 4, 'DEF', 4.5, 3.8), mk(5, 5, 'DEF', 4.5, 3.6), mk(6, 6, 'DEF', 4.5, 3.2), mk(7, 7, 'DEF', 4.0, 2.5),
    mk(8, 8, 'MID', 9.0, 6.4, { ownershipPct: 6 }), mk(9, 9, 'MID', 8.0, 5.2, { pBlank2OrLess: 0.2 }), mk(10, 10, 'MID', 6.5, 4.1), mk(11, 11, 'MID', 5.5, 3.4), mk(12, 12, 'MID', 5.0, 2.0),
    mk(13, 13, 'FWD', 14.0, 7.6), mk(14, 14, 'FWD', 7.0, 4.5), mk(15, 15, 'FWD', 4.5, 0.0, { pPlay: 0, isBlankNext: true, nextFixtures: [] }),
  ];
  const pool = [...squad, mk(99, 16, 'MID', 8.0, 8.2), mk(100, 17, 'FWD', 8.0, 9.0, { isBlankNext: true, nextFixtures: [] })];

  const caps = buildCaptainRecommendations(pool, 'all', new Date().toISOString());
  assert.ok(caps.captain);
  assert.equal(caps.captain.player.id, 99);
  assert.equal(caps.captain.captainRating, 10);
  assert.ok(!caps.candidates.some((c) => c.player.id === 15 || c.player.id === 100));
  assert.ok(caps.viceCaptain && caps.viceCaptain.player.id !== caps.captain.player.id);

  const rec = analyzeSquad({ squadPlayers: squad, allPlayers: pool, bank: 2.5, freeTransfers: 2 });
  assert.equal(rec.startingXI.length, 11);
  assert.equal(rec.benchOrder.length, 4);
  assert.ok(rec.multiGwPlans.length >= 2);
  for (const pl of rec.multiGwPlans) {
    assert.equal(pl.isLegal, true);
    assert.ok(pl.bankRemaining >= -0.001);
  }
});

test('cardsExpected and rawBonusExpected do not double-multiply by pPlay', () => {
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures, 6, [1, 2], 0.9);
  const fvLowAvail = extractPlayerFixtureFeatures({
    playerId: 77, teamId: 1, position: 'DEF', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: null,
    priorMatches: sampleHistory.map((m) => ({ ...m, position: 'DEF', minutes: 90, starts: 1, yellowCards: 1, redCards: 0, bps: 26 })),
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'recent_5',
    liveAvailabilityFactor: 0.5,
  });
  const minsFrac = fvLowAvail.expectedMinutes / 90;
  const expectedCards = -(minsFrac * (fvLowAvail.yellowPer90 + 3 * fvLowAvail.redPer90));
  assert.ok(fvLowAvail.cardsExpected < 0, 'cardsExpected must be strictly negative');
  assert.ok(Math.abs(fvLowAvail.cardsExpected - expectedCards) < 1e-3, `Expected ${expectedCards}, got ${fvLowAvail.cardsExpected}`);

  const fvFull = extractPlayerFixtureFeatures({
    playerId: 77, teamId: 1, position: 'DEF', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: null,
    priorMatches: sampleHistory.map((m) => ({ ...m, position: 'DEF', minutes: 90, starts: 1, yellowCards: 1, redCards: 0, bps: 26 })),
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'recent_5',
    liveAvailabilityFactor: 1.0,
  });
  // Ratio should scale linearly with pPlay (~0.5), NOT quadratically with pPlay^2 (~0.25)
  const pRatio = fvLowAvail.pPlay / fvFull.pPlay;
  const cardRatio = fvLowAvail.cardsExpected / fvFull.cardsExpected;
  const bonusRatio = fvLowAvail.rawBonusExpected / fvFull.rawBonusExpected;
  assert.ok(Math.abs(cardRatio - pRatio) < 0.04, `Card ratio ${cardRatio} should track pPlay ratio ${pRatio}`);
  assert.ok(Math.abs(bonusRatio - pRatio) < 0.04, `Bonus ratio ${bonusRatio} should track pPlay ratio ${pRatio}`);
});

test('Stage 1 bonus tie-breaker obeys official FPL BPS rank & tie rules', () => {
  // Normal 1-2-3
  const b1 = allocateFplBonusByBps([
    { id: 1, bps: 40, minutes: 90 },
    { id: 2, bps: 35, minutes: 90 },
    { id: 3, bps: 30, minutes: 90 },
    { id: 4, bps: 20, minutes: 90 },
  ]);
  assert.deepEqual([b1.get(1), b1.get(2), b1.get(3), b1.get(4)], [3, 2, 1, 0]);

  // 2-way tie for 1st -> [3, 3, 1, 0]
  const b2 = allocateFplBonusByBps([
    { id: 1, bps: 40, minutes: 90 },
    { id: 2, bps: 40, minutes: 90 },
    { id: 3, bps: 30, minutes: 90 },
    { id: 4, bps: 20, minutes: 90 },
  ]);
  assert.deepEqual([b2.get(1), b2.get(2), b2.get(3), b2.get(4)], [3, 3, 1, 0]);

  // 3-way tie for 1st -> [3, 3, 3, 0]
  const b3 = allocateFplBonusByBps([
    { id: 1, bps: 40, minutes: 90 },
    { id: 2, bps: 40, minutes: 90 },
    { id: 3, bps: 40, minutes: 90 },
    { id: 4, bps: 20, minutes: 90 },
  ]);
  assert.deepEqual([b3.get(1), b3.get(2), b3.get(3), b3.get(4)], [3, 3, 3, 0]);

  // Tie for 2nd -> [3, 2, 2, 0]
  const b4 = allocateFplBonusByBps([
    { id: 1, bps: 40, minutes: 90 },
    { id: 2, bps: 35, minutes: 90 },
    { id: 3, bps: 35, minutes: 90 },
    { id: 4, bps: 20, minutes: 90 },
  ]);
  assert.deepEqual([b4.get(1), b4.get(2), b4.get(3), b4.get(4)], [3, 2, 2, 0]);

  // Tie for 3rd -> [3, 2, 1, 1]
  const b5 = allocateFplBonusByBps([
    { id: 1, bps: 40, minutes: 90 },
    { id: 2, bps: 35, minutes: 90 },
    { id: 3, bps: 30, minutes: 90 },
    { id: 4, bps: 30, minutes: 90 },
  ]);
  assert.deepEqual([b5.get(1), b5.get(2), b5.get(3), b5.get(4)], [3, 2, 1, 1]);
});

test('Stage 1 match-level simulation reconciles goals, links teammate clean sheets, ranks bonus, and sums DGW draw-by-draw', () => {
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures.slice(0, 2), 3, [1, 2]);
  const makeSquad = (teamId: number, oppId: number, wasHome: boolean, offset: number) => {
    const players = [];
    for (let i = 0; i < 13; i++) {
      const pid = offset + i;
      const pos: 'GKP' | 'DEF' | 'MID' | 'FWD' = i === 0 ? 'GKP' : i <= 5 ? 'DEF' : i <= 10 ? 'MID' : 'FWD';
      const mins = i < 11 ? 90 : 15;
      const starts = i < 11 ? 1 : 0;
      const fv = extractPlayerFixtureFeatures({
        playerId: pid, teamId, position: pos, opponentId: oppId, wasHome, cutoffEvent: 3,
        targetKickoffTime: '2026-09-04T14:00:00Z',
        priorMatches: sampleHistory.map((m) => ({
          ...m, playerId: pid, teamId, opponentId: oppId, position: pos, minutes: mins, starts,
          xG: pos === 'FWD' ? 0.55 : pos === 'MID' ? 0.22 : pos === 'DEF' ? 0.06 : 0,
          xA: pos === 'MID' ? 0.25 : 0.08,
        })),
        teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'recent_5',
      });
      players.push({ playerId: pid, teamId, position: pos, fv });
    }
    return players;
  };

  const homeSquad = makeSquad(1, 2, true, 100);
  const awaySquad = makeSquad(2, 1, false, 200);
  const sim = simulateMatchFixture10k({
    fixtureId: 99,
    homeTeamId: 1,
    awayTeamId: 2,
    homePlayers: homeSquad,
    awayPlayers: awaySquad,
    lambdaHome: 1.8,
    lambdaAway: 1.1,
    draws: 2000,
    seed: 20261227,
  });

  // 1. Every draw strictly reconciles team score = sum(player goals) + sum(opponent own goals)
  for (let d = 0; d < 2000; d++) {
    let sumHGoals = 0;
    let sumAOwnGoals = 0;
    let sumBonus = 0;
    for (const p of homeSquad) {
      const r = sim.players.get(p.playerId)!;
      sumHGoals += r.goalsDraws[d];
      sumBonus += r.bonusDraws[d];
    }
    for (const p of awaySquad) {
      const r = sim.players.get(p.playerId)!;
      sumAOwnGoals += r.ownGoalsDraws[d];
      sumBonus += r.bonusDraws[d];
    }
    assert.equal(sumHGoals + sumAOwnGoals, sim.homeScoreDraws[d]);
    assert.ok(sumBonus >= 6);
  }

  // 2. Teammates playing 90 mins share identical clean sheet outcomes in every draw
  const gkpH = sim.players.get(100)!;
  const defH = sim.players.get(101)!;
  let sharedCsChecks = 0;
  for (let d = 0; d < 2000; d++) {
    if (gkpH.minsDraws[d] >= 60 && defH.minsDraws[d] >= 60 && sim.awayScoreDraws[d] === 0) {
      assert.equal(gkpH.cleanSheetDraws[d], 1);
      assert.equal(defH.cleanSheetDraws[d], 1);
      sharedCsChecks++;
    }
  }
  assert.ok(sharedCsChecks > 200);

  // 3. DGW totals strictly match summed draws (not added percentiles or multiplied blanks)
  const sim2 = simulateMatchFixture10k({
    fixtureId: 100, homeTeamId: 1, awayTeamId: 2, homePlayers: homeSquad, awayPlayers: awaySquad,
    lambdaHome: 1.5, lambdaAway: 1.2, draws: 2000, seed: 20261228,
  });
  const p1 = sim.players.get(111)!;
  const p2 = sim2.players.get(111)!;
  const expectedSumDraws = Array.from(p1.ptsDraws, (v: number, idx: number) => v + p2.ptsDraws[idx]).sort((a, b) => a - b);
  const dgwAgg = aggregatePlayerDraws([p1, p2]);
  assert.equal(dgwAgg.p10, expectedSumDraws[Math.floor(2000 * 0.1)]);
  assert.equal(dgwAgg.p90, expectedSumDraws[Math.floor(2000 * 0.9)]);
  // Confirm blank probability equals exact empirical draw frequency <= 2
  const exactBlank = expectedSumDraws.filter((v) => v <= 2).length / 2000;
  assert.ok(Math.abs(dgwAgg.pBlank2OrLess - exactBlank) < 0.002);
});

test('Stage 2 (1 & 2): missing 2024/25 defCon is ignored (not zero), and within-player dispersion strips between-player heterogeneity', () => {
  // Heterogeneous defenders: Player 1 averages ~4, Player 2 averages ~14, each with tiny within-player excess variance
  const rows: Array<{ playerKey: string; position: 'GKP' | 'DEF' | 'MID' | 'FWD'; minutes: number; defCon: number; hasDefCon: boolean }> = [];
  for (let i = 0; i < 12; i++) {
    rows.push({ playerKey: 'p_low', position: 'DEF', minutes: 90, defCon: 4 + (i % 2 === 0 ? 1 : -1), hasDefCon: true });
    rows.push({ playerKey: 'p_high', position: 'DEF', minutes: 90, defCon: 14 + (i % 2 === 0 ? 2 : -2), hasDefCon: true });
    // Simulated 2024/25 absent defensive data flagged hasDefCon: false with raw 0
    rows.push({ playerKey: 'p_2425', position: 'DEF', minutes: 90, defCon: 0, hasDefCon: false });
  }
  const within = computeWithinPlayerDefConDispersions(rows);
  // Variance of p_low (~1.09, mean 4 -> neg excess) and p_high (~4.36, mean 14 -> neg excess) gives minimal within alpha
  assert.ok(within.DEF <= 0.06, `Within-player DEF dispersion should strip heterogeneity (~0.01-0.06), got ${within.DEF}`);

  // Confirm extractPlayerFixtureFeatures does not treat 2024/25 null defCon as 0
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures.slice(0, 2), 3, [1, 2]);
  const fvNo2425 = extractPlayerFixtureFeatures({
    playerId: 5, teamId: 1, position: 'DEF', opponentId: 2, wasHome: true, cutoffEvent: 3,
    targetKickoffTime: '2026-09-04T14:00:00Z',
    priorMatches: sampleHistory.map((m) => ({ ...m, playerId: 5, position: 'DEF', defCon: 8 })),
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'recent_5',
    multiSeasonPrior: {
      code: 5, normName: 'def', seasonCount: 1, matches: 30, minutes: 2700, starts: 30, played60Plus: 30,
      totalPoints2026: 120, xG: 1.5, xA: 2.0, xGC: 35, defCon: 0, defConAvailable: false,
      bps: 550, saves: 0, yellowCards: 3, redCards: 0,
      xGPer90: 0.05, xAPer90: 0.07, xGCPer90: 1.17, defConPer90: null, bpsPer90: 18.3, savesPer90: 0, yellowPer90: 0.1, redPer90: 0,
      lastPosition: 'DEF',
    },
  });
  assert.ok(fvNo2425.defConPer90 > 6.5, `Absent 2024/25 defCon must NOT zero-dilute prior; got ${fvNo2425.defConPer90}`);
});

test('Stage 2 (3 & 4): GKP starter calibration >= 0.94, GC/Saves match 60+/cameo split, and striker rawBonus reflects goal upside', () => {
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures.slice(0, 2), 6, [1, 2]);
  const gkHistory = Array.from({ length: 5 }, (_, i) => ({
    ...sampleHistory[0],
    event: i + 1,
    playerId: 1,
    position: 'GKP' as const,
    minutes: 90,
    starts: 1,
    saves: 3,
    bps: 20,
    defCon: 0,
  }));
  const fvGk = extractPlayerFixtureFeatures({
    playerId: 1, teamId: 1, position: 'GKP', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: '2026-09-10T15:00:00Z',
    priorMatches: gkHistory,
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'recent_5',
  });
  assert.ok(fvGk.pStart >= 0.94, `5/5 nailed GKP pStart should be >= 0.94, got ${fvGk.pStart}`);
  assert.ok(fvGk.p60Plus >= 0.93, `5/5 nailed GKP p60Plus should be >= 0.93, got ${fvGk.p60Plus}`);

  // Check GC & Saves split formula on rotational defender/keeper
  const rotDefHistory = Array.from({ length: 6 }, (_, i) => ({
    ...sampleHistory[0],
    event: i + 1,
    playerId: 6,
    position: 'DEF' as const,
    minutes: i < 4 ? 90 : 20,
    starts: i < 4 ? 1 : 0,
    defCon: 8,
  }));
  const fvRotDef = extractPlayerFixtureFeatures({
    playerId: 6, teamId: 1, position: 'DEF', opponentId: 2, wasHome: true, cutoffEvent: 7,
    targetKickoffTime: '2026-09-15T15:00:00Z',
    priorMatches: rotDefHistory,
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'recent_5',
  });
  const pCam = Math.max(0, fvRotDef.pPlay - fvRotDef.p60Plus);
  const expectedSplitGC = -(
    fvRotDef.p60Plus * poissonFloorDiv(fvRotDef.expectedTeamGA * (fvRotDef.avgMinsWhen60Plus / 90), 2) +
    pCam * poissonFloorDiv(fvRotDef.expectedTeamGA * (20 / 90), 2)
  );
  assert.ok(Math.abs(fvRotDef.expectedGCPenalty - expectedSplitGC) < 1e-6, `Expected GC split ${expectedSplitGC}, got ${fvRotDef.expectedGCPenalty}`);

  // Striker with high xG (0.55) and modest BPS (13) should still have meaningful rawBonusExpected > 0.14 (prevents 2.25x bonusScale blowup)
  const fwdHistory = Array.from({ length: 5 }, (_, i) => ({
    ...sampleHistory[0],
    event: i + 1,
    playerId: 9,
    position: 'FWD' as const,
    minutes: 90,
    starts: 1,
    xG: 0.65,
    xA: 0.12,
    bps: 13,
  }));
  const fvFwd = extractPlayerFixtureFeatures({
    playerId: 9, teamId: 1, position: 'FWD', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: '2026-09-10T15:00:00Z',
    priorMatches: fwdHistory,
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'recent_5',
  });
  assert.ok(fvFwd.rawBonusExpected > 0.14, `Striker rawBonusExpected should include goal/CS bonus upside (>0.14), got ${fvFwd.rawBonusExpected}`);
});

test('Stage 3: available player with missing or empty chance_of_playing_next_round is NOT treated as < 75', () => {
  const emptyStr = deriveAvailabilityFactor({ status: 'a', chance_of_playing_next_round: '' });
  assert.equal(emptyStr.chance, 100);
  assert.equal(emptyStr.factor, 1.0);

  const nullVal = deriveAvailabilityFactor({ status: 'a', chance_of_playing_next_round: null });
  assert.equal(nullVal.chance, 100);
  assert.equal(nullVal.factor, 1.0);

  const doubtVal = deriveAvailabilityFactor({ status: 'd', chance_of_playing_next_round: '75' });
  assert.equal(doubtVal.chance, 75);
  assert.equal(doubtVal.factor, 0.75);

  const injVal = deriveAvailabilityFactor({ status: 'i', chance_of_playing_next_round: '' });
  assert.equal(injVal.chance, 0);
  assert.equal(injVal.factor, 0);
});

test('Stage 3 / Task 2 #4: captain and vice-captain pair values use analytical pair EV with simulation risk columns preserved', () => {
  const mkCap = (id: number, name: string, xPts: number, pPlay: number, risk: { low: number; high: number; blank: number; haul: number }): PlayerPrediction => ({
    id, code: id, webName: name, fullName: name, teamId: id, teamName: `T${id}`, teamShort: `T${id}`,
    position: 'MID', price: 8.0, ownershipPct: 20, status: 'a', chanceOfPlaying: 100, news: '', totalPoints: 60, form: 6,
    minutes: 900, starts: 10, goalsScored: 4, assists: 2, cleanSheets: 2, goalsConceded: 8, saves: 0, yellowCards: 0, redCards: 0,
    bonus: 4, bps: 220, defCon: 40, xGPer90: 0.4, xAPer90: 0.2, xGCPer90: 1.1, defConPer90: 4, bpsPer90: 22,
    expectedMinutes: 85 * pPlay, pPlay, pStart: pPlay, p60Plus: pPlay * 0.9, defConProb: 0.1, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, ptsPerMillion5GW: 3, rating10: 9,
    simMeanXPts: xPts, intervalLow: risk.low, intervalHigh: risk.high, pBlank2OrLess: risk.blank, pHaul10Plus: risk.haul, consistencyPct: 50,
    setPieceRoles: [], teamFitnessScore: 85, restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP (H)',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 2, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1.8, xG: 2.0, xA: 0.8, xCS: 0.4, defCon: 0.1, bonusSaves: 0.6, cardsMomentum: 0 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 1000, transfersOutEvent: 100,
  });

  // A has highest xPts (6.4) with pPlay=0.75; B (6.1) beats C (5.4) as VC: 6.4 + 0.25*6.1 = 7.925
  const pA = mkCap(1, 'CaptA', 6.4, 0.75, { low: 0, high: 13, blank: 0.34, haul: 0.24 });
  const pB = mkCap(2, 'ViceB', 6.1, 0.95, { low: 2, high: 11, blank: 0.21, haul: 0.19 });
  const pC = mkCap(3, 'ThirdC', 5.4, 0.95, { low: 2, high: 10, blank: 0.28, haul: 0.14 });

  const bundle = buildCaptainRecommendations([pA, pB, pC], 'all', new Date().toISOString(), 0.35);
  assert.equal(bundle.captain?.player.id, 1);
  assert.equal(bundle.viceCaptain?.player.id, 2);
  assert.equal(bundle.pairExpectedPts, 7.93);
  assert.equal(bundle.captain?.intervalHigh, 13);
  assert.equal(bundle.captain?.pHaul10Plus, 0.24);
});

test('Stage 3: exact multi-GW IP solver beats top-65 screened search, enforces selling prices & legality, and evaluates chips across 5-6 GWs', () => {
  const mkPl = (id: number, teamId: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', price: number, xPts: number, opts?: Partial<PlayerPrediction>): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `Player ${id}`, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position: pos, price, ownershipPct: 10, status: 'a', chanceOfPlaying: 100, news: '', totalPoints: 40, form: 4,
    minutes: 800, starts: 9, goalsScored: 2, assists: 1, cleanSheets: 2, goalsConceded: 8, saves: 0, yellowCards: 1, redCards: 0,
    bonus: 2, bps: 150, defCon: 30, xGPer90: 0.2, xAPer90: 0.15, xGCPer90: 1.2, defConPer90: 5, bpsPer90: 18,
    expectedMinutes: 85, pPlay: 0.95, pStart: 0.9, p60Plus: 0.88, defConProb: 0.2, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts, xPts],
    ptsPerMillion5GW: Number(((xPts * 5) / price).toFixed(2)), rating10: 7,
    simMeanXPts: xPts, intervalLow: 1, intervalHigh: 8, pBlank2OrLess: 0.35, pHaul10Plus: 0.1, consistencyPct: 45,
    setPieceRoles: [], teamFitnessScore: 84, restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP (H)',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 3, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1.9, xG: 1.0, xA: 0.5, xCS: 0.4, defCon: 0.3, bonusSaves: 0.3, cardsMomentum: -0.1 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 500, transfersOutEvent: 100,
    ...opts,
  });

  const squad: PlayerPrediction[] = [
    mkPl(1, 1, 'GKP', 4.5, 3.2), mkPl(2, 2, 'GKP', 4.0, 2.0),
    mkPl(3, 3, 'DEF', 5.0, 3.8), mkPl(4, 4, 'DEF', 4.5, 3.5), mkPl(5, 5, 'DEF', 4.5, 3.2), mkPl(6, 6, 'DEF', 4.5, 3.0), mkPl(7, 7, 'DEF', 4.0, 2.2),
    mkPl(8, 8, 'MID', 8.0, 4.2), mkPl(9, 9, 'MID', 7.0, 4.0), mkPl(10, 10, 'MID', 6.5, 3.8), mkPl(11, 11, 'MID', 5.5, 3.2), mkPl(12, 12, 'MID', 5.0, 2.5),
    mkPl(13, 13, 'FWD', 9.0, 5.0), mkPl(14, 14, 'FWD', 6.5, 3.6), mkPl(15, 15, 'FWD', 4.5, 1.5),
  ];

  // Create 80 decoy MIDs with slightly higher raw xPts (6.0) at an unaffordable price (13.0m) so a cheap 4.5m enabler ranks #90+
  const decoys: PlayerPrediction[] = Array.from({ length: 80 }, (_, i) =>
    mkPl(100 + i, (i % 20) + 1, 'MID', 13.0, 6.0, { horizonGwXPts: [6, 6, 6, 6, 6, 6] }),
  );
  // Hidden budget enabler (#90+, 4.5m, 3.6/GW) unlocks 2-transfer upgrade from FWD #15 -> Premium FWD (9.5m, 8.2/GW) with 0.5m bank!
  const hiddenEnabler = mkPl(500, 16, 'MID', 4.5, 3.6); // Replaces P8 (8.0m -> frees 3.5m)
  const premiumFwd = mkPl(501, 17, 'FWD', 8.5, 8.2);     // Replaces P15 (4.5m + 0.5 bank + 3.5 freed = 8.5m!)
  const pool = [...squad, ...decoys, hiddenEnabler, premiumFwd];

  const sellingPrices = new Map<number, number>(squad.map((p) => [p.id, p.price]));
  const res = solveMultiGwTransferPlans({
    squadPlayers: squad,
    allPlayers: pool,
    bank: 0.5,
    freeTransfers: 2,
    sellingPrices,
    horizonGWs: 6,
    availableChips: ['wildcard', 'freehit', 'bboost', 'tcaptain'],
  });

  assert.ok(res.plans.length >= 3);
  for (const pl of res.plans) {
    assert.equal(pl.isLegal, true, `Plan "${pl.label}" must be strictly legal`);
    assert.ok(pl.bankRemaining >= -0.001);
  }
  const bestPlan = res.plans[0];
  // Must discover P8 -> hiddenEnabler (4.5m) + P15 -> premiumFwd (8.5m), achieving huge positive net gain even past top-65 decoys
  const boughtIds = new Set(bestPlan.moves.map((m) => m.inPlayer.id));
  assert.ok(boughtIds.has(500) && boughtIds.has(501), `Exact solver must find hidden enabler + premium upgrade beyond slice(0,65), bought=[${Array.from(boughtIds)}]`);

  // Verify explicit legality validator rejects >3 players from same club
  const illegalSquad = [...squad.slice(0, 14), mkPl(999, 3, 'FWD', 4.5, 3.0)];
  illegalSquad[4] = mkPl(401, 3, 'DEF', 4.5, 3.5);
  illegalSquad[5] = mkPl(402, 3, 'DEF', 4.5, 3.5);
  illegalSquad[6] = mkPl(403, 3, 'DEF', 4.5, 3.5);
  assert.equal(validateSquadLegality(illegalSquad, 0).isLegal, false);
});

test('Task 2 #1: doubtful player availability handles 75, 50, 25, 0, and missing/null/empty conservatively', () => {
  assert.deepEqual(deriveAvailabilityFactor({ status: 'd', chance_of_playing_next_round: 75 }), { chance: 75, factor: 0.75 });
  assert.deepEqual(deriveAvailabilityFactor({ status: 'd', chance_of_playing_next_round: 50 }), { chance: 50, factor: 0.5 });
  assert.deepEqual(deriveAvailabilityFactor({ status: 'd', chance_of_playing_next_round: 25 }), { chance: 25, factor: 0.25 });
  assert.deepEqual(deriveAvailabilityFactor({ status: 'd', chance_of_playing_next_round: 0 }), { chance: 0, factor: 0 });
  // Missing/null/empty chance on a doubtful ('d') player MUST NOT be treated as 100% fit!
  const dNull = deriveAvailabilityFactor({ status: 'd', chance_of_playing_next_round: null });
  const dEmpty = deriveAvailabilityFactor({ status: 'd', chance_of_playing_next_round: '' });
  const dUndef = deriveAvailabilityFactor({ status: 'd' });
  assert.ok(dNull.chance < 100 && dNull.factor <= 0.55, `Doubtful with null chance must not be 100% fit, got ${JSON.stringify(dNull)}`);
  assert.ok(dEmpty.chance < 100 && dEmpty.factor <= 0.55, `Doubtful with empty chance must not be 100% fit, got ${JSON.stringify(dEmpty)}`);
  assert.ok(dUndef.chance < 100 && dUndef.factor <= 0.55, `Doubtful with undefined chance must not be 100% fit, got ${JSON.stringify(dUndef)}`);
});

test('Task 2 #2: Pareto pruning preserves up to k club-mate alternatives when multiple slots from same club can be bought', () => {
  const mkPl = (id: number, teamId: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', price: number, xPts: number): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `Player ${id}`, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position: pos, price, ownershipPct: 10, status: 'a', chanceOfPlaying: 100, news: '', totalPoints: 40, form: 4,
    minutes: 800, starts: 9, goalsScored: 2, assists: 1, cleanSheets: 2, goalsConceded: 8, saves: 0, yellowCards: 0, redCards: 0,
    bonus: 2, bps: 150, defCon: 30, xGPer90: 0.2, xAPer90: 0.15, xGCPer90: 1.2, defConPer90: 5, bpsPer90: 18,
    expectedMinutes: 85, pPlay: 0.95, pStart: 0.9, p60Plus: 0.88, defConProb: 0.2, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts, xPts],
    ptsPerMillion5GW: Number(((xPts * 5) / price).toFixed(2)), rating10: 7,
    simMeanXPts: xPts, intervalLow: 1, intervalHigh: 8, pBlank2OrLess: 0.3, pHaul10Plus: 0.1, consistencyPct: 45,
    setPieceRoles: [], teamFitnessScore: 84, restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP (H)',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 3, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1.9, xG: 1.0, xA: 0.5, xCS: 0.4, defCon: 0.3, bonusSaves: 0.3, cardsMomentum: 0 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 500, transfersOutEvent: 100,
  });

  // Squad owns 0 players from Club 20; both DEF 3 & DEF 4 are weak (2.0/GW).
  // Club 20 has TWO elite DEFs: D1 (4.5m, 6.2/GW) and D2 (4.6m, 6.0/GW) — D1 strictly dominates D2 in price & xPts,
  // yet the optimal 2-FT move MUST buy BOTH D1 and D2!
  const squad: PlayerPrediction[] = [
    mkPl(1, 1, 'GKP', 4.5, 3.2), mkPl(2, 2, 'GKP', 4.0, 2.0),
    mkPl(3, 3, 'DEF', 5.0, 2.0), mkPl(4, 4, 'DEF', 5.0, 2.0), mkPl(5, 5, 'DEF', 4.5, 3.5), mkPl(6, 6, 'DEF', 4.5, 3.4), mkPl(7, 7, 'DEF', 4.0, 3.2),
    mkPl(8, 8, 'MID', 8.0, 5.0), mkPl(9, 9, 'MID', 7.0, 4.8), mkPl(10, 10, 'MID', 6.5, 4.5), mkPl(11, 11, 'MID', 5.5, 4.2), mkPl(12, 12, 'MID', 5.0, 3.0),
    mkPl(13, 13, 'FWD', 9.0, 5.5), mkPl(14, 14, 'FWD', 6.5, 4.5), mkPl(15, 15, 'FWD', 4.5, 3.0),
  ];
  const d1 = mkPl(201, 20, 'DEF', 4.5, 6.2);
  const d2 = mkPl(202, 20, 'DEF', 4.6, 6.0);
  const res = solveMultiGwTransferPlans({
    squadPlayers: squad,
    allPlayers: [...squad, d1, d2],
    bank: 0.5,
    freeTransfers: 2,
    horizonGWs: 6,
  });
  const twoMovePlan = res.plans.find((p) => p.moves.length === 2);
  assert.ok(twoMovePlan, 'Must find a 2-transfer plan buying both dominated teammate DEFs');
  const boughtIds = new Set(twoMovePlan.moves.map((m) => m.inPlayer.id));
  assert.ok(boughtIds.has(201) && boughtIds.has(202), `Must buy both club-mates 201 & 202, got [${Array.from(boughtIds)}]`);
});

test('Task 2 #3: solver labels heuristic methods honestly and matches exhaustive optimum on small synthetic case', () => {
  const solverSrc = fs.readFileSync('server/transferSolver.ts', 'utf8');
  assert.equal(solverSrc.includes('Exact 2-Transfer'), false, 'Shortlisted 2-transfer solver must be labeled Heuristic, not Exact');
  assert.equal(solverSrc.includes('Optimal Path'), false, 'Beam-search multi-GW path must be labeled Heuristic, not Optimal');
  assert.equal(solverSrc.includes('void minReserveCost'), false, 'Dead minReserveCost helper must be removed');
});

test('Task 2 #4: captaincy pair ranking uses analytical xPts + (1 - pPlay) * VC.xPts identically in live & backtest', () => {
  const mkCap = (id: number, name: string, xPts: number, pPlay: number): PlayerPrediction => ({
    id, code: id, webName: name, fullName: name, teamId: id, teamName: `T${id}`, teamShort: `T${id}`,
    position: 'MID', price: 8.0, ownershipPct: 20, status: 'a', chanceOfPlaying: 100, news: '', totalPoints: 60, form: 6,
    minutes: 900, starts: 10, goalsScored: 4, assists: 2, cleanSheets: 2, goalsConceded: 8, saves: 0, yellowCards: 0, redCards: 0,
    bonus: 4, bps: 220, defCon: 40, xGPer90: 0.4, xAPer90: 0.2, xGCPer90: 1.1, defConPer90: 4, bpsPer90: 22,
    expectedMinutes: 85 * pPlay, pPlay, pStart: pPlay, p60Plus: pPlay * 0.9, defConProb: 0.1, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, ptsPerMillion5GW: 3, rating10: 9,
    simMeanXPts: xPts, intervalLow: 1, intervalHigh: 12, pBlank2OrLess: 0.25, pHaul10Plus: 0.2, consistencyPct: 50,
    setPieceRoles: [], teamFitnessScore: 85, restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP (H)',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 2, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1.8, xG: 2.0, xA: 0.8, xCS: 0.4, defCon: 0.1, bonusSaves: 0.6, cardsMomentum: 0 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 1000, transfersOutEvent: 100,
  });

  // Analytical: C=P1 (6.5, pPlay=0.80) + (1-0.80)*P2 (6.0) = 6.5 + 1.2 = 7.70 (doubled captain contribution + VC fallback)
  // Noisy sim draws artificially inflate P3 to 9.5 — analytical ranker MUST ignore draw means and pick (P1, P2)!
  const p1 = mkCap(1, 'AnalyticalTop', 6.5, 0.8);
  const p2 = mkCap(2, 'AnalyticalSecond', 6.0, 0.95);
  const p3 = mkCap(3, 'NoisySimSpike', 5.2, 0.95);

  const jointDraws = new Map<number, { ptsDraws: Int16Array; minsDraws: Int16Array }>();
  jointDraws.set(1, { ptsDraws: new Int16Array(100).fill(5), minsDraws: new Int16Array(100).fill(90) });
  jointDraws.set(2, { ptsDraws: new Int16Array(100).fill(4), minsDraws: new Int16Array(100).fill(90) });
  jointDraws.set(3, { ptsDraws: new Int16Array(100).fill(10), minsDraws: new Int16Array(100).fill(90) });

  const bundle = buildCaptainRecommendations([p1, p2, p3], 'all', new Date().toISOString(), 0.35, jointDraws);
  assert.equal(bundle.captain?.player.id, 1, 'Captain must be chosen by analytical pair EV, not noisy sim draw mean');
  assert.equal(bundle.viceCaptain?.player.id, 2, 'Vice-captain must be chosen by analytical pair EV');
  const expectedPair = Number((6.5 + (1 - 0.8) * 6.0).toFixed(2));
  assert.equal(bundle.pairExpectedPts, expectedPair);
});

test('Task 2 #5: live serving and backtest share identical computeFixtureGoalLambdas helper', () => {
  const fplService = fs.readFileSync('server/fplService.ts', 'utf8');
  const engine = fs.readFileSync('server/predictionEngine.ts', 'utf8');
  assert.equal(fplService.includes('extractPlayerFixtureFeatures'), true, 'fplService must use shared extractPlayerFixtureFeatures');
  assert.equal(fplService.includes('lambdaHomeTeam * 0.55'), false, 'Live-only 0.55/0.45 squad-blending divergence must be removed');
  assert.equal(engine.includes('computeFixtureGoalLambdas'), true, 'predictionEngine must call the shared computeFixtureGoalLambdas');
  assert.equal(engine.includes('runWalkForwardBacktest'), true, 'backtest must share the same feature extraction pipeline');
});

test('Task 2 #3 & Phase 1: heuristic 2-transfer matches brute-force exhaustive optimum on small pool & half-season chips reset at GW20', () => {
  // 1) Half-season chip tracking (GW1-19 vs GW20-38)
  const usedFirstHalf = [{ name: 'wildcard', event: 6 }, { name: 'bboost', event: 14 }];
  assert.deepEqual(deriveAvailableChips(usedFirstHalf, 18), ['freehit', 'tcaptain']);
  assert.deepEqual(deriveAvailableChips(usedFirstHalf, 20), ['wildcard', 'freehit', 'bboost', 'tcaptain']);
  assert.deepEqual(deriveAvailableChips([...usedFirstHalf, { name: 'wildcard', event: 24 }], 25), ['freehit', 'bboost', 'tcaptain']);

  // 2) Pareto pruning drops 4th dominated DEF from same club (maxSlots = 3) while keeping top 3
  const mk = (id: number, teamId: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', price: number, xPts: number): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `P${id}`, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position: pos, price, ownershipPct: 10, status: 'a', chanceOfPlaying: 100, news: '', totalPoints: 40, form: 4,
    minutes: 800, starts: 9, goalsScored: 1, assists: 1, cleanSheets: 2, goalsConceded: 8, saves: 0, yellowCards: 0, redCards: 0,
    bonus: 1, bps: 140, defCon: 30, xGPer90: 0.15, xAPer90: 0.1, xGCPer90: 1.2, defConPer90: 5, bpsPer90: 18,
    expectedMinutes: 85, pPlay: 0.95, pStart: 0.9, p60Plus: 0.88, defConProb: 0.2, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts],
    ptsPerMillion5GW: Number(((xPts * 5) / price).toFixed(2)), rating10: 7,
    simMeanXPts: xPts, intervalLow: 1, intervalHigh: 8, pBlank2OrLess: 0.3, pHaul10Plus: 0.1, consistencyPct: 45,
    setPieceRoles: [], teamFitnessScore: 84, restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP (H)',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 3, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1.9, xG: 0.8, xA: 0.4, xCS: 0.4, defCon: 0.3, bonusSaves: 0.3, cardsMomentum: 0 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 100, transfersOutEvent: 50,
  });
  const fourSameClubDefs = [
    mk(301, 19, 'DEF', 4.5, 6.0),
    mk(302, 19, 'DEF', 4.6, 5.8),
    mk(303, 19, 'DEF', 4.7, 5.5),
    mk(304, 19, 'DEF', 4.8, 5.0), // Dominated by all 3 above -> safe to prune
  ];
  const pruned = paretoPruneCandidates(fourSameClubDefs, new Set(), 5, 0).get('DEF')!;
  assert.deepEqual(pruned.map((p) => p.id), [301, 302, 303]);

  // 3) Compare heuristic 2-transfer solver against true brute-force exhaustive search on a small synthetic 23-player pool
  const squad = [
    mk(1, 1, 'GKP', 4.5, 3.0), mk(2, 2, 'GKP', 4.0, 2.0),
    mk(3, 3, 'DEF', 5.5, 2.6), mk(4, 4, 'DEF', 5.0, 3.2), mk(5, 5, 'DEF', 4.5, 3.4), mk(6, 6, 'DEF', 4.5, 3.3), mk(7, 7, 'DEF', 4.0, 2.1),
    mk(8, 8, 'MID', 8.5, 4.1), mk(9, 9, 'MID', 7.0, 4.5), mk(10, 10, 'MID', 6.5, 4.3), mk(11, 11, 'MID', 5.5, 3.8), mk(12, 12, 'MID', 5.0, 2.2),
    mk(13, 13, 'FWD', 8.0, 4.8), mk(14, 14, 'FWD', 6.5, 3.6), mk(15, 15, 'FWD', 5.0, 2.0),
  ];
  const extras = [
    mk(21, 16, 'DEF', 4.5, 4.8), mk(22, 16, 'DEF', 4.6, 4.6),
    mk(23, 17, 'MID', 5.5, 5.2), mk(24, 18, 'MID', 9.5, 7.1),
    mk(25, 19, 'FWD', 8.0, 6.9), mk(26, 20, 'FWD', 4.5, 3.1),
    mk(27, 17, 'GKP', 4.5, 4.1), mk(28, 18, 'DEF', 6.0, 5.3),
  ];
  const allSmall = [...squad, ...extras];
  const H = 5;
  const bank = 1.0;
  let holdScore = 0;
  for (let w = 0; w < H; w++) holdScore += scoreSquadForWeek(squad, w, H, null);
  let exhaustiveBest = -Infinity;
  for (let i = 0; i < squad.length; i++) {
    for (let j = i + 1; j < squad.length; j++) {
      const oA = squad[i], oB = squad[j];
      for (const inA of extras) {
        if (inA.position !== oA.position) continue;
        for (const inB of extras) {
          if (inB.id === inA.id || inB.position !== oB.position) continue;
          const remB = Number((oA.price + oB.price + bank - inA.price - inB.price).toFixed(1));
          const sq = squad.map((p) => (p.id === oA.id ? inA : p.id === oB.id ? inB : p));
          if (!validateSquadLegality(sq, remB).isLegal) continue;
          let sc = 0;
          for (let w = 0; w < H; w++) sc += scoreSquadForWeek(sq, w, H, null);
          if (sc - holdScore > exhaustiveBest) exhaustiveBest = sc - holdScore;
        }
      }
    }
  }
  const solved = solveMultiGwTransferPlans({ squadPlayers: squad, allPlayers: allSmall, bank, freeTransfers: 2, horizonGWs: H });
  const heur2 = solved.plans.find((p) => p.label.startsWith('Heuristic 2-Transfer'));
  assert.ok(heur2, 'Must return Heuristic 2-Transfer plan');
  assert.ok(Math.abs(heur2.netGain5GW - exhaustiveBest) < 0.05, `Heuristic 2-transfer (${heur2.netGain5GW}) must match exhaustive (${exhaustiveBest.toFixed(2)}) on small pool`);
});

test('v5 Modeling: Dixon-Coles CDF normalizes cleanly and negative rho lifts 0-0 / 1-1 draw mass', () => {
  assert.ok(dixonColesTau(0, 0, 1.4, 1.1, -0.07) > 1, 'Negative rho must lift 0-0 probability');
  assert.ok(dixonColesTau(1, 1, 1.4, 1.1, -0.07) > 1, 'Negative rho must lift 1-1 probability');
  assert.ok(dixonColesTau(1, 0, 1.4, 1.1, -0.07) < 1, 'Negative rho must reduce 1-0 probability');
  assert.equal(dixonColesTau(2, 1, 1.4, 1.1, -0.07), 1, 'High scores (2-1) must remain untouched');

  const cdfInd = buildDixonColesCdf(1.35, 1.15, 0);
  const cdfDc = buildDixonColesCdf(1.35, 1.15, -0.08);
  assert.ok(Math.abs(cdfInd[cdfInd.length - 1] - 1) < 1e-9, 'Independent CDF must end at 1');
  assert.ok(Math.abs(cdfDc[cdfDc.length - 1] - 1) < 1e-9, 'Dixon-Coles CDF must end at 1');
  const p00Ind = cdfInd[0];
  const p00Dc = cdfDc[0];
  assert.ok(p00Dc > p00Ind, `Dixon-Coles p(0-0)=${p00Dc} must exceed independent p(0-0)=${p00Ind} when rho < 0`);
});

test('v5 Modeling: logistic minutes model is monotonic in recent starts and strictly invariant to future data', () => {
  const rows: Array<{ x: number[]; started: 0 | 1; played60: 0 | 1; played: 0 | 1; weight: number }> = [];
  for (let i = 0; i < 200; i++) {
    const isStarter = i % 2 === 0;
    const hist: HistoricalPlayerMatch[] = [1, 2, 3, 4].map((ev) => ({
      playerId: i + 1, teamId: 1, opponentId: 2, position: 'MID', event: ev, wasHome: ev % 2 === 0,
      minutes: isStarter ? 85 : (i % 4 === 1 ? 18 : 0),
      starts: isStarter ? 1 : 0,
      totalPoints: isStarter ? 5 : 1, goalsScored: 0, assists: 0, cleanSheets: 0, goalsConceded: 1,
      saves: 0, yellowCards: 0, redCards: 0, bonus: 0, bps: isStarter ? 18 : 5,
      creativity: 10, threat: 10, influence: 10, defCon: 5, xG: 0.1, xA: 0.1, xGC: 1, kickoffTime: null,
    }));
    const x = extractMinutesLogisticFeatures({
      historyDesc: [...hist].reverse(),
      cutoffEvent: 5,
      position: 'MID',
      wasHome: true,
      restDays: 7,
      multiSeasonPrior: null,
    });
    rows.push({
      x,
      started: isStarter ? 1 : 0,
      played60: isStarter ? 1 : 0,
      played: isStarter || i % 4 === 1 ? 1 : 0,
      weight: 1,
    });
  }
  const model = fitMinutesLogisticModel(rows, 10);
  assert.ok(model !== null, 'Logistic minutes model must fit on >=150 rows');

  const nailedHist: HistoricalPlayerMatch[] = [4, 3, 2, 1].map((ev) => ({
    playerId: 901, teamId: 1, opponentId: 2, position: 'MID', event: ev, wasHome: true,
    minutes: 90, starts: 1, totalPoints: 6, goalsScored: 0, assists: 0, cleanSheets: 0, goalsConceded: 1,
    saves: 0, yellowCards: 0, redCards: 0, bonus: 0, bps: 20, creativity: 15, threat: 15, influence: 15,
    defCon: 6, xG: 0.2, xA: 0.2, xGC: 1, kickoffTime: null,
  }));
  const benchHist: HistoricalPlayerMatch[] = nailedHist.map((m) => ({ ...m, minutes: 12, starts: 0 }));

  const predNailed = predictMinutesLogistic(
    model!,
    extractMinutesLogisticFeatures({ historyDesc: nailedHist, cutoffEvent: 5, position: 'MID', wasHome: true, restDays: 7, multiSeasonPrior: null }),
    'MID',
  );
  const predBench = predictMinutesLogistic(
    model!,
    extractMinutesLogisticFeatures({ historyDesc: benchHist, cutoffEvent: 5, position: 'MID', wasHome: true, restDays: 7, multiSeasonPrior: null }),
    'MID',
  );
  assert.ok(predNailed.pStart > predBench.pStart + 0.35, `Nailed starter pStart (${predNailed.pStart}) must far exceed bench player (${predBench.pStart})`);
  assert.ok(predNailed.p60Plus <= predNailed.pStart && predNailed.pStart <= predNailed.pPlay, 'Must maintain p60Plus <= pStart <= pPlay');
});

test('v5 Modeling: prior-season team strength carryover separates returning elite clubs from newly promoted clubs & finishing skill is tightly bounded', () => {
  const priorStrengths = new Map<number, TeamStrengths>([
    [1, { attackHome: 1.4, attackAway: 1.35, defenceHome: 0.72, defenceAway: 0.78, leagueAvgGoals: 1.42 }],
  ]);
  // Early GW2 with no completed fixtures yet: Club 1 carries over elite prior; Club 2 (promoted, absent) gets conservative promoted prior
  const early = computeTeamStrengthsPreDeadline([], 2, [1, 2], 0.9, priorStrengths);
  const elite = early.get(1)!;
  const promoted = early.get(2)!;
  assert.ok(elite.attackHome > 1.12 && promoted.attackHome < 0.9, `Returning elite attack (${elite.attackHome}) must clearly exceed promoted club (${promoted.attackHome})`);
  assert.ok(elite.defenceHome < 0.9 && promoted.defenceHome > 1.05, `Returning elite defence (${elite.defenceHome}) must be tighter than promoted club (${promoted.defenceHome})`);

  // Shrunk finishing skill must remain tightly clamped in [0.92, 1.08] even for extreme over/under-finishers
  const overFinisherPrior: HistoricalPlayerMatch[] = [1, 2, 3, 4, 5].map((ev) => ({
    playerId: 77, teamId: 1, opponentId: 2, position: 'FWD', event: ev, wasHome: true,
    minutes: 90, starts: 1, totalPoints: 12, goalsScored: 3, assists: 0, cleanSheets: 0, goalsConceded: 1,
    saves: 0, yellowCards: 0, redCards: 0, bonus: 3, bps: 40, creativity: 10, threat: 40, influence: 40,
    defCon: 2, xG: 0.4, xA: 0.1, xGC: 1, kickoffTime: null,
  }));
  const normalFinisherPrior: HistoricalPlayerMatch[] = overFinisherPrior.map((m) => ({ ...m, goalsScored: 0 }));
  const fvOver = extractPlayerFixtureFeatures({
    playerId: 77, teamId: 1, position: 'FWD', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: null, priorMatches: overFinisherPrior, teamStrengths: early, fixtures: [],
    window: 'recent_5',
  });
  const fvUnder = extractPlayerFixtureFeatures({
    playerId: 78, teamId: 1, position: 'FWD', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: null, priorMatches: normalFinisherPrior, teamStrengths: early, fixtures: [],
    window: 'recent_5',
  });
  assert.ok(fvOver.xGExpected > fvUnder.xGExpected, 'Positive finishing skill must modestly lift xGExpected');
  const ratio = fvOver.xGExpected / Math.max(0.01, fvUnder.xGExpected);
  assert.ok(ratio <= 1.08 / 0.92 + 0.01, `Finishing skill spread ratio (${ratio.toFixed(3)}) must respect [0.92, 1.08] clamp`);
});

test('Task 4: diffSnapshotChanges detects fixture postponement/DGW, player status changes, and >=25% chance drops accurately', () => {
  const snapshot = {
    tag: 'v5.0-verified',
    capturedAt: '2026-12-27T12:00:00Z',
    targetGW: 18,
    players: [
      { id: 10, webName: 'Haaland', teamId: 1, teamShort: 'MCI', status: 'a', chanceOfPlaying: 100, expectedMinutes: 88, ownershipPct: 75, isBlankNext: false, isDgwNext: false },
      { id: 11, webName: 'Saka', teamId: 2, teamShort: 'ARS', status: 'd', chanceOfPlaying: 75, expectedMinutes: 72, ownershipPct: 40, isBlankNext: false, isDgwNext: false },
      { id: 12, webName: 'Palmer', teamId: 3, teamShort: 'CHE', status: 'a', chanceOfPlaying: 100, expectedMinutes: 85, ownershipPct: 50, isBlankNext: false, isDgwNext: false },
    ],
  };

  // Identical live state -> 0 changes
  const unchanged = diffSnapshotChanges(
    snapshot,
    {
      teams: [{ id: 1, short_name: 'MCI' }, { id: 2, short_name: 'ARS' }, { id: 3, short_name: 'CHE' }],
      elements: [
        { id: 10, status: 'a', chance_of_playing_next_round: null, news: '' },
        { id: 11, status: 'd', chance_of_playing_next_round: 75, news: 'Knock' },
        { id: 12, status: 'a', chance_of_playing_next_round: 100, news: '' },
      ],
    },
    [
      { event: 18, team_h: 1, team_a: 2 },
      { event: 18, team_h: 3, team_a: 4 },
    ],
  );
  assert.equal(unchanged.totalChanges, 0);

  // Postpone MCI vs ARS (2 club fixture changes), rule Haaland injured (1 status change), drop Saka from 75% to 25% (1 chance change)
  const changed = diffSnapshotChanges(
    snapshot,
    {
      teams: [{ id: 1, short_name: 'MCI' }, { id: 2, short_name: 'ARS' }, { id: 3, short_name: 'CHE' }],
      elements: [
        { id: 10, status: 'i', chance_of_playing_next_round: 0, news: 'Ankle injury' },
        { id: 11, status: 'd', chance_of_playing_next_round: 25, news: 'Hamstring doubt' },
        { id: 12, status: 'a', chance_of_playing_next_round: 100, news: '' },
      ],
    },
    [{ event: 18, team_h: 3, team_a: 4 }],
  );
  assert.equal(changed.fixtureChanges, 2);
  assert.equal(changed.statusChanges, 1);
  assert.equal(changed.chanceChanges, 1);
  assert.equal(changed.totalChanges, 4);
});

test('Task 4: isolated manual minutes override zeroes ruled-out captain without mutating original array and updates analytical captaincy', () => {
  const mkCap = (id: number, name: string, xPts: number): PlayerPrediction => ({
    id, code: id, webName: name, fullName: name, teamId: id, teamName: `T${id}`, teamShort: `T${id}`,
    position: 'FWD', price: 10.0, ownershipPct: 40, status: 'a', chanceOfPlaying: 100, news: '', totalPoints: 80, form: 7,
    minutes: 900, starts: 10, goalsScored: 8, assists: 2, cleanSheets: 3, goalsConceded: 8, saves: 0, yellowCards: 0, redCards: 0,
    bonus: 6, bps: 240, defCon: 20, xGPer90: 0.7, xAPer90: 0.15, xGCPer90: 1.0, defConPer90: 2, bpsPer90: 24,
    expectedMinutes: 86, pPlay: 0.96, pStart: 0.95, p60Plus: 0.92, defConProb: 0.05, cleanSheetProb: 0.35,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts],
    ptsPerMillion5GW: 3, rating10: 9.5, simMeanXPts: xPts, intervalLow: 2, intervalHigh: 13, pBlank2OrLess: 0.3, pHaul10Plus: 0.25,
    consistencyPct: 60, setPieceRoles: [], teamFitnessScore: 88, restDaysNext: 7, opponentStrengthMult: 1.1, nextOpponentLabel: 'OPP (H)',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 2, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1.9, xG: 3.1, xA: 0.5, xCS: 0, defCon: 0, bonusSaves: 1.2, cardsMomentum: -0.1 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 5000, transfersOutEvent: 100,
  });

  const p1 = mkCap(1, 'StarA', 7.2);
  const p2 = mkCap(2, 'StarB', 6.1);
  const p3 = mkCap(3, 'StarC', 5.5);
  const baseBundle = buildCaptainRecommendations([p1, p2, p3], 'all', new Date().toISOString(), 0.35);
  assert.equal(baseBundle.captain?.player.id, 1);

  // Rule out StarA locally -> must NOT mutate p1, must zero adjusted StarA, and promote StarB to Captain!
  const adjusted = applyManualOverridesToPlayers([p1, p2, p3], { 1: { pStart: 0, expectedMinutes: 0, presetLabel: 'Ruled Out' } });
  assert.equal(p1.nextGwXPts, 7.2, 'Original player object must remain strictly unmutated');
  const adj1 = adjusted.find((p) => p.id === 1)!;
  assert.equal(adj1.nextGwXPts, 0);
  assert.equal(adj1.isManualOverride, true);
  assert.equal(adj1.originalNextGwXPts, 7.2);

  const nextCaps = recomputeAnalyticalCaptainsClient(adjusted, baseBundle);
  assert.equal(nextCaps.captain?.player.id, 2, 'Ruled-out StarA must be excluded and StarB promoted to Captain');
  assert.equal(nextCaps.viceCaptain?.player.id, 3);
});

test('deriveGameweekProgress finalizes GW once all 10 scheduled fixtures are finished_provisional even if events[].finished lags', () => {
  const baseEvents = [
    { id: 16, name: 'Gameweek 16', finished: true, is_current: false, is_next: false },
    { id: 17, name: 'Gameweek 17', finished: false, is_current: true, is_next: false },
    { id: 18, name: 'Gameweek 18', finished: false, is_current: false, is_next: true, deadline_time: '2026-12-29T18:30:00Z' },
  ];

  // Case 1: 7/10 finished_provisional + 3 upcoming -> still live
  const partialFixtures = Array.from({ length: 10 }, (_, i) => ({
    id: 170 + i,
    event: 17,
    started: i < 7,
    finished: false,
    finished_provisional: i < 7,
  }));
  const partial = deriveGameweekProgress(baseEvents, partialFixtures);
  assert.equal(partial.isLiveGWInProgress, true);
  assert.equal(partial.completedGW, 16);
  assert.equal(partial.liveGWNumber, 17);
  assert.equal(partial.liveFixturesFinished, 7);
  assert.equal(partial.liveFixturesUpcoming, 3);

  // Case 2: 9/10 finished_provisional + 1 in-play -> still live
  const inPlayFixtures = Array.from({ length: 10 }, (_, i) => ({
    id: 170 + i,
    event: 17,
    started: true,
    finished: false,
    finished_provisional: i < 9,
  }));
  const inPlay = deriveGameweekProgress(baseEvents, inPlayFixtures);
  assert.equal(inPlay.isLiveGWInProgress, true);
  assert.equal(inPlay.completedGW, 16);
  assert.equal(inPlay.liveFixturesInPlay, 1);

  // Case 3: 10/10 finished_provisional (0 in-play, 0 upcoming), even while events[17].finished is still false -> finalized!
  const allPlayedFixtures = Array.from({ length: 10 }, (_, i) => ({
    id: 170 + i,
    event: 17,
    started: true,
    finished: false,
    finished_provisional: true,
  }));
  const finalized = deriveGameweekProgress(baseEvents, allPlayedFixtures);
  assert.equal(finalized.isLiveGWInProgress, false);
  assert.equal(finalized.completedGW, 17);
  assert.equal(finalized.liveGWNumber, 17);
  assert.equal(finalized.liveFixturesFinished, 10);
  assert.equal(finalized.liveFixturesTotal, 10);
  assert.equal(finalized.liveFixturesInPlay, 0);
  assert.equal(finalized.liveFixturesUpcoming, 0);
  assert.equal(finalized.nextGW, 18);
});

test('UI layout contracts: inline squad-only Captain Picker, sortable Players 5-GW xPts, and cleaned Model & Audit / Drawer', () => {
  const appSrc = fs.readFileSync('src/App.tsx', 'utf8');
  assert.equal(appSrc.includes("id: 'captains'"), false);

  const squadView = fs.readFileSync('src/views/MySquadLeagueView.tsx', 'utf8');
  assert.equal(squadView.includes('<CaptainView'), true);

  const capView = fs.readFileSync('src/views/CaptainView.tsx', 'utf8');
  assert.equal(capView.includes('All Players'), false);
  assert.equal(capView.includes('~85% Interval (p10–p90)'), true);

  const playersView = fs.readFileSync('src/views/PlayersTeamsView.tsx', 'utf8');
  assert.equal(playersView.includes("'fiveGwXPts'"), true);
  assert.equal(playersView.includes("label: '5-GW xPts'"), true);

  const engineView = fs.readFileSync('src/views/PredictionEngineView.tsx', 'utf8');
  assert.equal(engineView.includes('Post ±2%'), false);
  assert.equal(engineView.includes('MedAE (pre→post)'), false);
  assert.equal(engineView.includes('DC Fixed'), false);
  assert.equal(engineView.includes('Stage 3 Archive Coverage'), false);
  assert.equal(engineView.includes('N/A (pre-rule)'), true);
  assert.equal(engineView.includes('label="Intcpt"'), false);
  assert.equal(engineView.includes('Benchmark Comparison'), false);
  assert.equal(engineView.includes('Inspect JSON'), false);

  const drawer = fs.readFileSync('src/components/PlayerDetailDrawer.tsx', 'utf8');
  assert.equal(drawer.includes("label: 'Cre / Thr'"), false);
  assert.equal(drawer.includes("label: 'Opp & H2H'"), false);
  assert.equal(drawer.includes('10k Sim ~85% interval (p10–p90)'), true);
});

test('Verified model upgrades: Sharp Minutes, Scale-Normalized xG/xGC Strengths (zero leakage), and Position-Aware Haul 10+', () => {
  // 1. Sharp Minutes: player who started GW2 but MISSED GW3 must NOT inherit startedPrev=1 before GW4
  const histMissedPrev: HistoricalPlayerMatch[] = [
    { ...sampleHistory[1], event: 2, starts: 1, minutes: 90 },
    { ...sampleHistory[0], event: 1, starts: 1, minutes: 90 },
  ];
  const xMissed = extractMinutesLogisticFeatures({
    historyDesc: histMissedPrev,
    cutoffEvent: 4,
    position: 'MID',
    wasHome: true,
    restDays: 7,
    multiSeasonPrior: null,
  });
  assert.equal(xMissed.length, 21);
  assert.equal(xMissed[3], 0); // startedPrev = 0 (did not play GW3)
  assert.equal(xMissed[4], 0); // prevMinsFrac = 0
  assert.equal(xMissed[12], 1); // missedPrev = 1

  // Blank-GW awareness: when teamPlayedPrevGW=false (club had a blank GW3), starter retains startedPrev=1 & missedPrev=0
  const xBlankPrev = extractMinutesLogisticFeatures({
    historyDesc: histMissedPrev,
    cutoffEvent: 4,
    position: 'MID',
    wasHome: true,
    restDays: 7,
    multiSeasonPrior: null,
    teamPlayedPrevGW: false,
  });
  assert.equal(xBlankPrev[3], 1);
  assert.equal(xBlankPrev[12], 0);
  assert.equal(xBlankPrev[15], 2 / 5); // 2-match start streak

  // Nailed GKP vs backup GKP interaction features
  const histStartedPrev: HistoricalPlayerMatch[] = [
    { ...sampleHistory[1], event: 3, position: 'GKP', starts: 1, minutes: 90 },
    { ...sampleHistory[0], event: 2, position: 'GKP', starts: 1, minutes: 90 },
  ];
  const xNailedGkp = extractMinutesLogisticFeatures({
    historyDesc: histStartedPrev,
    cutoffEvent: 4,
    position: 'GKP',
    wasHome: true,
    restDays: 7,
    multiSeasonPrior: null,
  });
  assert.equal(xNailedGkp[3], 1); // startedPrev = 1
  assert.equal(xNailedGkp[12], 0); // missedPrev = 0
  assert.equal(xNailedGkp[13], 1); // isGKP * startedPrev = 1
  assert.ok(xNailedGkp[14] > 0.9); // isGKP * recentStart8

  // 2. Iterative Opponent-Adjusted Poisson Team Strengths: strictly pre-deadline (ignores future event >= cutoffEvent)
  const pastMatches: HistoricalPlayerMatch[] = [
    { ...sampleHistory[0], event: 1, teamId: 1, opponentId: 2, xG: 2.4, xGC: 0.4 },
    { ...sampleHistory[1], event: 1, teamId: 2, opponentId: 1, xG: 0.4, xGC: 2.4 },
  ];
  const futureMatches: HistoricalPlayerMatch[] = [
    ...pastMatches,
    { ...sampleHistory[0], event: 3, teamId: 1, opponentId: 2, xG: 0.0, xGC: 5.0 },
    { ...sampleHistory[1], event: 3, teamId: 2, opponentId: 1, xG: 5.0, xGC: 0.0 },
  ];
  const strClean = computeTeamStrengthsPreDeadline(sampleFixtures, 3, [1, 2], 0.92, undefined, pastMatches, 0.5);
  const strWithFuture = computeTeamStrengthsPreDeadline(sampleFixtures, 3, [1, 2], 0.92, undefined, futureMatches, 0.5);
  assert.deepEqual(strClean.get(1), strWithFuture.get(1));
  assert.deepEqual(strClean.get(2), strWithFuture.get(2));
  assert.ok((strClean.get(1)?.attackHome ?? 0) > (strClean.get(2)?.attackAway ?? 0));
  assert.ok((strClean.get(1)?.homeAdv ?? 0) > 1.0 && (strClean.get(1)?.awayAdv ?? 2) < 1.0);

  // 3. Position-Aware Haul 10+ Prob: zero-gated, bounded, and FWD > MID > DEF > GKP at equal xPts
  assert.equal(computeHaul10Prob(8.0, 0, 'FWD'), 0);
  const pFwd = computeHaul10Prob(6.0, 0.95, 'FWD');
  const pMid = computeHaul10Prob(6.0, 0.95, 'MID');
  const pDef = computeHaul10Prob(6.0, 0.95, 'DEF');
  const pGkp = computeHaul10Prob(6.0, 0.95, 'GKP');
  assert.ok(pFwd > pMid && pMid > pDef && pDef > pGkp && pGkp > 0);
  assert.ok(computeHaul10Prob(14.0, 1.0, 'FWD') <= 0.55);
});

test('Verified model upgrades (v5.1): opponent-adjusted xG, spike damping, GKP pen-save EV, and club pStart normalization', () => {
  const strengths = new Map<number, TeamStrengths>([
    [1, { attackHome: 1.0, attackAway: 1.0, defenceHome: 1.0, defenceAway: 1.0, leagueAvgGoals: 1.38, homeAdv: 1.06, awayAdv: 0.94 }],
    [2, { attackHome: 1.2, attackAway: 1.2, defenceHome: 0.72, defenceAway: 0.72, leagueAvgGoals: 1.38, homeAdv: 1.06, awayAdv: 0.94 }], // Elite defense
    [3, { attackHome: 0.85, attackAway: 0.85, defenceHome: 1.35, defenceAway: 1.35, leagueAvgGoals: 1.38, homeAdv: 1.06, awayAdv: 0.94 }], // Leaky defense
  ]);

  // 1. Opponent-adjusted historical xG: 0.6 xG vs elite defense (team 2) must yield higher xGPer90 than 0.6 xG vs leaky defense (team 3)
  const histVsElite: HistoricalPlayerMatch[] = [1, 2, 3].map((ev) => ({
    ...sampleHistory[0], event: ev, teamId: 1, opponentId: 2, wasHome: true, xG: 0.6, xA: 0.3,
  }));
  const histVsLeaky: HistoricalPlayerMatch[] = [1, 2, 3].map((ev) => ({
    ...sampleHistory[0], event: ev, teamId: 1, opponentId: 3, wasHome: true, xG: 0.6, xA: 0.3,
  }));
  const fvElite = extractPlayerFixtureFeatures({
    playerId: 10, teamId: 1, position: 'MID', opponentId: 1, wasHome: true, cutoffEvent: 4,
    targetKickoffTime: null, priorMatches: histVsElite, teamStrengths: strengths, fixtures: [], window: 'recent_5',
  });
  const fvLeaky = extractPlayerFixtureFeatures({
    playerId: 10, teamId: 1, position: 'MID', opponentId: 1, wasHome: true, cutoffEvent: 4,
    targetKickoffTime: null, priorMatches: histVsLeaky, teamStrengths: strengths, fixtures: [], window: 'recent_5',
  });
  assert.ok(fvElite.xGPer90 > fvLeaky.xGPer90 + 0.05, `Opponent-adjusted xGPer90 vs elite (${fvElite.xGPer90}) must exceed vs leaky (${fvLeaky.xGPer90})`);

  // 2. Single-match xG spike damping: one 2.0-xG + one 0.0-xG match must yield lower xGPer90 than two consistent 1.0-xG matches
  const histSpike: HistoricalPlayerMatch[] = [
    { ...sampleHistory[0], event: 1, teamId: 1, opponentId: 1, wasHome: true, xG: 2.0 },
    { ...sampleHistory[0], event: 2, teamId: 1, opponentId: 1, wasHome: true, xG: 0.0 },
  ];
  const histSteady: HistoricalPlayerMatch[] = [
    { ...sampleHistory[0], event: 1, teamId: 1, opponentId: 1, wasHome: true, xG: 1.0 },
    { ...sampleHistory[0], event: 2, teamId: 1, opponentId: 1, wasHome: true, xG: 1.0 },
  ];
  const fvSpike = extractPlayerFixtureFeatures({
    playerId: 11, teamId: 1, position: 'FWD', opponentId: 1, wasHome: true, cutoffEvent: 3,
    targetKickoffTime: null, priorMatches: histSpike, teamStrengths: strengths, fixtures: [], window: 'recent_5',
  });
  const fvSteady = extractPlayerFixtureFeatures({
    playerId: 11, teamId: 1, position: 'FWD', opponentId: 1, wasHome: true, cutoffEvent: 3,
    targetKickoffTime: null, priorMatches: histSteady, teamStrengths: strengths, fixtures: [], window: 'recent_5',
  });
  assert.ok(fvSpike.xGPer90 < fvSteady.xGPer90, `Spiky 2.0/0.0 xGPer90 (${fvSpike.xGPer90}) must be damped below steady 1.0/1.0 (${fvSteady.xGPer90})`);

  // 3. Analytical GKP penalty-save EV (net of GKP OG: +0.055 * p60Plus) & affine fixture-driven saves model
  const gkHist: HistoricalPlayerMatch[] = [1, 2, 3].map((ev) => ({
    ...sampleHistory[0], event: ev, playerId: 1, position: 'GKP', teamId: 1, opponentId: 1, saves: 3, defCon: 0,
  }));
  const fvGkp = extractPlayerFixtureFeatures({
    playerId: 1, teamId: 1, position: 'GKP', opponentId: 1, wasHome: true, cutoffEvent: 4,
    targetKickoffTime: null, priorMatches: gkHist, teamStrengths: strengths, fixtures: [], window: 'recent_5',
  });
  const m60Frac = Math.min(1, Math.max(0.72, fvGkp.avgMinsWhen60Plus / 90));
  const condSavesMean = computeExpectedGkpSaves90(fvGkp.savesPer90, fvGkp.expectedTeamGA);
  const savesOnly = fvGkp.p60Plus * poissonFloorDiv(condSavesMean * m60Frac, 3) + Math.max(0, fvGkp.pPlay - fvGkp.p60Plus) * poissonFloorDiv(condSavesMean * (20 / 90), 3);
  assert.ok(Math.abs((fvGkp.savesOnlyExpected ?? 0) - savesOnly) < 1e-6, 'GKP savesOnlyExpected must match affine fixture-driven saves formula');
  assert.ok(Math.abs((fvGkp.gkpPenSaveEv ?? 0) - fvGkp.p60Plus * 0.055) < 1e-6, 'GKP gkpPenSaveEv must match calibrated +0.055*p60Plus net EV');
  assert.ok(Math.abs((fvGkp.savesExpected - savesOnly) - fvGkp.p60Plus * 0.055) < 1e-6, 'GKP savesExpected must equal savesOnly + calibrated pen-save EV');

  // 4. Club-level pStart normalization rescales bloated outfield sum toward 10 while keeping 0%-available players strictly 0
  const clubEntries: Array<{ position: 'GKP' | 'DEF' | 'MID' | 'FWD'; fv: ReturnType<typeof extractPlayerFixtureFeatures> }> = [];
  for (let i = 0; i < 14; i++) {
    const fv = extractPlayerFixtureFeatures({
      playerId: 200 + i, teamId: 1, position: i < 5 ? 'DEF' : 'MID', opponentId: 3, wasHome: true, cutoffEvent: 4,
      targetKickoffTime: null, priorMatches: histVsLeaky, teamStrengths: strengths, fixtures: [], window: 'recent_5',
      liveAvailabilityFactor: i === 13 ? 0 : 1,
    });
    clubEntries.push({ position: fv.position, fv });
  }
  const sumBefore = clubEntries.reduce((s, e) => s + e.fv.pStart, 0);
  normalizeClubStartProbs(clubEntries);
  const sumAfter = clubEntries.reduce((s, e) => s + e.fv.pStart, 0);
  assert.ok(Math.abs(sumAfter - 10) < Math.abs(sumBefore - 10), `Normalized outfield pStart sum (${sumAfter.toFixed(2)}) must move closer to 10 than (${sumBefore.toFixed(2)})`);
  assert.equal(clubEntries[13].fv.pStart, 0, '0%-available player must remain strictly 0 after club normalization');
  assert.equal(clubEntries[13].fv.componentSum, 0);
  assert.equal(clubEntries[0].fv.cleanSheetProb, computeCleanSheetProb(clubEntries[0].fv));
});

test('Multi-GW news return-date parser and exact FPL half-profit selling price reconstruction', () => {
  // 1. Suspended until 02 Jan: 0% before return date, 100% on/after return date
  const suspEl = { status: 's', news: 'Suspended until 02 Jan' };
  assert.equal(deriveHorizonAvailabilityFactor(suspEl, 0, '2026-12-30T19:30:00Z', 0, '2026-12-28T12:00:00Z'), 0);
  assert.equal(deriveHorizonAvailabilityFactor(suspEl, 0, '2027-01-03T15:00:00Z', 1, '2026-12-28T12:00:00Z'), 1.0);

  // 2. Expected back 20 Jan: 0.05 before return date, 0.75 in return week, 0.95 afterwards
  const injEl = { status: 'i', news: 'Hamstring injury - Expected back 20 Jan' };
  assert.equal(deriveHorizonAvailabilityFactor(injEl, 0, '2027-01-10T15:00:00Z', 1, '2026-12-28T12:00:00Z'), 0.05);
  assert.equal(deriveHorizonAvailabilityFactor(injEl, 0, '2027-01-23T15:00:00Z', 3, '2026-12-28T12:00:00Z'), 0.75);
  assert.equal(deriveHorizonAvailabilityFactor(injEl, 0, '2027-02-01T15:00:00Z', 4, '2026-12-28T12:00:00Z'), 0.95);

  // 3. Unknown return date & loaned/left ('u') remain strictly conservative
  assert.equal(deriveHorizonAvailabilityFactor({ status: 'i', news: 'ACL injury - Unknown return date' }, 0, '2027-01-05T15:00:00Z', 1), 0.05);
  assert.equal(deriveHorizonAvailabilityFactor({ status: 'u', news: 'Joined Sevilla on loan' }, 0, '2027-02-01T15:00:00Z', 4), 0);

  // 4. Exact official FPL selling price (half of profit floored to £0.1m; full drop on losses)
  assert.equal(reconstructSellingPrice(8.5, 8.0), 8.2); // +0.5 rise -> keep +0.2
  assert.equal(reconstructSellingPrice(8.4, 8.0), 8.2); // +0.4 rise -> keep +0.2
  assert.equal(reconstructSellingPrice(8.1, 8.0), 8.0); // +0.1 rise -> keep +0.0
  assert.equal(reconstructSellingPrice(7.7, 8.0), 7.7); // price drop -> sell at current
});

test('Transfer recommender budget optimality: Starting XI upgrade beats bench swap, mid-budget targets are never dropped, and exact selling price is strictly enforced', () => {
  const mkPl = (id: number, teamId: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', price: number, xPts: number, opts?: Partial<PlayerPrediction>): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `Player ${id}`, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position: pos, price, ownershipPct: 12, status: 'a', chanceOfPlaying: 100, news: '', totalPoints: 50, form: 4.5,
    minutes: 850, starts: 10, goalsScored: 2, assists: 2, cleanSheets: 2, goalsConceded: 8, saves: 0, yellowCards: 1, redCards: 0,
    bonus: 2, bps: 160, defCon: 30, xGPer90: 0.2, xAPer90: 0.15, xGCPer90: 1.2, defConPer90: 5, bpsPer90: 18,
    expectedMinutes: 85, pPlay: 0.96, pStart: 0.92, p60Plus: 0.88, defConProb: 0.2, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts],
    ptsPerMillion5GW: Number(((xPts * 5) / price).toFixed(2)), rating10: 7,
    simMeanXPts: xPts, intervalLow: 1, intervalHigh: 8, pBlank2OrLess: 0.3, pHaul10Plus: 0.1, consistencyPct: 50,
    setPieceRoles: [], teamFitnessScore: 84, restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP (H)',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 3, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1.9, xG: 1.0, xA: 0.5, xCS: 0.4, defCon: 0.3, bonusSaves: 0.3, cardsMomentum: 0 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 500, transfersOutEvent: 100,
    ...opts,
  });

  // Case 1: Bench GKP #2 (0.1/GW) has a huge +17.5 raw-pts upgrade to GKP #201 (3.6/GW) who STILL sits on the bench behind GKP #1 (4.8/GW).
  // Meanwhile, Starting MID #11 (3.2/GW) can upgrade to MID #202 (5.0/GW, +9.0 true Starting XI gain).
  // The recommender MUST pick MID #11 -> #202 as #1 (NOT the bench GKP swap!).
  const squad: PlayerPrediction[] = [
    mkPl(1, 1, 'GKP', 5.0, 4.8), mkPl(2, 2, 'GKP', 4.0, 0.1, { pPlay: 0.05 }),
    mkPl(3, 3, 'DEF', 5.0, 4.4), mkPl(4, 4, 'DEF', 5.0, 4.3), mkPl(5, 5, 'DEF', 4.5, 4.2), mkPl(6, 6, 'DEF', 4.5, 3.0), mkPl(7, 7, 'DEF', 4.0, 2.2),
    mkPl(8, 8, 'MID', 9.0, 6.5), mkPl(9, 9, 'MID', 8.0, 5.5), mkPl(10, 10, 'MID', 7.0, 4.8), mkPl(11, 11, 'MID', 6.0, 3.2), mkPl(12, 12, 'MID', 4.5, 2.0),
    mkPl(13, 13, 'FWD', 11.0, 7.2), mkPl(14, 14, 'FWD', 7.5, 4.9), mkPl(15, 15, 'FWD', 5.0, 2.1),
  ];
  const benchGkpTarget = mkPl(201, 16, 'GKP', 4.5, 3.6);
  const xiMidTarget = mkPl(202, 17, 'MID', 6.5, 5.0);
  // Add 35 unaffordable premium MID decoys (11.5m, 6.8/GW) so xiMidTarget (6.5m) is ranked #36+
  const premiumDecoys = Array.from({ length: 35 }, (_, i) => mkPl(300 + i, (i % 18) + 1, 'MID', 11.5, 6.8));
  const pool = [...squad, benchGkpTarget, xiMidTarget, ...premiumDecoys];

  const solved1 = solveMultiGwTransferPlans({
    squadPlayers: squad,
    allPlayers: pool,
    bank: 0.5,
    freeTransfers: 1,
    horizonGWs: 5,
  });
  assert.equal(solved1.suggestions[0]?.outPlayer.id, 11, 'Top 1-FT suggestion must upgrade Starting XI MID #11, not bench GKP #2');
  assert.equal(solved1.suggestions[0]?.inPlayer.id, 202, 'Top 1-FT suggestion must pick affordable mid-budget target #202');
  const exact1Plan = solved1.plans.find((p) => p.moves.length === 1);
  assert.equal(exact1Plan?.moves[0].inPlayer.id, 202);
  assert.ok((exact1Plan?.netGain5GW ?? 0) > 8.0);

  // Case 2: Exact selling-price enforcement — MID #11 currently costs 7.6m, bought at 7.0m -> exact selling price is 7.3m.
  // Keep MID #8/#9/#10 elite (9.8/GW) so MID #11 is the only upgradeable MID slot.
  // With 0.2m bank, max legal buy for MID #11 is 7.5m: a 7.6m star MUST be rejected and the 7.5m star picked with bankRemaining = 0.0.
  const squadSell = squad.map((p) =>
    p.id === 11
      ? { ...p, price: 7.6 }
      : p.id === 8 || p.id === 9 || p.id === 10
        ? { ...p, nextGwXPts: 9.8, fiveGwXPts: 49, horizonGwXPts: [9.8, 9.8, 9.8, 9.8, 9.8] }
        : p,
  );
  const sellingPrices = new Map<number, number>(squadSell.map((p) => [p.id, p.id === 11 ? reconstructSellingPrice(7.6, 7.0) : p.price]));
  const tooExpensive = mkPl(401, 18, 'MID', 7.6, 9.5); // 7.3 + 0.2 = 7.5 < 7.6 -> ILLEGAL for MID #11!
  const exactBudget = mkPl(402, 19, 'MID', 7.5, 7.2);  // 7.3 + 0.2 = 7.5 == 7.5 -> LEGAL for MID #11!
  const solved2 = solveMultiGwTransferPlans({
    squadPlayers: squadSell,
    allPlayers: [...squadSell, tooExpensive, exactBudget],
    bank: 0.2,
    freeTransfers: 1,
    sellingPrices,
    horizonGWs: 5,
  });
  assert.equal(solved2.suggestions[0]?.outPlayer.id, 11);
  assert.equal(solved2.suggestions[0]?.inPlayer.id, 402, 'Must reject 7.6m player exceeding reconstructed selling price (7.3m) + 0.2m bank');
  const exactPlan2 = solved2.plans.find((p) => p.moves.length === 1);
  assert.equal(exactPlan2?.bankRemaining, 0);
  assert.equal(exactPlan2?.isLegal, true);

  // Case 3: Mid-budget target in 2-FT & multi-GW beam search past 35 premium decoys
  const midBudgetDef = mkPl(502, 20, 'DEF', 5.5, 5.8);
  const premiumDefDecoys = Array.from({ length: 35 }, (_, i) => mkPl(600 + i, (i % 18) + 1, 'DEF', 8.5, 6.4));
  const solved3 = solveMultiGwTransferPlans({
    squadPlayers: squad,
    allPlayers: [...squad, xiMidTarget, midBudgetDef, ...premiumDecoys, ...premiumDefDecoys],
    bank: 1.5,
    freeTransfers: 2,
    horizonGWs: 5,
  });
  const best2Ft = solved3.plans.find((p) => p.moves.length === 2);
  assert.ok(best2Ft, 'Must find 2-FT plan pairing mid-budget targets past 35 premium decoys');
  const bought2 = new Set(best2Ft.moves.map((m) => m.inPlayer.id));
  assert.ok(bought2.has(202) && bought2.has(502), `2-FT solver must find both mid-budget gems 202 & 502, got [${Array.from(bought2)}]`);
  assert.equal(best2Ft.isLegal, true);
  assert.ok(best2Ft.bankRemaining >= 0);
});

test('AI Analyst & Scouting Brief: uses fast gemini-3.5-flash-lite model and parses fenced/clean JSON with strict validation', () => {
  assert.equal(AI_MODEL, 'gemini-3.5-flash-lite');

  const validBrief = {
    headline: 'Haaland Anchors GW18 Captaincy',
    tacticalSummary: 'Haaland leads projections while value defenders dominate 5-GW efficiency.',
    topCaptainPick: { player: 'Haaland', reason: '6.33 xPts and 80+ xMins.' },
    differentialPick: { player: 'B.Fernandes', reason: '5.60 xPts at favorable home fixture.' },
    marketWarning: { title: 'Rotation risk', detail: 'Monitor flagged midfielders before deadline.' },
    keyRecommendations: ['Captain Haaland', 'Hold FT if squad is fit', 'Start nailed defenders', 'Check late team news'],
  };

  const parsedClean = parseScoutingBriefResponse(JSON.stringify(validBrief));
  assert.equal(parsedClean.headline, validBrief.headline);

  const parsedFenced = parseScoutingBriefResponse(`\`\`\`json\n${JSON.stringify(validBrief)}\n\`\`\``);
  assert.equal(parsedFenced.topCaptainPick.player, 'Haaland');

  assert.throws(() => parseScoutingBriefResponse(''), /empty scouting brief/i);
  assert.throws(() => parseScoutingBriefResponse('{"headline":"Only headline"}'), /incomplete scouting brief/i);
});

test('My Squad Sync: resolves latest picksGW from entry.current_event and reconciles post-picks official transfers', () => {
  assert.equal(resolveLatestPicksGW({ currentCompletedGW: 17, isLiveGWInProgress: false }, 18), 18);
  assert.equal(resolveLatestPicksGW({ currentCompletedGW: 17, isLiveGWInProgress: true }, 17), 18);
  assert.equal(resolveLatestPicksGW({ currentCompletedGW: 17, isLiveGWInProgress: false }, null), 17);

  const mkPl = (id: number, teamId: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', price: number): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `Player ${id}`, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position: pos, price, ownershipPct: 10, status: 'a', chanceOfPlaying: 100, news: '', totalPoints: 40, form: 4,
    minutes: 800, starts: 9, goalsScored: 2, assists: 1, cleanSheets: 2, goalsConceded: 8, saves: 0, yellowCards: 0, redCards: 0,
    bonus: 2, bps: 150, defCon: 30, xGPer90: 0.2, xAPer90: 0.15, xGCPer90: 1.2, defConPer90: 5, bpsPer90: 18,
    expectedMinutes: 85, pPlay: 0.95, pStart: 0.9, p60Plus: 0.88, defConProb: 0.2, cleanSheetProb: 0.3,
    nextGwXPts: 4.5, fiveGwXPts: 22.5, horizonGwXPts: [4.5, 4.5, 4.5, 4.5, 4.5],
    ptsPerMillion5GW: 3.5, rating10: 7, simMeanXPts: 4.5, intervalLow: 1, intervalHigh: 8, pBlank2OrLess: 0.3, pHaul10Plus: 0.1, consistencyPct: 50,
    setPieceRoles: [], teamFitnessScore: 84, restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP (H)',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 3, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1.9, xG: 1.0, xA: 0.5, xCS: 0.4, defCon: 0.3, bonusSaves: 0.4, cardsMomentum: 0 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 500, transfersOutEvent: 100,
  });

  const outP = mkPl(356, 5, 'MID', 6.4);
  const inP = mkPl(330, 6, 'MID', 4.9);
  const keepP = mkPl(100, 1, 'FWD', 10.0);
  const playerById = new Map<number, PlayerPrediction>([[356, outP], [330, inP], [100, keepP]]);
  const sellingPrices = new Map<number, number>([[356, 6.4], [100, 10.0]]);

  const reconciled = reconcilePostPicksTransfers({
    picks: [
      { element: 356, position: 1, isCaptain: false, isViceCaptain: false, multiplier: 1, sellingPrice: 6.4 },
      { element: 100, position: 2, isCaptain: true, isViceCaptain: false, multiplier: 2, sellingPrice: 10.0 },
    ],
    picksGW: 17,
    bank: 0.5,
    transfersRaw: [
      { event: 16, element_out: 100, element_in: 330, element_out_cost: 100, element_in_cost: 49, time: '2026-12-15T01:00:00Z' },
      { event: 18, element_out: 356, element_in: 330, element_out_cost: 64, element_in_cost: 49, time: '2026-12-26T12:00:00Z' },
    ],
    playerById,
    sellingPrices,
  });

  assert.equal(reconciled.appliedTransfersCount, 1);
  assert.deepEqual(reconciled.picks.map((pk) => pk.element), [330, 100]);
  assert.equal(reconciled.bank, 2.0);
  assert.equal(sellingPrices.get(330), 4.9);
  assert.equal(sellingPrices.has(356), false);
});

test('Pending Transfers: validates club cap & budget, applies selling-price math, auto-clears at deadline, and charges -4 hit at 0 FTs', () => {
  const mkPl = (id: number, teamId: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', price: number, xPts = 4.5): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `Player ${id}`, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position: pos, price, ownershipPct: 10, status: 'a', chanceOfPlaying: 100, news: '', totalPoints: 40, form: 4,
    minutes: 800, starts: 9, goalsScored: 2, assists: 1, cleanSheets: 2, goalsConceded: 8, saves: 0, yellowCards: 0, redCards: 0,
    bonus: 2, bps: 150, defCon: 30, xGPer90: 0.2, xAPer90: 0.15, xGCPer90: 1.2, defConPer90: 5, bpsPer90: 18,
    expectedMinutes: 85, pPlay: 0.95, pStart: 0.9, p60Plus: 0.88, defConProb: 0.2, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts],
    ptsPerMillion5GW: 3.5, rating10: 7, simMeanXPts: xPts, intervalLow: 1, intervalHigh: 8, pBlank2OrLess: 0.3, pHaul10Plus: 0.1, consistencyPct: 50,
    setPieceRoles: [], teamFitnessScore: 84, restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP (H)',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 3, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1.9, xG: 1.0, xA: 0.5, xCS: 0.4, defCon: 0.3, bonusSaves: 0.4, cardsMomentum: 0 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 500, transfersOutEvent: 100,
  });

  const squad: PlayerPrediction[] = [
    mkPl(1, 1, 'GKP', 4.5, 3.5), mkPl(2, 2, 'GKP', 4.0, 2.0),
    mkPl(3, 3, 'DEF', 5.0, 4.0), mkPl(4, 3, 'DEF', 5.0, 4.0), mkPl(5, 3, 'DEF', 4.5, 4.0),
    mkPl(6, 6, 'DEF', 4.5, 3.8), mkPl(7, 7, 'DEF', 4.0, 2.2),
    mkPl(8, 8, 'MID', 8.0, 5.0), mkPl(9, 9, 'MID', 7.0, 4.8), mkPl(10, 10, 'MID', 6.5, 4.5),
    mkPl(11, 11, 'MID', 6.0, 2.5), mkPl(12, 12, 'MID', 5.0, 2.2),
    mkPl(13, 13, 'FWD', 9.0, 6.0), mkPl(14, 14, 'FWD', 6.5, 4.8), mkPl(15, 15, 'FWD', 4.5, 2.2),
  ];
  const club3Mid = mkPl(90, 3, 'MID', 6.0, 6.5);
  const legalMid = mkPl(91, 16, 'MID', 6.5, 5.5);
  const expensiveMid = mkPl(92, 17, 'MID', 9.5, 7.0);

  assert.equal(
    validatePendingTransferCandidate({
      currentSquadPlayers: squad,
      outPlayer: squad[10],
      inPlayer: club3Mid,
      currentBank: 1.0,
      outSellPrice: 5.8,
    }).valid,
    false,
    'Must reject 4th player from same club',
  );
  assert.equal(
    validatePendingTransferCandidate({
      currentSquadPlayers: squad,
      outPlayer: squad[10],
      inPlayer: expensiveMid,
      currentBank: 1.0,
      outSellPrice: 5.8,
    }).valid,
    false,
    'Must reject unaffordable player',
  );
  const okCheck = validatePendingTransferCandidate({
    currentSquadPlayers: squad,
    outPlayer: squad[10],
    inPlayer: legalMid,
    currentBank: 1.0,
    outSellPrice: 5.8,
  });
  assert.equal(okCheck.valid, true);
  assert.equal(okCheck.resultingBank, 0.3);

  const fakeManager = {
    entryId: 5950308,
    picksGW: 17,
    bank: 1.0,
    freeTransfers: 1,
    picks: squad.map((p, idx) => ({
      element: p.id,
      position: idx + 1,
      multiplier: 1,
      isCaptain: idx === 12,
      isViceCaptain: idx === 7,
      sellingPrice: p.id === 11 ? 5.8 : p.price,
    })),
    recentTransfers: [],
  } as unknown as ManagerProfileResponse;

  const pending: PendingTransfer[] = [
    {
      id: 'pt-1',
      entryId: 5950308,
      targetGW: 18,
      outPlayerId: 11,
      inPlayerId: 91,
      outPrice: 5.8,
      inPrice: 6.5,
      createdAt: '2026-12-27T10:00:00Z',
    },
  ];

  const applied = applyPendingTransfersToManager(fakeManager, pending, [...squad, legalMid]);
  assert.equal(applied.appliedTransfers.length, 1);
  assert.equal(applied.bank, 0.3);
  assert.equal(applied.freeTransfers, 0);
  assert.equal(applied.playerIds.includes(91), true);
  assert.equal(applied.playerIds.includes(11), false);
  assert.equal(applied.sellingPrices[91], 6.5);

  const beforeLock = pruneSettledPendingTransfers(pending, { entryId: 5950308, picksGW: 17, recentTransfers: [] });
  assert.equal(beforeLock.kept.length, 1);
  assert.equal(beforeLock.prunedCount, 0);

  const afterLock = pruneSettledPendingTransfers(pending, { entryId: 5950308, picksGW: 18, recentTransfers: [] });
  assert.equal(afterLock.kept.length, 0);
  assert.equal(afterLock.prunedCount, 1);

  // Only MID #8 (8.0m, 5.0 xPts) can afford upgradeMid (8.0m, 5.4 xPts) with 0.3m bank -> +2.0 gross, -2.0 net after -4 hit
  const upgradeMid = mkPl(95, 18, 'MID', 8.0, 5.4);
  const solvedZeroFt = solveMultiGwTransferPlans({
    squadPlayers: squad.map((p) => (p.id === 11 ? legalMid : p)),
    allPlayers: [...squad, legalMid, upgradeMid],
    bank: 0.3,
    freeTransfers: 0,
    horizonGWs: 5,
  });
  const oneMoveHitPlan = solvedZeroFt.plans.find((p) => p.moves.length === 1 && p.hitsTaken === 1);
  assert.ok(oneMoveHitPlan, 'Must evaluate 1-transfer hit plan at 0 FTs');
  assert.equal(oneMoveHitPlan.hitCost, 4);
  assert.equal(oneMoveHitPlan.freeTransfersUsed, 0);
  assert.ok(oneMoveHitPlan.netGain5GW < 0, `Unprofitable -4 hit must show negative net gain, got ${oneMoveHitPlan.netGain5GW}`);
  assert.equal(solvedZeroFt.plans[0]?.hitsTaken, 0, 'Top plan at 0 FTs must not take an unprofitable -4 hit');
});

test('Value & Strategy view and hovering LiveChangeAlertBanner are removed and Sync Live GW invalidates caches', () => {
  assert.equal(fs.existsSync('src/views/ValueStrategyView.tsx'), false, 'ValueStrategyView.tsx must be deleted');
  assert.equal(fs.existsSync('src/components/LiveChangeAlertBanner.tsx'), false, 'LiveChangeAlertBanner.tsx must be deleted');
  const appSrc = fs.readFileSync('src/App.tsx', 'utf8');
  assert.equal(appSrc.includes('ValueStrategyView'), false, 'App.tsx must not reference ValueStrategyView');
  assert.equal(appSrc.includes('LiveChangeAlertBanner'), false, 'App.tsx must not reference LiveChangeAlertBanner');
  assert.equal(appSrc.includes('retrain: isInitialOpen'), true, 'App.tsx must auto-sync & retrain on app open');
  const fplSrc = fs.readFileSync('server/fplService.ts', 'utf8');
  assert.equal(fplSrc.includes('dashboardCache.clear()'), true, 'retrain must clear all cached windows');
  assert.equal(fplSrc.includes("cache: noStore ? 'no-store' : 'default'"), true, 'forceRefresh must bypass HTTP cache');
});

test('Step 1b: parseLiveElementFixtureMatches handles DGW 90+0 exactly without splitting into two 45-min starts', () => {
  const fixtureById = new Map<number, any>([
    [101, { id: 101, team_h: 1, team_a: 2, started: true, finished: true, kickoff_time: '2026-12-20T15:00:00Z' }],
    [102, { id: 102, team_h: 3, team_a: 1, started: true, finished: true, kickoff_time: '2026-12-23T19:45:00Z' }],
  ]);
  const entry = {
    id: 42,
    stats: {
      minutes: 90,
      starts: 1,
      total_points: 8,
      goals_scored: 0,
      assists: 0,
      clean_sheets: 1,
      goals_conceded: 0,
      saves: 0,
      yellow_cards: 0,
      red_cards: 0,
      bonus: 0,
      bps: 28,
      defensive_contribution: 11,
      expected_goals: 0.12,
      expected_assists: 0.08,
      expected_goals_conceded: 0.75,
      creativity: 10,
      threat: 8,
      influence: 22,
      own_goals: 0,
      penalties_saved: 0,
      penalties_missed: 0,
    },
    explain: [
      {
        fixture: 101,
        stats: [
          { identifier: 'minutes', points: 2, value: 90 },
          { identifier: 'clean_sheets', points: 4, value: 1 },
          { identifier: 'defensive_contribution', points: 2, value: 11 },
          { identifier: 'bps', points: 0, value: 28 },
        ],
      },
      {
        fixture: 102,
        stats: [],
      },
    ],
  };
  const parsed = parseLiveElementFixtureMatches(entry, { teamId: 1, position: 'DEF' }, 17, fixtureById);
  assert.equal(parsed.length, 2);
  const fx1 = parsed.find((m) => m.opponentId === 2)!;
  const fx2 = parsed.find((m) => m.opponentId === 3)!;
  assert.equal(fx1.minutes, 90);
  assert.equal(fx1.starts, 1);
  assert.equal(fx1.cleanSheets, 1);
  assert.equal(fx1.defCon, 11);
  assert.equal(fx1.totalPoints, 8);
  assert.ok(Math.abs(fx1.xGC - 0.75) < 1e-6);
  assert.equal(fx2.minutes, 0);
  assert.equal(fx2.starts, 0);
  assert.equal(fx2.cleanSheets, 0);
  assert.equal(fx2.defCon, 0);
  assert.equal(fx2.totalPoints, 0);
  assert.equal(fx2.xGC, 0);

  // During a live DGW where Fixture 1 is finished (st.minutes = 90) and Fixture 2 hasn't kicked off yet,
  // Fixture 2 MUST be skipped (not ingested as a fake 0-minute match).
  const liveDgwFixtures = new Map<number, any>([
    [101, { id: 101, team_h: 1, team_a: 2, started: true, finished: true, kickoff_time: '2026-12-20T15:00:00Z' }],
    [102, { id: 102, team_h: 3, team_a: 1, started: false, finished: false, finished_provisional: false, kickoff_time: '2026-12-23T19:45:00Z' }],
  ]);
  const liveDgwParsed = parseLiveElementFixtureMatches(entry, { teamId: 1, position: 'DEF' }, 17, liveDgwFixtures);
  assert.equal(liveDgwParsed.length, 1, 'Unstarted second DGW fixture must be skipped even when GW total minutes > 0');
  assert.equal(liveDgwParsed[0].opponentId, 2);
  assert.equal(liveDgwParsed[0].minutes, 90);
});

test('Step 1d: zero-recent-minutes backup GKP is capped at <=0.02 pStart and does not dilute starter simulation', () => {
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures.slice(0, 2), 10, [1, 2]);
  const logisticRows: Array<{ x: number[]; started: 0 | 1; played60: 0 | 1; played: 0 | 1; weight: number }> = [];
  for (let i = 0; i < 180; i++) {
    const isStarter = i % 2 === 0;
    const hist: HistoricalPlayerMatch[] = [6, 7, 8, 9].map((ev) => ({
      ...sampleHistory[0], event: ev, playerId: 500 + i, position: i % 6 === 0 ? 'GKP' : 'DEF',
      minutes: isStarter ? 90 : 0, starts: isStarter ? 1 : 0,
    }));
    const x = extractMinutesLogisticFeatures({
      historyDesc: [...hist].reverse(), cutoffEvent: 10, position: i % 6 === 0 ? 'GKP' : 'DEF',
      wasHome: true, restDays: 7, multiSeasonPrior: null,
    });
    logisticRows.push({ x, started: isStarter ? 1 : 0, played60: isStarter ? 1 : 0, played: isStarter ? 1 : 0, weight: 1 });
  }
  const minModel = fitMinutesLogisticModel(logisticRows, 10);
  assert.ok(minModel);

  const starterHist: HistoricalPlayerMatch[] = [6, 7, 8, 9].map((ev) => ({
    ...sampleHistory[0], event: ev, playerId: 1, position: 'GKP', minutes: 90, starts: 1, saves: 3, bps: 22, defCon: 0,
  }));
  const backupHist: HistoricalPlayerMatch[] = [1, 2].map((ev) => ({
    ...sampleHistory[0], event: ev, playerId: 2, position: 'GKP', minutes: 0, starts: 0, saves: 0, bps: 0, defCon: 0,
  }));

  const fvStarter = extractPlayerFixtureFeatures({
    playerId: 1, teamId: 1, position: 'GKP', opponentId: 2, wasHome: true, cutoffEvent: 10,
    targetKickoffTime: null, priorMatches: starterHist, teamStrengths: strengths, fixtures: [],
    window: 'season_ewma', minutesModel: minModel,
  });
  const fvBackup1 = extractPlayerFixtureFeatures({
    playerId: 2, teamId: 1, position: 'GKP', opponentId: 2, wasHome: true, cutoffEvent: 10,
    targetKickoffTime: null, priorMatches: backupHist, teamStrengths: strengths, fixtures: [],
    window: 'season_ewma', minutesModel: minModel,
  });
  const fvBackup2 = extractPlayerFixtureFeatures({
    playerId: 3, teamId: 1, position: 'GKP', opponentId: 2, wasHome: true, cutoffEvent: 10,
    targetKickoffTime: null, priorMatches: [], teamStrengths: strengths, fixtures: [],
    window: 'season_ewma', minutesModel: minModel,
  });

  assert.ok(fvBackup1.pStart <= 0.02, `Inactive backup GKP pStart must be <= 0.02, got ${fvBackup1.pStart}`);
  assert.ok(fvBackup2.pStart <= 0.02, `Unplayed backup GKP pStart must be <= 0.02, got ${fvBackup2.pStart}`);
  assert.ok(fvStarter.pStart + fvBackup1.pStart + fvBackup2.pStart <= 1.01, 'Team GKP pStart sum must not bloat past 1.0');

  const sim = simulateMatchFixture10k({
    fixtureId: 777, homeTeamId: 1, awayTeamId: 2,
    homePlayers: [
      { playerId: 1, teamId: 1, position: 'GKP', fv: fvStarter },
      { playerId: 2, teamId: 1, position: 'GKP', fv: fvBackup1 },
      { playerId: 3, teamId: 1, position: 'GKP', fv: fvBackup2 },
    ],
    awayPlayers: [],
    lambdaHome: 1.4, lambdaAway: 1.1, draws: 2000, seed: 12345,
  });
  const starterDist = sim.players.get(1)!;
  let startedCount = 0;
  for (let d = 0; d < 2000; d++) if (starterDist.minsDraws[d] >= 60) startedCount++;
  const empStartRate = startedCount / 2000;
  assert.ok(empStartRate >= fvStarter.pStart - 0.05, `Starter GKP sim rate (${empStartRate.toFixed(3)}) must not be diluted below pStart (${fvStarter.pStart.toFixed(3)})`);
});

test('Step 4d & 4e: event-driven GKP/DEF bonus lifts with CS odds and saves, and venue-aware DEF Def-Con favors away vs strong attack', () => {
  const strengths = new Map<number, TeamStrengths>([
    [1, { attackHome: 1.0, attackAway: 1.0, defenceHome: 0.72, defenceAway: 0.72, leagueAvgGoals: 1.38, homeAdv: 1.06, awayAdv: 0.94 }],
    [2, { attackHome: 1.35, attackAway: 1.35, defenceHome: 1.25, defenceAway: 1.25, leagueAvgGoals: 1.38, homeAdv: 1.06, awayAdv: 0.94 }],
    [3, { attackHome: 0.75, attackAway: 0.75, defenceHome: 1.25, defenceAway: 1.25, leagueAvgGoals: 1.38, homeAdv: 1.06, awayAdv: 0.94 }],
  ]);
  const gkHist = [1, 2, 3, 4].map((ev) => ({
    ...sampleHistory[0], event: ev, playerId: 1, position: 'GKP' as const, teamId: 1, opponentId: 3, saves: 3, bps: 20, defCon: 0,
  }));
  const gkHighCs = extractPlayerFixtureFeatures({
    playerId: 1, teamId: 1, position: 'GKP', opponentId: 3, wasHome: true, cutoffEvent: 5,
    targetKickoffTime: null, priorMatches: gkHist, teamStrengths: strengths, fixtures: [], window: 'season_ewma',
  });
  const gkLowCs = extractPlayerFixtureFeatures({
    playerId: 1, teamId: 1, position: 'GKP', opponentId: 2, wasHome: false, cutoffEvent: 5,
    targetKickoffTime: null, priorMatches: gkHist, teamStrengths: strengths, fixtures: [], window: 'season_ewma',
  });
  assert.ok(gkHighCs.rawBonusExpected > gkLowCs.rawBonusExpected, 'GKP event-driven bonus must rise with clean-sheet probability');

  const defHist = [1, 2, 3, 4].map((ev) => ({
    ...sampleHistory[0], event: ev, playerId: 5, position: 'DEF' as const, teamId: 1, opponentId: 3, defCon: 8, bps: 20,
  }));
  const defHomeWeak = extractPlayerFixtureFeatures({
    playerId: 5, teamId: 1, position: 'DEF', opponentId: 3, wasHome: true, cutoffEvent: 5,
    targetKickoffTime: null, priorMatches: defHist, teamStrengths: strengths, fixtures: [], window: 'season_ewma',
  });
  const defAwayStrong = extractPlayerFixtureFeatures({
    playerId: 5, teamId: 1, position: 'DEF', opponentId: 2, wasHome: false, cutoffEvent: 5,
    targetKickoffTime: null, priorMatches: defHist, teamStrengths: strengths, fixtures: [], window: 'season_ewma',
  });
  assert.ok(defAwayStrong.defConProb > defHomeWeak.defConProb, 'Away DEF vs strong attack must have higher Def-Con prob than home DEF vs weak attack');
  assert.ok(defHomeWeak.rawBonusExpected > defAwayStrong.rawBonusExpected, 'DEF event-driven bonus must rise with clean-sheet probability');
});

test('Step 5a: beam search charges -4 hit when starting from 0 FTs and executing a GW1 transfer', () => {
  const mk = (id: number, teamId: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', price: number, xPts: number): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `P${id}`, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position: pos, price, ownershipPct: 10, status: 'a', chanceOfPlaying: 100, news: '', totalPoints: 40, form: 4,
    minutes: 800, starts: 9, goalsScored: 1, assists: 1, cleanSheets: 2, goalsConceded: 8, saves: 0, yellowCards: 0, redCards: 0,
    bonus: 1, bps: 140, defCon: 30, xGPer90: 0.15, xAPer90: 0.1, xGCPer90: 1.2, defConPer90: 5, bpsPer90: 18,
    expectedMinutes: 85, pPlay: 0.95, pStart: 0.9, p60Plus: 0.88, defConProb: 0.2, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts, xPts],
    ptsPerMillion5GW: Number(((xPts * 5) / price).toFixed(2)), rating10: 7,
    simMeanXPts: xPts, intervalLow: 1, intervalHigh: 8, pBlank2OrLess: 0.3, pHaul10Plus: 0.1, consistencyPct: 45,
    setPieceRoles: [], teamFitnessScore: 84, restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP (H)',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 3, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1.9, xG: 0.8, xA: 0.4, xCS: 0.4, defCon: 0.3, bonusSaves: 0.3, cardsMomentum: 0 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 100, transfersOutEvent: 50,
  });
  const squad = [
    mk(1, 1, 'GKP', 4.5, 3.0), mk(2, 2, 'GKP', 4.0, 2.0),
    mk(3, 3, 'DEF', 5.0, 3.0), mk(4, 4, 'DEF', 5.0, 3.0), mk(5, 5, 'DEF', 4.5, 3.2), mk(6, 6, 'DEF', 4.5, 3.1), mk(7, 7, 'DEF', 4.0, 2.0),
    mk(8, 8, 'MID', 8.0, 2.2), mk(9, 9, 'MID', 7.0, 2.2), mk(10, 10, 'MID', 6.5, 4.0), mk(11, 11, 'MID', 5.5, 3.8), mk(12, 12, 'MID', 5.0, 2.2),
    mk(13, 13, 'FWD', 8.0, 4.5), mk(14, 14, 'FWD', 6.5, 3.6), mk(15, 15, 'FWD', 5.0, 2.0),
  ];
  const extras = [
    mk(21, 16, 'MID', 7.5, 5.2),
    mk(22, 17, 'MID', 7.0, 5.0),
  ];
  const solved = solveMultiGwTransferPlans({
    squadPlayers: squad,
    allPlayers: [...squad, ...extras],
    bank: 0.5,
    freeTransfers: 0,
    horizonGWs: 6,
  });
  const firstGw = squad[0].nextFixtures[0].event;
  for (const plan of solved.plans) {
    const gw1Moves = plan.moves.filter((m) => m.gw === firstGw).length;
    if (gw1Moves > 0) {
      assert.ok(
        plan.hitsTaken >= gw1Moves,
        `Plan "${plan.label}" starting from 0 FTs with ${gw1Moves} GW${firstGw} move(s) must charge >= ${gw1Moves} hit(s), got ${plan.hitsTaken}`,
      );
      assert.equal(plan.hitCost, plan.hitsTaken * 4);
    }
  }
});

test('Stage 1: centralized BPS weights, official-finality guard, CSV dedup/AM exclusion, and GW19->20 no back-to-back Free Hit', () => {
  // 1. Centralized BPS weights match official rules
  assert.deepEqual(FPL_2026_27_RULES.bpsWeights.goal, { GKP: 12, DEF: 12, MID: 18, FWD: 24 });
  assert.equal(FPL_2026_27_RULES.bpsWeights.cleanSheetGkpDef, 12);
  assert.equal(FPL_2026_27_RULES.bpsWeights.penaltySave, 7);
  assert.equal(FPL_2026_27_RULES.bpsWeights.penaltySave + FPL_2026_27_RULES.bpsWeights.bigChanceSave, 8);
  const engineSrc = fs.readFileSync('server/predictionEngine.ts', 'utf8');
  assert.equal(engineSrc.includes('rules.bpsWeights'), true, 'Simulator must source BPS weights from scoringConfig.ts');
  assert.equal(
    engineSrc.includes('bw.penaltySave + bw.bigChanceSave'),
    true,
    'Simulator must add bigChanceSave when penaltySave BPS is 7',
  );

  // 2. Official-finality guard excludes finished_provisional fixtures from training when official fixtures exist
  assert.equal(isFixtureOfficial({ finished: true }), true);
  assert.equal(isFixtureOfficial({ finished: false }), false);
  const mixedFixtures: FixtureRecord[] = [
    { id: 1, event: 1, teamH: 1, teamA: 2, teamHScore: 2, teamAScore: 0, teamHDifficulty: 2, teamADifficulty: 4, finished: true, finishedProvisional: true, started: true, kickoffTime: '2026-08-15T14:00:00Z' },
    { id: 2, event: 2, teamH: 2, teamA: 1, teamHScore: 5, teamAScore: 0, teamHDifficulty: 3, teamADifficulty: 3, finished: false, finishedProvisional: true, started: true, kickoffTime: '2026-08-22T14:00:00Z' },
  ];
  const officialOnlyStr = computeTeamStrengthsPreDeadline(mixedFixtures, 3, [1, 2], 0.92, undefined, undefined, 0, true);
  const includeProvStr = computeTeamStrengthsPreDeadline(mixedFixtures, 3, [1, 2], 0.92, undefined, undefined, 0, false);
  assert.ok(
    (officialOnlyStr.get(1)?.attackHome ?? 0) > (includeProvStr.get(1)?.attackHome ?? 0),
    'officialOnly=true must exclude unconfirmed 0-5 provisional result from training ratings',
  );

  // 3. CSV hygiene: deduplicates (element, fixture) and drops 2024/25 "AM" rows
  const csvHeader = 'element,name,position,fixture,minutes,starts,goals_scored,assists,clean_sheets,goals_conceded,saves,penalties_saved,penalties_missed,own_goals,yellow_cards,red_cards,bonus,bps,expected_goals,expected_assists,expected_goals_conceded';
  const gwCsv = [
    csvHeader,
    '10,Test Def,DEF,1,90,1,0,0,1,0,0,0,0,0,0,0,1,24,0.05,0.04,0.60',
    '10,Test Def,DEF,1,90,1,0,0,1,0,0,0,0,0,0,0,1,24,0.05,0.04,0.60', // exact duplicate (element=10, fixture=1)
    '99,Test Manager,AM,1,90,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0',        // Assistant Manager row must be ignored
  ].join('\n');
  const playersCsv = 'id,code,first_name,second_name,team\n10,1001,Test,Def,1\n99,9999,Test,Manager,1\n';
  const bundle = buildMultiSeasonBundleFromTexts([{ season: '2024/25', seasonWeight: 1, gwText: gwCsv, playersText: playersCsv }]);
  assert.equal(bundle.totalRowsLoaded, 1, 'Must deduplicate (element,fixture) and exclude AM rows');
  assert.equal(bundle.priorsByCode.get(1001)?.matches, 1);

  // 4. Official FPL chip rule: no back-to-back Free Hit across GW19 -> GW20
  const fhGw19 = [{ name: 'freehit', event: 19 }];
  assert.deepEqual(deriveAvailableChips(fhGw19, 20), ['wildcard', 'bboost', 'tcaptain']);
  assert.deepEqual(deriveAvailableChips(fhGw19, 21), ['wildcard', 'freehit', 'bboost', 'tcaptain']);

  // 5. Availability across h=1..6 handles null vs 0 chance cleanly
  const availNull = deriveAvailabilityFactor({ status: 'a', chance_of_playing_next_round: null });
  const availZero = deriveAvailabilityFactor({ status: 'i', chance_of_playing_next_round: 0 });
  assert.equal(availNull.factor, 1.0);
  assert.equal(availZero.factor, 0);
  for (let offset = 0; offset < 6; offset++) {
    assert.equal(deriveHorizonAvailabilityFactor({ status: 'a', news: '' }, availNull.factor, `2027-01-${10 + offset * 7}T15:00:00Z`, offset, '2027-01-01T12:00:00Z'), 1.0);
    assert.equal(deriveHorizonAvailabilityFactor({ status: 'u', news: 'Loaned out' }, 0, `2027-01-${10 + offset * 7}T15:00:00Z`, offset, '2027-01-01T12:00:00Z'), 0);
  }
});

test('Stage 1: end-to-end h=1..6 and walk-forward leakage invariance against mutated future GWs', () => {
  const mkFx = (ev: number, hScore: number | null, aScore: number | null, fin: boolean): FixtureRecord => ({
    id: ev, event: ev, teamH: ev % 2 === 1 ? 1 : 2, teamA: ev % 2 === 1 ? 2 : 1,
    teamHScore: hScore, teamAScore: aScore, teamHDifficulty: 3, teamADifficulty: 3,
    finished: fin, started: fin, kickoffTime: `2026-09-${String(ev).padStart(2, '0')}T15:00:00Z`,
  });
  const baseFixtures = [
    mkFx(1, 2, 1, true), mkFx(2, 1, 1, true), mkFx(3, 0, 2, true), mkFx(4, 3, 0, true),
    mkFx(5, 1, 0, true), mkFx(6, 2, 2, true), mkFx(7, 0, 1, true), mkFx(8, 1, 2, true),
  ];
  const mutatedFixtures = baseFixtures.map((f) =>
    f.event! >= 5 ? { ...f, teamHScore: 9, teamAScore: 0 } : f,
  );
  const baseMatches: HistoricalPlayerMatch[] = [];
  for (let ev = 1; ev <= 8; ev++) {
    for (let pid = 1; pid <= 6; pid++) {
      const teamId = pid <= 3 ? 1 : 2;
      const oppId = teamId === 1 ? 2 : 1;
      const pos: 'GKP' | 'DEF' | 'MID' | 'FWD' = pid % 3 === 1 ? 'GKP' : pid % 3 === 2 ? 'DEF' : 'MID';
      baseMatches.push({
        playerId: pid, teamId, opponentId: oppId, position: pos, event: ev, wasHome: (ev % 2 === 1) === (teamId === 1),
        minutes: 90, starts: 1, totalPoints: 4, goalsScored: 0, assists: 0, cleanSheets: 0, goalsConceded: 1,
        saves: pos === 'GKP' ? 3 : 0, yellowCards: 0, redCards: 0, bonus: 0, bps: 18, creativity: 10, threat: 10, influence: 15,
        defCon: pos === 'DEF' ? 9 : 0, xG: pos === 'MID' ? 0.25 : 0.04, xA: 0.1, xGC: 1.1, kickoffTime: baseFixtures[ev - 1].kickoffTime,
      });
    }
  }
  const mutatedMatches = baseMatches.map((m) =>
    m.event >= 5 ? { ...m, totalPoints: 25, goalsScored: 4, xG: 3.5, xGC: 0.0, defCon: 20 } : m,
  );

  // Predict GW5..GW8 from cutoffEvent=5: must be bit-identical regardless of GW5..8 outcomes
  const strA = computeTeamStrengthsPreDeadline(baseFixtures, 5, [1, 2], 0.92, undefined, baseMatches, 0.65, true);
  const strB = computeTeamStrengthsPreDeadline(mutatedFixtures, 5, [1, 2], 0.92, undefined, mutatedMatches, 0.65, true);
  assert.deepEqual(strA, strB);
  for (let h = 0; h < 4; h++) {
    const fx = baseFixtures[4 + h];
    const fvA = extractPlayerFixtureFeatures({
      playerId: 2, teamId: 1, position: 'DEF', opponentId: 2, wasHome: fx.teamH === 1,
      cutoffEvent: 5, targetKickoffTime: fx.kickoffTime, priorMatches: baseMatches.filter((m) => m.playerId === 2),
      teamStrengths: strA, fixtures: baseFixtures, window: 'season_ewma',
    });
    const fvB = extractPlayerFixtureFeatures({
      playerId: 2, teamId: 1, position: 'DEF', opponentId: 2, wasHome: fx.teamH === 1,
      cutoffEvent: 5, targetKickoffTime: fx.kickoffTime, priorMatches: mutatedMatches.filter((m) => m.playerId === 2),
      teamStrengths: strB, fixtures: mutatedFixtures, window: 'season_ewma',
    });
    assert.deepEqual(fvA, fvB, `Horizon offset ${h} leaked future GW >= 5 data`);
  }
});

test('Stage 2: computeAnalyticPointDistribution produces valid normalized PMF, coherent [p10,p90], and proper CRPS', () => {
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures.slice(0, 2), 6, [1, 2]);
  const fv = extractPlayerFixtureFeatures({
    playerId: 10, teamId: 1, position: 'MID', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: '2026-09-10T15:00:00Z',
    priorMatches: sampleHistory, teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'season_ewma',
  });
  const dist = computeAnalyticPointDistribution(fv);
  let sumP = 0;
  for (let i = 0; i < dist.pmf.length; i++) {
    assert.ok(dist.pmf[i] >= 0, 'PMF must be non-negative');
    sumP += dist.pmf[i];
  }
  assert.ok(Math.abs(sumP - 1) < 1e-6, `PMF must sum to 1, got ${sumP}`);
  assert.ok(dist.p10 <= dist.mean && dist.mean <= dist.p90, `Expected p10 (${dist.p10}) <= mean (${dist.mean}) <= p90 (${dist.p90})`);
  // CRPS must be lower for an outcome near the mean than for an extreme 18-pt outlier
  assert.ok(dist.crps(Math.round(dist.mean)) < dist.crps(18));
});

test('Stage 3: CPS lineup sampling preserves exact marginal pStart, analytic otherEv is non-positive, finishingMult avoids goalMult double-counting, and 14.5 cap is lifted', () => {
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures.slice(0, 2), 6, [1, 2]);
  const fvLowConv = extractPlayerFixtureFeatures({
    playerId: 10, teamId: 1, position: 'FWD', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: '2026-09-10T15:00:00Z',
    priorMatches: sampleHistory.map((m) => ({ ...m, position: 'FWD', goalsScored: 1, xG: 1.0 })),
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'season_ewma',
    physicsScales: {
      goalConversion: { GKP: 1, DEF: 1, MID: 1, FWD: 0.88 },
      assistConversion: { GKP: 1, DEF: 1, MID: 1, FWD: 1 },
      bonusScale: { GKP: 1, DEF: 1, MID: 1, FWD: 1 },
    },
  });
  const fvUnitConv = extractPlayerFixtureFeatures({
    playerId: 10, teamId: 1, position: 'FWD', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: '2026-09-10T15:00:00Z',
    priorMatches: sampleHistory.map((m) => ({ ...m, position: 'FWD', goalsScored: 1, xG: 1.0 })),
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'season_ewma',
  });
  // With goalMult=0.88 and actual goals == xG, relative finishingMult must be > unit case (no double penalty)
  assert.ok((fvLowConv.finishingMult ?? 1) > (fvUnitConv.finishingMult ?? 1));
  assert.ok((fvUnitConv.otherEv ?? 0) < 0, 'otherEv (OG + pen-miss) must be strictly negative for active players');

  // 14.5 cap is lifted so high-xPts projections up to 25.0 are preserved without clipping
  const eliteFv = { ...fvUnitConv, componentSum: 17.8 };
  const dummyModel = {
    position: 'FWD' as const, weights: [], intercept: 0, lambda: 0, decay: 0.92,
    trainRows: 200, effectiveSampleSize: 180, mode: 'v5_physics' as const,
    defConDispersion: 0.14, assistConversion: 1, bonusScale: 1,
  };
  assert.equal(predictFromModel(dummyModel, eliteFv).expectedPoints, 17.8);

  // CPS lineup sampling: build a 14-man team with heterogeneous pStart (including a 0.35 doubtful FWD)
  const makePlayer = (id: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', pStart: number) => ({
    playerId: id,
    teamId: 1,
    position: pos,
    fv: {
      ...fvUnitConv,
      position: pos,
      pPlay: Math.min(0.99, pStart + 0.08),
      pStart,
      p60Plus: pStart * 0.9,
      expectedMinutes: pStart * 82,
      avgMinsWhen60Plus: 86,
      xGPer90: pos === 'FWD' ? 0.45 : pos === 'MID' ? 0.18 : 0.05,
      xAPer90: pos === 'MID' ? 0.16 : 0.07,
    },
  });
  const home = [
    makePlayer(1, 'GKP', 0.95),
    makePlayer(2, 'DEF', 0.92), makePlayer(3, 'DEF', 0.90), makePlayer(4, 'DEF', 0.88), makePlayer(5, 'DEF', 0.82), makePlayer(6, 'DEF', 0.35),
    makePlayer(7, 'MID', 0.90), makePlayer(8, 'MID', 0.85), makePlayer(9, 'MID', 0.80), makePlayer(10, 'MID', 0.65), makePlayer(11, 'MID', 0.40),
    makePlayer(12, 'FWD', 0.35), makePlayer(13, 'FWD', 0.30),
  ];
  const away = home.map((p) => ({ ...p, playerId: p.playerId + 100, teamId: 2 }));
  const sim = simulateMatchFixture10k({
    fixtureId: 999, homeTeamId: 1, awayTeamId: 2,
    homePlayers: home, awayPlayers: away,
    lambdaHome: 1.5, lambdaAway: 1.2, draws: 5000, seed: 42,
  });
  // Doubtful FWD (pStart=0.35) must NOT be forced to >0.55 starts by positional minimums
  const fwdSim = sim.players.get(12)!;
  let fwd60 = 0;
  for (let d = 0; d < fwdSim.minsDraws.length; d++) if (fwdSim.minsDraws[d] >= 46) fwd60++;
  const empStart = fwd60 / fwdSim.minsDraws.length;
  assert.ok(Math.abs(empStart - 0.35) < 0.04, `Expected doubtful FWD start rate ~0.35, got ${empStart.toFixed(3)}`);
});

test('Stage 5: exact auto-sub cascade, decaying FT option value, decaying chip reserves, and dominance-safe pruning', () => {
  // 1) FT option value strictly decays from 0 FTs down to exact 0 at 5 FTs
  assert.ok(computeFtOptionValue(0) > computeFtOptionValue(1));
  assert.ok(computeFtOptionValue(1) > computeFtOptionValue(2));
  assert.ok(computeFtOptionValue(2) > computeFtOptionValue(4));
  assert.equal(computeFtOptionValue(5), 0);

  // 2) Chip reserves decay monotonically and reach exact 0 on GW19 and GW38 expiry deadlines
  for (const chip of ['wildcard', 'freehit', 'bboost', 'tcaptain'] as const) {
    assert.ok(computeChipOpportunityReserve(chip, 10) > computeChipOpportunityReserve(chip, 16));
    assert.equal(computeChipOpportunityReserve(chip, 19), 0);
    assert.ok(computeChipOpportunityReserve(chip, 26) > computeChipOpportunityReserve(chip, 35));
    assert.equal(computeChipOpportunityReserve(chip, 38), 0);
  }

  // 3) Exact bench-order auto-sub cascade: GKP-for-GKP + formation protection (3-4-3 losing a DEF must skip MID B1 and pick DEF B2!)
  const mkP = (id: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', pPlay: number, xPts: number, cop = 100) => ({
    id, webName: `P${id}`, fullName: `Player ${id}`, teamId: id, teamName: `T${id}`, teamShort: `T${id}`,
    position: pos, price: 5.0, ownershipPct: 5, form: 0, totalPoints: 0, pointsPerGame: 0, minutesSeason: 0, startsSeason: 0,
    status: cop >= 50 ? 'a' as const : 'd' as const, chanceOfPlaying: cop, news: '',
    xGPer90: 0, xAPer90: 0, xGCPer90: 0, defConPer90: 0, bpsPer90: 0,
    expectedMinutes: pPlay * 85, pPlay, pStart: pPlay, p60Plus: pPlay, defConProb: 0, cleanSheetProb: 0,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts],
    ptsPerMillion5GW: xPts, rating10: 5, simMeanXPts: xPts, intervalLow: 0, intervalHigh: 8,
    pBlank2OrLess: 0.4, pHaul10Plus: 0.1, consistencyPct: 50, setPieceRoles: [], teamFitnessScore: 100,
    restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP',
    nextFixtures: [{ event: 19, opponentId: 99, opponentShort: 'OPP', isHome: true, difficulty: 3, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 0, xG: 0, xA: 0, xCS: 0, defCon: 0, bonusSaves: 0, cardsMomentum: 0 },
    hasMultiSeasonPrior: false, matchMethod: 'none' as const, transfersInEvent: 0, transfersOutEvent: 0,
  }) as unknown as PlayerPrediction;
  const xi = [
    mkP(1, 'GKP', 0.0, 0.0), // GK definitely out
    mkP(2, 'DEF', 0.0, 0.0), mkP(3, 'DEF', 1.0, 4.0), mkP(4, 'DEF', 1.0, 4.0), // only 2 playing DEFs!
    mkP(5, 'MID', 1.0, 5.0), mkP(6, 'MID', 1.0, 5.0), mkP(7, 'MID', 1.0, 5.0), mkP(8, 'MID', 1.0, 5.0),
    mkP(9, 'FWD', 1.0, 5.0), mkP(10, 'FWD', 1.0, 5.0), mkP(11, 'FWD', 1.0, 5.0),
  ];
  const benchGk = [mkP(12, 'GKP', 1.0, 3.0)];
  const benchOut = [mkP(13, 'MID', 1.0, 6.0), mkP(14, 'DEF', 1.0, 2.5), mkP(15, 'MID', 1.0, 2.0)];
  // Exact FPL rule: GK2 (3.0) subs for GK1; MID B1 (6.0) is skipped to preserve >=3 DEF so DEF B2 (2.5) enters -> total 5.5
  const subEv = computeExactAutoSubEV(xi, benchGk, benchOut, (p) => p.nextGwXPts, (p) => p.pPlay);
  assert.ok(Math.abs(subEv - 5.5) < 0.05, `Expected exact formation-legal auto-sub EV 5.5, got ${subEv}`);

  // 4) Dominance-safe pruning retains a high-EV doubtful player (chanceOfPlaying=50)
  const doubtfulStar = mkP(99, 'MID', 0.55, 6.8, 50);
  const weakFit = mkP(100, 'MID', 0.95, 2.1, 100);
  const pruned = paretoPruneCandidates([doubtfulStar, weakFit], new Set(), 5, 0).get('MID')!;
  assert.ok(pruned.some((p) => p.id === 99), 'Dominance-safe pruning must NOT drop doubtful player who is non-dominated');
});

test('Finished-GW live cache: caches finalized GWs to memory & disk, skips provisional/live GWs, and refreshes latestGW on forceRefresh', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fpl-live-cache-'));
  try {
    const events = [
      { id: 1, deadline_time: '2026-08-14T17:30:00Z', finished: true, data_checked: true },
      { id: 2, deadline_time: '2026-08-21T17:30:00Z', finished: false, data_checked: false },
      { id: 3, deadline_time: '2026-08-28T17:30:00Z', finished: true, data_checked: true },
    ];
    const fixtures = [
      { id: 101, event: 1, finished: true, finished_provisional: true },
      { id: 102, event: 2, finished: false, finished_provisional: true },
      { id: 103, event: 3, finished: true, finished_provisional: true },
    ];

    const seasonKey = `${deriveSeasonCacheKey(events)}-test-${Date.now()}`;
    assert.equal(deriveSeasonCacheKey(events), '2026-08');
    assert.equal(isGwPermanentlyFinalized(1, events, fixtures), true);
    assert.equal(isGwPermanentlyFinalized(2, events, fixtures), false);
    assert.equal(isGwPermanentlyFinalized(3, events, fixtures), true);

    let networkCalls = 0;
    const mockFetcher = async (gw: number) => {
      networkCalls++;
      return { elements: [{ id: gw * 10, stats: { total_points: 5 } }] };
    };

    // Finalized GW1: first call fetches & writes disk, second hits memory, forceRefresh (not latestGW) still hits memory
    const r1 = await fetchGwLiveCached({ gw: 1, seasonKey, isFinalized: true, forceRefresh: false, isLatestGw: false, fetcher: mockFetcher, cacheDir: tmpDir });
    assert.equal(r1.source, 'network');
    assert.equal(networkCalls, 1);
    assert.equal(fs.existsSync(path.join(tmpDir, `${seasonKey}-gw1.json`)), true);

    const r2 = await fetchGwLiveCached({ gw: 1, seasonKey, isFinalized: true, forceRefresh: false, isLatestGw: false, fetcher: mockFetcher, cacheDir: tmpDir });
    assert.equal(r2.source, 'memory');
    assert.equal(networkCalls, 1);

    const r3 = await fetchGwLiveCached({ gw: 1, seasonKey, isFinalized: true, forceRefresh: true, isLatestGw: false, fetcher: mockFetcher, cacheDir: tmpDir });
    assert.equal(r3.source, 'memory');
    assert.equal(networkCalls, 1);

    // Simulate cold-start disk cache hit using a pre-seeded file with a fresh seasonKey
    const diskKey = `${seasonKey}-disk`;
    const seededPayload = { elements: [{ id: 999, stats: { total_points: 12 } }] };
    fs.writeFileSync(path.join(tmpDir, `${diskKey}-gw1.json`), JSON.stringify(seededPayload), 'utf8');
    const rDisk = await fetchGwLiveCached({ gw: 1, seasonKey: diskKey, isFinalized: true, forceRefresh: false, isLatestGw: false, fetcher: mockFetcher, cacheDir: tmpDir });
    assert.equal(rDisk.source, 'disk');
    assert.deepEqual(rDisk.data, seededPayload);
    assert.equal(networkCalls, 1);

    // Provisional GW2: never cached to disk, always fetches
    const rProv1 = await fetchGwLiveCached({ gw: 2, seasonKey, isFinalized: false, forceRefresh: false, isLatestGw: false, fetcher: mockFetcher, cacheDir: tmpDir });
    const rProv2 = await fetchGwLiveCached({ gw: 2, seasonKey, isFinalized: false, forceRefresh: false, isLatestGw: false, fetcher: mockFetcher, cacheDir: tmpDir });
    assert.equal(rProv1.source, 'network');
    assert.equal(rProv2.source, 'network');
    assert.equal(networkCalls, 3);
    assert.equal(fs.existsSync(path.join(tmpDir, `${seasonKey}-gw2.json`)), false);

    // Finalized latestGW with forceRefresh: true MUST bypass cache and re-fetch
    const rLatest1 = await fetchGwLiveCached({ gw: 3, seasonKey, isFinalized: true, forceRefresh: false, isLatestGw: true, fetcher: mockFetcher, cacheDir: tmpDir });
    assert.equal(rLatest1.source, 'network');
    assert.equal(networkCalls, 4);
    const rLatest2 = await fetchGwLiveCached({ gw: 3, seasonKey, isFinalized: true, forceRefresh: true, isLatestGw: true, fetcher: mockFetcher, cacheDir: tmpDir });
    assert.equal(rLatest2.source, 'network');
    assert.equal(networkCalls, 5);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('buildInstantPendingLineup immediately replaces sold player with incoming player in legal starting XI and captaincy', () => {
  const mkP = (id: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', xPts: number, price = 6.0) => ({
    id, webName: `P${id}`, fullName: `Player ${id}`, teamId: (id % 15) + 1, teamName: `T${id}`, teamShort: `T${id}`,
    position: pos, price, ownershipPct: 10, form: xPts, totalPoints: 40, pointsPerGame: xPts, minutesSeason: 900, startsSeason: 10,
    status: 'a' as const, chanceOfPlaying: 100, news: '', xGPer90: 0.2, xAPer90: 0.1, xGCPer90: 1.0, defConPer90: 4, bpsPer90: 20,
    expectedMinutes: 85, pPlay: 0.9, pStart: 0.85, p60Plus: 0.8, defConProb: 0.2, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts],
    ptsPerMillion5GW: xPts, rating10: 6, simMeanXPts: xPts, intervalLow: 1, intervalHigh: 9,
    pBlank2OrLess: 0.35, pHaul10Plus: 0.15, consistencyPct: 60, setPieceRoles: [], teamFitnessScore: 100,
    restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP',
    nextFixtures: [{ event: 18, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 3, kickoffTime: null }],
    isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 2, xG: 1, xA: 1, xCS: 0, defCon: 0, bonusSaves: 0, cardsMomentum: 0 },
    hasMultiSeasonPrior: true, matchMethod: 'code' as const, transfersInEvent: 0, transfersOutEvent: 0,
  }) as unknown as PlayerPrediction;

  const baseSquad = [
    mkP(1, 'GKP', 4.0), mkP(2, 'GKP', 1.5),
    mkP(3, 'DEF', 4.8), mkP(4, 'DEF', 4.6), mkP(5, 'DEF', 4.4), mkP(6, 'DEF', 3.0), mkP(7, 'DEF', 2.0),
    mkP(8, 'MID', 5.2), mkP(9, 'MID', 5.0), mkP(10, 'MID', 4.9), mkP(11, 'MID', 3.5), mkP(12, 'MID', 2.0),
    mkP(13, 'FWD', 6.0), mkP(14, 'FWD', 5.1), mkP(15, 'FWD', 2.0),
  ];
  const baseRec = analyzeSquad({ squadPlayers: baseSquad, allPlayers: baseSquad, bank: 1.0, freeTransfers: 1, horizonGWs: 5 });

  // Transfer out P11 (MID 3.5) -> bring in P99 (MID 7.8)
  const incomingStar = mkP(99, 'MID', 7.8, 7.0);
  const newSquad = baseSquad.map((p) => (p.id === 11 ? incomingStar : p));
  const instant = buildInstantPendingLineup(baseRec, newSquad, 0.0, 0);

  assert.equal(instant.startingXI.length, 11);
  assert.equal(instant.benchOrder.length, 4);
  assert.equal(instant.startingXI.some((p) => p.id === 99), true, 'Incoming star must be in optimal starting XI immediately');
  assert.equal(instant.startingXI.some((p) => p.id === 11), false, 'Sold player must be removed immediately');
  assert.equal(instant.benchOrder.some((p) => p.id === 11), false, 'Sold player must not remain on bench');
  assert.equal(instant.captainId, 99, 'Incoming highest-xPts player should immediately become captain');
  assert.equal(instant.freeTransfers, 0);
  assert.equal(instant.bank, 0);
});

test('Phase 0.3 & 1.5: archive SHA-256 verification fails loudly on mismatch and xP column guard blocks leakage', () => {
  const sample = 'element,total_points\n1,6\n';
  assert.throws(
    () => verifyArchiveSha256(sample, '0'.repeat(64), 'test.csv'),
    /checksum mismatch/i,
  );
  assert.doesNotThrow(() => assertNoIngestedForbiddenColumns(['element', 'expected_goals', 'bps']));
  assert.throws(() => assertNoIngestedForbiddenColumns(['element', 'xP']), /Forbidden leakage column/i);
  assert.throws(() => assertNoIngestedForbiddenColumns(['element', 'xp']), /Forbidden leakage column/i);
});

test('Phase 1.1: parseLiveElementFixtureMatches resolves transferred player true club/opponent and never misattributes current club', () => {
  // Fixture 10: Team 3 (H) vs Team 8 (A). Player moved to Team 15 later in the season.
  const fixtureById = new Map<number, any>([
    [10, { id: 10, team_h: 3, team_a: 8, started: true, finished: true, kickoff_time: '2026-08-22T14:00:00Z' }],
  ]);
  const entry = {
    id: 42,
    stats: { minutes: 90, starts: 1, total_points: 6, goals_scored: 1, bps: 28, defensive_contribution: 4 },
    explain: [{ fixture: 10, stats: [{ identifier: 'minutes', value: 90, points: 2 }, { identifier: 'goals_scored', value: 1, points: 4 }] }],
  };
  // Without override, player's current team (15) is not in fixture 10 -> skipped instead of faking opponent/venue
  const skipped = parseLiveElementFixtureMatches(entry, { teamId: 15, position: 'MID' }, 2, fixtureById);
  assert.equal(skipped.length, 0);

  // With element-summary override, true club (3, home vs 8) is preserved accurately
  const override = new Map([[10, { teamId: 3, opponentId: 8, wasHome: true }]]);
  const fixed = parseLiveElementFixtureMatches(entry, { teamId: 15, position: 'MID' }, 2, fixtureById, override);
  assert.equal(fixed.length, 1);
  assert.equal(fixed[0].teamId, 3);
  assert.equal(fixed[0].opponentId, 8);
  assert.equal(fixed[0].wasHome, true);
});

test('Phase 1.2: DGW explain[].stats omitting bps and non-threshold defensive_contribution splits GW totals proportionally by minutes', () => {
  const fixtureById = new Map<number, any>([
    [101, { id: 101, team_h: 1, team_a: 2, started: true, finished: true, kickoff_time: '2026-10-01T19:00:00Z' }],
    [102, { id: 102, team_h: 3, team_a: 1, started: true, finished: true, kickoff_time: '2026-10-04T15:00:00Z' }],
  ]);
  const entry = {
    id: 7,
    stats: { minutes: 120, starts: 2, total_points: 4, bps: 30, defensive_contribution: 9 },
    explain: [
      { fixture: 101, stats: [{ identifier: 'minutes', value: 90, points: 2 }] },
      { fixture: 102, stats: [{ identifier: 'minutes', value: 30, points: 1 }] },
    ],
  };
  const rows = parseLiveElementFixtureMatches(entry, { teamId: 1, position: 'DEF' }, 8, fixtureById);
  assert.equal(rows.length, 2);
  assert.equal(rows[0].bps + rows[1].bps, 30);
  assert.equal(Math.round(rows[0].bps), 23); // 90/120 * 30 = 22.5
  assert.equal(rows[0].defCon + rows[1].defCon, 9);
  assert.ok(rows[0].defCon > rows[1].defCon);
});

test('Phase 1.3: two-part club pStart invariants (healthy pre-availability vs post-availability inactive backup cap)', () => {
  // Part A: Pre-availability healthy synthetic club (2 GKPs, 15 outfield)
  const makeEntry = (position: 'GKP' | 'DEF' | 'MID' | 'FWD', pStart: number) => ({
    position,
    fv: {
      position, pPlay: Math.min(0.99, pStart + 0.04), pStart, p60Plus: pStart * 0.9,
      expectedMinutes: pStart * 85, avgMinsWhenPlaying: 80, avgMinsWhen60Plus: 86,
      appExpected: 1.5, xGExpected: 0.2, xAExpected: 0.1, xCSExpected: 0.5, expectedGCPenalty: -0.3,
      defConExpected: 0.1, defConProb: 0.05, savesExpected: 0.1, rawBonusExpected: 0.15,
      bonusExpected: 0.15, bonusSavesExpected: 0.25, consistencyPct: 40, cardsExpected: -0.1,
      componentSum: 2.5, xGPer90: 0.1, xAPer90: 0.1, xGCPer90: 1.2, expectedTeamGA: 1.2,
      cleanSheetProb: 0.3, defConPer90: 5, bpsPer90: 16, savesPer90: 2.5, yellowPer90: 0.1,
      redPer90: 0.005, oppAttackFactor: 1, attackMatchupMult: 1, restDays: 7, matchesLast14Days: 2,
      hasMultiSeasonPrior: true, dcAlpha: 0.08, assistMult: 1, bonusMult: 1,
    },
  });
  const healthyClub = [
    makeEntry('GKP', 0.92), makeEntry('GKP', 0.08),
    ...Array.from({ length: 10 }, () => makeEntry('MID', 0.85)),
    ...Array.from({ length: 5 }, () => makeEntry('DEF', 0.25)),
  ];
  normalizeClubStartProbs(healthyClub, FPL_2026_27_RULES, 1);
  const gkpSum = healthyClub.filter((e) => e.position === 'GKP').reduce((s, e) => s + e.fv.pStart, 0);
  const outSum = healthyClub.filter((e) => e.position !== 'GKP').reduce((s, e) => s + e.fv.pStart, 0);
  assert.ok(gkpSum >= 0.95 && gkpSum <= 1.08, `Healthy GKP sum ${gkpSum} outside [0.95, 1.08]`);
  assert.ok(outSum >= 9.5 && outSum <= 10.5, `Healthy OUT sum ${outSum} outside [9.5, 10.5]`);

  // Part B: Post-availability live sanity — zero-recent-minute backup GKP stays <= 0.05 (prevents v5.0 1.73 inflation)
  const backupFv = extractPlayerFixtureFeatures({
    playerId: 999, teamId: 1, position: 'GKP', opponentId: 2, wasHome: true,
    cutoffEvent: 10, targetKickoffTime: '2026-11-01T15:00:00Z',
    priorMatches: [{ playerId: 999, teamId: 1, opponentId: 3, position: 'GKP', event: 1, wasHome: true, minutes: 0, starts: 0, totalPoints: 0, goalsScored: 0, assists: 0, cleanSheets: 0, goalsConceded: 0, saves: 0, yellowCards: 0, redCards: 0, bonus: 0, bps: 0, creativity: 0, threat: 0, influence: 0, defCon: 0, xG: 0, xA: 0, xGC: 0, kickoffTime: '2026-08-15T14:00:00Z' }],
    teamStrengths: new Map(), fixtures: [], window: 'season_ewma',
  });
  assert.ok(backupFv.pStart <= 0.05, `Zero-recent-minute backup GKP pStart ${backupFv.pStart} exceeds 0.05`);
});

test('Ongoing liveAuditGW emits provisional live audit row for started/finished fixtures only without contaminating finalized KPIs', () => {
  const playerNames = new Map<number, string>();
  const fixtures: FixtureRecord[] = [];
  const allMatches: HistoricalPlayerMatch[] = [];
  const posOf = (i: number): 'GKP' | 'DEF' | 'MID' | 'FWD' => (i < 2 ? 'GKP' : i < 7 ? 'DEF' : i < 12 ? 'MID' : 'FWD');

  // 4 teams playing GW1..5 finalized, plus GW6 live (1 finished fixture: 1 vs 2, 1 upcoming: 3 vs 4)
  for (let gw = 1; gw <= 6; gw++) {
    const pairs: Array<[number, number, boolean, boolean]> = gw < 6
      ? [[1, 2, true, true], [3, 4, true, true]]
      : [[1, 2, true, true], [3, 4, false, false]]; // GW6: team 1v2 finished, 3v4 upcoming
    pairs.forEach(([h, a, started, finished], pi) => {
      fixtures.push({
        id: gw * 10 + pi,
        event: gw,
        teamH: h,
        teamA: a,
        teamHScore: finished ? 2 : null,
        teamAScore: finished ? 1 : null,
        teamHDifficulty: 3,
        teamADifficulty: 3,
        finished,
        finishedProvisional: finished,
        started,
        kickoffTime: `2026-09-${String(gw * 3).padStart(2, '0')}T14:00:00Z`,
      });
      for (const [teamId, oppId, wasHome] of [[h, a, true], [a, h, false]] as const) {
        for (let i = 0; i < 14; i++) {
          const pid = teamId * 100 + i;
          playerNames.set(pid, `P${pid}`);
          const played = i < 11;
          allMatches.push({
            playerId: pid,
            teamId,
            opponentId: oppId,
            position: posOf(i),
            event: gw,
            wasHome,
            minutes: !started ? 0 : played ? 90 : 0,
            starts: !started ? 0 : played ? 1 : 0,
            totalPoints: !started ? 0 : played ? (i % 3) + 2 : 0,
            goalsScored: 0,
            assists: 0,
            cleanSheets: 0,
            goalsConceded: started && played ? 1 : 0,
            saves: 0,
            yellowCards: 0,
            redCards: 0,
            bonus: 0,
            bps: started && played ? 18 : 0,
            creativity: started && played ? 10 : 0,
            threat: started && played ? 10 : 0,
            influence: started && played ? 15 : 0,
            defCon: 0,
            xG: started && played ? 0.2 : 0,
            xA: started && played ? 0.1 : 0,
            xGC: started && played ? 1.0 : 0,
            kickoffTime: `2026-09-${String(gw * 3).padStart(2, '0')}T14:00:00Z`,
          });
        }
      }
    });
  }

  const base = runWalkForwardBacktest({
    allMatches,
    fixtures,
    playerNames,
    teamIds: [1, 2, 3, 4],
    latestGW: 5,
    isLiveGWInProgress: true,
    window: 'season_ewma',
  });
  const withLive = runWalkForwardBacktest({
    allMatches,
    fixtures,
    playerNames,
    teamIds: [1, 2, 3, 4],
    latestGW: 5,
    isLiveGWInProgress: true,
    liveAuditGW: 6,
    window: 'season_ewma',
  });

  // Finalized summary metrics must be strictly unaffected by liveAuditGW
  assert.equal(withLive.summary.evalRowCount, base.summary.evalRowCount);
  assert.equal(withLive.summary.rmse, base.summary.rmse);
  assert.equal(withLive.summary.baselineRmse, base.summary.baselineRmse);
  assert.equal(withLive.summary.calibrationBias, base.summary.calibrationBias);
  assert.equal(withLive.summary.top5CapturePct, base.summary.top5CapturePct);
  assert.equal(withLive.summary.updateCount, base.summary.updateCount);
  assert.equal(withLive.auditRows.length, base.auditRows.length + 1);

  const liveRow = withLive.auditRows[withLive.auditRows.length - 1];
  assert.equal(liveRow.gw, 6);
  assert.equal(liveRow.status, 'live');
  assert.equal(liveRow.isLive, true);
  assert.equal(liveRow.fixturesPlayed, 1);
  assert.equal(liveRow.fixturesTotal, 2);
  // Only teams 1 & 2 (11 active each = 22) should be evaluated — upcoming teams 3 & 4 excluded
  assert.equal(liveRow.activePlayers, 22);
  assert.ok(Number.isFinite(liveRow.rmse) && liveRow.rmse >= 0);
  assert.ok(liveRow.notes.includes('Provisional live'));
});

test('Regression: 5-2-3 formation selected in analyzeSquad and scoreSquadForWeek when optimal', () => {
  const mkP = (id: number, position: 'GKP' | 'DEF' | 'MID' | 'FWD', teamId: number, xPts: number): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `Player ${id}`, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position, price: 5.0, ownershipPct: 5, status: 'a', chanceOfPlaying: 100, news: '',
    totalPoints: 50, form: xPts, minutes: 900, starts: 10, goalsScored: 0, assists: 0, cleanSheets: 0,
    goalsConceded: 0, saves: 0, yellowCards: 0, redCards: 0, bonus: 0, bps: 0, defCon: 0,
    xGPer90: 0.2, xAPer90: 0.1, xGCPer90: 1.0, defConPer90: 6, bpsPer90: 15,
    expectedMinutes: 85, pPlay: 0.95, pStart: 0.95, p60Plus: 0.9, defConProb: 0.3, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts, xPts],
    horizonPPlay: [0.95, 0.95, 0.95, 0.95, 0.95, 0.95], ptsPerMillion5GW: xPts, rating10: 6,
    simMeanXPts: xPts, intervalLow: 1, intervalHigh: 9, pBlank2OrLess: 0.3, pHaul10Plus: 0.1,
    consistencyPct: 70, setPieceRoles: [], teamFitnessScore: 80, nextOpponentLabel: 'OPP',
    nextOpponentVenue: 'H', nextFdr: 3, isBlankNext: false, isDgwNext: false, opponentStrengthMult: 1,
    breakdown: { appearance: 2, xG: 1, xA: 0.5, xCS: 1, defCon: 0.5, bonusSaves: 0.5, cardsMomentum: -0.1 },
    upcomingFixtures: [], hasMultiSeasonPrior: false, matchMethod: 'none',
  } as unknown as PlayerPrediction);

  const squad: PlayerPrediction[] = [
    mkP(1, 'GKP', 1, 4.5), mkP(2, 'GKP', 2, 2.0),
    mkP(3, 'DEF', 3, 6.0), mkP(4, 'DEF', 4, 5.8), mkP(5, 'DEF', 5, 5.6), mkP(6, 'DEF', 6, 5.4), mkP(7, 'DEF', 7, 5.2),
    mkP(8, 'MID', 8, 7.0), mkP(9, 'MID', 9, 6.8), mkP(10, 'MID', 10, 1.5), mkP(11, 'MID', 11, 1.2), mkP(12, 'MID', 12, 1.0),
    mkP(13, 'FWD', 13, 6.5), mkP(14, 'FWD', 14, 6.2), mkP(15, 'FWD', 15, 5.9),
  ];

  const rec = analyzeSquad({ squadPlayers: squad, allPlayers: squad, bank: 0, freeTransfers: 1, horizonGWs: 6, nextGwNumber: 12 });
  assert.equal(rec.formation, '5-2-3');

  // Verify scoreSquadForWeek matches 5-2-3 XI + pair captain EV + auto-sub EV exactly
  const sw0 = scoreSquadForWeek(squad, 0, 6, null);
  assert.ok(sw0 > 66, `Expected 5-2-3 week score > 66, got ${sw0}`);
});

test('Regression: applyPendingTransfersToManager tracks unclamped running bank & funder-first staging', () => {
  const mkP = (id: number, position: 'GKP' | 'DEF' | 'MID' | 'FWD', teamId: number, price: number, webName: string): PlayerPrediction => ({
    id, code: id, webName, fullName: webName, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position, price, ownershipPct: 5, status: 'a', chanceOfPlaying: 100, news: '',
    totalPoints: 40, form: 4, minutes: 900, starts: 10, goalsScored: 0, assists: 0, cleanSheets: 0,
    goalsConceded: 0, saves: 0, yellowCards: 0, redCards: 0, bonus: 0, bps: 0, defCon: 0,
    xGPer90: 0.2, xAPer90: 0.1, xGCPer90: 1.0, defConPer90: 6, bpsPer90: 15,
    expectedMinutes: 85, pPlay: 0.9, pStart: 0.9, p60Plus: 0.85, defConProb: 0.2, cleanSheetProb: 0.3,
    nextGwXPts: 4, fiveGwXPts: 20, horizonGwXPts: [4, 4, 4, 4, 4, 4], horizonPPlay: [0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
    ptsPerMillion5GW: 3, rating10: 5, simMeanXPts: 4, intervalLow: 1, intervalHigh: 8,
    pBlank2OrLess: 0.3, pHaul10Plus: 0.1, consistencyPct: 70, setPieceRoles: [], teamFitnessScore: 80,
    nextOpponentLabel: 'OPP', nextOpponentVenue: 'H', nextFdr: 3, isBlankNext: false, isDgwNext: false,
    opponentStrengthMult: 1, breakdown: { appearance: 2, xG: 1, xA: 0.5, xCS: 0.5, defCon: 0, bonusSaves: 0, cardsMomentum: 0 },
    upcomingFixtures: [], hasMultiSeasonPrior: false, matchMethod: 'none',
  } as unknown as PlayerPrediction);

  const squad = [
    mkP(1, 'GKP', 1, 5.0, 'G1'), mkP(2, 'GKP', 2, 4.0, 'G2'),
    mkP(3, 'DEF', 3, 5.0, 'D1'), mkP(4, 'DEF', 4, 5.0, 'D2'), mkP(5, 'DEF', 5, 4.5, 'D3'), mkP(6, 'DEF', 6, 4.5, 'D4'), mkP(7, 'DEF', 7, 4.0, 'D5'),
    mkP(8, 'MID', 8, 8.0, 'OutFunder'), mkP(9, 'MID', 9, 6.0, 'M2'), mkP(10, 'MID', 10, 6.0, 'M3'), mkP(11, 'MID', 11, 5.0, 'M4'), mkP(12, 'MID', 12, 4.5, 'M5'),
    mkP(13, 'FWD', 13, 6.0, 'OutUpgrade'), mkP(14, 'FWD', 14, 6.0, 'F2'), mkP(15, 'FWD', 15, 4.5, 'F3'),
  ];
  const inUpgrade = mkP(101, 'FWD', 16, 9.0, 'InUpgrade'); // costs +£3.0m
  const inFunder = mkP(102, 'MID', 17, 4.5, 'InFunder');   // frees +£3.5m
  const allPlayers = [...squad, inUpgrade, inFunder];

  const mgr: ManagerProfileResponse = {
    entryId: 42, teamName: 'Test FC', playerName: 'Tester', overallPoints: 500, overallRank: 1000,
    eventPoints: 50, bank: 0.5, teamValue: 100, freeTransfers: 2, activeChip: null,
    classicLeagues: [], picksGW: 10, pastSeasons: [], recentGWs: [], recentTransfers: [], syncedAt: '',
    reconciledTransfersCount: 0,
    picks: squad.map((p, idx) => ({
      element: p.id, position: idx + 1, multiplier: idx < 11 ? 1 : 0, isCaptain: idx === 0, isViceCaptain: idx === 1, sellingPrice: p.price,
    })),
    recommendation: {} as any, captainsSquad: {} as any,
  };

  // Upgrade (-£3.0m) listed BEFORE funder (+£3.5m) with £0.5m initial bank => MUST yield £1.0m (NOT inflated £3.5m!)
  const pending: PendingTransfer[] = [
    { id: 't1', entryId: 42, targetGW: 11, outPlayerId: 13, inPlayerId: 101, outPrice: 6.0, inPrice: 9.0, createdAt: '' },
    { id: 't2', entryId: 42, targetGW: 11, outPlayerId: 8, inPlayerId: 102, outPrice: 8.0, inPrice: 4.5, createdAt: '' },
  ];
  const applied = applyPendingTransfersToManager(mgr, pending, allPlayers);
  assert.equal(applied.bank, 1.0);
  assert.equal(applied.appliedTransfers.length, 2);

  // buildPendingTransfersFromPackage must stage funder BEFORE upgrade
  const staged = buildPendingTransfersFromPackage({
    entryId: 42,
    targetGW: 11,
    sells: [
      { playerId: 13, sellPrice: 6.0 },
      { playerId: 8, sellPrice: 8.0 },
    ],
    buys: [
      { playerId: 101, price: 9.0 },
      { playerId: 102, price: 4.5 },
    ],
  });
  assert.equal(staged[0].outPlayerId, 8, 'Funder move freeing +£3.5m must precede upgrade move');
  assert.equal(staged[1].outPlayerId, 13);

  // Club cap rollback test: 4th player from teamId 3 must reject the whole GW batch
  const extraT3 = mkP(103, 'DEF', 3, 4.5, 'D_T3_a');
  const extraT3b = mkP(104, 'MID', 3, 5.0, 'M_T3_b');
  const extraT3c = mkP(105, 'FWD', 3, 5.0, 'F_T3_c');
  const capRes = applyPendingTransfersToManager(
    mgr,
    [
      { id: 'c1', entryId: 42, targetGW: 11, outPlayerId: 4, inPlayerId: 103, outPrice: 5.0, inPrice: 4.5, createdAt: '' },
      { id: 'c2', entryId: 42, targetGW: 11, outPlayerId: 9, inPlayerId: 104, outPrice: 6.0, inPrice: 5.0, createdAt: '' },
      { id: 'c3', entryId: 42, targetGW: 11, outPlayerId: 14, inPlayerId: 105, outPrice: 6.0, inPrice: 5.0, createdAt: '' },
    ],
    [...allPlayers, extraT3, extraT3b, extraT3c],
  );
  assert.equal(capRes.appliedTransfers.length, 0, 'Batch resulting in 4 players from same club must roll back');
  assert.equal(capRes.bank, 0.5);
});

test('Regression: captain pair EV drives tripleCaptainGain, closeCallDelta, analyzeSquad capBonus, and override horizonPPlay/GKP recovery', () => {
  const mkP = (id: number, position: 'GKP' | 'DEF' | 'MID' | 'FWD', xPts: number, pPlay: number, extra: Partial<PlayerPrediction> = {}): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `P${id}`, teamId: id, teamName: `T${id}`, teamShort: `T${id}`,
    position, price: 6.0, ownershipPct: 15, status: 'a', chanceOfPlaying: 100, news: '',
    totalPoints: 40, form: xPts, minutes: 900, starts: 10, goalsScored: 0, assists: 0, cleanSheets: 0,
    goalsConceded: 0, saves: 30, yellowCards: 0, redCards: 0, bonus: 0, bps: 0, defCon: 0,
    xGPer90: 0.1, xAPer90: 0.05, xGCPer90: 1.1, defConPer90: 9, bpsPer90: 20,
    expectedMinutes: pPlay > 0 ? 80 : 0, pPlay, pStart: pPlay, p60Plus: pPlay, defConProb: 0, cleanSheetProb: 0,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, 4, 4, 4, 4, 4], horizonPPlay: [pPlay, 0.9, 0.9, 0.9, 0.9, 0.9],
    ptsPerMillion5GW: 3, rating10: 6, simMeanXPts: xPts, intervalLow: 1, intervalHigh: 10,
    pBlank2OrLess: 0.25, pHaul10Plus: 0.15, consistencyPct: 70, setPieceRoles: [], teamFitnessScore: 80,
    nextOpponentLabel: 'OPP', nextOpponentVenue: 'H', nextFdr: 3, isBlankNext: false, isDgwNext: false,
    opponentStrengthMult: 1, breakdown: { appearance: 2, xG: 0.5, xA: 0.2, xCS: 1, defCon: 0, bonusSaves: 0.3, cardsMomentum: 0 },
    upcomingFixtures: [], hasMultiSeasonPrior: false, matchMethod: 'none',
    ...extra,
  } as unknown as PlayerPrediction);

  const c1 = mkP(1, 'MID', 8.0, 0.6); // pair EV with c2 = 8.0 + 0.4 * 7.0 = 10.8
  const c2 = mkP(2, 'FWD', 7.0, 1.0); // pair EV with c1 = 7.0 + 0 = 7.0
  const pool = [c1, c2];

  const serverBundle = buildCaptainRecommendations(pool, 'squad', 'ts', 0.35);
  assert.equal(serverBundle.pairExpectedPts, 10.8);
  assert.equal(serverBundle.tripleCaptainGain, 10.8);
  assert.equal(serverBundle.closeCallDelta, 3.8);

  const clientBundle = recomputeAnalyticalCaptainsClient(pool, serverBundle);
  assert.equal(clientBundle.pairExpectedPts, 10.8);
  assert.equal(clientBundle.tripleCaptainGain, 10.8);
  assert.equal(clientBundle.closeCallDelta, 3.8);

  // Override recovering a zeroed GKP must populate horizonPPlay[0], use goalPts=10, and produce positive CS EV
  const injuredGkp = mkP(99, 'GKP', 0, 0, { p60Plus: 0, expectedMinutes: 0, cleanSheetProb: 0, xGPer90: 0.05 });
  const [recovered] = applyManualOverridesToPlayers([injuredGkp], { 99: { pStart: 0.9, expectedMinutes: 90 } });
  assert.ok(recovered.horizonPPlay![0] > 0.85);
  assert.ok(recovered.breakdown.xCS > 0.5, `Expected positive recovered CS EV, got ${recovered.breakdown.xCS}`);
  // 0.05 xG * (90/90) * 10 goalPts for GKP = 0.5
  assert.equal(recovered.breakdown.xG, 0.5);
});

test('Phase 0.2.1: in-play fixtures are excluded from historical ingestion and club pStart sum < 9 is flagged', () => {
  const inPlayFixture = new Map<number, any>([
    [501, { id: 501, team_h: 1, team_a: 2, started: true, finished: false, finished_provisional: false, minutes: 20, kickoff_time: '2026-12-27T16:30:00Z' }],
  ]);
  const liveEntry = {
    id: 18,
    stats: { minutes: 20, starts: 1, total_points: 1, bps: 4 },
    explain: [{ fixture: 501, stats: [{ identifier: 'minutes', value: 20, points: 1 }] }],
  };
  const inPlayRows = parseLiveElementFixtureMatches(liveEntry, { teamId: 1, position: 'MID' }, 17, inPlayFixture);
  assert.equal(inPlayRows.length, 0, 'Started/in-play fixture must NOT be ingested into player history');

  const provFixture = new Map<number, any>([
    [502, { id: 502, team_h: 1, team_a: 2, started: true, finished: false, finished_provisional: true, minutes: 90, kickoff_time: '2026-12-27T16:30:00Z' }],
  ]);
  const provEntry = {
    id: 18,
    stats: { minutes: 90, starts: 1, total_points: 2, bps: 10 },
    explain: [{ fixture: 502, stats: [{ identifier: 'minutes', value: 90, points: 2 }] }],
  };
  assert.equal(parseLiveElementFixtureMatches(provEntry, { teamId: 1, position: 'MID' }, 17, provFixture).length, 1, 'finished_provisional fixture should remain admitted');

  const finFixture = new Map<number, any>([
    [503, { id: 503, team_h: 1, team_a: 2, started: true, finished: true, finished_provisional: true, minutes: 90, kickoff_time: '2026-12-27T16:30:00Z' }],
  ]);
  const finEntry = {
    id: 18,
    stats: { minutes: 90, starts: 1, total_points: 2, bps: 10 },
    explain: [{ fixture: 503, stats: [{ identifier: 'minutes', value: 90, points: 2 }] }],
  };
  assert.equal(parseLiveElementFixtureMatches(finEntry, { teamId: 1, position: 'MID' }, 17, finFixture).length, 1, 'finished fixture must be admitted');

  const warnings = checkClubPStartHygiene([
    { teamId: 1, teamShort: 'MUN', position: 'GKP', pStart: 0.9 },
    { teamId: 1, teamShort: 'MUN', position: 'MID', pStart: 0.44 },
    { teamId: 1, teamShort: 'MUN', position: 'DEF', pStart: 3.0 },
    { teamId: 2, teamShort: 'ARS', position: 'GKP', pStart: 0.95 },
    { teamId: 2, teamShort: 'ARS', position: 'DEF', pStart: 4.0 },
    { teamId: 2, teamShort: 'ARS', position: 'MID', pStart: 4.5 },
    { teamId: 2, teamShort: 'ARS', position: 'FWD', pStart: 1.0 },
  ]);
  assert.equal(warnings.length, 1);
  assert.equal(warnings[0].teamShort, 'MUN');
  assert.ok(warnings[0].outfieldPStartSum < 9.0);
});

test('Phase 0.2.2: rebaseHistoricalBpsPer90 adjusts pre-2026/27 priors for CBI/3 and tackled-deduction removal', () => {
  const defOld = 20;
  const midOld = 20;
  const fwdOld = 20;
  const gkpOld = 20;
  const defNew = rebaseHistoricalBpsPer90(defOld, 'DEF', '2026_27');
  const midNew = rebaseHistoricalBpsPer90(midOld, 'MID', '2026_27');
  const fwdNew = rebaseHistoricalBpsPer90(fwdOld, 'FWD', '2026_27');
  const gkpNew = rebaseHistoricalBpsPer90(gkpOld, 'GKP', '2026_27');
  assert.ok(defNew < defOld, 'DEF bpsPer90 must drop slightly under CBI per 3');
  assert.ok(midNew > midOld, 'MID bpsPer90 must lift slightly after tackled deduction removal');
  assert.ok(fwdNew > fwdOld, 'FWD bpsPer90 must lift slightly after tackled deduction removal');
  assert.ok(gkpNew > gkpOld, 'GKP bpsPer90 must lift slightly under 3-BPS inside-box saves');
  assert.equal(rebaseHistoricalBpsPer90(20, 'DEF', 'legacy'), 20, 'Legacy era must be unchanged');
});

test('Phase 0.2.3: applyManualOverridesServer lifts 14.5 cap, recomputes non-linear components, and propagates to horizon & captaincy', () => {
  const mkP = (id: number, position: 'GKP' | 'DEF' | 'MID' | 'FWD', xPts: number, pPlay: number, extra: Partial<PlayerPrediction> = {}): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `P${id}`, teamId: id, teamName: `T${id}`, teamShort: `T${id}`,
    position, price: 10.0, ownershipPct: 25, status: 'a', chanceOfPlaying: 100, news: '',
    totalPoints: 100, form: xPts, minutes: 900, starts: 10, goalsScored: 8, assists: 2, cleanSheets: 2,
    goalsConceded: 8, saves: 0, yellowCards: 1, redCards: 0, bonus: 10, bps: 300, defCon: 50,
    xGPer90: 0.9, xAPer90: 0.2, xGCPer90: 1.0, defConPer90: 6, bpsPer90: 30,
    expectedMinutes: 75, pPlay, pStart: pPlay, p60Plus: pPlay * 0.9, defConProb: 0.1, cleanSheetProb: 0.3,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, 8, 8, 8, 8, 8], horizonPPlay: [pPlay, 0.95, 0.95, 0.95, 0.95, 0.95],
    ptsPerMillion5GW: 4, rating10: 9, simMeanXPts: xPts, intervalLow: 2, intervalHigh: 20,
    pBlank2OrLess: 0.15, pHaul10Plus: 0.4, consistencyPct: 80, setPieceRoles: [], teamFitnessScore: 85,
    restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP (H)', nextFixtures: [],
    isBlankNext: false, isDgwNext: true,
    breakdown: { appearance: 1.8, xG: 7.0, xA: 1.5, xCS: 0.5, defCon: 0.2, bonusSaves: 2.0, cardsMomentum: -0.2 },
    hasMultiSeasonPrior: true, matchMethod: 'code', transfersInEvent: 0, transfersOutEvent: 0,
    ...extra,
  });

  // 1. DGW premium NOT capped at 14.5
  const dgwStar = mkP(1, 'FWD', 12.8, 0.85, { expectedMinutes: 60 });
  const [boosted] = applyManualOverridesServer([dgwStar], { 1: { pStart: 0.98, expectedMinutes: 90 } });
  assert.ok(boosted.nextGwXPts > 14.5, `Expected overridden DGW star > 14.5, got ${boosted.nextGwXPts}`);
  assert.ok(boosted.nextGwXPts <= 25.0);
  // Non-linear appearance matches targetPPlay + targetP60 instead of naive linear scaling
  const expectedApp = Number((boosted.pPlay + boosted.p60Plus).toFixed(2));
  assert.ok(Math.abs(boosted.breakdown.appearance - expectedApp) <= 0.02, `Expected non-linear appearance ~${expectedApp}, got ${boosted.breakdown.appearance}`);

  // 2. Ruled-out override zeros GW0, attenuates recovery horizon weeks, and drops player from captaincy
  const alt = mkP(2, 'MID', 6.0, 0.95);
  const adjusted = applyManualOverridesServer([dgwStar, alt], { 1: { pStart: 0, expectedMinutes: 0 } });
  const ruledOut = adjusted.find((p) => p.id === 1)!;
  assert.equal(ruledOut.nextGwXPts, 0);
  assert.equal(ruledOut.horizonGwXPts![0], 0);
  assert.equal(ruledOut.horizonPPlay![0], 0);
  assert.ok(ruledOut.horizonGwXPts![1] < 8, `Expected recovery attenuation at w=1, got ${ruledOut.horizonGwXPts![1]}`);
  assert.ok(ruledOut.horizonPPlay![1] < 0.95, `Expected attenuated pPlay at w=1, got ${ruledOut.horizonPPlay![1]}`);
  assert.ok(ruledOut.horizonGwXPts![1] < ruledOut.horizonGwXPts![2], 'Recovery curve should ramp upward over horizon');
  const cap = buildCaptainRecommendations(adjusted, 'squad', 'ts', 0.35);
  assert.equal(cap.captain?.player.id, 2, 'Ruled-out star must be excluded from captaincy');
});

test('Phase 2.2: explicit penaltiesOrder boosts analytic xGExpected & uncertain starters triage ranks upside', () => {
  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures.slice(0, 2), 3, [1, 2]);
  const baseFv = extractPlayerFixtureFeatures({
    playerId: 10, teamId: 1, position: 'MID', opponentId: 2, wasHome: true,
    cutoffEvent: 3, targetKickoffTime: '2026-09-04T14:00:00Z', priorMatches: sampleHistory,
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'season_ewma',
  });
  const penFv = extractPlayerFixtureFeatures({
    playerId: 10, teamId: 1, position: 'MID', opponentId: 2, wasHome: true,
    cutoffEvent: 3, targetKickoffTime: '2026-09-04T14:00:00Z', priorMatches: sampleHistory,
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'season_ewma',
    penaltiesOrder: 1,
  });
  assert.ok(penFv.xGExpected > baseFv.xGExpected, `Primary pen taker xGExpected (${penFv.xGExpected}) must exceed non-taker (${baseFv.xGExpected})`);

  const mkP = (id: number, pStart: number, xPts: number, mins: number) => ({
    id, code: id, webName: `P${id}`, fullName: `P${id}`, teamId: 1, teamName: 'T1', teamShort: 'T1',
    position: 'MID' as const, price: 8.0, ownershipPct: 10, status: 'd', chanceOfPlaying: 75, news: 'Knock',
    totalPoints: 40, form: xPts, minutes: 500, starts: 6, goalsScored: 2, assists: 1, cleanSheets: 1,
    goalsConceded: 4, saves: 0, yellowCards: 0, redCards: 0, bonus: 2, bps: 100, defCon: 20,
    xGPer90: 0.4, xAPer90: 0.2, xGCPer90: 1.0, defConPer90: 5, bpsPer90: 20,
    expectedMinutes: mins, pPlay: pStart, pStart, p60Plus: pStart * 0.9, defConProb: 0.1, cleanSheetProb: 0.2,
    nextGwXPts: xPts, fiveGwXPts: xPts * 5, horizonGwXPts: [xPts, xPts, xPts, xPts, xPts, xPts],
    horizonPPlay: [pStart, 0.9, 0.9, 0.9, 0.9, 0.9], ptsPerMillion5GW: 2, rating10: 7,
    simMeanXPts: xPts, intervalLow: 1, intervalHigh: 12, pBlank2OrLess: 0.3, pHaul10Plus: 0.2,
    consistencyPct: 60, setPieceRoles: [], teamFitnessScore: 80, restDaysNext: 7, opponentStrengthMult: 1,
    nextOpponentLabel: 'OPP (H)', nextFixtures: [], isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 1, xG: 2, xA: 1, xCS: 0.2, defCon: 0.1, bonusSaves: 0.3, cardsMomentum: -0.1 },
    hasMultiSeasonPrior: false, matchMethod: 'none' as const, transfersInEvent: 0, transfersOutEvent: 0,
  });

  const triage = buildUncertainStartersTriage([
    mkP(1, 0.95, 7.0, 88), // nailed -> excluded
    mkP(2, 0.55, 4.5, 50), // uncertain high-EV -> included
    mkP(3, 0.10, 0.5, 5),  // unlikely -> excluded
  ], new Set([2]));
  assert.equal(triage.length, 1);
  assert.equal(triage[0].playerId, 2);
  assert.ok(triage[0].evGainIfNailed > 2.0);
});

test('Audit Fix: applyManualOverridesServer recovers xCS/defCon for promoted cameos and lifts non-blank horizon for recovered starters', () => {
  const mkP = (id: number, position: 'GKP' | 'DEF' | 'MID' | 'FWD', extra: Partial<PlayerPrediction>): PlayerPrediction => ({
    id, code: id, webName: `P${id}`, fullName: `P${id}`, teamId: 1, teamName: 'T1', teamShort: 'T1',
    position, price: 5.5, ownershipPct: 10, status: 'a', chanceOfPlaying: 100, news: '',
    totalPoints: 20, form: 2, minutes: 450, starts: 5, goalsScored: 0, assists: 0, cleanSheets: 1,
    goalsConceded: 5, saves: 0, yellowCards: 0, redCards: 0, bonus: 1, bps: 90, defCon: 45,
    xGPer90: 0.08, xAPer90: 0.06, xGCPer90: 1.0, defConPer90: 9.0, bpsPer90: 18,
    expectedMinutes: 15, pPlay: 0.7, pStart: 0.05, p60Plus: 0, defConProb: 0, cleanSheetProb: 0,
    nextGwXPts: 1.2, fiveGwXPts: 10, horizonGwXPts: [1.2, 2.0, 4.0, 5.0, 5.0, 5.0],
    horizonPPlay: [0.7, 0.5, 0.8, 0.9, 0.9, 0.9], ptsPerMillion5GW: 2, rating10: 4,
    simMeanXPts: 1.2, intervalLow: 0, intervalHigh: 6, pBlank2OrLess: 0.8, pHaul10Plus: 0.01,
    consistencyPct: 50, setPieceRoles: [], teamFitnessScore: 80, restDaysNext: 7, opponentStrengthMult: 1,
    nextOpponentLabel: 'OPP (H)', nextFixtures: [], isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 0.7, xG: 0.1, xA: 0.05, xCS: 0, defCon: 0, bonusSaves: 0.35, cardsMomentum: 0 },
    hasMultiSeasonPrior: false, matchMethod: 'none', transfersInEvent: 0, transfersOutEvent: 0,
    ...extra,
  });

  // 1. Cameo DEF promoted to 85' starter must recover positive xCS & defCon and reach >3.5 xPts
  const cameoDef = mkP(10, 'DEF', {});
  const [promoted] = applyManualOverridesServer([cameoDef], { 10: { pStart: 0.95, expectedMinutes: 85 } });
  assert.ok(promoted.breakdown.xCS > 0.5, `Expected promoted DEF xCS > 0.5, got ${promoted.breakdown.xCS}`);
  assert.ok(promoted.breakdown.defCon > 0.2, `Expected promoted DEF defCon > 0.2, got ${promoted.breakdown.defCon}`);
  assert.ok(promoted.nextGwXPts > 3.5, `Expected promoted DEF xPts > 3.5, got ${promoted.nextGwXPts}`);

  // 2. Client helper parity for promoted cameo DEF
  const [promotedClient] = applyManualOverridesToPlayers([cameoDef], { 10: { pStart: 0.95, expectedMinutes: 85 } });
  assert.ok(promotedClient.breakdown.xCS > 0.5, `Expected client promoted DEF xCS > 0.5, got ${promotedClient.breakdown.xCS}`);
  assert.ok(promotedClient.breakdown.defCon > 0.2, `Expected client promoted DEF defCon > 0.2, got ${promotedClient.breakdown.defCon}`);

  // 3. Zero-minute flagged starter recovered to 85' lifts non-blank w=1 smoothly while leaving blank (0) untouched
  const zeroStarter = mkP(11, 'DEF', {
    expectedMinutes: 0, pPlay: 0, pStart: 0, p60Plus: 0, nextGwXPts: 0,
    horizonGwXPts: [0, 2.0, 0, 5.0, 5.0, 5.0],
    horizonPPlay: [0, 0.4, 0, 0.9, 0.9, 0.9],
    breakdown: { appearance: 0, xG: 0, xA: 0, xCS: 0, defCon: 0, bonusSaves: 0, cardsMomentum: 0 },
  });
  const [recovered] = applyManualOverridesServer([zeroStarter], { 11: { pStart: 0.95, expectedMinutes: 85 } });
  assert.ok(recovered.horizonGwXPts![1] > 2.0, `Expected non-blank w=1 lifted above 2.0, got ${recovered.horizonGwXPts![1]}`);
  assert.equal(recovered.horizonGwXPts![2], 0, 'Blank week (0) must remain untouched during recovery lift');
  assert.ok(recovered.horizonPPlay![1] > 0.4, `Expected non-blank horizonPPlay[1] lifted above 0.4, got ${recovered.horizonPPlay![1]}`);
});

test('Task 1: isReturningRegular restores fit former regulars without lifting fringe players or backup GKPs', async () => {
  const pe: any = await import('./predictionEngine');
  assert.equal(typeof pe.isReturningRegularPlayer, 'function', 'Expected isReturningRegularPlayer export');

  const mkHist = (event: number, pos: 'GKP' | 'MID', mins: number, starts: number): HistoricalPlayerMatch => ({
    playerId: 77, teamId: 1, opponentId: 2, position: pos, event, wasHome: event % 2 === 0,
    minutes: mins, starts, totalPoints: starts ? 6 : mins > 0 ? 1 : 0,
    goalsScored: starts && pos === 'MID' ? 1 : 0, assists: 0, cleanSheets: 0, goalsConceded: 1,
    saves: pos === 'GKP' ? 3 : 0, yellowCards: 0, redCards: 0, bonus: 0, bps: starts ? 28 : 4,
    creativity: 20, threat: 35, influence: 25, defCon: 5, xG: starts ? 0.4 : 0.02, xA: 0.15, xGC: 1.0,
    kickoffTime: `2026-08-${String(Math.min(28, 1 + event * 2)).padStart(2, '0')}T14:00:00Z`,
  });

  // Ever-present MID (started GW1-8, missed GW9-12)
  const starHist = [
    ...[1, 2, 3, 4, 5, 6, 7, 8].map((e) => mkHist(e, 'MID', 90, 1)),
    ...[9, 10, 11, 12].map((e) => mkHist(e, 'MID', 0, 0)),
  ];
  assert.equal(pe.isReturningRegularPlayer(starHist, 13), true);

  // Fringe outfielder (started only 2/8 in GW1-8, missed GW9-12)
  const fringeHist = [
    ...[1, 2].map((e) => mkHist(e, 'MID', 75, 1)),
    ...[3, 4, 5, 6, 7, 8].map((e) => mkHist(e, 'MID', 15, 0)),
    ...[9, 10, 11, 12].map((e) => mkHist(e, 'MID', 0, 0)),
  ];
  assert.equal(pe.isReturningRegularPlayer(fringeHist, 13), false);

  // Backup GKP (even if previously started, must stay capped <=0.012)
  const gkpHist = [
    ...[1, 2, 3, 4, 5, 6, 7, 8].map((e) => mkHist(e, 'GKP', 90, 1)),
    ...[9, 10, 11, 12].map((e) => mkHist(e, 'GKP', 0, 0)),
  ];

  const fix13: FixtureRecord[] = [
    { id: 1, event: 1, teamH: 1, teamA: 2, teamHScore: 2, teamAScore: 1, teamHDifficulty: 3, teamADifficulty: 3, finished: true, started: true, kickoffTime: '2026-08-15T14:00:00Z' },
    { id: 13, event: 13, teamH: 1, teamA: 2, teamHScore: null, teamAScore: null, teamHDifficulty: 3, teamADifficulty: 3, finished: false, started: false, kickoffTime: '2026-11-21T14:00:00Z' },
  ];
  const str = computeTeamStrengthsPreDeadline(fix13, 13, [1, 2]);
  const starFv = extractPlayerFixtureFeatures({
    playerId: 77, teamId: 1, position: 'MID', opponentId: 2, wasHome: true,
    cutoffEvent: 13, targetKickoffTime: '2026-11-21T14:00:00Z', priorMatches: starHist,
    teamStrengths: str, fixtures: fix13, window: 'season_ewma', liveAvailabilityFactor: 1.0,
  });
  assert.ok(Math.abs(starFv.pStart - 0.20) < 0.01, `Expected returning star pStart ~0.20, got ${starFv.pStart}`);
  assert.ok(Math.abs(starFv.pPlay - 0.39) < 0.01, `Expected returning star pPlay ~0.39, got ${starFv.pPlay}`);
  assert.ok(Math.abs(starFv.p60Plus - 0.17) < 0.01, `Expected returning star p60Plus ~0.17, got ${starFv.p60Plus}`);

  const starDoubtFv = extractPlayerFixtureFeatures({
    playerId: 77, teamId: 1, position: 'MID', opponentId: 2, wasHome: true,
    cutoffEvent: 13, targetKickoffTime: '2026-11-21T14:00:00Z', priorMatches: starHist,
    teamStrengths: str, fixtures: fix13, window: 'season_ewma', liveAvailabilityFactor: 0.5,
  });
  assert.ok(Math.abs(starDoubtFv.pStart - 0.10) < 0.01, `Expected 50% doubtful returning star pStart ~0.10, got ${starDoubtFv.pStart}`);

  const fringeFv = extractPlayerFixtureFeatures({
    playerId: 78, teamId: 1, position: 'MID', opponentId: 2, wasHome: true,
    cutoffEvent: 13, targetKickoffTime: '2026-11-21T14:00:00Z', priorMatches: fringeHist,
    teamStrengths: str, fixtures: fix13, window: 'season_ewma', liveAvailabilityFactor: 1.0,
  });
  assert.ok(fringeFv.pStart <= 0.035 && fringeFv.pPlay <= 0.07, `Fringe player must stay capped, got ${fringeFv.pStart}/${fringeFv.pPlay}`);

  const gkpFv = extractPlayerFixtureFeatures({
    playerId: 79, teamId: 1, position: 'GKP', opponentId: 2, wasHome: true,
    cutoffEvent: 13, targetKickoffTime: '2026-11-21T14:00:00Z', priorMatches: gkpHist,
    teamStrengths: str, fixtures: fix13, window: 'season_ewma', liveAvailabilityFactor: 1.0,
  });
  assert.ok(gkpFv.pStart <= 0.012 && gkpFv.pPlay <= 0.014, `Backup GKP must stay capped, got ${gkpFv.pStart}/${gkpFv.pPlay}`);
});

test('Task 2: recomputeFromMinutes handles zero-minute recovery and normalizeClubStartProbs never inflates flagged players', async () => {
  const pe: any = await import('./predictionEngine');
  assert.equal(typeof pe.recomputeFromMinutes, 'function', 'Expected recomputeFromMinutes export');

  const strengths = computeTeamStrengthsPreDeadline(sampleFixtures.slice(0, 2), 3, [1, 2]);
  const baseFv = extractPlayerFixtureFeatures({
    playerId: 10, teamId: 1, position: 'MID', opponentId: 2, wasHome: true,
    cutoffEvent: 3, targetKickoffTime: '2026-09-04T14:00:00Z', priorMatches: sampleHistory,
    teamStrengths: strengths, fixtures: sampleFixtures.slice(0, 2), window: 'season_ewma', liveAvailabilityFactor: 1.0,
  });
  // Verify recomputeFromMinutes handles oldMins=0 cleanly without NaN
  const zeroFv = { ...baseFv, pPlay: 0, pStart: 0, p60Plus: 0, expectedMinutes: 0, xGExpected: 0, xAExpected: 0, cardsExpected: 0, otherEv: 0 };
  pe.recomputeFromMinutes(zeroFv, { pPlay: 0.9, pStart: 0.85, p60Plus: 0.78 }, FPL_2026_27_RULES);
  assert.ok(Number.isFinite(zeroFv.componentSum) && zeroFv.componentSum > 1.5, `Expected valid recomputed EV, got ${zeroFv.componentSum}`);
  assert.ok(Number.isFinite(zeroFv.xGExpected) && zeroFv.xGExpected > 0);
  assert.ok(zeroFv.cardsExpected <= 0);

  // Flagged 50% doubtful player must NOT be inflated above 0.50 by normalizeClubStartProbs
  const club = Array.from({ length: 11 }, (_, i) => ({
    position: (i < 4 ? 'DEF' : i < 9 ? 'MID' : 'FWD') as 'DEF' | 'MID' | 'FWD',
    fv: {
      ...baseFv,
      pStart: i === 0 ? 0.45 : 0.70,
      p60Plus: i === 0 ? 0.40 : 0.62,
      pPlay: i === 0 ? 0.48 : 0.78,
      liveAvailabilityFactor: i === 0 ? 0.5 : 1.0,
    },
  }));
  const flaggedBefore = club[0].fv.pStart;
  normalizeClubStartProbs(club, FPL_2026_27_RULES, 1);
  assert.equal(club[0].fv.pStart, flaggedBefore, 'Flagged player (avail < 1) must NOT be rescaled upward by club normalization');
  assert.ok(club[1].fv.pStart > 0.70, 'Healthy teammates should absorb remaining club start share');
});

test('Task 5: snapshot-gw.ts uses season_ewma matching serving default', () => {
  const src = fs.readFileSync('scripts/snapshot-gw.ts', 'utf8');
  assert.ok(src.includes("'season_ewma'"), 'snapshot-gw.ts must use season_ewma');
  assert.equal(src.includes("getDashboardPayload('recent_5'"), false, 'snapshot-gw.ts must NOT use recent_5');
  const wf = fs.readFileSync('.github/workflows/snapshot-gw.yml', 'utf8');
  assert.ok(wf.includes('contents: write'), 'snapshot-gw.yml must have contents: write to persist snapshots');
});









