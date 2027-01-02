import test from 'node:test';
import assert from 'node:assert/strict';
import { buildDecisionLayer, isFunderOnlyPackage, rankDecisionCandidates } from './decisionLayer';
import { solveFplMilp, type MilpSolutionCandidate } from './milpSolver';
import { buildMilpCacheKey } from './worker';
import { enhanceRecommendationWithMilp } from './index';
import { analyzeSquad } from '../predictionEngine';
import { scoreSquadForWeek } from '../transferSolver';
import type { PlayerPrediction, Position } from '../../src/types/fpl';

function mk(id: number, pos: Position, teamId: number, price: number, xPts: number, webName?: string): PlayerPrediction {
  const h = [xPts, xPts, xPts, xPts, xPts, xPts];
  const pPlay = xPts > 0 ? 0.95 : 0;
  return {
    id,
    webName: webName ?? `P${id}`,
    fullName: webName ?? `Player ${id}`,
    teamId,
    teamName: `T${teamId}`,
    teamShort: `T${teamId}`,
    position: pos,
    price,
    ownershipPct: 10,
    form: xPts,
    totalPoints: Math.round(xPts * 10),
    pointsPerGame: xPts,
    minutesSeason: pPlay > 0 ? 900 : 0,
    startsSeason: pPlay > 0 ? 10 : 0,
    status: pPlay > 0 ? 'a' : 'd',
    chanceOfPlaying: pPlay > 0 ? 100 : 0,
    news: '',
    xGPer90: 0,
    xAPer90: 0,
    xGCPer90: 0,
    defConPer90: 0,
    bpsPer90: 0,
    expectedMinutes: pPlay > 0 ? 85 : 0,
    pPlay,
    pStart: pPlay,
    p60Plus: pPlay,
    defConProb: 0,
    cleanSheetProb: 0,
    nextGwXPts: xPts,
    fiveGwXPts: xPts * 5,
    horizonGwXPts: h,
    horizonPPlay: h.map((v) => (v > 0 ? pPlay : 0)),
    ptsPerMillion5GW: price > 0 ? (xPts * 5) / price : 0,
    rating10: 5,
    simMeanXPts: xPts,
    intervalLow: 0,
    intervalHigh: 10,
    pBlank2OrLess: 0.2,
    pHaul10Plus: 0.1,
    consistencyPct: 70,
    setPieceRoles: [],
    teamFitnessScore: 100,
    restDaysNext: 7,
    opponentStrengthMult: 1,
    nextOpponentLabel: 'OPP',
    nextFixtures: [{ event: 10, opponentId: 99, opponentShort: 'OPP', isHome: true, fdr: 3, kickoffTime: null }],
    isBlankNext: false,
    isDgwNext: false,
    breakdown: { appearance: 0, xG: 0, xA: 0, xCS: 0, defCon: 0, bonusSaves: 0, cardsMomentum: 0 },
    hasMultiSeasonPrior: false,
    matchMethod: 'none',
    transfersInEvent: 0,
    transfersOutEvent: 0,
  } as unknown as PlayerPrediction;
}

function baseSquad(): PlayerPrediction[] {
  return [
    mk(1, 'GKP', 1, 5.0, 4.0),
    mk(2, 'GKP', 2, 4.0, 0.0),
    mk(3, 'DEF', 3, 5.5, 4.5),
    mk(4, 'DEF', 4, 5.0, 4.0),
    mk(5, 'DEF', 5, 4.5, 3.5),
    mk(6, 'DEF', 6, 6.5, 2.2, 'OverpricedDef'),
    mk(7, 'DEF', 7, 4.5, 2.0),
    mk(8, 'MID', 8, 9.0, 6.0),
    mk(9, 'MID', 9, 8.0, 5.5),
    mk(10, 'MID', 10, 7.0, 5.0),
    mk(11, 'MID', 11, 8.5, 2.2, 'OverpricedMid'),
    mk(12, 'MID', 12, 4.5, 2.0),
    mk(13, 'FWD', 13, 6.5, 3.0, 'WeakFwd'),
    mk(14, 'FWD', 14, 6.0, 4.0),
    mk(15, 'FWD', 15, 4.5, 2.0),
  ];
}

test('Phase 3 Decision Layer: tags funders vs upgrades, never recommends funder alone, reports winRate & price risk', async () => {
  const squad = baseSquad();
  const fodderMid = mk(101, 'MID', 16, 4.5, 0.0, 'ZeroFodderMid');
  const fodderDef = mk(102, 'DEF', 17, 4.0, 0.0, 'ZeroFodderDef');
  const megaFwd = mk(103, 'FWD', 18, 13.0, 9.0, 'MegaFwd');
  const pool = [...squad, fodderMid, fodderDef, megaFwd];

  const milpResult = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 0,
    freeTransfers: 3,
    horizonGWs: 6,
    maxAlternatives: 6,
    timeLimitSec: 10,
  });

  const decision = buildDecisionLayer({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 0,
    freeTransfers: 3,
    nextGwNumber: 10,
    milpResult,
    monteCarloDraws: 500,
    hitMargin: 2.0,
  });

  const rec = decision.recommendedPackage;
  assert.equal(isFunderOnlyPackage(rec), false, 'Must never recommend a funder-only package');
  assert.equal(rec.buys.length, 3, `Expected 3-move funding package, got ${rec.buys.length}`);
  assert.ok(rec.moveRoles.some((m) => m.role === 'funder'), 'Expected funder role tags on downgrade moves');
  assert.ok(rec.moveRoles.some((m) => m.role === 'upgrade'), 'Expected upgrade role tag on MegaFwd move');
  assert.ok(rec.winRate > 0.85, `Expected high MC winRate vs Roll for huge upgrade, got ${rec.winRate}`);
  assert.equal(rec.bankAfter, 0, 'Exact bank after 3-move package should be £0.0m');
  assert.ok(rec.priceRiskWarnings.length >= 1, 'Expected ±£0.1m price risk warning when £0.0m ITB');
  assert.ok(rec.explanation.includes('GW10'), 'Explanation must cite GW number');
});

test('Phase 3 Decision Layer: hit discipline blocks hits that do not clear best no-hit by >= +2.0 net xPts', async () => {
  const squad = baseSquad();
  // Create a mild upgrade worth only +1.2 net over 6 GWs after -4 hit (gross ~ +5.2 => ~+1.1/GW)
  const mildMid = mk(201, 'MID', 16, 8.5, 3.2, 'MildMid');
  const pool = [...squad, mildMid];

  const milpResult = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 0,
    freeTransfers: 0, // force a -4 hit for any move
    horizonGWs: 6,
    maxAlternatives: 4,
    timeLimitSec: 5,
  });

  const decision = buildDecisionLayer({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 0,
    freeTransfers: 0,
    nextGwNumber: 10,
    milpResult,
    hitMargin: 2.0,
    monteCarloDraws: 200,
  });

  // With +0.0 Roll and hit net below +2.0, recommendation MUST be Roll
  if (decision.bestHitPackage && decision.bestHitPackage.gainVsRoll < 2.0) {
    assert.equal(decision.recommendedPackage.buys.length, 0, 'Hit package below +2.0 margin must not be recommended');
  }
});

test('Phase 4 End-to-End: enhanceRecommendationWithMilp upgrades analyzeSquad with TransferPackages and banked cash preference', async () => {
  const squad = baseSquad();
  const costlyEq = mk(301, 'MID', 16, 8.5, 6.0, 'CostlyEq');
  const cheaperEq = mk(302, 'MID', 17, 7.0, 6.0, 'CheaperEq');
  const pool = [...squad, costlyEq, cheaperEq];

  const baseRec = analyzeSquad({
    squadPlayers: squad,
    allPlayers: pool,
    bank: 0,
    freeTransfers: 1,
    horizonGWs: 6,
  });

  const enhanced = await enhanceRecommendationWithMilp(baseRec, {
    squadPlayers: squad,
    allPlayers: pool,
    bank: 0,
    freeTransfers: 1,
    nextGwNumber: 10,
    horizonGWs: 6,
    useWorker: false,
    timeLimitSec: 5,
  });

  assert.equal(enhanced.solverEngine, 'milp');
  assert.ok(enhanced.transferPackages && enhanced.transferPackages.length >= 1);
  assert.equal(enhanced.horizonGWs, 6);
  const best = enhanced.transferPackages![0];
  assert.ok(best.buys.some((b) => b.playerId === cheaperEq.id), `Expected CheaperEq to be preferred via bank value, got ${best.label}`);
  assert.equal(enhanced.recommendRoll, best.buys.length === 0, 'recommendRoll must match recommendedPackage');
});

test('Regression: buildMilpCacheKey distinguishes scenarioKey with identical dataTimestamp', () => {
  const baseKey = buildMilpCacheKey({
    squadIds: [1, 2, 3],
    bankTenths: 10,
    freeTransfers: 1,
    horizonGWs: 6,
    discount: 0.9,
    bankValuePerMillion: 0.1,
    dataTimestamp: '2026-12-30T12:00:00Z',
  });
  const scA = buildMilpCacheKey({
    squadIds: [1, 2, 3],
    bankTenths: 10,
    freeTransfers: 1,
    horizonGWs: 6,
    discount: 0.9,
    bankValuePerMillion: 0.1,
    dataTimestamp: '2026-12-30T12:00:00Z',
    scenarioKey: 'whatif-team1-gw10-double',
  });
  const scB = buildMilpCacheKey({
    squadIds: [1, 2, 3],
    bankTenths: 10,
    freeTransfers: 1,
    horizonGWs: 6,
    discount: 0.9,
    bankValuePerMillion: 0.1,
    dataTimestamp: '2026-12-30T12:00:00Z',
    scenarioKey: 'override-p5-fit',
  });
  assert.notEqual(baseKey, scA);
  assert.notEqual(scA, scB);
});

test('Regression: Decision Layer separates Roll-GW0+GW1 moves from true Hold and gates GW1 hits by hitMargin', () => {
  const squad = baseSquad();
  const upA = mk(401, 'MID', 16, 8.5, 4.0, 'UpA'); // +1.8 over OverpricedMid(11)
  const upB = mk(402, 'DEF', 17, 6.5, 3.0, 'UpB'); // +0.8 over OverpricedDef(6)
  const allPlayers = [...squad, upA, upB];

  // Candidate 1: Rolls GW0, then makes 1 free move in GW1 (0 hits)
  const rollGw0FreeGw1: MilpSolutionCandidate = {
    weekPlans: Array.from({ length: 6 }, (_, w) => ({
      weekIdx: w,
      buys: w === 1 ? [upA.id] : [],
      sells: w === 1 ? [11] : [],
      squadIds: squad.map((p) => (w >= 1 && p.id === 11 ? upA.id : p.id)),
      lineupIds: [],
      captainId: 0,
      bankAfterTenths: 0,
      ftBefore: w === 0 ? 0 : 1,
      hits: 0,
      transfers: w === 1 ? 1 : 0,
    })),
    week0Key: 'B:|S:',
    week0Buys: [],
    week0Sells: [],
    milpObjective: 100,
    solverGap: 0,
    status: 'optimal',
    solveMs: 1,
  };

  // Candidate 2: Rolls GW0, then takes 2 moves in GW1 (1 hit since ftBefore=1)
  const rollGw0HitGw1: MilpSolutionCandidate = {
    weekPlans: Array.from({ length: 6 }, (_, w) => ({
      weekIdx: w,
      buys: w === 1 ? [upA.id, upB.id] : [],
      sells: w === 1 ? [11, 6] : [],
      squadIds: squad.map((p) => (w >= 1 ? (p.id === 11 ? upA.id : p.id === 6 ? upB.id : p.id) : p.id)),
      lineupIds: [],
      captainId: 0,
      bankAfterTenths: 0,
      ftBefore: w === 0 ? 0 : 1,
      hits: w === 1 ? 1 : 0,
      transfers: w === 1 ? 2 : 0,
    })),
    week0Key: 'B:|S:',
    week0Buys: [],
    week0Sells: [],
    milpObjective: 101,
    solverGap: 0,
    status: 'optimal',
    solveMs: 1,
  };

  const out = buildDecisionLayer({
    squadPlayers: squad,
    allPlayers,
    bankTenths: 0,
    freeTransfers: 0,
    nextGwNumber: 10,
    hitMargin: 2.0,
    monteCarloDraws: 200,
    milpResult: {
      candidates: [rollGw0FreeGw1, rollGw0HitGw1],
      bestStatus: 'optimal',
      bestGap: 0,
      totalSolveMs: 2,
      poolSize: allPlayers.length,
      horizonGWs: 6,
      discount: 0.9,
      bankValuePerMillion: 0.1,
    },
  });

  // True all-weeks Hold MUST exist separately from Roll-GW0+GW1 plans (no signature collision!)
  assert.equal(out.rollPackage.provisionalWeeks?.length ?? 0, 0);
  assert.equal(out.rollPackage.winRate, 0.5);
  assert.equal(out.rollPackage.gainVsRoll, 0);

  const gw1FreePkg = out.packages.find(
    (p) => p.buys.length === 0 && (p.provisionalWeeks?.length ?? 0) === 1 && p.provisionalWeeks?.[0].hits === 0,
  );
  assert.ok(gw1FreePkg, 'Roll GW0 + GW1 free move plan must be retained alongside true Hold');
  assert.ok(gw1FreePkg!.explanation.includes('GW11'), `Explanation should cite GW11 planned moves: ${gw1FreePkg!.explanation}`);

  // If GW1 hit does not clear free plan by >= +2.0, it must be classified in bestHitPackage and NOT recommended
  assert.ok(out.bestHitPackage && out.bestHitPackage.provisionalWeeks?.[0]?.hits === 1);
  if (out.bestHitPackage!.gainVsRoll < out.bestFreePackage!.gainVsRoll + 2.0) {
    assert.notEqual(out.recommendedPackage, out.bestHitPackage);
  }
});

test('Regression: scoreSquadForWeek handles incomplete squads without -Infinity bestScore', () => {
  const mini = [mk(1, 'GKP', 1, 5.0, 4.0), mk(2, 'DEF', 2, 5.0, 4.5)];
  const sc = scoreSquadForWeek(mini, 0, 5, null);
  assert.ok(Number.isFinite(sc) && sc > 0, `Expected positive finite score, got ${sc}`);
});

test('Phase 2 Finding #4: rankDecisionCandidates is strictly transitive across all 6 permutations of A/B/C cycle', () => {
  // Non-transitive under old ±1.0 tie-break comparator:
  //   A(5.0, win 0.50) vs B(4.3, win 0.65): within 1.0 -> B beats A
  //   B(4.3, win 0.65) vs C(3.6, win 0.80): within 1.0 -> C beats B
  //   C(3.6, win 0.80) vs A(5.0, win 0.50): diff 1.4 > 1.0 -> A beats C!
  const mkEv = (sig: string, gainVsRoll: number, winRate: number, bankAfter = 0.5, stdDev = 2.0) => ({
    pkg: {
      gw: 10, sells: [], buys: [{ playerId: Number(sig.charCodeAt(0)), price: 5.0 }],
      bankBefore: 0.5, bankAfter, freeUsed: 1, hits: 0, gainVsRollByGw: [gainVsRoll],
      gainVsRoll, winRate, solverGap: 0, moveRoles: [], horizonGWs: 6,
      solverStatus: 'optimal' as const, priceRiskWarnings: [], explanation: '', label: sig,
    },
    stdDev,
  });
  const A = mkEv('A', 5.0, 0.5);
  const B = mkEv('B', 4.3, 0.65);
  const C = mkEv('C', 3.6, 0.8);
  const perms = [
    [A, B, C], [A, C, B],
    [B, A, C], [B, C, A],
    [C, A, B], [C, B, A],
  ];
  const winners = new Set<string>();
  const orders = new Set<string>();
  for (const p of perms) {
    const ranked = rankDecisionCandidates(p);
    winners.add(ranked[0].pkg.label);
    orders.add(ranked.map((x) => x.pkg.label).join(','));
  }
  assert.equal(winners.size, 1, `Winner must be identical across all permutations, got ${[...winners].join(',')}`);
  assert.equal(orders.size, 1, `Full ranking order must be identical across all permutations, got ${[...orders].join(' | ')}`);
});
