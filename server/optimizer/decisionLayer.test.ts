import test from 'node:test';
import assert from 'node:assert/strict';
import { buildDecisionLayer, isFunderOnlyPackage } from './decisionLayer';
import { solveFplMilp } from './milpSolver';
import { enhanceRecommendationWithMilp } from './index';
import { analyzeSquad } from '../predictionEngine';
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
});
