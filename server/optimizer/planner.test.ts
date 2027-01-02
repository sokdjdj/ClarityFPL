import test from 'node:test';
import assert from 'node:assert/strict';
import type { PlayerPrediction, Position, SquadRecommendation } from '../../src/types/fpl';
import { validateSquadLegality } from '../transferSolver';
import { getHighsInstance } from './milpSolver';
import {
  CANONICAL_PLANNER_DEFAULTS,
  enhanceRecommendationWithMilp,
  planGameweekDecision,
} from './index';
import { buildDiverseStartingSquads } from '../../scripts/replay-manager';

function mkPlayer(
  id: number,
  position: Position,
  teamId: number,
  price: number,
  horizonGwXPts: number[],
  pPlay = 0.92,
): PlayerPrediction {
  const next = horizonGwXPts[0] ?? 0;
  const five = horizonGwXPts.slice(0, 5).reduce((s, v) => s + v, 0);
  return {
    id,
    webName: `P${id}`,
    fullName: `Player ${id}`,
    teamId,
    teamName: `T${teamId}`,
    teamShort: `T${teamId}`,
    position,
    price,
    ownershipPct: 10,
    form: next,
    totalPoints: 50,
    pointsPerGame: next,
    minutesSeason: 900,
    startsSeason: 10,
    status: pPlay > 0.1 ? 'a' : 'i',
    chanceOfPlaying: pPlay >= 0.75 ? 100 : pPlay >= 0.4 ? 50 : 0,
    news: '',
    xGPer90: 0.3,
    xAPer90: 0.2,
    xGCPer90: 1.0,
    defConPer90: 5,
    bpsPer90: 20,
    expectedMinutes: Math.round(pPlay * 88),
    pPlay,
    pStart: pPlay * 0.95,
    p60Plus: pPlay * 0.9,
    defConProb: 0.1,
    cleanSheetProb: 0.3,
    nextGwXPts: next,
    fiveGwXPts: five,
    horizonGwXPts,
    horizonPPlay: horizonGwXPts.map(() => pPlay),
    ptsPerMillion5GW: price > 0 ? five / price : 0,
    rating10: 6,
    simMeanXPts: next,
    intervalLow: 0,
    intervalHigh: next + 5,
    pBlank2OrLess: 0.3,
    pHaul10Plus: 0.1,
    consistencyPct: 60,
    setPieceRoles: [],
    teamFitnessScore: 100,
    restDaysNext: 7,
    opponentStrengthMult: 1,
    nextOpponentLabel: 'OPP',
    nextFixtures: [],
    isBlankNext: false,
    isDgwNext: false,
    breakdown: {
      appearance: 2,
      xG: 1,
      xA: 0.5,
      xCS: 0.5,
      defCon: 0.1,
      bonusSaves: 0.4,
      cardsMomentum: -0.1,
    },
    hasMultiSeasonPrior: true,
    matchMethod: 'code',
    transfersInEvent: 0,
    transfersOutEvent: 0,
  } as unknown as PlayerPrediction;
}

function buildSyntheticPool() {
  const squad = [
    mkPlayer(1, 'GKP', 1, 5.0, [4.0, 4.0, 4.0, 4.0, 4.0, 4.0]),
    mkPlayer(2, 'GKP', 2, 4.0, [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
    mkPlayer(3, 'DEF', 3, 5.5, [4.5, 4.5, 4.5, 4.5, 4.5, 4.5]),
    mkPlayer(4, 'DEF', 4, 5.0, [4.2, 4.2, 4.2, 4.2, 4.2, 4.2]),
    mkPlayer(5, 'DEF', 5, 4.5, [3.6, 3.6, 3.6, 3.6, 3.6, 3.6]),
    mkPlayer(6, 'DEF', 6, 4.5, [3.2, 3.2, 3.2, 3.2, 3.2, 3.2]),
    mkPlayer(7, 'DEF', 7, 4.0, [2.1, 2.1, 2.1, 2.1, 2.1, 2.1]),
    mkPlayer(8, 'MID', 8, 9.5, [6.2, 6.2, 6.2, 6.2, 6.2, 6.2]),
    mkPlayer(9, 'MID', 9, 7.5, [5.4, 5.4, 5.4, 5.4, 5.4, 5.4]),
    mkPlayer(10, 'MID', 10, 6.5, [4.8, 4.8, 4.8, 4.8, 4.8, 4.8]),
    mkPlayer(11, 'MID', 11, 5.5, [3.8, 3.8, 3.8, 3.8, 3.8, 3.8]),
    mkPlayer(12, 'MID', 12, 4.5, [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
    mkPlayer(13, 'FWD', 13, 8.5, [5.8, 5.8, 5.8, 5.8, 5.8, 5.8]),
    mkPlayer(14, 'FWD', 14, 6.5, [4.6, 4.6, 4.6, 4.6, 4.6, 4.6]),
    mkPlayer(15, 'FWD', 15, 4.5, [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
  ];
  // Clear upgrades + extra diverse players for 12-squad test
  const extras = [
    mkPlayer(16, 'GKP', 16, 4.5, [4.3, 4.3, 4.3, 4.3, 4.3, 4.3]),
    mkPlayer(17, 'GKP', 17, 4.5, [3.9, 3.9, 3.9, 3.9, 3.9, 3.9]),
    mkPlayer(18, 'DEF', 18, 6.0, [5.5, 5.5, 5.5, 5.5, 5.5, 5.5]),
    mkPlayer(19, 'DEF', 19, 5.0, [4.7, 4.7, 4.7, 4.7, 4.7, 4.7]),
    mkPlayer(20, 'DEF', 20, 4.5, [4.0, 4.0, 4.0, 4.0, 4.0, 4.0]),
    mkPlayer(21, 'DEF', 1, 5.5, [5.0, 5.0, 5.0, 5.0, 5.0, 5.0]),
    mkPlayer(22, 'DEF', 2, 4.5, [3.9, 3.9, 3.9, 3.9, 3.9, 3.9]),
    mkPlayer(23, 'MID', 16, 10.0, [8.2, 8.2, 8.2, 8.2, 8.2, 8.2]),
    mkPlayer(24, 'MID', 17, 7.0, [6.4, 6.4, 6.4, 6.4, 6.4, 6.4]),
    mkPlayer(25, 'MID', 18, 6.0, [5.2, 5.2, 5.2, 5.2, 5.2, 5.2]),
    mkPlayer(26, 'MID', 19, 5.5, [4.6, 4.6, 4.6, 4.6, 4.6, 4.6]),
    mkPlayer(27, 'MID', 20, 8.5, [6.8, 6.8, 6.8, 6.8, 6.8, 6.8]),
    mkPlayer(28, 'MID', 3, 12.0, [8.4, 8.4, 8.4, 8.4, 8.4, 8.4]),
    mkPlayer(29, 'FWD', 16, 9.0, [7.6, 7.6, 7.6, 7.6, 7.6, 7.6]),
    mkPlayer(30, 'FWD', 17, 7.5, [6.0, 6.0, 6.0, 6.0, 6.0, 6.0]),
    mkPlayer(31, 'FWD', 18, 6.0, [5.1, 5.1, 5.1, 5.1, 5.1, 5.1]),
    mkPlayer(32, 'FWD', 19, 11.5, [8.1, 8.1, 8.1, 8.1, 8.1, 8.1]),
  ];
  return { squad, allPlayers: [...squad, ...extras] };
}

function emptyBaseRec(): SquadRecommendation {
  return {
    startingXI: [],
    bench: [],
    captainId: 8,
    viceCaptainId: 13,
    formation: '3-4-3',
    projectedPointsXI: 50,
    projectedPointsWithCaptain: 56,
    transferSuggestions: [],
    multiGwPlans: [],
    netGain5GW: 0,
    recommendRoll: false,
    chipAdvice: [],
  } as unknown as SquadRecommendation;
}

test('Phase 1 & Finding #3: CANONICAL_PLANNER_DEFAULTS uses identical pool (120) and time limit (5s) for normal and chip MILP', () => {
  assert.equal(CANONICAL_PLANNER_DEFAULTS.horizonGWs, 6);
  assert.equal(CANONICAL_PLANNER_DEFAULTS.maxPoolSize, 120);
  assert.equal(CANONICAL_PLANNER_DEFAULTS.maxAlternatives, 10);
  assert.equal(CANONICAL_PLANNER_DEFAULTS.timeLimitSec, 5);
  assert.equal(CANONICAL_PLANNER_DEFAULTS.chipMaxPoolSize, CANONICAL_PLANNER_DEFAULTS.maxPoolSize);
  assert.equal(CANONICAL_PLANNER_DEFAULTS.chipTimeLimitSec, CANONICAL_PLANNER_DEFAULTS.timeLimitSec);
  assert.equal(CANONICAL_PLANNER_DEFAULTS.discount, 0.9);
  assert.equal(CANONICAL_PLANNER_DEFAULTS.bankValuePerMillion, 0.1);
  assert.equal(CANONICAL_PLANNER_DEFAULTS.hitMargin, 2.0);
  assert.equal(CANONICAL_PLANNER_DEFAULTS.monteCarloDraws, 500);
});

function buildCompactMilpPool() {
  const squad = [
    mkPlayer(1, 'GKP', 1, 5.0, [4.0, 4.1, 4.0, 4.2, 4.0, 4.1]),
    mkPlayer(2, 'GKP', 2, 4.0, [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
    mkPlayer(3, 'DEF', 3, 5.5, [4.5, 4.6, 4.4, 4.5, 4.6, 4.5]),
    mkPlayer(4, 'DEF', 4, 5.0, [4.2, 4.1, 4.3, 4.2, 4.1, 4.2]),
    mkPlayer(5, 'DEF', 5, 4.5, [3.6, 3.7, 3.5, 3.6, 3.7, 3.6]),
    mkPlayer(6, 'DEF', 6, 4.5, [3.2, 3.1, 3.3, 3.2, 3.1, 3.2]),
    mkPlayer(7, 'DEF', 7, 4.0, [2.1, 2.1, 2.1, 2.1, 2.1, 2.1]),
    mkPlayer(8, 'MID', 8, 9.5, [6.2, 6.4, 6.1, 6.3, 6.2, 6.4]),
    mkPlayer(9, 'MID', 9, 7.5, [5.4, 5.3, 5.5, 5.4, 5.2, 5.3]),
    mkPlayer(10, 'MID', 10, 6.5, [4.8, 4.9, 4.7, 4.8, 4.9, 4.7]),
    mkPlayer(11, 'MID', 11, 5.5, [3.8, 3.7, 3.9, 3.8, 3.7, 3.8]),
    mkPlayer(12, 'MID', 12, 4.5, [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
    mkPlayer(13, 'FWD', 13, 8.5, [5.8, 5.9, 5.7, 5.8, 5.9, 5.7]),
    mkPlayer(14, 'FWD', 14, 6.5, [4.6, 4.5, 4.7, 4.6, 4.5, 4.6]),
    mkPlayer(15, 'FWD', 15, 4.5, [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
  ];
  const extras = [
    mkPlayer(18, 'DEF', 18, 6.0, [5.5, 5.6, 5.4, 5.5, 5.6, 5.4]),
    mkPlayer(23, 'MID', 16, 10.0, [8.2, 8.4, 8.1, 8.3, 8.2, 8.0]),
    mkPlayer(24, 'MID', 17, 7.0, [6.4, 6.2, 6.5, 6.3, 6.1, 6.4]),
    mkPlayer(28, 'MID', 3, 12.0, [8.6, 8.5, 8.4, 8.7, 8.5, 8.3]),
    mkPlayer(29, 'FWD', 16, 9.0, [7.6, 7.5, 7.7, 7.4, 7.6, 7.5]),
  ];
  return { squad, allPlayers: [...squad, ...extras] };
}

test('Phase 1: planGameweekDecision and enhanceRecommendationWithMilp match identically (no-chip & chips)', async () => {
  const { squad, allPlayers } = buildCompactMilpPool();
  const highs = await getHighsInstance();

  for (const availableChips of [[] as const, ['tcaptain', 'bboost'] as const]) {
    const canon = await planGameweekDecision({
      squadPlayers: squad,
      allPlayers,
      bank: 2.0,
      freeTransfers: 2,
      nextGwNumber: 18,
      availableChips: [...availableChips],
      useWorker: false,
      highsInstance: highs,
      includeSensitivity: false,
      seed: 42,
    });
    const rec = await enhanceRecommendationWithMilp(emptyBaseRec(), {
      squadPlayers: squad,
      allPlayers,
      bank: 2.0,
      freeTransfers: 2,
      nextGwNumber: 18,
      availableChips: [...availableChips],
      useWorker: false,
      includeSensitivity: false,
      dataTimestamp: `parity-${availableChips.join('-')}`,
      seed: 42,
    });

    assert.equal(canon.action.solverEngine, 'milp');
    assert.equal(rec.solverEngine, canon.action.solverEngine);
    assert.equal(rec.horizonGWs, CANONICAL_PLANNER_DEFAULTS.horizonGWs);
    assert.equal(rec.netGain5GW, canon.action.gainVsRoll);
    assert.equal(rec.recommendRoll, (canon.decision?.recommendedPackage.buys.length ?? 0) === 0);
    assert.equal(validateSquadLegality(canon.action.newSquad, canon.action.newBank).isLegal, true);
    assert.deepEqual(
      canon.milpPlans.map((p) => p.moves.map((m) => [m.outPlayer.id, m.inPlayer.id])),
      rec.multiGwPlans.slice(0, canon.milpPlans.length).map((p) => p.moves.map((m) => [m.outPlayer.id, m.inPlayer.id])),
    );
  }
});

test('Phase 1: includeSensitivity flag does not mutate week-0 action', async () => {
  const { squad, allPlayers } = buildCompactMilpPool();
  const highs = await getHighsInstance();
  const withoutSens = await planGameweekDecision({
    squadPlayers: squad,
    allPlayers,
    bank: 2.0,
    freeTransfers: 1,
    nextGwNumber: 10,
    availableChips: [],
    useWorker: false,
    highsInstance: highs,
    includeSensitivity: false,
    seed: 123,
  });
  const withSens = await planGameweekDecision({
    squadPlayers: squad,
    allPlayers,
    bank: 2.0,
    freeTransfers: 1,
    nextGwNumber: 10,
    availableChips: [],
    useWorker: false,
    highsInstance: highs,
    includeSensitivity: true,
    sensitivityDraws: 8,
    seed: 123,
  });
  assert.deepEqual(
    withoutSens.action.moves.map((m) => [m.outPlayer.id, m.inPlayer.id]),
    withSens.action.moves.map((m) => [m.outPlayer.id, m.inPlayer.id]),
  );
  assert.equal(withoutSens.action.gainVsRoll, withSens.action.gainVsRoll);
  assert.equal(withoutSens.action.hits, withSens.action.hits);
});

test('Phase 1: joint chip MILP produces legal 15-man newSquad for immediate chip week-0', async () => {
  const { squad, allPlayers } = buildCompactMilpPool();
  // Create a huge GW19 DGW spike so TC/BB/FH/WC at GW19 is clearly optimal before expiry
  const boostedAll = allPlayers.map((p) =>
    p.id === 28
      ? mkPlayer(28, 'MID', 3, 12.0, [14.0, 5.0, 5.0, 5.0, 5.0, 5.0])
      : p,
  );
  const highs = await getHighsInstance();
  const res = await planGameweekDecision({
    squadPlayers: squad,
    allPlayers: boostedAll,
    bank: 3.0,
    freeTransfers: 1,
    nextGwNumber: 19,
    availableChips: ['tcaptain', 'bboost', 'freehit', 'wildcard'],
    useWorker: false,
    highsInstance: highs,
    includeSensitivity: false,
    seed: 7,
  });
  assert.equal(res.action.solverEngine, 'milp');
  assert.ok(res.action.chip !== null, 'Expected a chip to be played at GW19 expiry');
  assert.equal(res.action.newSquad.length, 15);
  assert.equal(validateSquadLegality(res.action.newSquad, res.action.newBank).isLegal, true);
});

test('Phase 1 & Finding #6: fallback path returns heuristic_fallback with explicit reason when MILP cannot solve', async () => {
  const res = await planGameweekDecision({
    squadPlayers: [],
    allPlayers: [],
    bank: 0,
    freeTransfers: 1,
    nextGwNumber: 5,
    availableChips: [],
    useWorker: false,
    includeSensitivity: false,
  });
  assert.equal(res.action.solverEngine, 'heuristic_fallback');
  assert.ok(
    typeof (res.action as any).fallbackReason === 'string' && (res.action as any).fallbackReason.length > 0,
    'Expected non-empty fallbackReason when falling back to heuristic solver',
  );
  assert.deepEqual(res.action.moves, []);
  assert.equal(res.action.chip, null);

  const rec = await enhanceRecommendationWithMilp(emptyBaseRec(), {
    squadPlayers: [],
    allPlayers: [],
    bank: 0,
    freeTransfers: 1,
    nextGwNumber: 5,
    availableChips: [],
    useWorker: false,
    includeSensitivity: false,
  });
  assert.equal(rec.solverEngine, 'heuristic_fallback');
  assert.ok(
    typeof rec.solverFallbackReason === 'string' && rec.solverFallbackReason.length > 0,
    'Expected solverFallbackReason surfaced on SquadRecommendation',
  );
});

test('Phase 2 Finding #1: tcaptain/bboost chip plans preserve and apply week-0 transfers', async () => {
  const { squad, allPlayers } = buildCompactMilpPool();
  // GW19 expiry with only tcaptain available, 2 FTs, and huge clear upgrade (#23 for #8)
  const highs = await getHighsInstance();
  const res = await planGameweekDecision({
    squadPlayers: squad,
    allPlayers,
    bank: 3.0,
    freeTransfers: 2,
    nextGwNumber: 19,
    availableChips: ['tcaptain'],
    useWorker: false,
    highsInstance: highs,
    includeSensitivity: false,
    seed: 19,
  });
  assert.equal(res.action.chip, 'tcaptain', 'TC should trigger at GW19 expiry');
  assert.ok(
    res.action.moves.length >= 1,
    `Expected week-0 moves to be preserved on TC week, got ${res.action.moves.length}`,
  );
  assert.ok(
    res.milpChipPlans[0]?.moves.length === res.action.moves.length,
    'milpChipPlans[0].moves must match action.moves on TC week',
  );
  assert.equal(validateSquadLegality(res.action.newSquad, res.action.newBank).isLegal, true);
  assert.ok(
    res.action.newSquad.some((p) => res.action.moves.some((m) => m.inPlayer.id === p.id)),
    'Bought player(s) must be present in action.newSquad after TC week',
  );
});

test('Phase 2 Finding #2: transferPackages[0] and action share one unified ranked decision across chips and transfers', async () => {
  const { squad, allPlayers } = buildCompactMilpPool();
  const boostedAll = allPlayers.map((p) =>
    p.id === 28
      ? mkPlayer(28, 'MID', 3, 12.0, [14.0, 5.0, 5.0, 5.0, 5.0, 5.0])
      : p,
  );
  const highs = await getHighsInstance();
  const res = await planGameweekDecision({
    squadPlayers: squad,
    allPlayers: boostedAll,
    bank: 3.0,
    freeTransfers: 1,
    nextGwNumber: 19,
    availableChips: ['tcaptain'],
    useWorker: false,
    highsInstance: highs,
    includeSensitivity: false,
    seed: 19,
  });
  const topPkg = res.decision?.recommendedPackage;
  assert.ok(topPkg, 'Expected recommendedPackage');
  assert.equal(
    (topPkg as any).chipPlayed,
    'tcaptain',
    'Expiring GW19 TC beats no-chip plan and MUST appear directly on transferPackages[0]',
  );
  assert.equal(res.action.chip, (topPkg as any).chipPlayed);

  const rec = await enhanceRecommendationWithMilp(emptyBaseRec(), {
    squadPlayers: squad,
    allPlayers: boostedAll,
    bank: 3.0,
    freeTransfers: 1,
    nextGwNumber: 19,
    availableChips: ['tcaptain'],
    useWorker: false,
    includeSensitivity: false,
    dataTimestamp: 'finding2-unified',
    seed: 19,
  });
  assert.equal((rec.transferPackages?.[0] as any)?.chipPlayed, 'tcaptain');
  assert.equal(rec.recommendRoll, false);
  assert.equal(rec.netGain5GW, rec.transferPackages?.[0]?.gainVsRoll);
});

test('Phase 1: buildDiverseStartingSquads creates 12 legal, deterministic, pairwise-distinct squads', () => {
  const { allPlayers } = buildSyntheticPool();
  // Add a few extra players across positions so 12 distinct <=£100m squads are achievable
  const richPool = [
    ...allPlayers,
    mkPlayer(40, 'GKP', 4, 4.0, [2.8, 2.8, 2.8, 2.8, 2.8, 2.8]),
    mkPlayer(41, 'DEF', 8, 4.5, [4.1, 4.3, 3.8, 3.7, 3.6, 3.5]),
    mkPlayer(42, 'DEF', 9, 5.0, [3.8, 4.1, 4.9, 4.9, 4.9, 4.9]),
    mkPlayer(43, 'MID', 10, 8.0, [7.2, 5.8, 5.5, 5.4, 5.4, 5.4]),
    mkPlayer(44, 'MID', 11, 6.5, [4.6, 4.8, 6.3, 6.5, 6.6, 6.6]),
    mkPlayer(45, 'FWD', 12, 8.0, [7.0, 5.5, 5.2, 5.2, 5.2, 5.2]),
    mkPlayer(46, 'FWD', 13, 6.5, [4.4, 4.7, 6.2, 6.3, 6.3, 6.3]),
  ];
  const a = buildDiverseStartingSquads(richPool, 12);
  const b = buildDiverseStartingSquads(richPool, 12);
  assert.equal(a.length, 12);
  assert.deepEqual(
    a.map((x) => x.squad.map((p) => p.id).sort((u, v) => u - v)),
    b.map((x) => x.squad.map((p) => p.id).sort((u, v) => u - v)),
  );
  for (const item of a) {
    assert.equal(item.squad.length, 15, `${item.name} must have 15 players`);
    assert.ok(item.bank >= -1e-6, `${item.name} must fit within £100m`);
    assert.equal(validateSquadLegality(item.squad, Math.max(0, item.bank)).isLegal, true, `${item.name} must be legal`);
  }
  for (let i = 0; i < a.length; i++) {
    const idsI = new Set(a[i].squad.map((p) => p.id));
    for (let j = i + 1; j < a.length; j++) {
      let diff = 0;
      for (const p of a[j].squad) if (!idsI.has(p.id)) diff++;
      assert.ok(diff >= 3, `${a[i].name} vs ${a[j].name} differ by only ${diff} players (<3)`);
    }
  }
});

test('Phase 3 Commit 3.5: generateFixedSquadHoldoutPlans produces 3 legal pre-deadline holdout planner records', async () => {
  const { generateFixedSquadHoldoutPlans } = await import('../../scripts/snapshot-gw');
  const { allPlayers } = buildSyntheticPool();
  const plans = await generateFixedSquadHoldoutPlans(allPlayers, 20, {
    count: 3,
    includeSensitivity: false,
  });
  assert.equal(plans.length, 3);
  for (const pl of plans) {
    assert.equal(pl.squadIds.length, 15);
    assert.ok(pl.bankBefore >= -1e-6);
    assert.equal(pl.solverEngine, 'milp');
    assert.equal(typeof pl.isCloseCall, 'boolean');
    assert.ok(Number.isFinite(pl.gainVsRoll));
    assert.ok(Number.isFinite(pl.solveMs));
  }
});
