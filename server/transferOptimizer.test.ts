import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildHeuristicChipSquad,
  paretoPruneCandidates,
  solveMultiGwTransferPlans,
  validateSquadLegality,
} from './transferSolver';
import { reconstructSellingPrice } from './fplService';
import type { PlayerPrediction, Position } from '../src/types/fpl';

function makePlayer(
  id: number,
  pos: Position,
  teamId: number,
  price: number,
  xPtsPerGw: number,
  opts?: {
    webName?: string;
    pPlay?: number;
    horizonGwXPts?: number[];
    horizonPPlay?: number[];
  },
): PlayerPrediction {
  const H = opts?.horizonGwXPts ?? [xPtsPerGw, xPtsPerGw, xPtsPerGw, xPtsPerGw, xPtsPerGw, xPtsPerGw];
  const pPlay = opts?.pPlay ?? (xPtsPerGw > 0 ? 0.95 : 0);
  const hPlay = opts?.horizonPPlay ?? H.map((v) => (v > 0 ? pPlay : 0));
  const five = H.slice(0, 5).reduce((s, v) => s + v, 0);
  return {
    id,
    webName: opts?.webName ?? `P${id}`,
    fullName: opts?.webName ?? `Player ${id}`,
    teamId,
    teamName: `Team ${teamId}`,
    teamShort: `T${teamId}`,
    position: pos,
    price,
    ownershipPct: 10,
    form: xPtsPerGw,
    totalPoints: Math.round(xPtsPerGw * 10),
    pointsPerGame: xPtsPerGw,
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
    nextGwXPts: H[0] ?? 0,
    fiveGwXPts: five,
    horizonGwXPts: H,
    horizonPPlay: hPlay,
    ptsPerMillion5GW: price > 0 ? five / price : 0,
    rating10: 5,
    simMeanXPts: H[0] ?? 0,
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

function buildBaseSquad(): PlayerPrediction[] {
  return [
    makePlayer(1, 'GKP', 1, 5.0, 4.0),
    makePlayer(2, 'GKP', 2, 4.0, 0.0),
    makePlayer(3, 'DEF', 3, 5.5, 4.5),
    makePlayer(4, 'DEF', 4, 5.0, 4.0),
    makePlayer(5, 'DEF', 5, 4.5, 3.5),
    makePlayer(6, 'DEF', 6, 6.5, 2.2, { webName: 'OverpricedDef' }),
    makePlayer(7, 'DEF', 7, 4.5, 2.0),
    makePlayer(8, 'MID', 8, 9.0, 6.0),
    makePlayer(9, 'MID', 9, 8.0, 5.5),
    makePlayer(10, 'MID', 10, 7.0, 5.0),
    makePlayer(11, 'MID', 11, 8.5, 2.2, { webName: 'OverpricedMid' }),
    makePlayer(12, 'MID', 12, 4.5, 2.0),
    makePlayer(13, 'FWD', 13, 6.5, 3.0, { webName: 'WeakFwd' }),
    makePlayer(14, 'FWD', 14, 6.0, 4.0),
    makePlayer(15, 'FWD', 15, 4.5, 2.0),
  ];
}

test('Selling price formula: 7.0->8.0=7.5, 7.0->7.1=7.0, 7.0->6.8=6.8', () => {
  assert.equal(reconstructSellingPrice(8.0, 7.0), 7.5);
  assert.equal(reconstructSellingPrice(7.1, 7.0), 7.0);
  assert.equal(reconstructSellingPrice(6.8, 7.0), 6.8);
});

test('Repro Defect 1: 3-FT two downgrades funding one premium forward (~+59 xPts over 6 GWs)', () => {
  const squad = buildBaseSquad();
  // Downgrade OverpricedMid (8.5 -> 4.5 fodder, +4.0m) and OverpricedDef (6.5 -> 4.0 fodder, +2.5m)
  // Frees 6.5m + 0.0m bank -> upgrades WeakFwd (6.5, 3.0 xPts) to MegaFwd (13.0, 9.0 xPts, captained = +12 xPts/GW -> +72 gross over 6 GWs)
  const fodderMid = makePlayer(101, 'MID', 16, 4.5, 1.5, { webName: 'FodderMid' });
  const fodderDef = makePlayer(102, 'DEF', 17, 4.0, 1.5, { webName: 'FodderDef' });
  const megaFwd = makePlayer(103, 'FWD', 18, 13.0, 9.0, { webName: 'MegaFwd' });
  // Ensure individual downgrades are negative and individual upgrade is unaffordable without both
  const pool = [...squad, fodderMid, fodderDef, megaFwd];

  const solved = solveMultiGwTransferPlans({
    squadPlayers: squad,
    allPlayers: pool,
    bank: 0.0,
    freeTransfers: 3,
    horizonGWs: 6,
    nextGwNumber: 10,
  });

  const best = solved.plans[0];
  assert.ok(best, 'Expected a top plan');
  assert.equal(best.moves.length, 3, `Expected 3-move funding package, got ${best.moves.length} (${best.label})`);
  assert.ok(
    best.moves.some((m) => m.inPlayer.id === megaFwd.id),
    `Expected MegaFwd in top plan, got ${best.label}`,
  );
  assert.ok(best.netGain5GW >= 40, `Expected large net gain, got ${best.netGain5GW}`);
});

test('Repro Defect 2: chip squad must be able to afford retaining price-risen owned players', () => {
  const squad = buildBaseSquad().map((p) =>
    // Market price is 1.0m higher than selling price for every owned player (total market = +15.0m above sell budget!)
    p,
  );
  // Simulate manager who bought every player £1.0m cheaper, so selling price = market - 0.5m
  const sellingPrices = new Map<number, number>(squad.map((p) => [p.id, Math.round((p.price - 0.5) * 10) / 10]));
  const totalSellBudget = squad.reduce((s, p) => s + (sellingPrices.get(p.id) ?? p.price), 0); // 7.5m below market sum
  // Only give the squad players themselves as the pool — keeping own squad is 100% legal and costs totalSellBudget!
  const built = buildHeuristicChipSquad(squad, totalSellBudget, 0, 6, false);
  assert.ok(built !== null, 'Chip squad builder returned null even though keeping own squad is affordable at selling prices!');
  assert.equal(validateSquadLegality(built!.squad, built!.bank).isLegal, true);
});

test('Repro Defect 3: paretoPruneCandidates must retain £4.0m bench fodder with 0.0 xPts', () => {
  const squad = buildBaseSquad();
  const fodder = makePlayer(201, 'MID', 19, 4.0, 0.0, { webName: 'ZeroFodderMid', pPlay: 0 });
  const pruned = paretoPruneCandidates([...squad, fodder], new Set(squad.map((p) => p.id)), 6, 0);
  const mids = pruned.get('MID') ?? [];
  assert.ok(
    mids.some((p) => p.id === fodder.id),
    'Expected £4.0m zero-xPts bench fodder to be kept for freeing cash',
  );
});

test('Repro Defect 8: horizon naming honesty and banked cash preference', () => {
  const squad = buildBaseSquad();
  const altA = makePlayer(301, 'MID', 16, 8.5, 6.0, { webName: 'CostlyEq' });
  const altB = makePlayer(302, 'MID', 17, 7.0, 6.0, { webName: 'CheaperEq' });
  const pool = [...squad, altA, altB];
  const solved = solveMultiGwTransferPlans({
    squadPlayers: squad,
    allPlayers: pool,
    bank: 0.0,
    freeTransfers: 1,
    horizonGWs: 6,
    nextGwNumber: 10,
  });
  const best = solved.plans[0];
  assert.ok(best.moves.length === 1 && best.moves[0].inPlayer.id === altB.id, `Expected CheaperEq to beat CostlyEq due to banked cash value, got ${best.label}`);
});
