import test from 'node:test';
import assert from 'node:assert/strict';
import { solveFplMilp } from './milpSolver';
import { toTenths, fromTenths } from './money';
import { validateSquadLegality, scoreSquadForWeek } from '../transferSolver';
import type { PlayerPrediction, Position } from '../../src/types/fpl';

function mk(
  id: number,
  pos: Position,
  teamId: number,
  price: number,
  xPts: number,
  opts?: { webName?: string; hPts?: number[]; pPlay?: number },
): PlayerPrediction {
  const h = opts?.hPts ?? [xPts, xPts, xPts, xPts, xPts, xPts];
  const pPlay = opts?.pPlay ?? (xPts > 0 ? 0.95 : 0);
  const five = h.slice(0, 5).reduce((s, v) => s + v, 0);
  return {
    id,
    webName: opts?.webName ?? `P${id}`,
    fullName: opts?.webName ?? `Player ${id}`,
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
    nextGwXPts: h[0] ?? 0,
    fiveGwXPts: five,
    horizonGwXPts: h,
    horizonPPlay: h.map((v) => (v > 0 ? pPlay : 0)),
    ptsPerMillion5GW: price > 0 ? five / price : 0,
    rating10: 5,
    simMeanXPts: h[0] ?? 0,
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
    mk(6, 'DEF', 6, 6.5, 2.2, { webName: 'OverpricedDef' }),
    mk(7, 'DEF', 7, 4.5, 2.0),
    mk(8, 'MID', 8, 9.0, 6.0),
    mk(9, 'MID', 9, 8.0, 5.5),
    mk(10, 'MID', 10, 7.0, 5.0),
    mk(11, 'MID', 11, 8.5, 2.2, { webName: 'OverpricedMid' }),
    mk(12, 'MID', 12, 4.5, 2.0),
    mk(13, 'FWD', 13, 6.5, 3.0, { webName: 'WeakFwd' }),
    mk(14, 'FWD', 14, 6.0, 4.0),
    mk(15, 'FWD', 15, 4.5, 2.0),
  ];
}

test('Phase 2 MILP (Defect 1): finds exact 3-move funding package with zero-xPts fodder (Defect 3)', async () => {
  const squad = baseSquad();
  const fodderMid = mk(101, 'MID', 16, 4.5, 0.0, { webName: 'ZeroFodderMid' });
  const fodderDef = mk(102, 'DEF', 17, 4.0, 0.0, { webName: 'ZeroFodderDef' });
  const megaFwd = mk(103, 'FWD', 18, 13.0, 9.0, { webName: 'MegaFwd' });
  const pool = [...squad, fodderMid, fodderDef, megaFwd];

  const res = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 0,
    freeTransfers: 3,
    horizonGWs: 6,
    maxAlternatives: 5,
    timeLimitSec: 10,
  });

  assert.equal(res.bestStatus, 'optimal', `Expected optimal, got ${res.bestStatus} gap=${res.bestGap}`);
  assert.ok(res.candidates.length >= 1, 'Expected at least 1 MILP candidate');
  const best = res.candidates[0];
  assert.equal(best.solverGap, 0);
  assert.ok(best.week0Buys.includes(megaFwd.id), `Expected MegaFwd in week 0 buys, got ${best.week0Key}`);
  assert.ok(best.week0Buys.includes(fodderMid.id), `Expected ZeroFodderMid in week 0 buys, got ${best.week0Key}`);
  assert.ok(best.week0Buys.includes(fodderDef.id), `Expected ZeroFodderDef in week 0 buys, got ${best.week0Key}`);
  assert.equal(best.weekPlans[0].hits, 0, 'All 3 transfers should be covered by 3 FTs');

  // Verify every single week passes validateSquadLegality & hit formula
  const byId = new Map(pool.map((p) => [p.id, p]));
  for (const wp of best.weekPlans) {
    const sq = wp.squadIds.map((id) => byId.get(id)!);
    const leg = validateSquadLegality(sq, fromTenths(wp.bankAfterTenths));
    assert.equal(leg.isLegal, true, `Week ${wp.weekIdx} illegal: ${leg.reason}`);
    assert.equal(wp.hits, Math.max(0, wp.transfers - wp.ftBefore));
  }
});

test('Phase 2 MILP (Defect 2): Free Hit and Wildcard afford retaining price-risen owned players', async () => {
  const squad = baseSquad();
  const sellingPricesTenths = new Map<number, number>(squad.map((p) => [p.id, toTenths(p.price) - 5]));
  // Market sum is £7.5m ABOVE sell budget — only retaining owned players at sellPrice is affordable
  const fhRes = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: squad,
    bankTenths: 0,
    freeTransfers: 1,
    sellingPricesTenths,
    horizonGWs: 6,
    mode: 'freehit',
    chipWeek: 0,
    timeLimitSec: 5,
  });
  assert.equal(fhRes.bestStatus, 'optimal');
  assert.equal(fhRes.candidates.length, 1);
  assert.equal(fhRes.candidates[0].weekPlans[0].squadIds.length, 15);

  const wcRes = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: squad,
    bankTenths: 0,
    freeTransfers: 2,
    sellingPricesTenths,
    horizonGWs: 4,
    mode: 'wildcard',
    chipWeek: 0,
    maxAlternatives: 1,
    timeLimitSec: 5,
  });
  assert.equal(wcRes.bestStatus, 'optimal');
  assert.equal(wcRes.candidates[0].weekPlans[0].hits, 0);
  // FT preserved through WC into week 1
  assert.equal(wcRes.candidates[0].weekPlans[1].ftBefore, 2);
});

test('Phase 2 MILP: brute-force parity on small 19-player pool & bank/FT monotonicity', async () => {
  const squad = baseSquad();
  const extras = [
    mk(201, 'DEF', 16, 5.5, 5.4),
    mk(202, 'MID', 17, 9.0, 7.2),
    mk(203, 'MID', 18, 6.5, 5.8),
    mk(204, 'FWD', 19, 7.5, 6.5),
  ];
  const pool = [...squad, ...extras];
  const byId = new Map(pool.map((p) => [p.id, p]));

  const lowBank = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 0,
    freeTransfers: 1,
    horizonGWs: 3,
    maxAlternatives: 1,
    timeLimitSec: 8,
  });
  const highBank = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 30,
    freeTransfers: 1,
    horizonGWs: 3,
    maxAlternatives: 1,
    timeLimitSec: 8,
  });
  const moreFt = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 30,
    freeTransfers: 3,
    horizonGWs: 3,
    maxAlternatives: 1,
    timeLimitSec: 8,
  });

  // Objective monotonicity: more bank >= less bank; more FTs >= fewer FTs
  assert.ok(highBank.candidates[0].milpObjective >= lowBank.candidates[0].milpObjective - 1e-4, 'More bank must never worsen MILP objective');
  assert.ok(moreFt.candidates[0].milpObjective >= highBank.candidates[0].milpObjective - 1e-4, 'More FTs must never worsen MILP objective');

  // Verify week-0 single/pair best brute-force score is matched or beaten by MILP
  const w0Sq = highBank.candidates[0].weekPlans[0].squadIds.map((id) => byId.get(id)!);
  let milp3GwScore = 0;
  for (let w = 0; w < 3; w++) milp3GwScore += scoreSquadForWeek(w0Sq, w, 3, null);
  let brute1FtBest = 0;
  for (let w = 0; w < 3; w++) brute1FtBest += scoreSquadForWeek(squad, w, 3, null);
  for (const outP of squad) {
    for (const inP of extras.filter((e) => e.position === outP.position)) {
      if (toTenths(inP.price) > toTenths(outP.price) + 30) continue;
      const cand = squad.map((p) => (p.id === outP.id ? inP : p));
      if (!validateSquadLegality(cand, fromTenths(toTenths(outP.price) + 30 - toTenths(inP.price))).isLegal) continue;
      let sc = 0;
      for (let w = 0; w < 3; w++) sc += scoreSquadForWeek(cand, w, 3, null);
      if (sc > brute1FtBest) brute1FtBest = sc;
    }
  }
  assert.ok(milp3GwScore >= brute1FtBest - 1e-2, `MILP week-0 (${milp3GwScore.toFixed(2)}) < brute 1-FT best (${brute1FtBest.toFixed(2)})`);
});

test('Phase 2 MILP: distinct week-0 alternatives via no-good cuts & no rebuy of sold player', async () => {
  const squad = baseSquad();
  const extras = [
    mk(301, 'MID', 16, 8.5, 6.2),
    mk(302, 'MID', 17, 8.5, 6.1),
    mk(303, 'MID', 18, 8.5, 6.0),
    mk(304, 'FWD', 19, 6.5, 4.9),
  ];
  const pool = [...squad, ...extras];

  const res = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 5,
    freeTransfers: 2,
    horizonGWs: 4,
    maxAlternatives: 5,
    timeLimitSec: 8,
  });

  assert.ok(res.candidates.length >= 4, `Expected >=4 distinct alternatives, got ${res.candidates.length}`);
  const keys = new Set(res.candidates.map((c) => c.week0Key));
  assert.equal(keys.size, res.candidates.length, 'Every returned candidate must have a distinct week-0 action');

  for (const cand of res.candidates) {
    const soldSoFar = new Set<number>();
    for (const wp of cand.weekPlans) {
      for (const bId of wp.buys) {
        assert.equal(soldSoFar.has(bId), false, `Player ${bId} was rebought after being sold earlier in the plan`);
      }
      for (const sId of wp.sells) soldSoFar.add(sId);
    }
  }
});
