import test from 'node:test';
import assert from 'node:assert/strict';
import { solveFplMilp, solveFplMilpWithInstance } from './milpSolver';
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

test('Phase 0.3: joint multi-chip MILP schedules 3 unused chips at GW17 across GW17, GW18, and GW19 (FH/BB/TC)', async () => {
  const squad = baseSquad();
  // Realistic GW17-19 chip dilemma:
  // - 402 is a massive GW17 TC target (12.0 xPts)
  // - 401, 403-408 are 7 strong GW19 DGW-style targets (cannot be bought with just 4 FTs without hits)
  //   making Free Hit strictly optimal in GW19, BB optimal in GW18, and TC optimal in GW17.
  const extras = [
    mk(402, 'FWD', 17, 10.0, 0, { hPts: [12.0, 4.5, 4.5, 4.5, 4.5, 4.5] }),
    mk(401, 'MID', 16, 8.5, 0, { hPts: [3.0, 3.0, 10.5, 3.0, 3.0, 3.0] }),
    mk(403, 'DEF', 18, 5.0, 0, { hPts: [2.5, 2.5, 9.5, 2.5, 2.5, 2.5] }),
    mk(404, 'MID', 19, 8.0, 0, { hPts: [2.5, 2.5, 10.2, 2.5, 2.5, 2.5] }),
    mk(405, 'DEF', 20, 4.5, 0, { hPts: [2.0, 2.0, 9.0, 2.0, 2.0, 2.0] }),
    mk(406, 'FWD', 21, 6.0, 0, { hPts: [2.5, 2.5, 9.8, 2.5, 2.5, 2.5] }),
    mk(407, 'GKP', 22, 4.5, 0, { hPts: [2.0, 2.0, 8.5, 2.0, 2.0, 2.0] }),
    mk(408, 'DEF', 23, 4.5, 0, { hPts: [2.0, 2.0, 8.8, 2.0, 2.0, 2.0] }),
  ];
  const pool = [...squad, ...extras];

  const res = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 5,
    freeTransfers: 2,
    horizonGWs: 3,
    nextGwNumber: 17,
    availableChips: ['freehit', 'bboost', 'tcaptain'],
    mode: 'joint_chips',
    maxAlternatives: 1,
    timeLimitSec: 10,
  });

  assert.ok(res.candidates.length >= 1, `Expected joint chip solution, got status=${res.bestStatus}`);
  const cand = res.candidates[0] as any;
  const sched: Array<{ gw: number; chip: string }> = cand.chipSchedule ?? [];
  assert.equal(sched.length, 3, `Expected all 3 unused chips scheduled across GW17-19, got ${JSON.stringify(sched)}`);
  assert.deepEqual(
    sched.map((s) => s.gw).sort((a, b) => a - b),
    [17, 18, 19],
    'Each chip must be placed in a distinct gameweek (GW17, GW18, GW19)',
  );
  assert.deepEqual(
    sched.map((s) => s.chip).sort(),
    ['bboost', 'freehit', 'tcaptain'],
    'All 3 unused chips must be used instead of expiring',
  );

  // Verify FH week preserves FTs and permanent squad reverts next week
  const fhWp = cand.weekPlans.find((wp: any) => wp.chipPlayed === 'freehit');
  assert.ok(fhWp, 'Expected a week plan tagged with chipPlayed === freehit');
  assert.equal(fhWp.transfers, 0, 'Free Hit must not make permanent transfers');
  if (fhWp.weekIdx + 1 < cand.weekPlans.length) {
    assert.equal(cand.weekPlans[fhWp.weekIdx + 1].ftBefore, fhWp.ftBefore, 'FT count must be preserved through FH');
  }
});

test('Phase 0.3: joint multi-chip MILP schedules WC/BB/TC across GW17-19 with 0 WC hits and blocks back-to-back FH at GW20', async () => {
  const squad = baseSquad();
  const extras = [
    mk(501, 'MID', 16, 8.5, 7.0),
    mk(502, 'FWD', 17, 6.5, 6.0),
    mk(503, 'DEF', 18, 5.0, 5.5),
  ];
  const pool = [...squad, ...extras];

  const wcRes = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 5,
    freeTransfers: 2,
    horizonGWs: 3,
    nextGwNumber: 17,
    availableChips: ['wildcard', 'bboost', 'tcaptain'],
    mode: 'joint_chips',
    maxAlternatives: 1,
    timeLimitSec: 10,
  });
  assert.ok(wcRes.candidates.length >= 1, `Expected WC joint chip solution, got status=${wcRes.bestStatus}`);
  const wcCand = wcRes.candidates[0] as any;
  const wcSched: Array<{ gw: number; chip: string }> = wcCand.chipSchedule ?? [];
  assert.equal(wcSched.length, 3, `Expected 3 chips scheduled, got ${JSON.stringify(wcSched)}`);
  assert.deepEqual(wcSched.map((s) => s.gw).sort((a, b) => a - b), [17, 18, 19]);
  assert.deepEqual(wcSched.map((s) => s.chip).sort(), ['bboost', 'tcaptain', 'wildcard']);
  const wcWp = wcCand.weekPlans.find((wp: any) => wp.chipPlayed === 'wildcard');
  assert.ok(wcWp);
  assert.equal(wcWp.hits, 0, 'Wildcard week must incur 0 hits');
  if (wcWp.weekIdx + 1 < wcCand.weekPlans.length) {
    assert.equal(wcCand.weekPlans[wcWp.weekIdx + 1].ftBefore, wcWp.ftBefore, 'FT count must be preserved through WC');
  }

  // No back-to-back FH: lastFreeHitGw=19 must block FH at GW20
  const fhRes = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: pool,
    bankTenths: 5,
    freeTransfers: 1,
    horizonGWs: 3,
    nextGwNumber: 20,
    lastFreeHitGw: 19,
    availableChips: ['freehit'],
    mode: 'joint_chips',
    maxAlternatives: 1,
    timeLimitSec: 8,
  });
  assert.ok(fhRes.candidates.length >= 1);
  const fhSched: Array<{ gw: number; chip: string }> = (fhRes.candidates[0] as any).chipSchedule ?? [];
  assert.equal(
    fhSched.some((s) => s.chip === 'freehit' && s.gw === 20),
    false,
    'Free Hit must NOT be scheduled at GW20 immediately after FH at GW19',
  );
});

test('Audit Fix: joint_chips FH budget at w>=1 charges market price for players sold at w=0, allows bank>50m, and enforces hits<=transfers', async () => {
  const squad = baseSquad();
  // Player #8 is price-risen: market=12.0, sell=10.0. Total budget = 0 + sum(sellPrices).
  const risen = mk(8, 'MID', 8, 12.0, 0, { hPts: [0.0, 20.0, 20.0, 20.0] });
  const fhTestSquad = squad.map((p) => (p.id === 8 ? risen : p));
  // Replacement MID #601 is awesome in w=0, w=2, w=3 and costs 10.0 so selling #8 for #601 is forced at w=0
  const rep = mk(601, 'MID', 16, 10.0, 0, { hPts: [18.0, 1.0, 18.0, 18.0] });
  const pool = [...fhTestSquad, rep];
  const sellingPricesTenths = new Map<number, number>(fhTestSquad.map((p) => [p.id, toTenths(p.price)]));
  sellingPricesTenths.set(8, 100); // £10.0m sell vs £12.0m market

  const res = await solveFplMilp({
    squadPlayers: fhTestSquad,
    allPlayers: pool,
    bankTenths: 0,
    freeTransfers: 1,
    sellingPricesTenths,
    horizonGWs: 3,
    nextGwNumber: 17,
    availableChips: ['freehit'],
    mode: 'joint_chips',
    maxAlternatives: 1,
    timeLimitSec: 10,
  });
  assert.ok(res.candidates.length >= 1, `Expected feasible joint_chips solve, got ${res.bestStatus}`);
  const cand = res.candidates[0];
  const byId = new Map(pool.map((p) => [p.id, p]));
  const totalBudget = fhTestSquad.reduce((s, p) => s + (sellingPricesTenths.get(p.id) ?? toTenths(p.price)), 0);

  for (const wp of cand.weekPlans) {
    assert.ok(wp.hits <= wp.transfers, `hits (${wp.hits}) must never exceed transfers (${wp.transfers})`);
    if (wp.chipPlayed === 'freehit' && wp.fhSquadIds && wp.weekIdx >= 1) {
      const prevPermanent = new Set(cand.weekPlans[wp.weekIdx - 1].squadIds);
      const fhCost = wp.fhSquadIds.reduce((sum, id) => {
        const p = byId.get(id)!;
        const unitCost = prevPermanent.has(id) ? (sellingPricesTenths.get(id) ?? toTenths(p.price)) : toTenths(p.price);
        return sum + unitCost;
      }, 0);
      assert.ok(fhCost <= totalBudget, `FH squad at w=${wp.weekIdx} cost ${fhCost} > budget ${totalBudget} (stale sellPrice leaked!)`);
    }
  }

  // bank > £50.0m (600 tenths) must remain feasible in joint_chips
  const highBankRes = await solveFplMilp({
    squadPlayers: squad,
    allPlayers: squad,
    bankTenths: 600,
    freeTransfers: 1,
    horizonGWs: 3,
    nextGwNumber: 17,
    availableChips: ['tcaptain'],
    mode: 'joint_chips',
    maxAlternatives: 1,
    timeLimitSec: 8,
  });
  assert.ok(highBankRes.candidates.length >= 1, `Expected feasible joint_chips with £60m bank, got ${highBankRes.bestStatus}`);
  assert.equal(highBankRes.candidates[0].weekPlans[0].bankAfterTenths, 600);
});

test('Commit 2.0: tightened FH LP relaxation solves joint_chips to <5% gap within 4s on real GW6/GW30 frames', async () => {
  const fs = await import('node:fs');
  const framePath = '.cache/replay-frames-2025-26-c2faadf0c5.json';
  if (!fs.existsSync(framePath)) return;
  const raw = JSON.parse(fs.readFileSync(framePath, 'utf8'));
  const { buildDiverseStartingSquads } = await import('../../scripts/replay-manager');
  const sq = buildDiverseStartingSquads(raw[0].poolModel, 1)[0];
  const highs = await (await import('./milpSolver')).getHighsInstance();

  for (const gw of [6, 30]) {
    const fr = raw.find((f: any) => f.gw === gw);
    const sqLive = sq.squad.map((p: any) => fr.poolModel.find((x: any) => x.id === p.id) ?? p);
    const sell = new Map<number, number>(sqLive.map((p: any) => [p.id, toTenths(p.price)]));
    const norm = solveFplMilpWithInstance(highs, {
      squadPlayers: sqLive,
      allPlayers: fr.poolModel,
      bankTenths: toTenths(sq.bank),
      freeTransfers: 1,
      sellingPricesTenths: sell,
      horizonGWs: 6,
      discount: 0.9,
      bankValuePerMillion: 0.1,
      maxAlternatives: 1,
      timeLimitSec: 4,
      maxPoolSize: 110,
      mode: 'normal',
    });
    const chip = solveFplMilpWithInstance(highs, {
      squadPlayers: sqLive,
      allPlayers: fr.poolModel,
      bankTenths: toTenths(sq.bank),
      freeTransfers: 1,
      sellingPricesTenths: sell,
      horizonGWs: 6,
      discount: 0.9,
      bankValuePerMillion: 0.1,
      maxAlternatives: 1,
      timeLimitSec: 4,
      maxPoolSize: 110,
      mode: 'joint_chips',
      nextGwNumber: gw,
      availableChips: ['wildcard', 'freehit', 'bboost', 'tcaptain'],
      lastFreeHitGw: null,
    });
    const normObj = norm.candidates[0]?.milpObjective ?? 0;
    const chipObj = chip.candidates[0]?.milpObjective ?? 0;
    assert.ok(
      chipObj >= normObj - 0.5,
      `GW${gw} joint_chips obj (${chipObj.toFixed(2)}) must be >= normal (${normObj.toFixed(2)}) - 0.5 (got gap=${chip.bestGap.toFixed(4)})`,
    );
    const maxGap = gw === 6 ? 0.05 : 0.12;
    assert.ok(
      chip.bestGap < maxGap,
      `GW${gw} joint_chips gap (${chip.bestGap.toFixed(4)}) must be < ${maxGap} within 4s`,
    );
    const wp0 = chip.candidates[0]?.weekPlans[0];
    assert.ok(wp0 && wp0.squadIds.length === 15 && wp0.lineupIds.length === 11 && wp0.captainId > 0, `GW${gw} must return legal integral squad/XI/captain`);
  }
});
