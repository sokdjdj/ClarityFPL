import test from 'node:test';
import assert from 'node:assert/strict';
import { getHighsInstance } from './milpSolver';
import { runMilpSensitivityAnalysis } from './sensitivity';
import * as workerMod from './worker';
import type { PlayerPrediction, Position } from '../../src/types/fpl';

function mk(id: number, pos: Position, teamId: number, price: number, xPts: number): PlayerPrediction {
  const h = [xPts, xPts, xPts, xPts];
  const pPlay = xPts > 0 ? 0.92 : 0;
  return {
    id, webName: `P${id}`, fullName: `Player ${id}`, teamId, teamName: `T${teamId}`, teamShort: `T${teamId}`,
    position: pos, price, ownershipPct: 10, form: xPts, totalPoints: Math.round(xPts * 10),
    status: 'a', chanceOfPlaying: 100, news: '', xGPer90: 0, xAPer90: 0, xGCPer90: 0,
    defConPer90: 0, bpsPer90: 0, expectedMinutes: 85, pPlay, pStart: pPlay, p60Plus: pPlay,
    defConProb: 0, cleanSheetProb: 0, nextGwXPts: xPts, fiveGwXPts: xPts * 5,
    horizonGwXPts: h, horizonPPlay: h.map((v) => (v > 0 ? pPlay : 0)),
    ptsPerMillion5GW: 2, rating10: 5, simMeanXPts: xPts, intervalLow: 0, intervalHigh: 10,
    pBlank2OrLess: 0.2, pHaul10Plus: 0.1, consistencyPct: 70, setPieceRoles: [],
    teamFitnessScore: 100, restDaysNext: 7, opponentStrengthMult: 1, nextOpponentLabel: 'OPP',
    nextFixtures: [], isBlankNext: false, isDgwNext: false,
    breakdown: { appearance: 0, xG: 0, xA: 0, xCS: 0, defCon: 0, bonusSaves: 0, cardsMomentum: 0 },
    hasMultiSeasonPrior: false, matchMethod: 'none', transfersInEvent: 0, transfersOutEvent: 0,
  } as unknown as PlayerPrediction;
}

function baseSquad(): PlayerPrediction[] {
  return [
    mk(1, 'GKP', 1, 5.0, 4.0), mk(2, 'GKP', 2, 4.0, 0.0),
    mk(3, 'DEF', 3, 5.5, 4.5), mk(4, 'DEF', 4, 5.0, 4.0), mk(5, 'DEF', 5, 4.5, 3.5), mk(6, 'DEF', 6, 4.5, 3.0), mk(7, 'DEF', 7, 4.5, 2.5),
    mk(8, 'MID', 8, 9.0, 6.0), mk(9, 'MID', 9, 8.0, 5.5), mk(10, 'MID', 10, 7.0, 5.0), mk(11, 'MID', 11, 8.5, 2.0), mk(12, 'MID', 12, 4.5, 2.0),
    mk(13, 'FWD', 13, 6.5, 4.5), mk(14, 'FWD', 14, 6.0, 4.0), mk(15, 'FWD', 15, 4.5, 2.0),
  ];
}

test('Phase 3.2: perturbed-input MILP sensitivity is deterministic, finishes N=50 in <5s, and flags dominant vs fragile moves', async () => {
  const highs = await getHighsInstance();
  const squad = baseSquad();
  const dominant = mk(101, 'MID', 16, 8.5, 9.5); // +7.5 xPts upgrade over #11
  const pool = [...squad, dominant];

  const a = runMilpSensitivityAnalysis(
    highs,
    { squadPlayers: squad, allPlayers: pool, bankTenths: 5, freeTransfers: 1, horizonGWs: 3 },
    { draws: 50, seed: 12345 },
  );
  const b = runMilpSensitivityAnalysis(
    highs,
    { squadPlayers: squad, allPlayers: pool, bankTenths: 5, freeTransfers: 1, horizonGWs: 3 },
    { draws: 50, seed: 12345 },
  );

  assert.equal(a.drawsCompleted, 50, `Expected 50 completed perturbed solves, got ${a.drawsCompleted}`);
  assert.ok(a.elapsedMs < 5000, `Expected N=50 < 5000ms, got ${a.elapsedMs}ms`);
  assert.deepEqual(Array.from(a.actionRobustnessPct.entries()), Array.from(b.actionRobustnessPct.entries()));
  const domKey = `B:${dominant.id}|S:11`;
  const domPct = a.actionRobustnessPct.get(domKey) ?? 0;
  assert.ok(domPct >= 70, `Dominant move should achieve >=70% robustness, got ${domPct}%`);
  assert.equal(a.isActionFragile(domKey, 7.5), false);
  assert.equal(a.isActionFragile('B:999|S:11', 0.1), true);
});

test('Audit Fix: runMilpSensitivityCached offloads sensitivity cleanly and caches repeated calls', async () => {
  const runCached = (workerMod as any).runMilpSensitivityCached;
  assert.equal(typeof runCached, 'function', 'Expected runMilpSensitivityCached export from server/optimizer/worker');
  const squad = baseSquad();
  const dominant = mk(101, 'MID', 16, 8.5, 9.5);
  const pool = [...squad, dominant];
  const params = { squadPlayers: squad, allPlayers: pool, bankTenths: 5, freeTransfers: 1, horizonGWs: 3 };
  const opts = { draws: 10, seed: 999 };

  const inProc = await runCached(params, opts, 'audit-ts-1', false);
  assert.equal(inProc.drawsCompleted, 10);
  const cachedHit = await runCached(params, opts, 'audit-ts-1', false);
  assert.deepEqual(
    Array.from(cachedHit.actionRobustnessPct.entries()),
    Array.from(inProc.actionRobustnessPct.entries()),
  );
  assert.equal(cachedHit.isActionFragile(`B:${dominant.id}|S:11`, 7.5), false);

  const workerRes = await runCached(params, opts, 'audit-ts-worker', true);
  assert.equal(workerRes.drawsCompleted, 10);
  assert.deepEqual(
    Array.from(workerRes.actionRobustnessPct.entries()),
    Array.from(inProc.actionRobustnessPct.entries()),
  );
});

test('Phase 2 Finding #5: runMilpSensitivityAnalysis respects full horizonGWs=6 and maxPoolSize=120 without clamping', async () => {
  const { buildMilpCandidatePool } = await import('./candidatePool');
  const highs = await getHighsInstance();
  const squad = baseSquad();
  const extras = Array.from({ length: 85 }, (_, i) =>
    mk(200 + i, (['DEF', 'MID', 'FWD', 'GKP'][i % 4]) as Position, (i % 20) + 1, 5.0 + (i % 5) * 0.5, 3.0 + (i % 7) * 0.4),
  );
  const pool = [...squad, ...extras];
  const expectedPoolSize = buildMilpCandidatePool({
    squadPlayers: squad,
    allPlayers: pool,
    horizonGWs: 6,
    discount: 0.9,
    maxPoolSize: 120,
  }).candidates.length;
  const res = runMilpSensitivityAnalysis(
    highs,
    { squadPlayers: squad, allPlayers: pool, bankTenths: 5, freeTransfers: 1, horizonGWs: 6 },
    { draws: 5, maxPoolSize: 120, maxTotalMs: 5000, seed: 77 },
  );
  assert.equal(res.horizonGWs, 6, 'Sensitivity must use horizonGWs=6 without clamping to 4');
  assert.equal(res.poolSize, expectedPoolSize, 'Sensitivity must match exact candidate pool at maxPoolSize=120');
  assert.ok(res.poolSize > 60, `Sensitivity must not clamp pool to 60 (got ${res.poolSize})`);
});
