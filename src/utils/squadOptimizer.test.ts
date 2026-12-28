import test from 'node:test';
import assert from 'node:assert/strict';
import type { PlayerPrediction, Position } from '../types/fpl';
import { buildOptimalBudgetSquad, parseFplEntryId } from './squadOptimizer';

function makePlayer(id: number, teamId: number, position: Position, price: number, xPts5: number, status = 'a'): PlayerPrediction {
  return {
    id,
    code: id,
    webName: `P${id}`,
    fullName: `Player ${id}`,
    teamId,
    teamShort: `T${teamId}`,
    teamName: `Team ${teamId}`,
    position,
    price,
    ownershipPct: 10,
    status,
    chanceOfPlaying: status === 'a' ? 100 : 0,
    news: '',
    totalPoints: Math.round(xPts5 * 3),
    form: 4.5,
    minutes: 900,
    starts: 10,
    goalsScored: 2,
    assists: 2,
    cleanSheets: 4,
    goalsConceded: 8,
    saves: 10,
    yellowCards: 1,
    redCards: 0,
    bonus: 5,
    bps: 200,
    defCon: 50,
    xGPer90: 0.3,
    xAPer90: 0.2,
    xGCPer90: 1.1,
    defConPer90: 8,
    bpsPer90: 20,
    expectedMinutes: 85,
    pPlay: 0.95,
    pStart: 0.9,
    p60Plus: 0.85,
    defConProb: 0.3,
    cleanSheetProb: 0.3,
    nextGwXPts: xPts5 / 5,
    fiveGwXPts: xPts5,
    ptsPerMillion5GW: Number((xPts5 / price).toFixed(2)),
    rating10: 7.2,
    simMeanXPts: xPts5 / 5,
    intervalLow: 1,
    intervalHigh: 8,
    pBlank2OrLess: 0.3,
    pHaul10Plus: 0.12,
    consistencyPct: 60,
    setPieceRoles: [],
    teamFitnessScore: 84,
    restDaysNext: 7,
    opponentStrengthMult: 1.0,
    nextOpponentLabel: 'T1 (H)',
    nextFixtures: [],
    isBlankNext: false,
    isDgwNext: false,
    breakdown: {
      appearance: 1.9,
      xG: 1.2,
      xA: 0.8,
      xCS: 0.6,
      defCon: 0.4,
      bonusSaves: 0.5,
      cardsMomentum: -0.1,
    },
    hasMultiSeasonPrior: true,
    matchMethod: 'code',
    transfersInEvent: 1000,
    transfersOutEvent: 500,
  };
}

test('parseFplEntryId parses numeric IDs and full FPL entry URLs', () => {
  assert.equal(parseFplEntryId('123456'), '123456');
  assert.equal(parseFplEntryId('https://fantasy.premierleague.com/entry/987654/event/17'), '987654');
  assert.equal(parseFplEntryId('not-an-id'), null);
});

test('buildOptimalBudgetSquad constructs legal <= £100m squads excluding injured players', () => {
  const pool: PlayerPrediction[] = [];
  let id = 1;
  // 20 teams with mix of budget and premium fit players + injured trap star
  pool.push(makePlayer(999, 1, 'MID', 12.0, 60.0, 'i'));
  for (let t = 1; t <= 12; t++) {
    pool.push(makePlayer(id++, t, 'GKP', 4.0, 14 + t * 0.2));
    pool.push(makePlayer(id++, t, 'GKP', 5.0, 20 + t * 0.3));
    pool.push(makePlayer(id++, t, 'DEF', 4.0, 14 + t * 0.2));
    pool.push(makePlayer(id++, t, 'DEF', 5.5, 22 + t * 0.4));
    pool.push(makePlayer(id++, t, 'MID', 4.5, 13 + t * 0.2));
    pool.push(makePlayer(id++, t, 'MID', 8.5, 28 + t * 0.5));
    pool.push(makePlayer(id++, t, 'FWD', 4.5, 12 + t * 0.2));
    pool.push(makePlayer(id++, t, 'FWD', 9.0, 29 + t * 0.5));
  }

  for (const strategy of ['cheaper_bench', 'balanced_depth'] as const) {
    const squad = buildOptimalBudgetSquad(pool, strategy);
    const all15 = [...squad.startingXI, ...squad.bench];
    assert.equal(all15.length, 15);
    assert.equal(squad.startingXI.length, 11);
    assert.equal(squad.bench.length, 4);
    assert.ok(squad.totalCapital <= 100.01, `Budget exceeded: ${squad.totalCapital}`);
    assert.ok(!all15.some((p) => p.id === 999), 'Injured player must be excluded');

    // Enforce max 3 per club
    const clubCounts = new Map<number, number>();
    for (const p of all15) {
      clubCounts.set(p.teamId, (clubCounts.get(p.teamId) ?? 0) + 1);
    }
    for (const count of clubCounts.values()) {
      assert.ok(count <= 3, `Club cap exceeded: ${count}`);
    }

    // Verify 1-4-4-2 starting XI
    assert.equal(squad.startingXI.filter((p) => p.position === 'GKP').length, 1);
    assert.equal(squad.startingXI.filter((p) => p.position === 'DEF').length, 4);
    assert.equal(squad.startingXI.filter((p) => p.position === 'MID').length, 4);
    assert.equal(squad.startingXI.filter((p) => p.position === 'FWD').length, 2);
  }
});
