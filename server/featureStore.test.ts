import test from 'node:test';
import assert from 'node:assert/strict';
import { buildFeatureStoreIndex, extractLagFeatures } from './featureStore';
import type { FixtureRecord, HistoricalPlayerMatch } from './predictionEngine';

function mkMatch(event: number, playerId: number, teamId: number, oppId: number, wasHome: boolean, mins: number, pts: number, xG: number, val = 6.0): HistoricalPlayerMatch {
  return {
    playerId, teamId, opponentId: oppId, position: 'MID', event, wasHome,
    minutes: mins, starts: mins >= 45 ? 1 : 0, totalPoints: pts,
    goalsScored: pts >= 7 ? 1 : 0, assists: 0, cleanSheets: 0, goalsConceded: 1,
    saves: 0, yellowCards: 0, redCards: 0, bonus: 0, bps: mins > 0 ? 20 : 0,
    creativity: 15, threat: 25, influence: 20, defCon: 6, xG, xA: 0.1, xGC: 1.1,
    value: val, kickoffTime: `2026-08-${String(10 + event * 4).padStart(2, '0')}T14:00:00Z`,
  };
}

const fixtures: FixtureRecord[] = [
  { id: 1, event: 1, teamH: 1, teamA: 2, teamHScore: 1, teamAScore: 0, teamHDifficulty: 3, teamADifficulty: 3, finished: true, started: true, kickoffTime: '2026-08-14T14:00:00Z' },
  { id: 2, event: 2, teamH: 2, teamA: 1, teamHScore: 0, teamAScore: 2, teamHDifficulty: 3, teamADifficulty: 3, finished: true, started: true, kickoffTime: '2026-08-18T14:00:00Z' },
  { id: 3, event: 3, teamH: 1, teamA: 2, teamHScore: 2, teamAScore: 1, teamHDifficulty: 3, teamADifficulty: 3, finished: true, started: true, kickoffTime: '2026-08-22T14:00:00Z' },
  { id: 4, event: 4, teamH: 1, teamA: 2, teamHScore: null, teamAScore: null, teamHDifficulty: 3, teamADifficulty: 3, finished: false, started: false, kickoffTime: '2026-08-25T19:45:00Z' },
  { id: 5, event: 5, teamH: 2, teamA: 1, teamHScore: null, teamAScore: null, teamHDifficulty: 3, teamADifficulty: 3, finished: false, started: false, kickoffTime: '2026-08-28T19:45:00Z' },
];

test('Phase 1.3: featureStore is strictly invariant to mutated future gameweeks (zero leakage)', () => {
  const clean = [
    mkMatch(1, 10, 1, 2, true, 90, 8, 0.5, 6.0),
    mkMatch(2, 10, 1, 2, false, 0, 0, 0, 6.1),
    mkMatch(3, 10, 1, 2, true, 0, 0, 0, 6.2),
    mkMatch(4, 10, 1, 2, true, 90, 15, 1.2, 6.8),
    mkMatch(1, 20, 2, 1, false, 90, 2, 0.1, 5.0),
    mkMatch(2, 20, 2, 1, true, 90, 5, 0.3, 5.0),
    mkMatch(3, 20, 2, 1, false, 90, 2, 0.1, 5.0),
    mkMatch(4, 20, 2, 1, false, 90, 12, 0.9, 5.5),
  ];
  const mutated = clean.map((m) =>
    m.event >= 4 ? { ...m, totalPoints: 99, xG: 9.9, minutes: 90, value: 15.0 } : m,
  );

  const idxA = buildFeatureStoreIndex(clean, fixtures);
  const idxB = buildFeatureStoreIndex(mutated, fixtures);

  const fA = extractLagFeatures(idxA, { playerId: 10, teamId: 1, opponentId: 2, wasHome: true, cutoffEvent: 4, targetKickoffTime: '2026-08-25T19:45:00Z' });
  const fB = extractLagFeatures(idxB, { playerId: 10, teamId: 1, opponentId: 2, wasHome: true, cutoffEvent: 4, targetKickoffTime: '2026-08-25T19:45:00Z' });

  assert.deepEqual(fA, fB, 'Future GW mutation must NOT change any cutoffEvent feature');
  assert.equal(fA.consecutiveGwsMissed, 2);
  assert.equal(fA.laggedValue, 6.2);
  assert.equal(fA.daysUntilNextMatch, 3);
  assert.equal(fA.venueMatchCount, 2);
});

test('Audit Fix: fallbackValue supplies live price when history omits value without overwriting historical value', () => {
  const liveNoVal = [
    { ...mkMatch(1, 10, 1, 2, true, 90, 6, 0.4), value: undefined },
    { ...mkMatch(2, 10, 1, 2, false, 90, 4, 0.3), value: undefined },
  ];
  const withVal = [
    mkMatch(1, 10, 1, 2, true, 90, 6, 0.4, 7.2),
    mkMatch(2, 10, 1, 2, false, 90, 4, 0.3, 7.4),
  ];
  const idxLive = buildFeatureStoreIndex(liveNoVal, fixtures);
  const idxHist = buildFeatureStoreIndex(withVal, fixtures);

  const fLive = extractLagFeatures(idxLive, {
    playerId: 10, teamId: 1, opponentId: 2, wasHome: true, cutoffEvent: 4,
    targetKickoffTime: '2026-08-25T19:45:00Z', fallbackValue: 12.5,
  } as any);
  const fHist = extractLagFeatures(idxHist, {
    playerId: 10, teamId: 1, opponentId: 2, wasHome: true, cutoffEvent: 4,
    targetKickoffTime: '2026-08-25T19:45:00Z', fallbackValue: 12.5,
  } as any);

  assert.equal(fLive.laggedValue, 12.5, 'Live serving without m.value must fall back to current price');
  assert.equal(fHist.laggedValue, 7.4, 'Historical m.value must never be overwritten by fallbackValue');
});

test('Audit Fix: DGW matches for same team and event stay separate in teamMatchStats (mean, not summed)', () => {
  const dgwMatches = [
    mkMatch(1, 10, 1, 2, true, 90, 6, 1.5, 6.0),
    mkMatch(1, 10, 1, 3, false, 90, 5, 1.5, 6.0),
    mkMatch(2, 10, 1, 2, false, 90, 4, 1.5, 6.0),
  ];
  const idx = buildFeatureStoreIndex(dgwMatches, fixtures);
  const f = extractLagFeatures(idx, {
    playerId: 10, teamId: 1, opponentId: 2, wasHome: true, cutoffEvent: 4,
    targetKickoffTime: '2026-08-25T19:45:00Z',
  });
  assert.equal(idx.teamMatchStats.get(1)?.length, 3, 'DGW must produce 2 separate team-match entries + GW2 = 3 total');
  assert.ok(Math.abs(f.teamXGRoll5 - 1.5) < 1e-6, `Expected per-match mean teamXGRoll5=1.5, got ${f.teamXGRoll5}`);
  assert.deepEqual(idx.teamCompletedGws.get(1), [1, 2], 'teamCompletedGws must deduplicate DGW event numbers');
});
