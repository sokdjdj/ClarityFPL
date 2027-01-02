import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  assertRequiredReplayFiles,
  computeSeasonModelHash,
  resolveRequestedReplaySeasons,
} from '../../scripts/replay-manager';
import {
  evaluatePlannerGate,
  gwClusterBootstrapSumCI,
  type BaselineJson,
} from '../../scripts/planner-gate';

test('Phase 0: replay-manager assertRequiredReplayFiles fails loudly when cache files are missing', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'clarity-replay-missing-'));
  try {
    assert.throws(
      () => assertRequiredReplayFiles(tmpDir, ['2425', '2526']),
      (err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        return (
          /Missing required replay files/i.test(msg) &&
          msg.includes('vaastav-2425-gw.csv') &&
          msg.includes('fplcache-avail-2526.json') &&
          msg.includes('ml-minutes-eval2526.json') &&
          msg.includes('ml-horizon-eval2425.json') &&
          msg.includes('ml-residuals-eval2526.json')
        );
      },
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Phase 0 audit: assertRequiredReplayFiles for 2526 also requires prior-season 2425 CSVs', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'clarity-replay-2526-'));
  try {
    assert.throws(
      () => assertRequiredReplayFiles(tmpDir, ['2526']),
      (err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        return (
          msg.includes('vaastav-2324-gw.csv') &&
          msg.includes('vaastav-2425-gw.csv') &&
          msg.includes('vaastav-2425-teams.csv') &&
          msg.includes('vaastav-2526-gw.csv')
        );
      },
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Phase 0 audit: resolveRequestedReplaySeasons fails loudly on unrecognized --season filter', () => {
  assert.deepEqual(resolveRequestedReplaySeasons(null), ['2425', '2526']);
  assert.deepEqual(resolveRequestedReplaySeasons('2025/26'), ['2526']);
  assert.deepEqual(resolveRequestedReplaySeasons('2025-26'), ['2526']);
  assert.deepEqual(resolveRequestedReplaySeasons('2425'), ['2425']);
  assert.throws(() => resolveRequestedReplaySeasons('2026/27'), /Unrecognized --season/i);
  assert.throws(() => resolveRequestedReplaySeasons('bogus'), /Unrecognized --season/i);
});

test('Phase 0 audit: computeSeasonModelHash is isolated per season', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'clarity-replay-hash-'));
  try {
    const write = (name: string, content: string) => fs.writeFileSync(path.join(tmpDir, name), content);
    for (const slug of ['2425', '2526'] as const) {
      write(`fplcache-avail-${slug}.json`, `avail-${slug}-v1`);
      write(`ml-minutes-eval${slug}.json`, `min-${slug}-v1`);
      write(`ml-horizon-eval${slug}.json`, `hz-${slug}-v1`);
      write(`ml-residuals-eval${slug}.json`, `res-${slug}-v1`);
    }
    const h25Before = computeSeasonModelHash(tmpDir, '2526');
    const h25Repeat = computeSeasonModelHash(tmpDir, '2526');
    assert.equal(h25Before, h25Repeat);

    // Changing 2425 must NOT change 2526's cache key
    write('fplcache-avail-2425.json', 'avail-2425-v2');
    assert.equal(computeSeasonModelHash(tmpDir, '2526'), h25Before);

    // Changing 2526 MUST change 2526's cache key
    write('fplcache-avail-2526.json', 'avail-2526-v2');
    assert.notEqual(computeSeasonModelHash(tmpDir, '2526'), h25Before);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Phase 2/3 gate: gwClusterBootstrapSumCI is deterministic and evaluatePlannerGate enforces tuning & correctness rules', () => {
  const deltas = [1, 2, 1.5, 0.5, 2.5, 1.2, 0.8, 1.8];
  const ci1 = gwClusterBootstrapSumCI(deltas, 2000, 42);
  const ci2 = gwClusterBootstrapSumCI(deltas, 2000, 42);
  assert.deepEqual(ci1, ci2);
  assert.ok(ci1.ciLow > 0 && ci1.ciHigh >= ci1.mean && ci1.ciLow <= ci1.mean);

  const mkBase = (pts24: number[], pts25: number[], ms = 1000): BaselineJson => ({
    generatedAt: '2027-01-02T00:00:00Z',
    slices: [
      {
        season: '2024/25', chipMode: 'no_chips', squadIdx: 0, squadName: 's0',
        totalPts: pts24.reduce((a, b) => a + b, 0), totalHits: 0, totalTransfers: 0, totalCapPts: 0,
        chipCounts: { wildcard: 0, freehit: 0, bboost: 0, tcaptain: 0 },
        gwNetPts: pts24.map((v, i) => ({ gw: i + 4, netPts: v, solveMs: ms, fallback: false })),
        solveMs: pts24.map(() => ms), fallbackCount: 0,
      },
      {
        season: '2025/26', chipMode: 'no_chips', squadIdx: 0, squadName: 's0',
        totalPts: pts25.reduce((a, b) => a + b, 0), totalHits: 0, totalTransfers: 0, totalCapPts: 0,
        chipCounts: { wildcard: 0, freehit: 0, bboost: 0, tcaptain: 0 },
        gwNetPts: pts25.map((v, i) => ({ gw: i + 4, netPts: v, solveMs: ms, fallback: false })),
        solveMs: pts25.map(() => ms), fallbackCount: 0,
      },
    ],
  });

  const base = mkBase([50, 50, 50, 50, 50], [50, 50, 50, 50, 50], 1000);
  const better = mkBase([52, 51, 53, 52, 51], [51, 52, 52, 51, 53], 900);
  const mixed = mkBase([52, 52, 52, 52, 52], [49, 49, 49, 49, 49], 900);
  const slower = mkBase([52, 52, 52, 52, 52], [52, 52, 52, 52, 52], 1500);

  assert.equal(evaluatePlannerGate(base, better, { mode: 'tuning', chipMode: 'no_chips', draws: 1000 }).passed, true);
  assert.equal(evaluatePlannerGate(base, mixed, { mode: 'tuning', chipMode: 'no_chips', draws: 1000 }).passed, false);
  assert.equal(evaluatePlannerGate(base, slower, { mode: 'tuning', chipMode: 'no_chips', draws: 1000 }).passed, false);
  assert.equal(evaluatePlannerGate(base, mixed, { mode: 'correctness', chipMode: 'no_chips', draws: 1000 }).passed, false);
});
