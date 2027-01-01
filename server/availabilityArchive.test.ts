import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  deriveAvailabilityFactorFromRecord,
  extractAvailabilityFeatureMap,
  sha256Buffer,
  verifyArchiveChecksumAndTimestamps,
  type AvailabilityElementRecord,
  type AvailabilitySeasonArchive,
} from './availabilityArchive';

test('Task 0: deriveAvailabilityFactorFromRecord handles explicit chance and null-chance status fallbacks', () => {
  const base: AvailabilityElementRecord = {
    status: 'a', chance: null, news: '', sel: 10, trIn: 0, trOut: 0, penOrder: null, cost: 6.0,
  };
  assert.equal(deriveAvailabilityFactorFromRecord(null), 1.0);
  assert.equal(deriveAvailabilityFactorFromRecord({ ...base, status: 'a', chance: null }), 1.0);
  assert.equal(deriveAvailabilityFactorFromRecord({ ...base, status: 'd', chance: null }), 0.5);
  assert.equal(deriveAvailabilityFactorFromRecord({ ...base, status: 'i', chance: null }), 0.0);
  assert.equal(deriveAvailabilityFactorFromRecord({ ...base, status: 's', chance: null }), 0.0);
  assert.equal(deriveAvailabilityFactorFromRecord({ ...base, status: 'u', chance: null }), 0.0);
  assert.equal(deriveAvailabilityFactorFromRecord({ ...base, status: 'n', chance: null }), 0.0);
  assert.equal(deriveAvailabilityFactorFromRecord({ ...base, status: 'd', chance: 75 }), 0.75);
  assert.equal(deriveAvailabilityFactorFromRecord({ ...base, status: 'i', chance: 25 }), 0.25);
  assert.equal(deriveAvailabilityFactorFromRecord({ ...base, status: 'a', chance: 0 }), 0.0);
});

test('Task 0: extractAvailabilityFeatureMap bounds transfer velocity and encodes status/penalties', () => {
  const rec: AvailabilityElementRecord = {
    status: 'd', chance: 50, news: 'Knock - 50% chance', sel: 0.01, trIn: 50_000, trOut: 100_000, penOrder: 1, cost: 7.5,
  };
  const f = extractAvailabilityFeatureMap(rec, 10_000_000, 6.0);
  assert.equal(f.availChance, 0.5);
  assert.equal(f.statusD, 1);
  assert.equal(f.statusA, 0);
  assert.equal(f.hasNews, 1);
  assert.equal(f.penaltiesOrder, 1.0);
  assert.equal(f.currentPrice, 7.5);
  assert.ok(f.netTransfersPerOwner >= -1.0 && f.netTransfersPerOwner <= 2.0);
  assert.ok(f.transfersOutPerOwner >= 0 && f.transfersOutPerOwner <= 1.0);
});

test('Task 0: verifyArchiveChecksumAndTimestamps rejects SHA-256 tamper and post-deadline leakage', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fplcache-test-'));
  try {
    const cleanObj: AvailabilitySeasonArchive = {
      repo: 'Randdalf/fplcache',
      commit: 'd6f7bacdabb7f86683a05e2250b97272c3f2e575',
      season: '2024/25',
      variant: 'near',
      gwCount: 1,
      gws: {
        '5': {
          gw: 5,
          snapshotPath: 'cache/2024/9/21/0620.json.xz',
          snapshotIso: '2024-09-21T06:20:00Z',
          deadlineIso: '2024-09-21T10:00:00Z',
          hoursBeforeDeadline: 3.67,
          totalPlayers: 10_000_000,
          byCode: {},
        },
      },
    };
    const fp = path.join(tmpDir, 'clean.json');
    const buf = Buffer.from(JSON.stringify(cleanObj));
    fs.writeFileSync(fp, buf);
    const sha = sha256Buffer(buf);
    const ok = verifyArchiveChecksumAndTimestamps(fp, sha);
    assert.equal(ok.gwCount, 1);

    assert.throws(() => verifyArchiveChecksumAndTimestamps(fp, 'deadbeef'), /SHA-256 mismatch/);

    const leakObj: AvailabilitySeasonArchive = {
      ...cleanObj,
      gws: {
        '5': {
          ...cleanObj.gws['5'],
          snapshotIso: '2024-09-21T10:00:00Z', // equal to deadline -> forbidden!
        },
      },
    };
    const leakFp = path.join(tmpDir, 'leak.json');
    const leakBuf = Buffer.from(JSON.stringify(leakObj));
    fs.writeFileSync(leakFp, leakBuf);
    assert.throws(() => verifyArchiveChecksumAndTimestamps(leakFp, sha256Buffer(leakBuf)), /leakage guard failed/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
