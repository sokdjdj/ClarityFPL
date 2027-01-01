import test from 'node:test';
import assert from 'node:assert/strict';
import { calculateMatchPoints, elementTypeToPosition, FPL_2026_27_RULES } from './scoringConfig';

test('elementTypeToPosition maps FPL types accurately', () => {
  assert.equal(elementTypeToPosition(1), 'GKP');
  assert.equal(elementTypeToPosition(2), 'DEF');
  assert.equal(elementTypeToPosition(3), 'MID');
  assert.equal(elementTypeToPosition(4), 'FWD');
});

test('2026/27 defensive contribution awards +2 at exact thresholds', () => {
  const base = {
    minutes: 90,
    goalsScored: 0,
    assists: 0,
    cleanSheet: false,
    saves: 0,
    penaltiesSaved: 0,
    goalsConceded: 1,
    penaltiesMissed: 0,
    ownGoals: 0,
    yellowCards: 0,
    redCards: 0,
    bonus: 0,
  };

  // DEF threshold is 10
  assert.equal(calculateMatchPoints({ ...base, position: 'DEF', defensiveContribution: 9 }), 2);
  assert.equal(calculateMatchPoints({ ...base, position: 'DEF', defensiveContribution: 10 }), 4);

  // MID threshold is 12
  assert.equal(calculateMatchPoints({ ...base, position: 'MID', defensiveContribution: 11 }), 2);
  assert.equal(calculateMatchPoints({ ...base, position: 'MID', defensiveContribution: 12 }), 4);

  // FWD threshold is 12
  assert.equal(calculateMatchPoints({ ...base, position: 'FWD', defensiveContribution: 11 }), 2);
  assert.equal(calculateMatchPoints({ ...base, position: 'FWD', defensiveContribution: 12 }), 4);
});

test('2026/27 goal, clean sheet, saves, goals conceded, and cards match official rules', () => {
  // GKP: 90m (2) + CS (4) + 6 saves (2) + pen save (5) + 3 bonus (3) = 16
  assert.equal(
    calculateMatchPoints({
      position: 'GKP',
      minutes: 90,
      goalsScored: 0,
      assists: 0,
      cleanSheet: true,
      saves: 6,
      penaltiesSaved: 1,
      goalsConceded: 0,
      penaltiesMissed: 0,
      ownGoals: 0,
      yellowCards: 0,
      redCards: 0,
      bonus: 3,
      defensiveContribution: 0,
    }),
    16,
  );

  // DEF: 90m (2) + goal (6) + assist (3) + CS (4) + yellow (-1) + defCon 12 (2) = 16
  assert.equal(
    calculateMatchPoints({
      position: 'DEF',
      minutes: 90,
      goalsScored: 1,
      assists: 1,
      cleanSheet: true,
      saves: 0,
      penaltiesSaved: 0,
      goalsConceded: 0,
      penaltiesMissed: 0,
      ownGoals: 0,
      yellowCards: 1,
      redCards: 0,
      bonus: 0,
      defensiveContribution: 12,
    }),
    16,
  );

  // Negative FPL score case: 25m (1) + red (-3) + pen miss (-2) + own goal (-2) = -6
  assert.equal(
    calculateMatchPoints({
      position: 'FWD',
      minutes: 25,
      goalsScored: 0,
      assists: 0,
      cleanSheet: false,
      saves: 0,
      penaltiesSaved: 0,
      goalsConceded: 0,
      penaltiesMissed: 1,
      ownGoals: 1,
      yellowCards: 0,
      redCards: 1,
      bonus: 0,
      defensiveContribution: 0,
    }),
    -6,
  );

  assert.equal(FPL_2026_27_RULES.goalPoints.GKP, 10);
  assert.equal(FPL_2026_27_RULES.goalPoints.MID, 5);
  assert.equal(FPL_2026_27_RULES.goalPoints.FWD, 4);
});

test('squadLimits.legalFormations contains all 8 official FPL formations including 5-2-3', () => {
  const formations = FPL_2026_27_RULES.squadLimits.legalFormations;
  const labels = formations.map((f) => `${f.def}-${f.mid}-${f.fwd}`).sort();
  assert.deepEqual(labels, [
    '3-4-3',
    '3-5-2',
    '4-3-3',
    '4-4-2',
    '4-5-1',
    '5-2-3',
    '5-3-2',
    '5-4-1',
  ]);
  for (const f of formations) {
    assert.ok(f.def >= 3 && f.def <= 5, `def out of range: ${f.def}`);
    assert.ok(f.mid >= 2 && f.mid <= 5, `mid out of range: ${f.mid}`);
    assert.ok(f.fwd >= 1 && f.fwd <= 3, `fwd out of range: ${f.fwd}`);
    assert.equal(f.def + f.mid + f.fwd, 10);
  }
});

test('Phase 0.2: 2026/27 BPS weights match official rules (saves, CBI per 3, no tackled deduction)', () => {
  const bw = FPL_2026_27_RULES.bpsWeights as any;
  assert.equal(bw.saveInsideBox, 3, 'Save inside the box must award 3 BPS');
  assert.equal(bw.saveOutsideBox, 2, 'Save outside the box must award 2 BPS');
  assert.equal(bw.bigChanceSave, 1, 'Big-chance save bonus must be +1 BPS');
  assert.equal(bw.penaltySave, 7, 'Penalty save base BPS must be 7 in 2026/27 (plus +1 big-chance save = 8)');
  assert.equal(bw.penaltySave + bw.bigChanceSave, 8, 'Penalty save + big-chance save must equal 8 incremental BPS');
  assert.equal(bw.cbiPerBps, 3, 'CBI must award 1 BPS per 3 actions (previously 2)');
  assert.equal(bw.tackledDeduction, 0, 'Deduction for being tackled must be removed (0)');
  assert.ok(bw.save >= 2.4 && bw.save <= 2.8, `Blended save BPS (${bw.save}) should reflect inside/outside box mix`);
});
