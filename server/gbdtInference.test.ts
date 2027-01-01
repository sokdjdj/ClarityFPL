import test from 'node:test';
import assert from 'node:assert/strict';
import {
  predictGbdtBinary,
  predictGbdtRaw,
  predictGbdtRegression,
  type GbdtEnsembleJson,
} from './gbdtInference';
import {
  applyGbdtMinutesBlend,
  applyGbdtResidualAdjustment,
  HORIZON_MINUTES_FEATURES,
  loadGbdtHorizonMinutesModel,
  loadGbdtMinutesModel,
  loadGbdtResidualsModel,
  MINUTES_SET_A_FEATURES,
  type GbdtMinutesBundle,
  type GbdtResidualsBundle,
} from './models/index';

const sampleBinaryModel: GbdtEnsembleJson = {
  version: 'test-1',
  task: 'binary',
  featureNames: ['f0', 'f1'],
  baselinePrediction: -0.2,
  trees: [
    {
      nodes: [
        { isLeaf: false, value: 0, featureIdx: 0, threshold: 0.5, left: 1, right: 2, missingLeft: true },
        { isLeaf: true, value: -1.0, featureIdx: 0, threshold: 0, left: -1, right: -1, missingLeft: false },
        { isLeaf: false, value: 0, featureIdx: 1, threshold: 10, left: 3, right: 4, missingLeft: false },
        { isLeaf: true, value: 0.4, featureIdx: 0, threshold: 0, left: -1, right: -1, missingLeft: false },
        { isLeaf: true, value: 1.5, featureIdx: 0, threshold: 0, left: -1, right: -1, missingLeft: false },
      ],
    },
  ],
};

test('Phase 2.1: GbdtInference evaluates splits, missing values (NaN), and sigmoid accurately', () => {
  assert.ok(Math.abs(predictGbdtRaw(sampleBinaryModel, [0.2, 15]) - (-1.2)) < 1e-9);
  assert.ok(Math.abs(predictGbdtRaw(sampleBinaryModel, [NaN, 15]) - (-1.2)) < 1e-9); // missingLeft=true
  assert.ok(Math.abs(predictGbdtRaw(sampleBinaryModel, [0.8, 5]) - 0.2) < 1e-9);
  assert.ok(Math.abs(predictGbdtRaw(sampleBinaryModel, [0.8, NaN]) - 1.3) < 1e-9); // missingLeft=false
  const p = predictGbdtBinary(sampleBinaryModel, [0.8, 12]);
  assert.ok(Math.abs(p - 1 / (1 + Math.exp(-1.3))) < 1e-9);
  const reg: GbdtEnsembleJson = { ...sampleBinaryModel, task: 'regression' };
  assert.ok(Math.abs(predictGbdtRegression(reg, [0.8, 12]) - 1.3) < 1e-9);
});

test('Task 2: applyGbdtMinutesBlend hard-gates 0% availability and blends availability-aware models without double-multiplying', () => {
  // Availability-aware model directly predicts sigmoid(0.0) = 0.50 when given a 50% doubtful player's flags
  const availAwareModel: GbdtEnsembleJson = {
    version: 'v6-test',
    task: 'binary',
    featureNames: Array.from({ length: 35 }, (_, i) => `f${i}`),
    baselinePrediction: 0.0,
    trees: [],
  };
  const minBundle: GbdtMinutesBundle = {
    started: { alpha: 0.75, model: availAwareModel },
    played60: { alpha: 0.75, model: availAwareModel },
    played: { alpha: 0.75, model: availAwareModel },
  };
  const feats = new Array<number>(35).fill(0);
  feats[2] = 0.45;
  feats[3] = 0.40;
  feats[4] = 0.47;
  feats[5] = 38;

  const blended = applyGbdtMinutesBlend(
    minBundle,
    feats,
    { pStart: 0.45, p60Plus: 0.40, pPlay: 0.47 },
    0.93,
    0.5,
  );
  // Direct blend WITHOUT multiplying by 0.5 a second time:
  // pStart = 0.25 * 0.45 + 0.75 * 0.50 = 0.4875 (NOT 0.24375!)
  assert.ok(Math.abs(blended.pStart - 0.4875) < 1e-6, `Expected direct blend 0.4875, got ${blended.pStart}`);
  assert.ok(Math.abs(blended.pPlay - 0.4925) < 1e-6, `Expected direct blend 0.4925, got ${blended.pPlay}`);
  assert.ok(Math.abs(blended.p60Plus - 0.475) < 1e-6, `Expected direct blend 0.475, got ${blended.p60Plus}`);

  const zeroed = applyGbdtMinutesBlend(
    minBundle,
    feats,
    { pStart: 0.45, p60Plus: 0.40, pPlay: 0.47 },
    0.93,
    0,
  );
  assert.deepEqual(zeroed, { pStart: 0, p60Plus: 0, pPlay: 0 });

  // Residual adjustment scales delta by availFactor
  const resModel: GbdtEnsembleJson = {
    version: 'audit-res',
    task: 'regression',
    featureNames: Array.from({ length: 55 }, (_, i) => `r${i}`),
    baselinePrediction: 1.0,
    trees: [],
  };
  const resBundle: GbdtResidualsBundle = {
    MID: { weight: 0.6, model: resModel },
  };
  const rFeats = new Array<number>(55).fill(0);
  const fullAdj = applyGbdtResidualAdjustment(resBundle, 'MID', 4.0, rFeats, 1.0);
  const halfAdj = applyGbdtResidualAdjustment(resBundle, 'MID', 4.0, rFeats, 0.5);
  const zeroAdj = applyGbdtResidualAdjustment(resBundle, 'MID', 4.0, rFeats, 0.0);
  assert.ok(Math.abs(fullAdj - 4.6) < 1e-9);
  assert.ok(Math.abs(halfAdj - 4.3) < 1e-9, `Expected half-scaled delta 4.3, got ${halfAdj}`);
  assert.ok(Math.abs(zeroAdj - 4.0) < 1e-9, `Expected zero delta 4.0, got ${zeroAdj}`);
});

test('Audit contract: shipped production GBDT models match canonical feature schemas and produce finite outputs', () => {
  const minBundle = loadGbdtMinutesModel();
  assert.ok(minBundle, 'server/models/gbdt-minutes.json must exist and load');
  for (const head of ['started', 'played60', 'played'] as const) {
    const entry: { alpha: number; model: GbdtEnsembleJson } | undefined = minBundle[head];
    assert.ok(entry, `minutes bundle missing ${head}`);
    assert.deepEqual(
      entry.model.featureNames,
      [...MINUTES_SET_A_FEATURES],
      `minutes.${head} featureNames must match canonical MINUTES_SET_A_FEATURES`,
    );
    const x = new Array<number>(MINUTES_SET_A_FEATURES.length).fill(0);
    x[2] = 0.8; x[3] = 0.72; x[4] = 0.88; x[5] = 74; x[28] = 1.0; x[29] = 1;
    const p = predictGbdtBinary(entry.model, x);
    assert.ok(Number.isFinite(p) && p >= 0 && p <= 1, `minutes.${head} prediction out of [0,1]: ${p}`);
  }
  const zeroVec = new Array<number>(MINUTES_SET_A_FEATURES.length).fill(0);
  assert.deepEqual(
    applyGbdtMinutesBlend(minBundle, zeroVec, { pStart: 0.8, p60Plus: 0.72, pPlay: 0.88 }, 0.93, 0),
    { pStart: 0, p60Plus: 0, pPlay: 0 },
  );

  const hzBundle = loadGbdtHorizonMinutesModel();
  assert.ok(hzBundle, 'server/models/gbdt-horizon-minutes.json must exist and load');
  assert.equal(hzBundle.h2, undefined, 'h2 failed Rule 3 on 2024/25 and must not be shipped');
  assert.equal(hzBundle.h34, undefined, 'h34 failed Rule 3 on 2024/25 and must not be shipped');
  assert.ok(hzBundle.h56, 'h56 passed dual-season Rule 3 and must be shipped');
  for (const head of ['started', 'played60', 'played'] as const) {
    const entry: { alpha: number; model: GbdtEnsembleJson } | undefined = hzBundle.h56[head];
    assert.ok(entry, `h56 bundle missing ${head}`);
    assert.deepEqual(
      entry.model.featureNames,
      [...HORIZON_MINUTES_FEATURES],
      `h56.${head} featureNames must match canonical HORIZON_MINUTES_FEATURES`,
    );
    const x = new Array<number>(HORIZON_MINUTES_FEATURES.length).fill(0);
    x[2] = 4; x[3] = 0.65; x[4] = 0.58; x[5] = 0.75; x[6] = 60; x[8] = 1; x[9] = 1; x[10] = 1;
    const p = predictGbdtBinary(entry.model, x);
    assert.ok(Number.isFinite(p) && p >= 0 && p <= 1, `h56.${head} prediction out of [0,1]: ${p}`);
  }

  const resBundle = loadGbdtResidualsModel();
  assert.ok(resBundle?.MID, 'server/models/gbdt-residuals.json must keep Rule-3-validated MID model');
  assert.equal(resBundle.MID.model.featureNames.length, 55, 'MID residual must expect exact 55 features');
  const rVal = predictGbdtRegression(resBundle.MID.model, new Array<number>(55).fill(0));
  assert.ok(Number.isFinite(rVal), `MID residual output must be finite, got ${rVal}`);
});
