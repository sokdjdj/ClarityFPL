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

test('Audit Fix: applyGbdtMinutesBlend and applyGbdtResidualAdjustment preserve FPL availability flags', () => {
  // Always predicts sigmoid(2.2) ≈ 0.9002 for a healthy starter
  const alwaysHigh: GbdtEnsembleJson = {
    version: 'audit-test',
    task: 'binary',
    featureNames: Array.from({ length: 28 }, (_, i) => `f${i}`),
    baselinePrediction: 2.2,
    trees: [],
  };
  const minBundle: GbdtMinutesBundle = {
    started: { alpha: 0.75, model: alwaysHigh },
    played60: { alpha: 0.75, model: alwaysHigh },
    played: { alpha: 0.75, model: alwaysHigh },
  };
  const feats = new Array<number>(28).fill(0);
  // 50% doubtful player whose base logistic probabilities were pre-scaled by availFactor=0.5
  feats[2] = 0.45;
  feats[3] = 0.40;
  feats[4] = 0.47;
  feats[5] = 38;

  const blended = (applyGbdtMinutesBlend as any)(
    minBundle,
    feats,
    { pStart: 0.45, p60Plus: 0.40, pPlay: 0.47 },
    0.93,
    0.5,
  );
  assert.ok(blended.pPlay <= 0.50, `Doubtful 50% player pPlay must stay <= 0.50, got ${blended.pPlay}`);
  assert.ok(blended.pStart <= 0.50, `Doubtful 50% player pStart must stay <= 0.50, got ${blended.pStart}`);
  assert.ok(blended.p60Plus <= 0.50, `Doubtful 50% player p60Plus must stay <= 0.50, got ${blended.p60Plus}`);

  const zeroed = (applyGbdtMinutesBlend as any)(
    minBundle,
    feats,
    { pStart: 0, p60Plus: 0, pPlay: 0 },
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
  const fullAdj = (applyGbdtResidualAdjustment as any)(resBundle, 'MID', 4.0, rFeats, 1.0);
  const halfAdj = (applyGbdtResidualAdjustment as any)(resBundle, 'MID', 4.0, rFeats, 0.5);
  const zeroAdj = (applyGbdtResidualAdjustment as any)(resBundle, 'MID', 4.0, rFeats, 0.0);
  assert.ok(Math.abs(fullAdj - 4.6) < 1e-9);
  assert.ok(Math.abs(halfAdj - 4.3) < 1e-9, `Expected half-scaled delta 4.3, got ${halfAdj}`);
  assert.ok(Math.abs(zeroAdj - 4.0) < 1e-9, `Expected zero delta 4.0, got ${zeroAdj}`);
});
