import test from 'node:test';
import assert from 'node:assert/strict';
import {
  predictGbdtBinary,
  predictGbdtRaw,
  predictGbdtRegression,
  type GbdtEnsembleJson,
} from './gbdtInference';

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
