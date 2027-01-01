/**
 * Zero-dependency TypeScript evaluator for exported Python HistGradientBoosting
 * (LightGBM-style histogram leaf-wise GBDT) JSON tree ensembles.
 */
export interface GbdtNodeJson {
  isLeaf: boolean;
  value: number;
  featureIdx: number;
  threshold: number;
  left: number;
  right: number;
  missingLeft: boolean;
}

export interface GbdtTreeJson {
  nodes: GbdtNodeJson[];
}

export interface GbdtEnsembleJson {
  version: string;
  task: 'binary' | 'regression';
  featureNames: string[];
  baselinePrediction: number;
  trees: GbdtTreeJson[];
}

function sigmoid(z: number): number {
  if (z >= 35) return 1;
  if (z <= -35) return 0;
  return 1 / (1 + Math.exp(-z));
}

export function predictGbdtRaw(model: GbdtEnsembleJson, features: ArrayLike<number>): number {
  let sum = model.baselinePrediction;
  const trees = model.trees;
  for (let t = 0; t < trees.length; t++) {
    const nodes = trees[t].nodes;
    let idx = 0;
    while (idx >= 0 && idx < nodes.length) {
      const n = nodes[idx];
      if (n.isLeaf) {
        sum += n.value;
        break;
      }
      const x = features[n.featureIdx];
      const goLeft = Number.isNaN(x) ? n.missingLeft : x <= n.threshold;
      idx = goLeft ? n.left : n.right;
    }
  }
  return sum;
}

export function predictGbdtBinary(model: GbdtEnsembleJson, features: ArrayLike<number>): number {
  return sigmoid(predictGbdtRaw(model, features));
}

export function predictGbdtRegression(model: GbdtEnsembleJson, features: ArrayLike<number>): number {
  return predictGbdtRaw(model, features);
}
