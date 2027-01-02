/**
 * Perturbed-Input MILP Sensitivity Analysis (Phase 3.2 — Sertalp Cay / Solio Style).
 *
 * Replaces post-hoc noise on fixed deterministic plans with N true perturbed HiGHS MILP
 * re-solves using team-correlated + player-idiosyncratic shocks to BOTH xPts and pStart/minutes.
 *
 * Latency budget: single-best solves (maxAlternatives=1), tightened Pareto pool (<=60),
 * mip_rel_gap=0.015, per-solve limit 0.25s, hard wall-clock budget 4.2s (interactive N=50).
 */
import type { Highs } from 'highs';
import type { PlayerPrediction } from '../../src/types/fpl';
import { solveFplMilpWithInstance, type MilpParams } from './milpSolver';
import { buildMilpCandidatePool } from './candidatePool';

export interface MilpSensitivityResult {
  drawsCompleted: number;
  drawsRequested: number;
  elapsedMs: number;
  horizonGWs: number;
  poolSize: number;
  /** Map from week0Key (`B:...|S:...`) -> selection frequency in [0, 100]. */
  actionRobustnessPct: Map<string, number>;
  /** Map from captain playerId -> selection frequency in [0, 100]. */
  captainRobustnessPct: Map<number, number>;
  /** Fragile if best action appears in < 35% of perturbed solves or deterministic edge < 0.5 xPts. */
  isActionFragile: (week0Key: string, gainVsRoll?: number) => boolean;
}

function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNormal(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function runMilpSensitivityAnalysis(
  highs: Highs,
  params: MilpParams,
  opts?: {
    draws?: number; // 50 interactive, 100 deep CLI
    seed?: number;
    maxTotalMs?: number;
    maxPoolSize?: number;
    teamShockSd?: number;
    xPtsNoiseScale?: number;
  },
): MilpSensitivityResult {
  const t0 = Date.now();
  const drawsRequested = Math.max(5, Math.min(200, Math.round(opts?.draws ?? 50)));
  const maxTotalMs = opts?.maxTotalMs ?? 4200;
  const maxPoolSize = Math.max(15, Math.round(opts?.maxPoolSize ?? params.maxPoolSize ?? 120));
  const teamShockSd = opts?.teamShockSd ?? 0.45;
  const xPtsNoiseScale = opts?.xPtsNoiseScale ?? 0.5;
  const rng = makeRng(opts?.seed ?? 20270101);
  const H = Math.max(3, Math.min(8, Math.round(params.horizonGWs ?? 6)));
  const delta = params.discount ?? 0.9;

  // Pre-prune pool ONCE so all N solves operate on the exact same compact Pareto set
  const { candidates: basePool } = buildMilpCandidatePool({
    squadPlayers: params.squadPlayers,
    allPlayers: params.allPlayers,
    horizonGWs: H,
    discount: delta,
    maxPoolSize,
  });
  const teamIds = Array.from(new Set(basePool.map((p) => p.teamId)));
  const ownedIds = new Set(params.squadPlayers.map((p) => p.id));

  const actionCounts = new Map<string, number>();
  const captainCounts = new Map<number, number>();
  let drawsCompleted = 0;

  for (let d = 0; d < drawsRequested; d++) {
    if (d > 0 && Date.now() - t0 >= maxTotalMs) break;

    const teamShock = new Map<string, number>();
    for (let w = 0; w < H; w++) {
      for (const tid of teamIds) teamShock.set(`${w}:${tid}`, randNormal(rng) * teamShockSd);
    }

    const perturbedPool: PlayerPrediction[] = basePool.map((p) => {
      const baseH = p.horizonGwXPts
        ? Array.from({ length: H }, (_, w) => p.horizonGwXPts![w] ?? p.nextGwXPts)
        : Array.from({ length: H }, () => p.nextGwXPts);
      const baseP = p.horizonPPlay
        ? Array.from({ length: H }, (_, w) => p.horizonPPlay![w] ?? p.pPlay)
        : Array.from({ length: H }, () => p.pPlay);

      const newH: number[] = [];
      const newP: number[] = [];
      for (let w = 0; w < H; w++) {
        const bp = baseP[w];
        const bx = baseH[w];
        if (bx <= 0.01 || bp <= 0.005) {
          newH.push(0);
          newP.push(0);
          continue;
        }
        // Perturb both minutes/pStart availability AND expected points (correlated by team)
        const minJitter = Math.max(0.15, Math.min(1.0, bp + randNormal(rng) * 0.08));
        const minScale = bp > 0.05 ? Math.max(0.55, Math.min(1.25, minJitter / bp)) : 1;
        const sd = Math.min(2.4, Math.sqrt(Math.max(0.5, bx)) * xPtsNoiseScale);
        const shock = (teamShock.get(`${w}:${p.teamId}`) ?? 0) + randNormal(rng) * sd;
        const px = Math.max(0, Math.min(25, bx * minScale + shock * 0.35));
        newH.push(px);
        newP.push(minJitter);
      }

      return {
        ...p,
        nextGwXPts: newH[0],
        fiveGwXPts: newH.slice(0, Math.min(5, H)).reduce((s, v) => s + v, 0),
        horizonGwXPts: newH,
        horizonPPlay: newP,
        pPlay: newP[0],
      };
    });

    const perturbedSquad = perturbedPool.filter((p) => ownedIds.has(p.id));
    if (perturbedSquad.length < 11) continue;

    const sol = solveFplMilpWithInstance(highs, {
      ...params,
      squadPlayers: perturbedSquad,
      allPlayers: perturbedPool,
      horizonGWs: H,
      maxPoolSize,
      maxAlternatives: 1,
      timeLimitSec: 0.35,
      mode: 'normal',
    });

    const cand = sol.candidates[0];
    if (!cand) continue;
    drawsCompleted++;
    actionCounts.set(cand.week0Key, (actionCounts.get(cand.week0Key) ?? 0) + 1);
    const capId = cand.weekPlans[0]?.captainId ?? 0;
    if (capId > 0) captainCounts.set(capId, (captainCounts.get(capId) ?? 0) + 1);
  }

  const denom = Math.max(1, drawsCompleted);
  const actionRobustnessPct = new Map<string, number>();
  for (const [k, c] of actionCounts.entries()) {
    actionRobustnessPct.set(k, Math.round((c / denom) * 1000) / 10);
  }
  const captainRobustnessPct = new Map<number, number>();
  for (const [cid, c] of captainCounts.entries()) {
    captainRobustnessPct.set(cid, Math.round((c / denom) * 1000) / 10);
  }

  return {
    drawsCompleted,
    drawsRequested,
    elapsedMs: Date.now() - t0,
    horizonGWs: H,
    poolSize: basePool.length,
    actionRobustnessPct,
    captainRobustnessPct,
    isActionFragile: (week0Key: string, gainVsRoll?: number) => {
      const pct = actionRobustnessPct.get(week0Key) ?? 0;
      if (pct < 35) return true;
      if (gainVsRoll !== undefined && gainVsRoll > 0 && gainVsRoll < 0.5) return true;
      return false;
    },
  };
}
