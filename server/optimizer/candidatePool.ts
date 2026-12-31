/**
 * Candidate pool selector for the HiGHS MILP transfer optimizer.
 * Keeps ~150 players while guaranteeing:
 *  - All owned squad players (so retaining the current squad is always feasible)
 *  - Best xPts and best xPts/£ per (position, price band)
 *  - 2 cheapest playable players per (club, position)
 *  - Cheapest bench fodder per position EVEN IF xPts === 0 (fixes Defect 3)
 */
import type { PlayerPrediction, Position } from '../../src/types/fpl';
import { toTenths } from './money';

const POSITIONS: Position[] = ['GKP', 'DEF', 'MID', 'FWD'];

// Price bands in integer tenths of £1m
const PRICE_BANDS_TENTHS: Array<{ min: number; max: number }> = [
  { min: 0, max: 45 },
  { min: 46, max: 60 },
  { min: 61, max: 80 },
  { min: 81, max: 100 },
  { min: 101, max: 999 },
];

export function getHorizonXPtsSum(p: PlayerPrediction, horizonGWs: number, discount = 1): number {
  let sum = 0;
  for (let w = 0; w < horizonGWs; w++) {
    const xw =
      p.horizonGwXPts && p.horizonGwXPts[w] !== undefined
        ? p.horizonGwXPts[w]
        : w === 0
          ? p.nextGwXPts
          : p.fiveGwXPts / Math.max(1, Math.min(5, horizonGWs));
    sum += xw * Math.pow(discount, w);
  }
  return sum;
}

export interface CandidatePoolResult {
  candidates: PlayerPrediction[];
  ownedIds: Set<number>;
}

export function buildMilpCandidatePool(params: {
  squadPlayers: PlayerPrediction[];
  allPlayers: PlayerPrediction[];
  horizonGWs: number;
  discount?: number;
  maxPoolSize?: number;
}): CandidatePoolResult {
  const { squadPlayers, allPlayers, horizonGWs, discount = 0.9, maxPoolSize = 150 } = params;
  const ownedIds = new Set<number>(squadPlayers.map((p) => p.id));
  const selected = new Map<number, PlayerPrediction>();

  // 1. Always keep every owned player
  for (const p of squadPlayers) selected.set(p.id, p);

  // Precompute discounted horizon score and price in tenths
  const scoreById = new Map<number, number>();
  const priceTById = new Map<number, number>();
  for (const p of allPlayers) {
    scoreById.set(p.id, getHorizonXPtsSum(p, horizonGWs, discount));
    priceTById.set(p.id, toTenths(p.price));
  }
  const sc = (p: PlayerPrediction) => scoreById.get(p.id) ?? 0;
  const pr = (p: PlayerPrediction) => priceTById.get(p.id) ?? toTenths(p.price);

  const byPos = new Map<Position, PlayerPrediction[]>();
  for (const pos of POSITIONS) byPos.set(pos, []);
  for (const p of allPlayers) {
    const arr = byPos.get(p.position);
    if (arr) arr.push(p);
  }

  // Track guaranteed fodder / cheapest playable IDs so maxPoolSize trimming never drops them
  const protectedIds = new Set<number>(ownedIds);

  // 2. Cheapest bench fodder per position (even with 0.0 xPts) — fixes Defect 3
  for (const pos of POSITIONS) {
    const pool = [...(byPos.get(pos) ?? [])].sort((a, b) => pr(a) - pr(b) || sc(b) - sc(a));
    for (const p of pool.slice(0, 3)) {
      selected.set(p.id, p);
      protectedIds.add(p.id);
    }
  }

  // 3. 2 cheapest playable players per (club, position)
  const byClubPos = new Map<string, PlayerPrediction[]>();
  for (const p of allPlayers) {
    if (sc(p) <= 0.1 && (p.pPlay ?? 0) <= 0.05) continue;
    const key = `${p.teamId}:${p.position}`;
    const arr = byClubPos.get(key);
    if (arr) arr.push(p);
    else byClubPos.set(key, [p]);
  }
  for (const grp of byClubPos.values()) {
    grp.sort((a, b) => pr(a) - pr(b) || sc(b) - sc(a));
    for (const p of grp.slice(0, 2)) {
      selected.set(p.id, p);
    }
  }

  // 4. Best xPts and best xPts/£ per (position, price band)
  const perBandTop = 4;
  for (const pos of POSITIONS) {
    const pool = byPos.get(pos) ?? [];
    for (const band of PRICE_BANDS_TENTHS) {
      const inBand = pool.filter((p) => {
        const pt = pr(p);
        return pt >= band.min && pt <= band.max;
      });
      if (inBand.length === 0) continue;

      const byScore = [...inBand].sort((a, b) => sc(b) - sc(a) || pr(a) - pr(b));
      for (const p of byScore.slice(0, perBandTop)) {
        selected.set(p.id, p);
        if (sc(p) > 0) protectedIds.add(p.id);
      }

      const byValue = [...inBand].sort((a, b) => {
        const va = pr(a) > 0 ? sc(a) / pr(a) : 0;
        const vb = pr(b) > 0 ? sc(b) / pr(b) : 0;
        return vb - va || sc(b) - sc(a);
      });
      for (const p of byValue.slice(0, Math.max(2, perBandTop - 1))) {
        selected.set(p.id, p);
      }
    }
  }

  // 5. Global top xPts per position to guarantee coverage even on small/skewed pools
  const topGlobal: Record<Position, number> = { GKP: 8, DEF: 18, MID: 24, FWD: 14 };
  for (const pos of POSITIONS) {
    const sorted = [...(byPos.get(pos) ?? [])].sort((a, b) => sc(b) - sc(a) || pr(a) - pr(b));
    for (const p of sorted.slice(0, topGlobal[pos])) {
      selected.set(p.id, p);
    }
  }

  // Trim strictly non-protected extras if above maxPoolSize
  let candidates = Array.from(selected.values());
  if (candidates.length > maxPoolSize) {
    const mustKeep = candidates.filter((p) => protectedIds.has(p.id));
    const optional = candidates
      .filter((p) => !protectedIds.has(p.id))
      .sort((a, b) => sc(b) - sc(a) || pr(a) - pr(b));
    const slots = Math.max(0, maxPoolSize - mustKeep.length);
    candidates = [...mustKeep, ...optional.slice(0, slots)];
  }

  return { candidates, ownedIds };
}
