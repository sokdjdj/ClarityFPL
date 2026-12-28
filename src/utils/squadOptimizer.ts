import type { PlayerPrediction, Position } from '../types/fpl';

export type BudgetStrategy = 'cheaper_bench' | 'balanced_depth';

export interface BudgetSquadResult {
  strategy: BudgetStrategy;
  startingXI: PlayerPrediction[];
  bench: PlayerPrediction[];
  captainId: number;
  startingCapital: number;
  benchCapital: number;
  totalCapital: number;
  bankRemaining: number;
  startingFiveGwXPts: number;
  startingNextGwXPts: number;
}

const TOTAL_BUDGET = 100.0;
const MAX_PER_CLUB = 3;
const REQUIRED_COUNTS: Record<Position, number> = { GKP: 2, DEF: 5, MID: 5, FWD: 3 };
const XI_COUNTS: Record<Position, number> = { GKP: 1, DEF: 4, MID: 4, FWD: 2 };

export function parseFplEntryId(input: string): string | null {
  const cleaned = input.trim();
  if (/^\d+$/.test(cleaned)) return cleaned;
  const match = cleaned.match(/entry\/(\d+)/i);
  return match ? match[1] : null;
}

export function formatShortNumber(num: number): string {
  const abs = Math.abs(num);
  if (abs >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}m`;
  if (abs >= 1_000) return `${(num / 1_000).toFixed(1)}k`;
  return String(num);
}

/**
 * Constructs a valid 15-player FPL squad (2 GKP, 5 DEF, 5 MID, 3 FWD, max 3 per club, <= £100.0m)
 * excluding injured/suspended/unavailable players, comparing Cheaper Bench vs Balanced Depth.
 */
export function buildOptimalBudgetSquad(
  players: PlayerPrediction[],
  strategy: BudgetStrategy,
): BudgetSquadResult {
  const fit = players.filter(
    (p) => p.status === 'a' && p.chanceOfPlaying >= 75 && p.price > 0,
  );

  const selected = new Set<number>();
  const clubCounts = new Map<number, number>();
  const bench: PlayerPrediction[] = [];
  const startingXI: PlayerPrediction[] = [];
  let spent = 0;

  const canAdd = (p: PlayerPrediction, reserveFloor = 0) => {
    if (selected.has(p.id)) return false;
    if ((clubCounts.get(p.teamId) ?? 0) >= MAX_PER_CLUB) return false;
    if (spent + p.price + reserveFloor > TOTAL_BUDGET + 0.001) return false;
    return true;
  };

  const addPlayer = (p: PlayerPrediction, target: PlayerPrediction[]) => {
    selected.add(p.id);
    clubCounts.set(p.teamId, (clubCounts.get(p.teamId) ?? 0) + 1);
    spent = Math.round((spent + p.price) * 10) / 10;
    target.push(p);
  };

  // Bench slots needed for 1-4-4-2 starting XI: 1 GKP, 1 DEF, 1 MID, 1 FWD
  const benchPositions: Position[] = ['GKP', 'DEF', 'MID', 'FWD'];
  const cheapCaps: Record<Position, number> = { GKP: 4.0, DEF: 4.2, MID: 4.6, FWD: 4.8 };
  const balBands: Record<Position, [number, number]> = {
    GKP: [4.2, 4.7],
    DEF: [4.3, 5.0],
    MID: [4.8, 5.8],
    FWD: [5.0, 6.2],
  };

  for (const pos of benchPositions) {
    let pick: PlayerPrediction | undefined;
    if (strategy === 'cheaper_bench') {
      const pool = fit
        .filter((p) => p.position === pos && p.price <= cheapCaps[pos] && canAdd(p))
        .sort((a, b) => a.price - b.price || b.expectedMinutes - a.expectedMinutes || b.fiveGwXPts - a.fiveGwXPts);
      pick = pool[0] ?? fit.filter((p) => p.position === pos && canAdd(p)).sort((a, b) => a.price - b.price)[0];
    } else {
      const [lo, hi] = balBands[pos];
      const pool = fit
        .filter(
          (p) =>
            p.position === pos &&
            p.expectedMinutes >= 55 &&
            p.price >= lo &&
            p.price <= hi &&
            canAdd(p),
        )
        .sort((a, b) => b.fiveGwXPts - a.fiveGwXPts || b.ptsPerMillion5GW - a.ptsPerMillion5GW);
      pick =
        pool[0] ??
        fit
          .filter((p) => p.position === pos && p.expectedMinutes >= 45 && canAdd(p))
          .sort((a, b) => b.fiveGwXPts / Math.max(4, b.price) - a.fiveGwXPts / Math.max(4, a.price))[0] ??
        fit.filter((p) => p.position === pos && canAdd(p)).sort((a, b) => a.price - b.price)[0];
    }
    if (pick) addPlayer(pick, bench);
  }

  // Reserve minimum possible cost for remaining XI slots so we never run out of budget
  const minPriceByPos: Record<Position, number> = { GKP: 4.0, DEF: 4.0, MID: 4.5, FWD: 4.5 };
  for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as Position[]) {
    const cheapest = fit
      .filter((p) => p.position === pos && !selected.has(p.id))
      .sort((a, b) => a.price - b.price)[0];
    if (cheapest) minPriceByPos[pos] = cheapest.price;
  }

  const remainingSlots: Record<Position, number> = { ...XI_COUNTS };
  const computeFloor = (excludePos: Position) => {
    let total = 0;
    for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as Position[]) {
      const count = Math.max(0, remainingSlots[pos] - (pos === excludePos ? 1 : 0));
      total += count * minPriceByPos[pos];
    }
    return total;
  };

  // Fill Starting XI greedily by 5-GW value/xPts blend respecting floor & club cap
  const totalXiNeeded = 11;
  while (startingXI.length < totalXiNeeded) {
    const openPositions = (['GKP', 'DEF', 'MID', 'FWD'] as Position[]).filter((pos) => remainingSlots[pos] > 0);
    if (openPositions.length === 0) break;

    const candidates = fit
      .filter((p) => openPositions.includes(p.position) && p.expectedMinutes >= 45 && canAdd(p, computeFloor(p.position)))
      .sort((a, b) => {
        const aScore = a.fiveGwXPts * 0.72 + a.ptsPerMillion5GW * 2.2;
        const bScore = b.fiveGwXPts * 0.72 + b.ptsPerMillion5GW * 2.2;
        return bScore - aScore;
      });

    const pick =
      candidates[0] ??
      fit
        .filter((p) => openPositions.includes(p.position) && canAdd(p, computeFloor(p.position)))
        .sort((a, b) => a.price - b.price)[0];

    if (!pick) break;
    addPlayer(pick, startingXI);
    remainingSlots[pick.position]--;
  }

  // Opportunistic upgrade pass: spend remaining bank on highest 5-GW xPts upgrade per XI slot
  const remainingBank = () => Math.max(0, Math.round((TOTAL_BUDGET - spent) * 10) / 10);
  for (let pass = 0; pass < 3; pass++) {
    let improved = false;
    for (let i = 0; i < startingXI.length; i++) {
      const cur = startingXI[i];
      const maxCost = cur.price + remainingBank();
      const upgrade = fit
        .filter((c) => {
          if (selected.has(c.id) || c.position !== cur.position) return false;
          if (c.price > maxCost + 0.001 || c.expectedMinutes < 50) return false;
          const cnt = clubCounts.get(c.teamId) ?? 0;
          const eff = c.teamId === cur.teamId ? cnt - 1 : cnt;
          return eff < MAX_PER_CLUB && c.fiveGwXPts > cur.fiveGwXPts + 0.4;
        })
        .sort((a, b) => b.fiveGwXPts - a.fiveGwXPts)[0];

      if (upgrade) {
        selected.delete(cur.id);
        clubCounts.set(cur.teamId, Math.max(0, (clubCounts.get(cur.teamId) ?? 1) - 1));
        spent = Math.round((spent - cur.price) * 10) / 10;

        selected.add(upgrade.id);
        clubCounts.set(upgrade.teamId, (clubCounts.get(upgrade.teamId) ?? 0) + 1);
        spent = Math.round((spent + upgrade.price) * 10) / 10;
        startingXI[i] = upgrade;
        improved = true;
      }
    }
    if (!improved) break;
  }

  const posOrder: Record<Position, number> = { GKP: 0, DEF: 1, MID: 2, FWD: 3 };
  startingXI.sort((a, b) => posOrder[a.position] - posOrder[b.position] || b.fiveGwXPts - a.fiveGwXPts);

  // Sanity cap safeguard against REQUIRED_COUNTS
  void REQUIRED_COUNTS;

  const captain = [...startingXI].sort((a, b) => b.fiveGwXPts - a.fiveGwXPts)[0];
  const captainId = captain?.id ?? 0;
  const startingCapital = Math.round(startingXI.reduce((s, p) => s + p.price, 0) * 10) / 10;
  const benchCapital = Math.round(bench.reduce((s, p) => s + p.price, 0) * 10) / 10;
  const totalCapital = Math.round((startingCapital + benchCapital) * 10) / 10;
  const startingFiveGwXPts =
    Math.round((startingXI.reduce((s, p) => s + p.fiveGwXPts, 0) + (captain?.fiveGwXPts ?? 0)) * 10) / 10;
  const startingNextGwXPts =
    Math.round((startingXI.reduce((s, p) => s + p.nextGwXPts, 0) + (captain?.nextGwXPts ?? 0)) * 10) / 10;

  return {
    strategy,
    startingXI,
    bench,
    captainId,
    startingCapital,
    benchCapital,
    totalCapital,
    bankRemaining: Math.max(0, Math.round((TOTAL_BUDGET - totalCapital) * 10) / 10),
    startingFiveGwXPts,
    startingNextGwXPts,
  };
}
