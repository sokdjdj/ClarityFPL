/**
 * Exact Multi-Gameweek FPL Transfer Optimizer using HiGHS WASM MILP.
 *
 * All money values are exact integer tenths of £1m.
 * - Binary variables per player p and week w:
 *     s[p,w] (squad), l[p,w] (starting XI), c[p,w] (captain), b[p,w] (buy), x[p,w] (sell)
 * - Continuous/integer per week w:
 *     bank[w] (tenths >= 0), ft[w] (0..5), tr[w] (transfers), hits[w] (hits >= 0)
 * - Terminal FT value uses 5 binary step vars so marginal value matches computeFtOptionValue.
 * - Stage 1: HiGHS generates up to K=10 distinct week-0 actions via no-good cuts.
 * - Stage 2: Re-scores each action sequence using exact scoreSquadForWeek (auto-subs + C/VC pair).
 */
import highsLoader, { type Highs, type ModelData } from 'highs';
import type { PlayerPrediction, Position } from '../../src/types/fpl';
import { FPL_2026_27_RULES } from '../scoringConfig';
import { fromTenths, toTenths } from './money';
import { buildMilpCandidatePool } from './candidatePool';

export interface MilpParams {
  squadPlayers: PlayerPrediction[];
  allPlayers: PlayerPrediction[];
  bankTenths: number;
  freeTransfers: number;
  sellingPricesTenths?: Map<number, number>;
  horizonGWs?: number; // clamped to 3..8 (default 6)
  discount?: number; // δ (default 0.9)
  bankValuePerMillion?: number; // β pts per £1m (default 0.1)
  hitCost?: number; // default 4
  benchWeight?: number; // small LP weight for bench players before exact stage-2 re-score (default 0.08)
  ftMarginals?: number[]; // marginal value table for 0->1, 1->2, 2->3, 3->4, 4->5
  maxAlternatives?: number; // default 10
  timeLimitSec?: number; // total wall-clock cap (default 20)
  maxPoolSize?: number; // default 150
  mode?: 'normal' | 'wildcard' | 'freehit';
  chipWeek?: number; // week index (0..H-1) when wildcard/freehit fires
}

export interface MilpWeekPlan {
  weekIdx: number;
  buys: number[]; // player IDs bought
  sells: number[]; // player IDs sold
  squadIds: number[];
  lineupIds: number[];
  captainId: number;
  bankAfterTenths: number;
  ftBefore: number;
  hits: number;
  transfers: number;
}

export type MilpStatus = 'optimal' | 'gap' | 'timeout' | 'infeasible' | 'error';

export interface MilpSolutionCandidate {
  weekPlans: MilpWeekPlan[];
  week0Key: string;
  week0Buys: number[];
  week0Sells: number[];
  milpObjective: number;
  solverGap: number; // relative MIP gap (0 = proven optimal)
  status: MilpStatus;
  solveMs: number;
}

export interface MilpSolveResult {
  candidates: MilpSolutionCandidate[];
  bestStatus: MilpStatus;
  bestGap: number;
  totalSolveMs: number;
  poolSize: number;
  horizonGWs: number;
  discount: number;
  bankValuePerMillion: number;
}

let cachedHighsPromise: Promise<Highs> | null = null;
export async function getHighsInstance(): Promise<Highs> {
  if (!cachedHighsPromise) {
    cachedHighsPromise = highsLoader();
  }
  return cachedHighsPromise;
}

const DEFAULT_FT_MARGINALS = [2.0, 1.5, 1.0, 0.55, 0.25];

function getPlayerWeekXPts(p: PlayerPrediction, weekIdx: number, horizonGWs: number): number {
  if (p.horizonGwXPts && p.horizonGwXPts[weekIdx] !== undefined) return p.horizonGwXPts[weekIdx];
  if (weekIdx === 0) return p.nextGwXPts;
  return p.fiveGwXPts / Math.max(1, Math.min(5, horizonGWs));
}

/**
 * Helper to build a CSC sparse matrix cleanly from row entries.
 */
class CscBuilder {
  private readonly numCols: number;
  private readonly cols: Array<Array<{ row: number; val: number }>>;
  private readonly rowLower: number[] = [];
  private readonly rowUpper: number[] = [];

  constructor(numCols: number) {
    this.numCols = numCols;
    this.cols = Array.from({ length: numCols }, () => []);
  }

  get numRows(): number {
    return this.rowLower.length;
  }

  addRow(lower: number, upper: number, entries: Array<[number, number]>): number {
    const r = this.rowLower.length;
    this.rowLower.push(lower);
    this.rowUpper.push(upper);
    for (const [col, val] of entries) {
      if (val !== 0 && col >= 0 && col < this.numCols) {
        this.cols[col].push({ row: r, val });
      }
    }
    return r;
  }

  build(): {
    numRows: number;
    rowLower: Float64Array;
    rowUpper: Float64Array;
    start: Int32Array;
    index: Int32Array;
    value: Float64Array;
  } {
    let nnz = 0;
    for (let c = 0; c < this.numCols; c++) nnz += this.cols[c].length;
    const start = new Int32Array(this.numCols + 1);
    const index = new Int32Array(nnz);
    const value = new Float64Array(nnz);
    let ptr = 0;
    for (let c = 0; c < this.numCols; c++) {
      start[c] = ptr;
      const entries = this.cols[c];
      for (let i = 0; i < entries.length; i++) {
        index[ptr] = entries[i].row;
        value[ptr] = entries[i].val;
        ptr++;
      }
    }
    start[this.numCols] = ptr;
    return {
      numRows: this.rowLower.length,
      rowLower: Float64Array.from(this.rowLower),
      rowUpper: Float64Array.from(this.rowUpper),
      start,
      index,
      value,
    };
  }
}

function classifyStatus(modelStatusCode: number | undefined, mipGap: number): MilpStatus {
  // HiGHS ModelStatusCode: 7 = Optimal, 13 = TimeLimit, 8 = Infeasible
  if (modelStatusCode === 8) return 'infeasible';
  if (modelStatusCode === 13) return 'timeout';
  if (modelStatusCode === 7 && mipGap <= 1e-4) return 'optimal';
  if (modelStatusCode === 7) return 'gap';
  if (Number.isFinite(mipGap) && mipGap > 1e-4) return 'gap';
  return 'error';
}

export function solveFplMilpWithInstance(highs: Highs, params: MilpParams): MilpSolveResult {
  const tStart = Date.now();
  const rules = FPL_2026_27_RULES;
  const maxBankedFt = rules.maxBankedFreeTransfers;
  const H = Math.max(3, Math.min(8, Math.round(params.horizonGWs ?? 6)));
  const delta = params.discount ?? 0.9;
  const beta = params.bankValuePerMillion ?? 0.1; // pts per £1m -> beta/10 pts per tenth
  const hitCost = params.hitCost ?? rules.transferHitCost;
  const benchWeight = params.benchWeight ?? 0.08;
  const ftMarginals = params.ftMarginals ?? DEFAULT_FT_MARGINALS;
  const maxAlternatives = Math.max(1, Math.min(12, params.maxAlternatives ?? 10));
  const timeLimitSec = Math.max(0.5, params.timeLimitSec ?? 20);
  const mode = params.mode ?? 'normal';
  const chipWeek = Math.max(0, Math.min(H - 1, params.chipWeek ?? 0));
  const initFT = Math.max(0, Math.min(maxBankedFt, Math.round(params.freeTransfers)));
  const initBankTenths = Math.max(0, Math.round(params.bankTenths));

  const { candidates: pool, ownedIds } = buildMilpCandidatePool({
    squadPlayers: params.squadPlayers,
    allPlayers: params.allPlayers,
    horizonGWs: H,
    discount: delta,
    maxPoolSize: params.maxPoolSize ?? 150,
  });

  const P = pool.length;
  const INF = highs.infinity;
  const initOwned: Array<0 | 1> = pool.map((p) => (ownedIds.has(p.id) ? 1 : 0));
  const marketTenths = pool.map((p) => toTenths(p.price));
  // Accurate sale value lookup by player index (exact when rebuying sold player is disallowed)
  const saleValueTenths = pool.map((p, i) => {
    if (initOwned[i] === 1 && params.sellingPricesTenths?.has(p.id)) {
      return Math.round(params.sellingPricesTenths.get(p.id)!);
    }
    return marketTenths[i];
  });
  // For chip squads (WC/FH), keeping an owned player costs their locked selling price,
  // buying an unowned player costs market price. Total budget = initBank + sum(owned sellPrices).
  const chipCostTenths = pool.map((_p, i) => (initOwned[i] === 1 ? saleValueTenths[i] : marketTenths[i]));
  const totalOwnedSellBudgetTenths =
    initBankTenths + initOwned.reduce<number>((sum, owned, i) => sum + (owned === 1 ? saleValueTenths[i] : 0), 0);

  // Special fast exact MILP for single-week Free Hit (at chipWeek)
  if (mode === 'freehit') {
    return solveFreeHitMilp(highs, {
      pool,
      initOwned,
      chipCostTenths,
      totalBudgetTenths: totalOwnedSellBudgetTenths,
      chipWeek,
      H,
      delta,
      beta,
      benchWeight,
      timeLimitSec,
      tStart,
    });
  }

  // Indexing for multi-GW normal / wildcard MILP
  const perWeekPlayerBlock = 5 * P; // s, l, c, b, x
  const sIdx = (p: number, w: number) => w * perWeekPlayerBlock + p;
  const lIdx = (p: number, w: number) => w * perWeekPlayerBlock + P + p;
  const cIdx = (p: number, w: number) => w * perWeekPlayerBlock + 2 * P + p;
  const bIdx = (p: number, w: number) => w * perWeekPlayerBlock + 3 * P + p;
  const xIdx = (p: number, w: number) => w * perWeekPlayerBlock + 4 * P + p;

  const weekScalarStart = H * perWeekPlayerBlock;
  const bankIdx = (w: number) => weekScalarStart + w; // w = 0..H-1
  const ftIdx = (w: number) => weekScalarStart + H + w; // w = 0..H (includes terminal ft[H])
  const trIdx = (w: number) => weekScalarStart + H + (H + 1) + w; // w = 0..H-1
  const hitsIdx = (w: number) => weekScalarStart + H + (H + 1) + H + w; // w = 0..H-1
  const ftBinStart = weekScalarStart + H + (H + 1) + H + H;
  const ftBinIdx = (k: number) => ftBinStart + k; // k = 0..4 (represents ft[H] >= k+1)
  const numCols = ftBinStart + maxBankedFt;

  const colCost = new Float64Array(numCols);
  const colLower = new Float64Array(numCols);
  const colUpper = new Float64Array(numCols);
  const integrality = new Int32Array(numCols);

  const INT_CONT = highs.constants.variableType.continuous;
  const INT_INT = highs.constants.variableType.integer;

  // Player-week binary vars
  for (let w = 0; w < H; w++) {
    const disc = Math.pow(delta, w);
    const isWcWeek = mode === 'wildcard' && w === chipWeek;
    for (let p = 0; p < P; p++) {
      const xp = getPlayerWeekXPts(pool[p], w, H);

      const si = sIdx(p, w);
      colCost[si] = disc * benchWeight * xp;
      colLower[si] = 0;
      colUpper[si] = 1;
      integrality[si] = INT_INT;

      const li = lIdx(p, w);
      colCost[li] = disc * (1 - benchWeight) * xp;
      colLower[li] = 0;
      colUpper[li] = 1;
      integrality[li] = INT_INT;

      const ci = cIdx(p, w);
      colCost[ci] = disc * xp;
      colLower[ci] = 0;
      colUpper[ci] = 1;
      integrality[ci] = INT_INT;

      const bi = bIdx(p, w);
      // Tiny tie-breaker against pointless churn of identical players
      colCost[bi] = -1e-4;
      colLower[bi] = 0;
      colUpper[bi] = 1;
      integrality[bi] = INT_INT;

      const xi = xIdx(p, w);
      colCost[xi] = 0;
      colLower[xi] = 0;
      colUpper[xi] = 1;
      integrality[xi] = INT_INT;

      // On Wildcard week we allow free swaps (no hit charged on wc week), so b/x still track transitions cleanly
      void isWcWeek;
    }
  }

  // Scalar week vars
  const maxPossibleBudget = Math.max(2000, totalOwnedSellBudgetTenths + 500);
  for (let w = 0; w < H; w++) {
    const bk = bankIdx(w);
    colCost[bk] = w === H - 1 ? beta / 10 : 0; // β pts per £1m = β/10 pts per £0.1m tenth
    colLower[bk] = 0;
    colUpper[bk] = maxPossibleBudget;
    integrality[bk] = INT_CONT;

    const tr = trIdx(w);
    colCost[tr] = 0;
    colLower[tr] = 0;
    colUpper[tr] = 15;
    integrality[tr] = INT_CONT;

    const hi = hitsIdx(w);
    colCost[hi] = -hitCost * Math.pow(delta, w);
    colLower[hi] = 0;
    colUpper[hi] = mode === 'wildcard' && w === chipWeek ? 0 : 15;
    integrality[hi] = INT_INT;
  }

  for (let w = 0; w <= H; w++) {
    const f = ftIdx(w);
    colCost[f] = 0;
    colLower[f] = w === 0 ? initFT : 0;
    colUpper[f] = w === 0 ? initFT : maxBankedFt;
    integrality[f] = INT_INT;
  }

  // Terminal FT value step binaries: ft[H] >= sum_{k=0..4} ftBin[k]
  const termDisc = Math.pow(delta, H);
  for (let k = 0; k < maxBankedFt; k++) {
    const fb = ftBinIdx(k);
    colCost[fb] = termDisc * (ftMarginals[k] ?? 0);
    colLower[fb] = 0;
    colUpper[fb] = 1;
    integrality[fb] = INT_INT;
  }

  // Build constraints
  const csc = new CscBuilder(numCols);

  const byPos: Record<Position, number[]> = { GKP: [], DEF: [], MID: [], FWD: [] };
  const byClub = new Map<number, number[]>();
  for (let p = 0; p < P; p++) {
    byPos[pool[p].position].push(p);
    const tid = pool[p].teamId;
    const arr = byClub.get(tid);
    if (arr) arr.push(p);
    else byClub.set(tid, [p]);
  }

  for (let w = 0; w < H; w++) {
    const isWcWeek = mode === 'wildcard' && w === chipWeek;

    // 1. Squad transition
    for (let p = 0; p < P; p++) {
      if (w === 0) {
        // s[p,0] - b[p,0] + x[p,0] = initOwned[p]
        csc.addRow(initOwned[p], initOwned[p], [
          [sIdx(p, 0), 1],
          [bIdx(p, 0), -1],
          [xIdx(p, 0), 1],
        ]);
        // Can't both buy and sell same player in week 0
        csc.addRow(-INF, 1, [
          [bIdx(p, 0), 1],
          [xIdx(p, 0), 1],
        ]);
      } else {
        // s[p,w] - s[p,w-1] - b[p,w] + x[p,w] = 0
        csc.addRow(0, 0, [
          [sIdx(p, w), 1],
          [sIdx(p, w - 1), -1],
          [bIdx(p, w), -1],
          [xIdx(p, w), 1],
        ]);
        // No rebuy of a player sold earlier in the same plan (including same week):
        // b[p,w] + sum_{k=0..w} x[p,k] <= 1
        const entries: Array<[number, number]> = [[bIdx(p, w), 1]];
        for (let k = 0; k <= w; k++) entries.push([xIdx(p, k), 1]);
        csc.addRow(-INF, 1, entries);
      }

      // Lineup & captain linking
      csc.addRow(-INF, 0, [
        [lIdx(p, w), 1],
        [sIdx(p, w), -1],
      ]);
      csc.addRow(-INF, 0, [
        [cIdx(p, w), 1],
        [lIdx(p, w), -1],
      ]);
    }

    // 2. Position composition & max 3 per club
    for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as Position[]) {
      const req = rules.squadLimits.counts[pos];
      csc.addRow(req, req, byPos[pos].map((p) => [sIdx(p, w), 1]));
    }
    for (const members of byClub.values()) {
      if (members.length > rules.squadLimits.maxPerClub) {
        csc.addRow(-INF, rules.squadLimits.maxPerClub, members.map((p) => [sIdx(p, w), 1]));
      }
    }

    // 3. Legal starting XI formation
    csc.addRow(11, 11, Array.from({ length: P }, (_, p) => [lIdx(p, w), 1]));
    csc.addRow(1, 1, byPos.GKP.map((p) => [lIdx(p, w), 1]));
    csc.addRow(3, 5, byPos.DEF.map((p) => [lIdx(p, w), 1]));
    csc.addRow(2, 5, byPos.MID.map((p) => [lIdx(p, w), 1]));
    csc.addRow(1, 3, byPos.FWD.map((p) => [lIdx(p, w), 1]));

    // 4. Exactly one captain
    csc.addRow(1, 1, Array.from({ length: P }, (_, p) => [cIdx(p, w), 1]));

    // 5. Exact integer-tenths bank flow
    const bankEntries: Array<[number, number]> = [[bankIdx(w), 1]];
    if (w > 0) bankEntries.push([bankIdx(w - 1), -1]);
    for (let p = 0; p < P; p++) {
      bankEntries.push([xIdx(p, w), -saleValueTenths[p]]);
      bankEntries.push([bIdx(p, w), marketTenths[p]]);
    }
    const rhs = w === 0 ? initBankTenths : 0;
    csc.addRow(rhs, rhs, bankEntries);

    // 6. Transfer count, hits, and FT carry-over
    const trEntries: Array<[number, number]> = [[trIdx(w), 1]];
    for (let p = 0; p < P; p++) trEntries.push([bIdx(p, w), -1]);
    csc.addRow(0, 0, trEntries);

    if (isWcWeek) {
      // Wildcard preserves FT count unchanged into w+1, 0 hits
      csc.addRow(0, 0, [
        [ftIdx(w + 1), 1],
        [ftIdx(w), -1],
      ]);
    } else {
      // hits[w] >= tr[w] - ft[w]
      csc.addRow(0, INF, [
        [hitsIdx(w), 1],
        [trIdx(w), -1],
        [ftIdx(w), 1],
      ]);
      // ft[w+1] <= ft[w] - tr[w] + hits[w] + 1
      csc.addRow(-INF, 1, [
        [ftIdx(w + 1), 1],
        [ftIdx(w), -1],
        [trIdx(w), 1],
        [hitsIdx(w), -1],
      ]);
    }
  }

  // At most one sale per player across the horizon (avoids duplicate x/b cycles)
  for (let p = 0; p < P; p++) {
    csc.addRow(-INF, 1, Array.from({ length: H }, (_, w) => [xIdx(p, w), 1]));
  }

  // Link terminal FT binary steps: sum(ftBin) <= ft[H]
  const ftLinkEntries: Array<[number, number]> = [[ftIdx(H), -1]];
  for (let k = 0; k < maxBankedFt; k++) ftLinkEntries.push([ftBinIdx(k), 1]);
  csc.addRow(-INF, 0, ftLinkEntries);

  // Also ensure ordering ftBin[k] <= ftBin[k-1] for cleaner LP relaxation
  for (let k = 1; k < maxBankedFt; k++) {
    csc.addRow(-INF, 0, [
      [ftBinIdx(k), 1],
      [ftBinIdx(k - 1), -1],
    ]);
  }

  const built = csc.build();
  const modelData: ModelData = {
    numCols,
    numRows: built.numRows,
    sense: highs.constants.objectiveSense.maximize,
    colCost,
    colLower,
    colUpper,
    rowLower: built.rowLower,
    rowUpper: built.rowUpper,
    integrality,
    matrix: {
      format: 'csc',
      numRows: built.numRows,
      numCols,
      starts: built.start,
      indices: built.index,
      values: built.value,
    },
  };

  const results: MilpSolutionCandidate[] = [];
  let bestStatus: MilpStatus = 'infeasible';
  let bestGap = 1;
  const seenKeys = new Set<string>();

  highs.withModel(modelData, (model) => {
    model.options.set('output_flag', false);
    model.options.set('mip_rel_gap', 0.001);

    for (let iter = 0; iter < maxAlternatives; iter++) {
      const elapsedSec = (Date.now() - tStart) / 1000;
      const remainingSec = timeLimitSec - elapsedSec;
      if (remainingSec <= 0.15) {
        if (results.length === 0) bestStatus = 'timeout';
        break;
      }

      const iterStart = Date.now();
      model.options.set('time_limit', iter === 0 ? Math.min(remainingSec, timeLimitSec * 0.55) : Math.min(remainingSec, 4.0));

      const runRes = model.run();
      const rawGap = Number(model.info.get('mip_gap') ?? NaN);
      const mipGap = Number.isFinite(rawGap) ? Math.max(0, rawGap) : (runRes.modelStatus === 7 ? 0 : 1);
      const status = classifyStatus(runRes.modelStatus, mipGap);
      const primalStatus = Number(model.info.get('primal_solution_status') ?? 0);

      if (status === 'infeasible' || primalStatus !== 2) {
        if (iter === 0) {
          bestStatus = status;
          bestGap = mipGap;
        }
        break;
      }

      const sol = model.getSolution();
      if (!sol.colValue || sol.colValue.length < numCols) {
        if (iter === 0) {
          bestStatus = status;
          bestGap = mipGap;
        }
        break;
      }

      // Check primal feasibility via objective_function_value
      const obj = Number(model.info.get('objective_function_value') ?? NaN);
      if (!Number.isFinite(obj)) break;

      const cv = sol.colValue;
      const weekPlans: MilpWeekPlan[] = [];
      for (let w = 0; w < H; w++) {
        const buys: number[] = [];
        const sells: number[] = [];
        const squadIds: number[] = [];
        const lineupIds: number[] = [];
        let captainId = 0;
        for (let p = 0; p < P; p++) {
          if (cv[bIdx(p, w)] > 0.5) buys.push(pool[p].id);
          if (cv[xIdx(p, w)] > 0.5) sells.push(pool[p].id);
          if (cv[sIdx(p, w)] > 0.5) squadIds.push(pool[p].id);
          if (cv[lIdx(p, w)] > 0.5) lineupIds.push(pool[p].id);
          if (cv[cIdx(p, w)] > 0.5) captainId = pool[p].id;
        }
        weekPlans.push({
          weekIdx: w,
          buys,
          sells,
          squadIds,
          lineupIds,
          captainId,
          bankAfterTenths: Math.max(0, Math.round(cv[bankIdx(w)])),
          ftBefore: Math.round(cv[ftIdx(w)]),
          hits: Math.max(0, Math.round(cv[hitsIdx(w)])),
          transfers: buys.length,
        });
      }

      const w0Buys = [...(weekPlans[0]?.buys ?? [])].sort((a, b) => a - b);
      const w0Sells = [...(weekPlans[0]?.sells ?? [])].sort((a, b) => a - b);
      const w0Key = `B:${w0Buys.join(',')}|S:${w0Sells.join(',')}`;

      if (iter === 0) {
        bestStatus = status;
        bestGap = mipGap;
      }

      if (!seenKeys.has(w0Key)) {
        seenKeys.add(w0Key);
        results.push({
          weekPlans,
          week0Key: w0Key,
          week0Buys: w0Buys,
          week0Sells: w0Sells,
          milpObjective: obj,
          solverGap: mipGap,
          status,
          solveMs: Date.now() - iterStart,
        });
      }

      // Add no-good cut on week-0 action (buys + sells) so next iteration finds a distinct week-0 move set
      const buySet = new Set(w0Buys);
      const sellSet = new Set(w0Sells);
      const cutIndices: number[] = [];
      const cutValues: number[] = [];
      let activeCount = 0;
      for (let p = 0; p < P; p++) {
        const pid = pool[p].id;
        if (buySet.has(pid)) {
          cutIndices.push(bIdx(p, 0));
          cutValues.push(1);
          activeCount++;
        } else {
          cutIndices.push(bIdx(p, 0));
          cutValues.push(-1);
        }
        if (sellSet.has(pid)) {
          cutIndices.push(xIdx(p, 0));
          cutValues.push(1);
          activeCount++;
        } else {
          cutIndices.push(xIdx(p, 0));
          cutValues.push(-1);
        }
      }
      // Note: for Roll (activeCount === 0), cut is -sum(b0 + x0) <= -1 => sum(b0 + x0) >= 1 (forces >= 1 move!)
      model.addRow(-INF, activeCount - 1, {
        indices: Int32Array.from(cutIndices),
        values: Float64Array.from(cutValues),
      });
    }
  });

  return {
    candidates: results,
    bestStatus,
    bestGap,
    totalSolveMs: Date.now() - tStart,
    poolSize: P,
    horizonGWs: H,
    discount: delta,
    bankValuePerMillion: beta,
  };
}

/**
 * Exact single-week Free Hit MILP using sellPrice for retained owned players and
 * market price for unowned players against totalBudget = bank + sum(owned sellPrices).
 */
function solveFreeHitMilp(
  highs: Highs,
  args: {
    pool: PlayerPrediction[];
    initOwned: number[];
    chipCostTenths: number[];
    totalBudgetTenths: number;
    chipWeek: number;
    H: number;
    delta: number;
    beta: number;
    benchWeight: number;
    timeLimitSec: number;
    tStart: number;
  },
): MilpSolveResult {
  const { pool, initOwned, chipCostTenths, totalBudgetTenths, chipWeek, H, delta, beta, benchWeight, timeLimitSec, tStart } = args;
  const rules = FPL_2026_27_RULES;
  const P = pool.length;
  const INF = highs.infinity;

  const sIdx = (p: number) => p;
  const lIdx = (p: number) => P + p;
  const cIdx = (p: number) => 2 * P + p;
  const numCols = 3 * P;

  const colCost = new Float64Array(numCols);
  const colLower = new Float64Array(numCols);
  const colUpper = new Float64Array(numCols);
  const integrality = new Int32Array(numCols);

  const disc = Math.pow(delta, chipWeek);
  for (let p = 0; p < P; p++) {
    const xp = getPlayerWeekXPts(pool[p], chipWeek, H);
    colCost[sIdx(p)] = disc * benchWeight * xp;
    colCost[lIdx(p)] = disc * (1 - benchWeight) * xp;
    colCost[cIdx(p)] = disc * xp;
    colLower[sIdx(p)] = colLower[lIdx(p)] = colLower[cIdx(p)] = 0;
    colUpper[sIdx(p)] = colUpper[lIdx(p)] = colUpper[cIdx(p)] = 1;
    integrality[sIdx(p)] = integrality[lIdx(p)] = integrality[cIdx(p)] = highs.constants.variableType.integer;
  }

  const csc = new CscBuilder(numCols);
  const byPos: Record<Position, number[]> = { GKP: [], DEF: [], MID: [], FWD: [] };
  const byClub = new Map<number, number[]>();
  for (let p = 0; p < P; p++) {
    byPos[pool[p].position].push(p);
    const tid = pool[p].teamId;
    const arr = byClub.get(tid);
    if (arr) arr.push(p);
    else byClub.set(tid, [p]);
    csc.addRow(-INF, 0, [[lIdx(p), 1], [sIdx(p), -1]]);
    csc.addRow(-INF, 0, [[cIdx(p), 1], [lIdx(p), -1]]);
  }
  for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as Position[]) {
    const req = rules.squadLimits.counts[pos];
    csc.addRow(req, req, byPos[pos].map((p) => [sIdx(p), 1]));
  }
  for (const members of byClub.values()) {
    if (members.length > rules.squadLimits.maxPerClub) {
      csc.addRow(-INF, rules.squadLimits.maxPerClub, members.map((p) => [sIdx(p), 1]));
    }
  }
  csc.addRow(11, 11, Array.from({ length: P }, (_, p) => [lIdx(p), 1]));
  csc.addRow(1, 1, byPos.GKP.map((p) => [lIdx(p), 1]));
  csc.addRow(3, 5, byPos.DEF.map((p) => [lIdx(p), 1]));
  csc.addRow(2, 5, byPos.MID.map((p) => [lIdx(p), 1]));
  csc.addRow(1, 3, byPos.FWD.map((p) => [lIdx(p), 1]));
  csc.addRow(1, 1, Array.from({ length: P }, (_, p) => [cIdx(p), 1]));
  // Budget: keeping owned pays sellPrice, buying unowned pays marketPrice
  csc.addRow(-INF, totalBudgetTenths, Array.from({ length: P }, (_, p) => [sIdx(p), chipCostTenths[p]]));

  const built = csc.build();
  let result: MilpSolutionCandidate | null = null;
  let status: MilpStatus = 'infeasible';
  let gap = 1;

  highs.withModel(
    {
      numCols,
      numRows: built.numRows,
      sense: highs.constants.objectiveSense.maximize,
      colCost,
      colLower,
      colUpper,
      rowLower: built.rowLower,
      rowUpper: built.rowUpper,
      integrality,
      matrix: {
        format: 'csc',
        numRows: built.numRows,
        numCols,
        starts: built.start,
        indices: built.index,
        values: built.value,
      },
    },
    (model) => {
      model.options.set('output_flag', false);
      model.options.set('time_limit', Math.min(timeLimitSec, 5));
      model.options.set('mip_rel_gap', 0.001);
      const runRes = model.run();
      const rawGap = Number(model.info.get('mip_gap') ?? NaN);
      gap = Number.isFinite(rawGap) ? Math.max(0, rawGap) : (runRes.modelStatus === 7 ? 0 : 1);
      status = classifyStatus(runRes.modelStatus, gap);
      const primalStatus = Number(model.info.get('primal_solution_status') ?? 0);
      if (status !== 'infeasible' && primalStatus === 2) {
        const sol = model.getSolution();
        if (sol.colValue && sol.colValue.length >= numCols) {
          const cv = sol.colValue;
          const squadIds: number[] = [];
          const lineupIds: number[] = [];
          const buys: number[] = [];
          const sells: number[] = [];
          let spent = 0;
          let captainId = 0;
          for (let p = 0; p < P; p++) {
            const picked = cv[sIdx(p)] > 0.5;
            if (picked) {
              squadIds.push(pool[p].id);
              spent += chipCostTenths[p];
              if (initOwned[p] === 0) buys.push(pool[p].id);
            } else if (initOwned[p] === 1) {
              sells.push(pool[p].id);
            }
            if (cv[lIdx(p)] > 0.5) lineupIds.push(pool[p].id);
            if (cv[cIdx(p)] > 0.5) captainId = pool[p].id;
          }
          const obj = Number(model.info.get('objective_function_value') ?? 0);
          result = {
            weekPlans: [
              {
                weekIdx: chipWeek,
                buys,
                sells,
                squadIds,
                lineupIds,
                captainId,
                bankAfterTenths: Math.max(0, totalBudgetTenths - spent),
                ftBefore: 0,
                hits: 0,
                transfers: buys.length,
              },
            ],
            week0Key: `FH:${chipWeek}:${buys.sort((a, b) => a - b).join(',')}`,
            week0Buys: buys,
            week0Sells: sells,
            milpObjective: obj,
            solverGap: gap,
            status,
            solveMs: Date.now() - tStart,
          };
        }
      }
    },
  );

  return {
    candidates: result ? [result] : [],
    bestStatus: status,
    bestGap: gap,
    totalSolveMs: Date.now() - tStart,
    poolSize: P,
    horizonGWs: H,
    discount: delta,
    bankValuePerMillion: beta,
  };
}

export async function solveFplMilp(params: MilpParams): Promise<MilpSolveResult> {
  const highs = await getHighsInstance();
  return solveFplMilpWithInstance(highs, params);
}
