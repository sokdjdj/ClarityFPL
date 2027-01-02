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
import { computeChipOpportunityReserve, type FplChipName } from '../transferSolver';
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
  mode?: 'normal' | 'wildcard' | 'freehit' | 'joint_chips';
  chipWeek?: number; // week index (0..H-1) when wildcard/freehit fires
  nextGwNumber?: number; // starting GW number for joint chip horizon/expiry
  availableChips?: FplChipName[]; // unused chips available in current half-season
  lastFreeHitGw?: number | null; // prevents back-to-back Free Hit (including GW19->20)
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
  chipPlayed?: FplChipName | null;
  fhSquadIds?: number[];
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
  chipSchedule?: Array<{ gw: number; chip: FplChipName }>;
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

  // Joint multi-chip MILP optimization across distinct gameweeks (WC, FH, BB, TC)
  if (mode === 'joint_chips') {
    const jointPoolSize = Math.min(params.maxPoolSize ?? 110, 110);
    const { candidates: jPool, ownedIds: jOwnedIds } = buildMilpCandidatePool({
      squadPlayers: params.squadPlayers,
      allPlayers: params.allPlayers,
      horizonGWs: H,
      discount: delta,
      maxPoolSize: jointPoolSize,
    });
    const jInitOwned: Array<0 | 1> = jPool.map((p) => (jOwnedIds.has(p.id) ? 1 : 0));
    const jMarketTenths = jPool.map((p) => toTenths(p.price));
    const jSaleValueTenths = jPool.map((p, i) =>
      jInitOwned[i] === 1 && params.sellingPricesTenths?.has(p.id)
        ? Math.round(params.sellingPricesTenths.get(p.id)!)
        : jMarketTenths[i],
    );
    const jChipCostTenths = jPool.map((_p, i) => (jInitOwned[i] === 1 ? jSaleValueTenths[i] : jMarketTenths[i]));
    const jTotalBudget =
      initBankTenths + jInitOwned.reduce<number>((sum, owned, i) => sum + (owned === 1 ? jSaleValueTenths[i] : 0), 0);

    return solveJointChipMilp(highs, {
      pool: jPool,
      initOwned: jInitOwned,
      marketTenths: jMarketTenths,
      saleValueTenths: jSaleValueTenths,
      chipCostTenths: jChipCostTenths,
      totalBudgetTenths: jTotalBudget,
      initBankTenths,
      initFT,
      H,
      delta,
      beta,
      hitCost,
      benchWeight,
      ftMarginals,
      timeLimitSec,
      nextGwNumber: params.nextGwNumber ?? 1,
      availableChips: params.availableChips ?? [],
      lastFreeHitGw: params.lastFreeHitGw ?? null,
      tStart,
    });
  }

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
      integrality[si] = INT_CONT; // Implied-integral via s[p,w] = s[p,w-1] + b[p,w] - x[p,w]

      const li = lIdx(p, w);
      colCost[li] = disc * (1 - benchWeight) * xp;
      colLower[li] = 0;
      colUpper[li] = 1;
      integrality[li] = INT_CONT; // Totally unimodular lineup selection given integral s

      const ci = cIdx(p, w);
      colCost[ci] = disc * xp;
      colLower[ci] = 0;
      colUpper[ci] = 1;
      integrality[ci] = INT_CONT; // Totally unimodular captain selection given integral l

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
      // hits[w] <= tr[w] (prevent phantom hits)
      csc.addRow(-INF, 0, [
        [hitsIdx(w), 1],
        [trIdx(w), -1],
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
      model.options.set('mip_rel_gap', iter === 0 ? 0.001 : 0.003);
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

      // Stop enumerating clearly dominated alternatives once we have >= 4 options
      if (iter >= 3 && results.length >= 4 && results[0].milpObjective - obj > 3.0) {
        break;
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

/**
 * Joint Multi-Chip MILP optimizer (Wildcard, Free Hit, Bench Boost, Triple Captain).
 * Places all unused chips across distinct gameweeks up to GW19 (H1) or GW38 (H2),
 * enforces <=1 chip per GW, no back-to-back Free Hit (including GW19->20),
 * preserves banked FTs across WC/FH, reverts FH squads automatically at w+1,
 * and applies opportunity-cost reserves that decay to exact 0 at GW19 / GW38 expiry.
 */
function solveJointChipMilp(
  highs: Highs,
  args: {
    pool: PlayerPrediction[];
    initOwned: Array<0 | 1>;
    marketTenths: number[];
    saleValueTenths: number[];
    chipCostTenths: number[];
    totalBudgetTenths: number;
    initBankTenths: number;
    initFT: number;
    H: number;
    delta: number;
    beta: number;
    hitCost: number;
    benchWeight: number;
    ftMarginals: number[];
    timeLimitSec: number;
    nextGwNumber: number;
    availableChips: FplChipName[];
    lastFreeHitGw: number | null;
    tStart: number;
  },
): MilpSolveResult {
  const {
    pool, initOwned, marketTenths, saleValueTenths, chipCostTenths, totalBudgetTenths,
    initBankTenths, initFT, H, delta, beta, hitCost, benchWeight, ftMarginals,
    timeLimitSec, nextGwNumber, availableChips, lastFreeHitGw, tStart,
  } = args;
  const rules = FPL_2026_27_RULES;
  const maxBankedFt = rules.maxBankedFreeTransfers;
  const P = pool.length;
  const INF = highs.infinity;
  const INT_INT = highs.constants.variableType.integer;
  const INT_CONT = highs.constants.variableType.continuous;

  const halfEndGw = nextGwNumber <= 19 ? 19 : 38;
  const horizonEndGw = nextGwNumber + H - 1;
  const availSet = new Set<FplChipName>(availableChips);
  const canUseChipAt = (chip: FplChipName, w: number): boolean => {
    if (!availSet.has(chip)) return false;
    const gw = nextGwNumber + w;
    if (gw > halfEndGw) return false;
    if (chip === 'freehit' && lastFreeHitGw !== null && gw === lastFreeHitGw + 1) return false;
    return true;
  };
  const fhEligibleWeek = Array.from({ length: H }, (_, w) => canUseChipAt('freehit', w));

  // Per-week column allocation
  let colPtr = 0;
  const alloc = (count: number) => {
    const start = colPtr;
    colPtr += count;
    return start;
  };

  const sBase: number[] = [];
  const bBase: number[] = [];
  const xBase: number[] = [];
  const sFhBase: number[] = [];
  const psBase: number[] = [];
  const retainFhBase: number[] = [];
  const lBase: number[] = [];
  const cBase: number[] = [];
  const baBase: number[] = [];
  const tcCapBase: number[] = [];
  const wcCol: number[] = [];
  const fhCol: number[] = [];
  const bbCol: number[] = [];
  const tcCol: number[] = [];
  const bankCol: number[] = [];
  const ftCol: number[] = [];
  const trCol: number[] = [];
  const hitsCol: number[] = [];

  // Initially-owned players with profit (market > sell) need retainFh[k, w] at w >= 1 so
  // selling them earlier forces Free Hit to pay their market price instead of stale sell price.
  const profitOwnedIdx: number[] = [];
  for (let p = 0; p < P; p++) {
    if (initOwned[p] === 1 && marketTenths[p] > saleValueTenths[p]) profitOwnedIdx.push(p);
  }

  for (let w = 0; w < H; w++) {
    sBase.push(alloc(P));
    bBase.push(alloc(P));
    xBase.push(alloc(P));
    sFhBase.push(fhEligibleWeek[w] ? alloc(P) : -1);
    psBase.push(fhEligibleWeek[w] ? alloc(P) : -1);
    retainFhBase.push(w >= 1 && fhEligibleWeek[w] && profitOwnedIdx.length > 0 ? alloc(profitOwnedIdx.length) : -1);
    lBase.push(alloc(P));
    cBase.push(alloc(P));
    baBase.push(alloc(P));
    tcCapBase.push(alloc(P));
    wcCol.push(alloc(1));
    fhCol.push(alloc(1));
    bbCol.push(alloc(1));
    tcCol.push(alloc(1));
    bankCol.push(alloc(1));
    trCol.push(alloc(1));
    hitsCol.push(alloc(1));
  }
  for (let w = 0; w <= H; w++) {
    ftCol.push(alloc(1));
  }
  const ftBinBase = alloc(maxBankedFt);
  const numCols = colPtr;

  const sIdx = (p: number, w: number) => sBase[w] + p;
  const bIdx = (p: number, w: number) => bBase[w] + p;
  const xIdx = (p: number, w: number) => xBase[w] + p;
  const sFhIdx = (p: number, w: number) => sFhBase[w] + p;
  const psIdx = (p: number, w: number) => (psBase[w] >= 0 ? psBase[w] + p : sBase[w] + p);
  const retainFhIdx = (k: number, w: number) => retainFhBase[w] + k;
  const lIdx = (p: number, w: number) => lBase[w] + p;
  const cIdx = (p: number, w: number) => cBase[w] + p;
  const baIdx = (p: number, w: number) => baBase[w] + p;
  const tcCapIdx = (p: number, w: number) => tcCapBase[w] + p;
  const ftBinIdx = (k: number) => ftBinBase + k;

  const colCost = new Float64Array(numCols);
  const colLower = new Float64Array(numCols);
  const colUpper = new Float64Array(numCols);
  const integrality = new Int32Array(numCols);

  const chipReserve = (chip: FplChipName): number =>
    horizonEndGw >= halfEndGw ? 0 : computeChipOpportunityReserve(chip, horizonEndGw);

  // Small tie-break bonus ONLY when horizon reaches expiry (GW19 / GW38) so expiring chips are never left unused on exact ties
  const expiryTieBreak = horizonEndGw >= halfEndGw ? 0.001 : 0;

  for (let w = 0; w < H; w++) {
    const disc = Math.pow(delta, w);
    const isTerminal = w === H - 1;
    for (let p = 0; p < P; p++) {
      const xp = getPlayerWeekXPts(pool[p], w, H);

      // Permanent squad variable (implied-integral via s = s_prev + b - x)
      colCost[sIdx(p, w)] = 0;
      colLower[sIdx(p, w)] = 0;
      colUpper[sIdx(p, w)] = 1;
      integrality[sIdx(p, w)] = INT_CONT;

      // Buy / sell binaries (tiny tie-breaker against pointless churn of identical players)
      colCost[bIdx(p, w)] = -1e-4;
      colLower[bIdx(p, w)] = 0;
      colUpper[bIdx(p, w)] = 1;
      integrality[bIdx(p, w)] = INT_INT;

      colCost[xIdx(p, w)] = 0;
      colLower[xIdx(p, w)] = 0;
      colUpper[xIdx(p, w)] = 1;
      integrality[xIdx(p, w)] = INT_INT;

      // Optional FH temporary squad & active playSquad
      if (fhEligibleWeek[w]) {
        colCost[sFhIdx(p, w)] = 0;
        colLower[sFhIdx(p, w)] = 0;
        colUpper[sFhIdx(p, w)] = 1;
        integrality[sFhIdx(p, w)] = INT_INT;

        colCost[psIdx(p, w)] = disc * benchWeight * xp;
        colLower[psIdx(p, w)] = 0;
        colUpper[psIdx(p, w)] = 1;
        integrality[psIdx(p, w)] = INT_CONT;
      } else {
        colCost[sIdx(p, w)] = disc * benchWeight * xp;
      }

      // Starting XI & Captain variables (totally unimodular given integral squad)
      colCost[lIdx(p, w)] = disc * (1 - benchWeight) * xp;
      colLower[lIdx(p, w)] = 0;
      colUpper[lIdx(p, w)] = 1;
      integrality[lIdx(p, w)] = INT_CONT;

      colCost[cIdx(p, w)] = disc * xp;
      colLower[cIdx(p, w)] = 0;
      colUpper[cIdx(p, w)] = 1;
      integrality[cIdx(p, w)] = INT_CONT;

      // Bench Boost active continuous [0, 1]
      colCost[baIdx(p, w)] = disc * (1 - benchWeight) * xp;
      colLower[baIdx(p, w)] = 0;
      colUpper[baIdx(p, w)] = canUseChipAt('bboost', w) ? 1 : 0;
      integrality[baIdx(p, w)] = INT_CONT;

      // Triple Captain extra continuous [0, 1]
      colCost[tcCapIdx(p, w)] = disc * xp;
      colLower[tcCapIdx(p, w)] = 0;
      colUpper[tcCapIdx(p, w)] = canUseChipAt('tcaptain', w) ? 1 : 0;
      integrality[tcCapIdx(p, w)] = INT_CONT;
    }

    // Chip activation binaries
    const chipSpecs: Array<[number, FplChipName]> = [
      [wcCol[w], 'wildcard'],
      [fhCol[w], 'freehit'],
      [bbCol[w], 'bboost'],
      [tcCol[w], 'tcaptain'],
    ];
    for (const [col, chip] of chipSpecs) {
      const ok = canUseChipAt(chip, w);
      colCost[col] = ok ? -chipReserve(chip) + expiryTieBreak : 0;
      colLower[col] = 0;
      colUpper[col] = ok ? 1 : 0;
      integrality[col] = INT_INT;
    }

    // Optional FH retention continuous vars for price-risen owned players at w >= 1
    if (retainFhBase[w] >= 0) {
      for (let k = 0; k < profitOwnedIdx.length; k++) {
        const ri = retainFhIdx(k, w);
        colCost[ri] = 0;
        colLower[ri] = 0;
        colUpper[ri] = 1;
        integrality[ri] = INT_CONT;
      }
    }

    // Bank (integer tenths) — exact parity with normal MILP terminal bank objective & upper bound
    colCost[bankCol[w]] = isTerminal ? beta / 10 : 0;
    colLower[bankCol[w]] = 0;
    colUpper[bankCol[w]] = Math.max(2000, totalBudgetTenths + 500);
    integrality[bankCol[w]] = INT_CONT;

    // Transfers & hits
    colCost[trCol[w]] = 0;
    colLower[trCol[w]] = 0;
    colUpper[trCol[w]] = 15;
    integrality[trCol[w]] = INT_INT;

    colCost[hitsCol[w]] = -disc * hitCost;
    colLower[hitsCol[w]] = 0;
    colUpper[hitsCol[w]] = 15;
    integrality[hitsCol[w]] = INT_INT;
  }

  for (let w = 0; w <= H; w++) {
    colCost[ftCol[w]] = 0;
    colLower[ftCol[w]] = w === 0 ? initFT : 0;
    colUpper[ftCol[w]] = w === 0 ? initFT : maxBankedFt;
    integrality[ftCol[w]] = INT_INT;
  }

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

  // Chip uniqueness across horizon
  csc.addRow(-INF, 1, wcCol.map((c) => [c, 1]));
  csc.addRow(-INF, 1, fhCol.map((c) => [c, 1]));
  csc.addRow(-INF, 1, bbCol.map((c) => [c, 1]));
  csc.addRow(-INF, 1, tcCol.map((c) => [c, 1]));

  for (let w = 0; w < H; w++) {
    // At most one chip per gameweek
    csc.addRow(-INF, 1, [
      [wcCol[w], 1],
      [fhCol[w], 1],
      [bbCol[w], 1],
      [tcCol[w], 1],
    ]);
    // No back-to-back Free Hit
    if (w < H - 1) {
      csc.addRow(-INF, 1, [
        [fhCol[w], 1],
        [fhCol[w + 1], 1],
      ]);
    }

    // 1. Permanent squad transitions
    for (let p = 0; p < P; p++) {
      if (w === 0) {
        csc.addRow(initOwned[p], initOwned[p], [
          [sIdx(p, 0), 1],
          [bIdx(p, 0), -1],
          [xIdx(p, 0), 1],
        ]);
        csc.addRow(-INF, 1, [
          [bIdx(p, 0), 1],
          [xIdx(p, 0), 1],
        ]);
      } else {
        csc.addRow(0, 0, [
          [sIdx(p, w), 1],
          [sIdx(p, w - 1), -1],
          [bIdx(p, w), -1],
          [xIdx(p, w), 1],
        ]);
        const entries: Array<[number, number]> = [[bIdx(p, w), 1]];
        for (let k = 0; k <= w; k++) entries.push([xIdx(p, k), 1]);
        csc.addRow(-INF, 1, entries);
      }

      if (fhEligibleWeek[w]) {
        // Tight Free Hit linking: sFh <= fhCol[w], sFh <= ps, ps <= s + sFh, ps <= sFh + (1 - fhCol[w])
        csc.addRow(-INF, 0, [
          [sFhIdx(p, w), 1],
          [fhCol[w], -1],
        ]);
        csc.addRow(-INF, 0, [
          [sFhIdx(p, w), 1],
          [psIdx(p, w), -1],
        ]);
        csc.addRow(-INF, 0, [
          [psIdx(p, w), 1],
          [sIdx(p, w), -1],
          [sFhIdx(p, w), -1],
        ]);
        csc.addRow(-INF, 1, [
          [psIdx(p, w), 1],
          [sFhIdx(p, w), -1],
          [fhCol[w], 1],
        ]);
      }

      // Lineup & captain linking against active playSquad
      csc.addRow(-INF, 0, [
        [lIdx(p, w), 1],
        [psIdx(p, w), -1],
      ]);
      csc.addRow(-INF, 0, [
        [cIdx(p, w), 1],
        [lIdx(p, w), -1],
      ]);

      // Bench Boost linking: ba[p,w] <= playSquad[p,w] - l[p,w] and ba[p,w] <= bb[w]
      csc.addRow(-INF, 0, [
        [baIdx(p, w), 1],
        [psIdx(p, w), -1],
        [lIdx(p, w), 1],
      ]);
      csc.addRow(-INF, 0, [
        [baIdx(p, w), 1],
        [bbCol[w], -1],
      ]);

      // Triple Captain linking: tcCap[p,w] <= c[p,w]
      csc.addRow(-INF, 0, [
        [tcCapIdx(p, w), 1],
        [cIdx(p, w), -1],
      ]);
    }

    // sum_p tcCap[p,w] == tc[w]
    const tcEntries: Array<[number, number]> = [[tcCol[w], -1]];
    for (let p = 0; p < P; p++) tcEntries.push([tcCapIdx(p, w), 1]);
    csc.addRow(0, 0, tcEntries);

    // Tight Bench Boost cardinality cut: sum_p ba[p,w] == 4 * bb[w]
    // (cuts off fractional bb[w] collecting 4.0 bench-boost units while paying only bb[w] * reserve)
    if (canUseChipAt('bboost', w)) {
      const bbEntries: Array<[number, number]> = [[bbCol[w], -4]];
      for (let p = 0; p < P; p++) bbEntries.push([baIdx(p, w), 1]);
      csc.addRow(0, 0, bbEntries);
    }

    // Free Hit temporary squad constraints
    if (fhEligibleWeek[w]) {
      csc.addRow(15, 15, Array.from({ length: P }, (_, p) => [psIdx(p, w), 1]));
      for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as Position[]) {
        const req = rules.squadLimits.counts[pos];
        const entries: Array<[number, number]> = byPos[pos].map((p) => [sFhIdx(p, w), 1]);
        entries.push([fhCol[w], -req]);
        csc.addRow(0, 0, entries);
      }
      for (const members of byClub.values()) {
        if (members.length > rules.squadLimits.maxPerClub) {
          const entries: Array<[number, number]> = members.map((p) => [sFhIdx(p, w), 1]);
          entries.push([fhCol[w], -rules.squadLimits.maxPerClub]);
          csc.addRow(-INF, 0, entries);
        }
      }
      if (w === 0) {
        const fhBudgetEntries: Array<[number, number]> = Array.from({ length: P }, (_, p) => [sFhIdx(p, w), chipCostTenths[p]]);
        fhBudgetEntries.push([fhCol[w], -totalBudgetTenths]);
        csc.addRow(-INF, 0, fhBudgetEntries);
      } else {
        // Exact Free Hit budget at w >= 1: pay marketPrice unless the price-risen player is still owned at w-1
        const fhBudgetEntries: Array<[number, number]> = Array.from({ length: P }, (_, p) => [sFhIdx(p, w), marketTenths[p]]);
        if (retainFhBase[w] >= 0) {
          for (let k = 0; k < profitOwnedIdx.length; k++) {
            const p = profitOwnedIdx[k];
            const discount = marketTenths[p] - saleValueTenths[p];
            const ri = retainFhIdx(k, w);
            csc.addRow(-INF, 0, [[ri, 1], [sFhIdx(p, w), -1]]);
            csc.addRow(-INF, 0, [[ri, 1], [sIdx(p, w - 1), -1]]);
            fhBudgetEntries.push([ri, -discount]);
          }
        }
        fhBudgetEntries.push([fhCol[w], -totalBudgetTenths]);
        csc.addRow(-INF, 0, fhBudgetEntries);
      }
    }

    // 2. Permanent squad composition & max 3 per club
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

    // 5. Exact integer-tenths bank flow on permanent squad
    const bankEntries: Array<[number, number]> = [[bankCol[w], 1]];
    if (w > 0) bankEntries.push([bankCol[w - 1], -1]);
    for (let p = 0; p < P; p++) {
      bankEntries.push([xIdx(p, w), -saleValueTenths[p]]);
      bankEntries.push([bIdx(p, w), marketTenths[p]]);
    }
    csc.addRow(w === 0 ? initBankTenths : 0, w === 0 ? initBankTenths : 0, bankEntries);

    // 6. Transfer count, hits, FH freeze, and FT carry-over
    const trEntries: Array<[number, number]> = [[trCol[w], 1]];
    for (let p = 0; p < P; p++) trEntries.push([bIdx(p, w), -1]);
    csc.addRow(0, 0, trEntries);

    // Freeze permanent transfers during Free Hit week (squad reverts cleanly in w+1)
    csc.addRow(-INF, 15, [
      [trCol[w], 1],
      [fhCol[w], 15],
    ]);

    // hits[w] >= tr[w] - ft[w] - 15 * wc[w]
    csc.addRow(0, INF, [
      [hitsCol[w], 1],
      [trCol[w], -1],
      [ftCol[w], 1],
      [wcCol[w], 15],
    ]);

    // hits[w] <= tr[w] (prevent phantom hits) and hits[w] <= 15 * (1 - wc[w]) (tighten fractional WC)
    csc.addRow(-INF, 0, [
      [hitsCol[w], 1],
      [trCol[w], -1],
    ]);
    csc.addRow(-INF, 15, [
      [hitsCol[w], 1],
      [wcCol[w], 15],
    ]);

    // Normal FT carry-over: ft[w+1] <= ft[w] - tr[w] + hits[w] + 1 + 15 * (wc[w] + fh[w])
    csc.addRow(-INF, 1, [
      [ftCol[w + 1], 1],
      [ftCol[w], -1],
      [trCol[w], 1],
      [hitsCol[w], -1],
      [wcCol[w], -15],
      [fhCol[w], -15],
    ]);

    // WC / FH FT preservation (do not gain +1 during WC/FH week): ft[w+1] <= ft[w] + 5 * (1 - wc[w] - fh[w])
    csc.addRow(-INF, 5, [
      [ftCol[w + 1], 1],
      [ftCol[w], -1],
      [wcCol[w], 5],
      [fhCol[w], 5],
    ]);
  }

  for (let p = 0; p < P; p++) {
    csc.addRow(-INF, 1, Array.from({ length: H }, (_, w) => [xIdx(p, w), 1]));
  }

  const ftLinkEntries: Array<[number, number]> = [[ftCol[H], -1]];
  for (let k = 0; k < maxBankedFt; k++) ftLinkEntries.push([ftBinIdx(k), 1]);
  csc.addRow(-INF, 0, ftLinkEntries);
  for (let k = 1; k < maxBankedFt; k++) {
    csc.addRow(-INF, 0, [
      [ftBinIdx(k), 1],
      [ftBinIdx(k - 1), -1],
    ]);
  }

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
      model.options.set('time_limit', Math.min(timeLimitSec, 10));
      model.options.set('mip_rel_gap', 0.005);
      model.options.set('mip_heuristic_effort', 0.15);
      const runRes = model.run();
      const rawGap = Number(model.info.get('mip_gap') ?? NaN);
      gap = Number.isFinite(rawGap) ? Math.max(0, rawGap) : (runRes.modelStatus === 7 ? 0 : 1);
      status = classifyStatus(runRes.modelStatus, gap);
      const primalStatus = Number(model.info.get('primal_solution_status') ?? 0);
      if (status !== 'infeasible' && primalStatus === 2) {
        const sol = model.getSolution();
        if (sol.colValue && sol.colValue.length >= numCols) {
          const cv = sol.colValue;
          const weekPlans: MilpWeekPlan[] = [];
          const chipSchedule: Array<{ gw: number; chip: FplChipName }> = [];
          for (let w = 0; w < H; w++) {
            let chipPlayed: FplChipName | null = null;
            if (cv[wcCol[w]] > 0.5) chipPlayed = 'wildcard';
            else if (cv[fhCol[w]] > 0.5) chipPlayed = 'freehit';
            else if (cv[bbCol[w]] > 0.5) chipPlayed = 'bboost';
            else if (cv[tcCol[w]] > 0.5) chipPlayed = 'tcaptain';
            if (chipPlayed) chipSchedule.push({ gw: nextGwNumber + w, chip: chipPlayed });

            const buys: number[] = [];
            const sells: number[] = [];
            const squadIds: number[] = [];
            const fhSquadIds: number[] = [];
            const lineupIds: number[] = [];
            let captainId = 0;
            for (let p = 0; p < P; p++) {
              if (cv[bIdx(p, w)] > 0.5) buys.push(pool[p].id);
              if (cv[xIdx(p, w)] > 0.5) sells.push(pool[p].id);
              if (cv[sIdx(p, w)] > 0.5) squadIds.push(pool[p].id);
              if (fhEligibleWeek[w] && cv[sFhIdx(p, w)] > 0.5) fhSquadIds.push(pool[p].id);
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
              bankAfterTenths: Math.max(0, Math.round(cv[bankCol[w]])),
              ftBefore: Math.round(cv[ftCol[w]]),
              hits: Math.max(0, Math.round(cv[hitsCol[w]])),
              transfers: buys.length,
              chipPlayed,
              fhSquadIds: chipPlayed === 'freehit' ? fhSquadIds : undefined,
            });
          }

          const obj = Number(model.info.get('objective_function_value') ?? 0);
          const w0Buys = [...(weekPlans[0]?.buys ?? [])].sort((a, b) => a - b);
          const w0Sells = [...(weekPlans[0]?.sells ?? [])].sort((a, b) => a - b);
          result = {
            weekPlans,
            week0Key: `JC:${chipSchedule.map((c) => `${c.chip}@${c.gw}`).join(',')}|B:${w0Buys.join(',')}|S:${w0Sells.join(',')}`,
            week0Buys: w0Buys,
            week0Sells: w0Sells,
            milpObjective: obj,
            solverGap: gap,
            status,
            solveMs: Date.now() - tStart,
            chipSchedule,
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
