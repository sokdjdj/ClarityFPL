import type { MultiGwPlanOption, PlayerPrediction, Position, TransferMove, TransferSuggestion } from '../src/types/fpl';
import { FPL_2026_27_RULES } from './scoringConfig';

export type FplChipName = 'wildcard' | 'freehit' | 'bboost' | 'tcaptain';

export interface SquadLegalityResult {
  isLegal: boolean;
  reason: string | null;
}

const round1 = (v: number) => Math.round(v * 10) / 10;
const round2 = (v: number) => Math.round(v * 100) / 100;

/**
 * Validates full 15-player FPL squad legality:
 * - Exact 15 unique players
 * - 2 GKP, 5 DEF, 5 MID, 3 FWD
 * - Max 3 per Premier League club
 * - Non-negative bank remaining
 * - At least 1 valid starting XI formation (1 GKP + >=3 DEF + >=2 MID + >=1 FWD)
 */
export function validateSquadLegality(squadPlayers: PlayerPrediction[], bankRemaining: number): SquadLegalityResult {
  if (bankRemaining < -1e-4) {
    return { isLegal: false, reason: `Negative bank remaining (${bankRemaining.toFixed(1)}m)` };
  }
  const rules = FPL_2026_27_RULES.squadLimits;
  const ids = new Set<number>();
  const posCounts: Record<Position, number> = { GKP: 0, DEF: 0, MID: 0, FWD: 0 };
  const clubCounts = new Map<number, number>();

  for (const p of squadPlayers) {
    if (ids.has(p.id)) return { isLegal: false, reason: `Duplicate player ${p.webName}` };
    ids.add(p.id);
    posCounts[p.position]++;
    const c = (clubCounts.get(p.teamId) ?? 0) + 1;
    if (c > rules.maxPerClub) {
      return { isLegal: false, reason: `Club ${p.teamShort} exceeds max ${rules.maxPerClub}` };
    }
    clubCounts.set(p.teamId, c);
  }

  if (squadPlayers.length !== rules.size) {
    return { isLegal: false, reason: `Squad size ${squadPlayers.length} !== ${rules.size}` };
  }
  for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as Position[]) {
    if (posCounts[pos] !== rules.counts[pos]) {
      return { isLegal: false, reason: `${pos} count ${posCounts[pos]} !== ${rules.counts[pos]}` };
    }
  }
  const hasLegalXI = rules.legalFormations.some(
    (f) => posCounts.GKP >= 1 && posCounts.DEF >= f.def && posCounts.MID >= f.mid && posCounts.FWD >= f.fwd,
  );
  if (!hasLegalXI) return { isLegal: false, reason: 'No valid starting XI formation' };
  return { isLegal: true, reason: null };
}

function getWeekXPts(p: PlayerPrediction, weekIdx: number, horizonGWs: number): number {
  if (p.horizonGwXPts && p.horizonGwXPts[weekIdx] !== undefined) return p.horizonGwXPts[weekIdx];
  if (weekIdx === 0) return p.nextGwXPts;
  return p.fiveGwXPts / Math.max(1, Math.min(5, horizonGWs));
}

/**
 * Per-horizon play probability using Stage 4's horizon-specific minutes model output
 * when available, or a smooth recovery curve 1 - (1 - pPlay) * 0.55^w (replaces flat 0.85).
 */
export function getWeekPPlay(p: PlayerPrediction, weekIdx: number, horizonGWs: number): number {
  if (p.horizonPPlay && p.horizonPPlay[weekIdx] !== undefined) {
    return Math.max(0, Math.min(0.99, p.horizonPPlay[weekIdx]));
  }
  if (weekIdx === 0) return Math.max(0, Math.min(0.99, p.pPlay));
  if (getWeekXPts(p, weekIdx, horizonGWs) <= 0.05) return 0;
  return Math.max(0, Math.min(0.99, 1 - (1 - Math.max(0, Math.min(0.99, p.pPlay))) * Math.pow(0.55, weekIdx)));
}

/**
 * Explicit decaying marginal option value of banking one extra free transfer
 * (strictly decreasing from f=0 to 0 at max banked FTs = 5; replaces flat 2.2 threshold).
 */
export function computeFtOptionValue(currentFts: number): number {
  const f = Math.max(0, Math.min(FPL_2026_27_RULES.maxBankedFreeTransfers, Math.round(currentFts)));
  // Calibrated marginal value of going from f -> min(5, f+1) FTs
  const table = [2.0, 1.5, 1.0, 0.55, 0.25, 0.0];
  return table[f] ?? 0;
}

/**
 * Remaining-half-season opportunity-cost reserve for chip timing.
 * Decays monotonically to 0 at the GW19 (first half) and GW38 (second half) expiry deadlines.
 */
export function computeChipOpportunityReserve(chip: FplChipName, targetGw: number): number {
  const halfEnd = targetGw <= 19 ? 19 : 38;
  const gwsLeft = Math.max(0, halfEnd - targetGw); // 0 on expiry GW -> use it or lose it
  const frac = Math.min(1, gwsLeft / 12);
  // Structural FPL DGW/BGW/squad-rebuild benchmarks (monotonically decay to 0 at GW19/GW38 expiry)
  const peak = chip === 'tcaptain' ? 8.5 : chip === 'bboost' ? 14.5 : chip === 'freehit' ? 14.0 : 18.0;
  return round2(peak * Math.pow(frac, 0.85));
}

// Module-level zero-allocation scratch buffers for computeExactAutoSubEV
const _pDef = new Float64Array(6);
const _pMid = new Float64Array(6);
const _pFwd = new Float64Array(4);
const _bPos = new Uint8Array(3);
const _bPlay = new Float64Array(3);
const _bCond = new Float64Array(3);
const _maskProbs = new Float64Array(8);
const _minPos: [number, number, number] = [3, 2, 1];

/**
 * Exact bench-order auto-sub expectation cascade (replaces the flat 0.65 fudge).
 * - GKP: swaps strictly GKP-for-GKP when starting GKP does not play.
 * - Outfield: factors starting miss counts into 3 independent 1D positional Poisson-binomial
 *   arrays (zero per-call heap allocations) and promotes bench slots B1 -> B2 -> B3 in exact FPL
 *   order, enforcing legal formation minimums (>=3 DEF, >=2 MID, >=1 FWD) and each bench player's pPlay.
 */
export function computeExactAutoSubEV(
  bestXI: PlayerPrediction[],
  benchGk: PlayerPrediction[],
  benchOut: PlayerPrediction[],
  valFn: (p: PlayerPrediction) => number,
  playFn: (p: PlayerPrediction) => number,
): number {
  let xiGk: PlayerPrediction | undefined;
  let cDefInit = 0, cMidInit = 0, cFwdInit = 0;
  _pDef[0] = 1; _pDef[1] = 0; _pDef[2] = 0; _pDef[3] = 0; _pDef[4] = 0; _pDef[5] = 0;
  _pMid[0] = 1; _pMid[1] = 0; _pMid[2] = 0; _pMid[3] = 0; _pMid[4] = 0; _pMid[5] = 0;
  _pFwd[0] = 1; _pFwd[1] = 0; _pFwd[2] = 0; _pFwd[3] = 0;

  for (let i = 0; i < bestXI.length; i++) {
    const p = bestXI[i];
    const pos = p.position;
    if (pos === 'GKP') {
      if (!xiGk) xiGk = p;
      continue;
    }
    const q = Math.max(0, Math.min(1, 1 - playFn(p)));
    const keep = 1 - q;
    if (pos === 'DEF') {
      cDefInit++;
      if (q >= 1e-6) {
        for (let k = cDefInit; k >= 1; k--) _pDef[k] = _pDef[k] * keep + _pDef[k - 1] * q;
        _pDef[0] *= keep;
      }
    } else if (pos === 'MID') {
      cMidInit++;
      if (q >= 1e-6) {
        for (let k = cMidInit; k >= 1; k--) _pMid[k] = _pMid[k] * keep + _pMid[k - 1] * q;
        _pMid[0] *= keep;
      }
    } else {
      cFwdInit++;
      if (q >= 1e-6) {
        for (let k = cFwdInit; k >= 1; k--) _pFwd[k] = _pFwd[k] * keep + _pFwd[k - 1] * q;
        _pFwd[0] *= keep;
      }
    }
  }

  const gkSubEv = xiGk && benchGk[0] ? (1 - playFn(xiGk)) * valFn(benchGk[0]) : 0;
  const nB = Math.min(3, benchOut.length);
  if (nB === 0 || cDefInit + cMidInit + cFwdInit === 0) return round2(gkSubEv);

  let maxBenchVal = 0;
  for (let j = 0; j < nB; j++) {
    const bp = benchOut[j];
    const bv = valFn(bp);
    const bpPlay = playFn(bp);
    _bPos[j] = bp.position === 'DEF' ? 0 : bp.position === 'MID' ? 1 : 2;
    _bPlay[j] = bpPlay;
    _bCond[j] = bpPlay > 0.01 ? bv / bpPlay : bv;
    if (bv > maxBenchVal) maxBenchVal = bv;
  }
  if (maxBenchVal <= 1e-4) return round2(gkSubEv);

  const masks = 1 << nB;
  for (let mask = 1; mask < masks; mask++) {
    let mp = 1;
    for (let j = 0; j < nB; j++) mp *= (mask & (1 << j)) ? _bPlay[j] : 1 - _bPlay[j];
    _maskProbs[mask] = mp;
  }

  let outSubEv = 0;
  for (let d = 0; d <= cDefInit; d++) {
    const pd = _pDef[d];
    if (pd <= 1e-7) continue;
    const baseD = cDefInit - d;
    for (let m = 0; m <= cMidInit; m++) {
      const pdm = pd * _pMid[m];
      if (pdm <= 1e-7) continue;
      const baseM = cMidInit - m;
      for (let f = 0; f <= cFwdInit; f++) {
        const totalMiss = d + m + f;
        if (totalMiss === 0) continue;
        const stProb = pdm * _pFwd[f];
        if (stProb <= 1e-7) continue;
        const baseF = cFwdInit - f;

        let stateEv = 0;
        for (let mask = 1; mask < masks; mask++) {
          const mProb = _maskProbs[mask];
          if (mProb <= 1e-9) continue;

          let cD = baseD, cM = baseM, cF = baseF;
          let slotsLeft = totalMiss;
          let usedMask = 0;
          let ev = 0;

          // Pass 1: fill any position below legal minimum in bench order
          for (let j = 0; j < nB && slotsLeft > 0; j++) {
            const bit = 1 << j;
            if (!(mask & bit)) continue;
            const bp = _bPos[j];
            const curC = bp === 0 ? cD : bp === 1 ? cM : cF;
            if (curC < _minPos[bp]) {
              usedMask |= bit;
              if (bp === 0) cD++; else if (bp === 1) cM++; else cF++;
              slotsLeft--;
              ev += _bCond[j];
            }
          }
          // Pass 2: fill remaining slots in bench order if remaining minimums stay feasible
          for (let j = 0; j < nB && slotsLeft > 0; j++) {
            const bit = 1 << j;
            if ((usedMask & bit) || !(mask & bit)) continue;
            const bp = _bPos[j];
            const nD = cD + (bp === 0 ? 1 : 0);
            const nM = cM + (bp === 1 ? 1 : 0);
            const nF = cF + (bp === 2 ? 1 : 0);
            const remDeficit =
              (nD < 3 ? 3 - nD : 0) +
              (nM < 2 ? 2 - nM : 0) +
              (nF < 1 ? 1 - nF : 0);
            if (remDeficit <= slotsLeft - 1) {
              usedMask |= bit;
              cD = nD; cM = nM; cF = nF;
              slotsLeft--;
              ev += _bCond[j];
            }
          }
          stateEv += mProb * ev;
        }
        outSubEv += stProb * stateEv;
      }
    }
  }

  return round2(gkSubEv + outSubEv);
}

function totalHorizonXPts(p: PlayerPrediction, horizonGWs: number): number {
  let sum = 0;
  for (let w = 0; w < horizonGWs; w++) sum += getWeekXPts(p, w, horizonGWs);
  return sum;
}

export function scoreSquadForWeek(
  squadPlayers: PlayerPrediction[],
  weekIdx: number,
  horizonGWs: number,
  chip: FplChipName | null = null,
): number {
  const rules = FPL_2026_27_RULES.squadLimits;
  const val = (p: PlayerPrediction) => getWeekXPts(p, weekIdx, horizonGWs);
  const playFn = (p: PlayerPrediction) => getWeekPPlay(p, weekIdx, horizonGWs);

  const gkps: PlayerPrediction[] = [];
  const defs: PlayerPrediction[] = [];
  const mids: PlayerPrediction[] = [];
  const fwds: PlayerPrediction[] = [];
  for (let i = 0; i < squadPlayers.length; i++) {
    const p = squadPlayers[i];
    if (p.position === 'GKP') gkps.push(p);
    else if (p.position === 'DEF') defs.push(p);
    else if (p.position === 'MID') mids.push(p);
    else fwds.push(p);
  }
  const byValDesc = (a: PlayerPrediction, b: PlayerPrediction) => val(b) - val(a);
  gkps.sort(byValDesc);
  defs.sort(byValDesc);
  mids.sort(byValDesc);
  fwds.sort(byValDesc);

  let bestF: { def: number; mid: number; fwd: number } | null = null;
  let bestScore = -Infinity;
  const g0Val = gkps.length > 0 ? val(gkps[0]) : 0;
  for (let fi = 0; fi < rules.legalFormations.length; fi++) {
    const f = rules.legalFormations[fi];
    if (gkps.length < 1 || defs.length < f.def || mids.length < f.mid || fwds.length < f.fwd) continue;
    let sc = g0Val;
    for (let i = 0; i < f.def; i++) sc += val(defs[i]);
    for (let i = 0; i < f.mid; i++) sc += val(mids[i]);
    for (let i = 0; i < f.fwd; i++) sc += val(fwds[i]);
    if (sc > bestScore) {
      bestScore = sc;
      bestF = f;
    }
  }

  let bestXI: PlayerPrediction[];
  let benchGk: PlayerPrediction[];
  let benchOut: PlayerPrediction[];
  if (bestF) {
    bestXI = [gkps[0]];
    for (let i = 0; i < bestF.def; i++) bestXI.push(defs[i]);
    for (let i = 0; i < bestF.mid; i++) bestXI.push(mids[i]);
    for (let i = 0; i < bestF.fwd; i++) bestXI.push(fwds[i]);
    benchGk = gkps.slice(1);
    benchOut = [];
    for (let i = bestF.def; i < defs.length; i++) benchOut.push(defs[i]);
    for (let i = bestF.mid; i < mids.length; i++) benchOut.push(mids[i]);
    for (let i = bestF.fwd; i < fwds.length; i++) benchOut.push(fwds[i]);
    benchOut.sort(byValDesc);
  } else {
    const sorted = [...squadPlayers].sort(byValDesc);
    bestXI = sorted.slice(0, 11);
    bestScore = bestXI.reduce((s, p) => s + val(p), 0);
    benchGk = [];
    benchOut = [];
    for (let i = 11; i < sorted.length; i++) {
      if (sorted[i].position === 'GKP') benchGk.push(sorted[i]);
      else benchOut.push(sorted[i]);
    }
  }

  let capBonus = 0;
  if (bestXI.length > 0) {
    const sortedCap = [...bestXI].sort(byValDesc);
    if (sortedCap.length >= 2) {
      let bestPair = -Infinity;
      const lim = Math.min(6, sortedCap.length);
      for (let i = 0; i < lim; i++) {
        const c = sortedCap[i];
        const cVal = val(c);
        const pZero = Math.max(0, Math.min(1, 1 - playFn(c)));
        for (let j = 0; j < lim; j++) {
          if (i === j) continue;
          const ev = cVal + pZero * val(sortedCap[j]);
          if (ev > bestPair) bestPair = ev;
        }
      }
      capBonus = bestPair > -Infinity ? bestPair : val(sortedCap[0]);
    } else {
      capBonus = val(sortedCap[0]);
    }
  }
  const capMult = chip === 'tcaptain' ? 2 : 1; // +1x normal (2x total) or +2x Triple Captain (3x total)

  if (chip === 'bboost') {
    let benchSum = 0;
    for (let i = 0; i < benchGk.length; i++) benchSum += val(benchGk[i]);
    for (let i = 0; i < benchOut.length; i++) benchSum += val(benchOut[i]);
    return bestScore + capBonus * capMult + benchSum;
  }

  const autoSub = computeExactAutoSubEV(bestXI, benchGk, benchOut, val, playFn);

  return bestScore + capBonus * capMult + autoSub;
}

/**
 * Club-slot-aware Pareto dominance pruning per (position, teamId):
 * Because a squad can hold up to maxSlots = min(maxPerClub, posCount) players from the same
 * club and position, a candidate is pruned only if at least `maxSlots` distinct non-owned players
 * from that same (position, club) each dominate it (price <= cand.price AND weekScore >= cand.weekScore
 * across every week in [fromWeek, horizonGWs)).
 */
export function paretoPruneCandidates(
  allPlayers: PlayerPrediction[],
  ownedIds: Set<number>,
  horizonGWs: number,
  fromWeek = 0,
): Map<Position, PlayerPrediction[]> {
  const rules = FPL_2026_27_RULES.squadLimits;
  const byPosTeam = new Map<string, PlayerPrediction[]>();
  for (const p of allPlayers) {
    if (ownedIds.has(p.id)) continue;
    // Keep zero-xPts cheap bench fodder (<= £4.5m) so the optimizer can always free cash (fixes Defect 3).
    let maxW = 0;
    for (let w = fromWeek; w < horizonGWs; w++) {
      const vw = getWeekXPts(p, w, horizonGWs);
      if (vw > maxW) maxW = vw;
    }
    if (maxW <= 0.01 && p.price > 4.5 + 1e-4) continue;
    const key = `${p.position}:${p.teamId}`;
    const arr = byPosTeam.get(key);
    if (arr) arr.push(p);
    else byPosTeam.set(key, [p]);
  }

  const byPos: Map<Position, PlayerPrediction[]> = new Map([
    ['GKP', []],
    ['DEF', []],
    ['MID', []],
    ['FWD', []],
  ]);

  const remScore = (p: PlayerPrediction) => {
    let s = 0;
    for (let w = fromWeek; w < horizonGWs; w++) s += getWeekXPts(p, w, horizonGWs);
    return s;
  };

  for (const group of byPosTeam.values()) {
    if (group.length === 0) continue;
    const pos = group[0].position;
    const maxSlots = Math.min(rules.maxPerClub, rules.counts[pos]);
    group.sort((a, b) => a.price - b.price || remScore(b) - remScore(a));
    const kept: PlayerPrediction[] = [];
    for (const cand of group) {
      let dominatorCount = 0;
      for (const f of kept) {
        if (f.price <= cand.price) {
          let allWeeksBetterEq = true;
          for (let w = fromWeek; w < horizonGWs; w++) {
            if (getWeekXPts(f, w, horizonGWs) < getWeekXPts(cand, w, horizonGWs) - 1e-6) {
              allWeeksBetterEq = false;
              break;
            }
          }
          if (allWeeksBetterEq) {
            dominatorCount++;
            if (dominatorCount >= maxSlots) break;
          }
        }
      }
      if (dominatorCount < maxSlots) kept.push(cand);
    }
    for (const f of kept) byPos.get(f.position)!.push(f);
  }

  for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as Position[]) {
    byPos.get(pos)!.sort((a, b) => remScore(b) - remScore(a));
  }
  return byPos;
}

/**
 * Heuristic 15-player squad builder for Wildcard or Free Hit under total budget and <=3/club:
 * seeds the cheapest legal 15, runs greedy 1-opt upgrades, then runs bounded 2-opt
 * budget-redistribution swaps (downtrade one slot + upgrade another) until local convergence.
 */
export function buildHeuristicChipSquad(
  allPlayers: PlayerPrediction[],
  totalBudget: number,
  targetWeek: number,
  horizonGWs: number,
  singleWeekOnly: boolean,
  ownedSellPrices?: Map<number, number>,
): { squad: PlayerPrediction[]; bank: number; score: number } | null {
  const rules = FPL_2026_27_RULES.squadLimits;
  const evalFn = (p: PlayerPrediction) => {
    if (singleWeekOnly) return getWeekXPts(p, targetWeek, horizonGWs);
    let s = 0;
    for (let w = targetWeek; w < horizonGWs; w++) s += getWeekXPts(p, w, horizonGWs);
    return s;
  };
  // Keeping an already-owned player costs their selling price; buying an unowned player costs market price.
  const costOf = (p: PlayerPrediction) =>
    ownedSellPrices?.has(p.id) ? (ownedSellPrices.get(p.id) ?? p.price) : p.price;

  // Dominance-safe filtering (Stage 5): only exclude strictly zero-EV non-fodder players
  const candidates = allPlayers
    .filter((p) => evalFn(p) > 0.01 || costOf(p) <= 4.5 || ownedSellPrices?.has(p.id))
    .sort((a, b) => evalFn(b) - evalFn(a));

  const picked: PlayerPrediction[] = [];
  const counts: Record<Position, number> = { GKP: 0, DEF: 0, MID: 0, FWD: 0 };
  const clubs = new Map<number, number>();
  const pickedIds = new Set<number>();
  let spent = 0;

  // Seed with cheapest legal 15 first (using costOf so retaining owned players is always affordable)
  for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as Position[]) {
    const need = rules.counts[pos];
    const cheapPool = candidates
      .filter((p) => p.position === pos)
      .sort((a, b) => costOf(a) - costOf(b) || evalFn(b) - evalFn(a));
    for (const p of cheapPool) {
      if (counts[pos] >= need) break;
      const cCnt = clubs.get(p.teamId) ?? 0;
      if (cCnt >= rules.maxPerClub) continue;
      picked.push(p);
      pickedIds.add(p.id);
      counts[pos]++;
      clubs.set(p.teamId, cCnt + 1);
      spent += costOf(p);
    }
  }
  if (picked.length < 15 || spent > totalBudget + 1e-4) return null;

  // Pass 1: Greedy best-improvement 1-opt swaps
  let bank = totalBudget - spent;
  for (let pass = 0; pass < 30; pass++) {
    let bestGain = 1e-4;
    let bestOutIdx = -1;
    let bestIn: PlayerPrediction | null = null;
    for (let oi = 0; oi < picked.length; oi++) {
      const outP = picked[oi];
      const outVal = evalFn(outP);
      const maxInPrice = costOf(outP) + bank + 1e-4;
      for (const inP of candidates) {
        if (inP.position !== outP.position || pickedIds.has(inP.id) || costOf(inP) > maxInPrice) continue;
        const cCnt = clubs.get(inP.teamId) ?? 0;
        const effCnt = inP.teamId === outP.teamId ? cCnt - 1 : cCnt;
        if (effCnt >= rules.maxPerClub) continue;
        const gain = evalFn(inP) - outVal;
        if (gain > bestGain) {
          bestGain = gain;
          bestOutIdx = oi;
          bestIn = inP;
        }
      }
    }
    if (bestOutIdx < 0 || !bestIn) break;
    const old = picked[bestOutIdx];
    picked[bestOutIdx] = bestIn;
    pickedIds.delete(old.id);
    pickedIds.add(bestIn.id);
    clubs.set(old.teamId, (clubs.get(old.teamId) ?? 1) - 1);
    clubs.set(bestIn.teamId, (clubs.get(bestIn.teamId) ?? 0) + 1);
    bank += costOf(old) - costOf(bestIn);
  }

  // Pass 2: Bounded 2-opt budget-redistribution swaps with price-bucketed candidate coverage
  const shortByPos: Record<Position, PlayerPrediction[]> = { GKP: [], DEF: [], MID: [], FWD: [] };
  const chipBuckets = [4.5, 5.5, 6.5, 7.5, 9.0];
  for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as Position[]) {
    const posPool = candidates.filter((p) => p.position === pos);
    const merged = new Map<number, PlayerPrediction>();
    for (const p of posPool.slice(0, 18)) merged.set(p.id, p);
    for (const cap of chipBuckets) {
      let added = 0;
      for (const p of posPool) {
        if (costOf(p) <= cap + 1e-4) {
          merged.set(p.id, p);
          if (++added >= 5) break;
        }
      }
    }
    const topCheap = [...posPool].sort((a, b) => costOf(a) - costOf(b) || evalFn(b) - evalFn(a)).slice(0, 10);
    for (const p of topCheap) merged.set(p.id, p);
    shortByPos[pos] = Array.from(merged.values());
  }

  for (let pass = 0; pass < 8; pass++) {
    let bestGain = 1e-4;
    let bestSwap: { i: number; j: number; inI: PlayerPrediction; inJ: PlayerPrediction } | null = null;
    for (let i = 0; i < picked.length; i++) {
      const outI = picked[i];
      const valI = evalFn(outI);
      for (let j = i + 1; j < picked.length; j++) {
        const outJ = picked[j];
        const pairBudget = costOf(outI) + costOf(outJ) + bank + 1e-4;
        const outSum = valI + evalFn(outJ);
        for (const inI of shortByPos[outI.position]) {
          if (pickedIds.has(inI.id) || costOf(inI) > pairBudget - 3.8) continue;
          for (const inJ of shortByPos[outJ.position]) {
            if (inJ.id === inI.id || pickedIds.has(inJ.id)) continue;
            if (costOf(inI) + costOf(inJ) > pairBudget) continue;
            const gain = evalFn(inI) + evalFn(inJ) - outSum;
            if (gain <= bestGain) continue;
            // Verify <=3/club after both replacements
            const clubDelta = new Map<number, number>();
            clubDelta.set(outI.teamId, (clubDelta.get(outI.teamId) ?? 0) - 1);
            clubDelta.set(outJ.teamId, (clubDelta.get(outJ.teamId) ?? 0) - 1);
            clubDelta.set(inI.teamId, (clubDelta.get(inI.teamId) ?? 0) + 1);
            clubDelta.set(inJ.teamId, (clubDelta.get(inJ.teamId) ?? 0) + 1);
            let legalClub = true;
            for (const [tid, d] of clubDelta) {
              if ((clubs.get(tid) ?? 0) + d > rules.maxPerClub) {
                legalClub = false;
                break;
              }
            }
            if (!legalClub) continue;
            bestGain = gain;
            bestSwap = { i, j, inI, inJ };
          }
        }
      }
    }
    if (!bestSwap) break;
    const oldI = picked[bestSwap.i];
    const oldJ = picked[bestSwap.j];
    picked[bestSwap.i] = bestSwap.inI;
    picked[bestSwap.j] = bestSwap.inJ;
    pickedIds.delete(oldI.id);
    pickedIds.delete(oldJ.id);
    pickedIds.add(bestSwap.inI.id);
    pickedIds.add(bestSwap.inJ.id);
    clubs.set(oldI.teamId, (clubs.get(oldI.teamId) ?? 1) - 1);
    clubs.set(oldJ.teamId, (clubs.get(oldJ.teamId) ?? 1) - 1);
    clubs.set(bestSwap.inI.teamId, (clubs.get(bestSwap.inI.teamId) ?? 0) + 1);
    clubs.set(bestSwap.inJ.teamId, (clubs.get(bestSwap.inJ.teamId) ?? 0) + 1);
    bank += costOf(oldI) + costOf(oldJ) - costOf(bestSwap.inI) - costOf(bestSwap.inJ);
  }

  const leg = validateSquadLegality(picked, bank);
  if (!leg.isLegal) return null;

  let score = 0;
  if (singleWeekOnly) {
    score = scoreSquadForWeek(picked, targetWeek, horizonGWs, null);
  } else {
    for (let w = targetWeek; w < horizonGWs; w++) score += scoreSquadForWeek(picked, w, horizonGWs, null);
  }
  return { squad: picked, bank: round1(bank), score };
}

function getRemainingPosScore(p: PlayerPrediction, fromWeek: number, horizonGWs: number): number {
  let s = 0;
  for (let w = fromWeek; w < horizonGWs; w++) s += getWeekXPts(p, w, horizonGWs);
  return s;
}

export interface TransferSolverResult {
  plans: MultiGwPlanOption[];
  suggestions: TransferSuggestion[];
  exactOneGwMoves: TransferMove[];
}

/**
 * Multi-GW Transfer & Chip Planner across 5–6 Gameweeks:
 * - Exact 1-FT enumeration over the club-slot-aware Pareto-preserved player pool
 * - Heuristic 2-transfer shortlist search, width-6 3-step beam search, and greedy+2-opt chip squads
 * - Enforces selling prices, banked FTs (1..5), -4 hits, <=3/club, and legal formations
 */
export function solveMultiGwTransferPlans(params: {
  squadPlayers: PlayerPrediction[];
  allPlayers: PlayerPrediction[];
  bank: number;
  freeTransfers?: number;
  sellingPrices?: Map<number, number>;
  horizonGWs?: number;
  availableChips?: FplChipName[];
  nextGwNumber?: number;
  lastFreeHitGw?: number | null;
}): TransferSolverResult {
  const {
    squadPlayers,
    allPlayers,
    bank,
    freeTransfers = 1,
    sellingPrices,
    horizonGWs = 6,
    availableChips = [],
    nextGwNumber: nextGwOverride,
    lastFreeHitGw = null,
  } = params;
  const rules = FPL_2026_27_RULES;
  const H = Math.max(5, Math.min(6, horizonGWs));
  const clampedFT = Math.max(0, Math.min(rules.maxBankedFreeTransfers, Math.round(freeTransfers)));
  const getSellPrice = (p: PlayerPrediction, ownedSinceStart: Set<number>) =>
    ownedSinceStart.has(p.id) ? (sellingPrices?.get(p.id) ?? p.price) : p.price;

  const initialIds = new Set(squadPlayers.map((p) => p.id));
  const paretoByPos = paretoPruneCandidates(allPlayers, initialIds, H, 0);

  // Baseline Hold score across weeks 0..H-1 (starting XI + captain + autosub each week)
  const holdWeeklyScores: number[] = [];
  let holdTotalScore = 0;
  for (let w = 0; w < H; w++) {
    const ws = scoreSquadForWeek(squadPlayers, w, H, null);
    holdWeeklyScores.push(ws);
    holdTotalScore += ws;
  }

  const formatMove = (outP: PlayerPrediction, inP: PlayerPrediction, sellP: number, gwNum: number): TransferMove => ({
    gw: gwNum,
    outPlayer: outP,
    inPlayer: inP,
    priceDelta: round1(inP.price - sellP),
    delta5GwXPts: round2(totalHorizonXPts(inP, 5) - totalHorizonXPts(outP, 5)),
    rationale:
      outP.chanceOfPlaying < 75
        ? `${outP.webName} flagged (${outP.chanceOfPlaying}% fit)`
        : inP.defConProb >= 0.45
          ? `${Math.round(inP.defConProb * 100)}% def-con upside`
          : `${inP.fiveGwXPts.toFixed(1)} vs ${outP.fiveGwXPts.toFixed(1)} 5-GW xPts`,
  });

  // 1) Exact Single-GW 1-Transfer Enumeration over ALL Pareto-pruned players,
  // ranked strictly by true net Starting XI + Captain + Auto-Sub gain within exact budget & squad legality.
  const clubCounts = new Map<number, number>();
  for (const p of squadPlayers) clubCounts.set(p.teamId, (clubCounts.get(p.teamId) ?? 0) + 1);
  const nextGwNumber = nextGwOverride ?? squadPlayers.find((p) => p.nextFixtures[0]?.event)?.nextFixtures[0]?.event ?? 1;
  const maxPerClub = rules.squadLimits.maxPerClub;
  const baseSquadLegal = validateSquadLegality(squadPlayers, bank).isLegal;

  // Fast cache for remaining H-week player totals and sound captain-lift bounds
  const remScoreCache = new Map<number, number>();
  const weekXPtsCache = new Map<number, number[]>();
  const getCachedWeekArr = (p: PlayerPrediction): number[] => {
    let arr = weekXPtsCache.get(p.id);
    if (!arr) {
      arr = new Array<number>(H);
      let s = 0;
      for (let w = 0; w < H; w++) {
        const vw = getWeekXPts(p, w, H);
        arr[w] = vw;
        s += vw;
      }
      weekXPtsCache.set(p.id, arr);
      remScoreCache.set(p.id, s);
    }
    return arr;
  };
  const getCachedRemScore = (p: PlayerPrediction): number => {
    const c = remScoreCache.get(p.id);
    if (c !== undefined) return c;
    getCachedWeekArr(p);
    return remScoreCache.get(p.id) ?? 0;
  };
  const capLiftOf = (p: PlayerPrediction, baseCapByW: number[]): number => {
    const arr = getCachedWeekArr(p);
    let lift = 0;
    for (let w = 0; w < H; w++) {
      if (arr[w] > baseCapByW[w]) lift += arr[w] - baseCapByW[w];
    }
    return lift;
  };
  const dummyZero = {
    ...squadPlayers[0],
    id: -1,
    teamId: -999,
    nextGwXPts: 0,
    fiveGwXPts: 0,
    horizonGwXPts: new Array<number>(H).fill(0),
    horizonPPlay: new Array<number>(H).fill(0),
    pPlay: 0,
    pStart: 0,
    p60Plus: 0,
  } as PlayerPrediction;
  const scoreWithout = (excludedA: number, excludedB = -1): { totalScore: number; capByW: number[] } => {
    const capByW = new Array<number>(H).fill(0);
    const masked = new Array<PlayerPrediction>(squadPlayers.length);
    for (let k = 0; k < squadPlayers.length; k++) {
      const p = squadPlayers[k];
      if (p.id === excludedA || p.id === excludedB) {
        masked[k] = { ...dummyZero, position: p.position };
      } else {
        masked[k] = p;
        const arr = getCachedWeekArr(p);
        for (let w = 0; w < H; w++) {
          if (arr[w] > capByW[w]) capByW[w] = arr[w];
        }
      }
    }
    let totalScore = 0;
    for (let w = 0; w < H; w++) totalScore += scoreSquadForWeek(masked, w, H, null);
    return { totalScore, capByW };
  };

  const bestSingleByOut: Array<{ move: TransferMove; netGain: number; nextSquad: PlayerPrediction[]; remBank: number }> = [];
  const secondarySingleMoves: Array<{ move: TransferMove; netGain: number }> = [];

  for (const outP of squadPlayers) {
    const sellP = getSellPrice(outP, initialIds);
    const maxAffordable = round1(sellP + bank);
    const perOutScored: Array<{ inP: PlayerPrediction; netGain: number; nextSquad: PlayerPrediction[]; remBank: number }> = [];
    const base14 = scoreWithout(outP.id);
    const rem14Gap = holdTotalScore - base14.totalScore;
    const candList = paretoByPos.get(outP.position) ?? [];

    for (const inP of candList) {
      if (inP.price > maxAffordable + 1e-4) continue;
      const curCnt = clubCounts.get(inP.teamId) ?? 0;
      const effCnt = inP.teamId === outP.teamId ? curCnt - 1 : curCnt;
      if (effCnt >= maxPerClub) continue;
      const remBank = round1(sellP + bank - inP.price);
      if (remBank < 0) continue;

      // Sound upper bound: skip candidates provably unable to beat 0.05 gain (or 3rd-best slot for this outP)
      if (perOutScored.length >= 3) {
        const thresh = perOutScored[2].netGain;
        const upperGain = getCachedRemScore(inP) + capLiftOf(inP, base14.capByW) + 0.5 - rem14Gap;
        if (upperGain <= thresh + 1e-4) continue;
      }

      const candSquad = squadPlayers.map((p) => (p.id === outP.id ? inP : p));
      if (!baseSquadLegal && !validateSquadLegality(candSquad, remBank).isLegal) continue;

      let candScore = 0;
      for (let w = 0; w < H; w++) candScore += scoreSquadForWeek(candSquad, w, H, null);
      const gain = candScore - holdTotalScore;
      if (gain > 0.05) {
        perOutScored.push({ inP, netGain: gain, nextSquad: candSquad, remBank });
        if (perOutScored.length > 1) {
          perOutScored.sort((a, b) => b.netGain - a.netGain || a.inP.price - b.inP.price);
        }
      }
    }

    if (perOutScored.length > 0) {
      const top = perOutScored[0];
      const mv = formatMove(outP, top.inP, sellP, nextGwNumber);
      // Store true Starting XI + Captain + Auto-Sub net gain (prevents bench-to-bench swaps outranking XI upgrades)
      mv.delta5GwXPts = round2(top.netGain);
      bestSingleByOut.push({ move: mv, netGain: top.netGain, nextSquad: top.nextSquad, remBank: top.remBank });

      for (const alt of perOutScored.slice(1, 3)) {
        const altMv = formatMove(outP, alt.inP, sellP, nextGwNumber);
        altMv.delta5GwXPts = round2(alt.netGain);
        secondarySingleMoves.push({ move: altMv, netGain: alt.netGain });
      }
    }
  }

  bestSingleByOut.sort((a, b) => b.netGain - a.netGain || a.move.priceDelta - b.move.priceDelta);
  secondarySingleMoves.sort((a, b) => b.netGain - a.netGain || a.move.priceDelta - b.move.priceDelta);
  const allSingleMoves: TransferMove[] = bestSingleByOut.map((x) => x.move);

  const plans: MultiGwPlanOption[] = [];

  // Plan 0: Roll FT (bank +1 FT up to 5)
  const calcMinutesRisk = (sq: PlayerPrediction[]) => {
    const sorted = [...sq].sort((a, b) => b.nextGwXPts - a.nextGwXPts).slice(0, 11);
    return round2(1 - sorted.reduce((s, p) => s + p.pPlay, 0) / Math.max(1, sorted.length));
  };
  plans.push({
    rank: 0,
    label:
      clampedFT === 0
        ? 'Hold Squad (0 FTs left — avoid extra hit)'
        : `Roll FT (bank → ${Math.min(rules.maxBankedFreeTransfers, clampedFT + 1)} FTs)`,
    moves: [],
    hitsTaken: 0,
    hitCost: 0,
    bankRemaining: round1(bank),
    freeTransfersUsed: 0,
    grossGain5GW: 0,
    netGain5GW: 0,
    minutesRiskAvg: calcMinutesRisk(squadPlayers),
    isLegal: validateSquadLegality(squadPlayers, bank).isLegal,
    horizonGWs: H,
    chipRecommended: null,
  });

  // Plan 1: Exact Single-GW Transfer (guaranteed global optimum within budget & legality)
  if (bestSingleByOut[0]) {
    const top1 = bestSingleByOut[0];
    const m1 = top1.move;
    const exactGross = round2(top1.netGain);
    const singleHits = clampedFT >= 1 ? 0 : 1;
    const singleHitCost = singleHits * rules.transferHitCost;
    plans.push({
      rank: 0,
      label:
        singleHits > 0
          ? `1-Transfer (-${singleHitCost} hit): ${m1.outPlayer.webName} → ${m1.inPlayer.webName}`
          : `Exact 1-FT: ${m1.outPlayer.webName} → ${m1.inPlayer.webName}`,
      moves: [m1],
      hitsTaken: singleHits,
      hitCost: singleHitCost,
      bankRemaining: top1.remBank,
      freeTransfersUsed: Math.min(1, clampedFT),
      grossGain5GW: exactGross,
      netGain5GW: round2(exactGross - singleHitCost),
      minutesRiskAvg: calcMinutesRisk(top1.nextSquad),
      isLegal: true,
      horizonGWs: H,
      chipRecommended: null,
    });
  }

  // 2) Heuristic 2-Transfer Solver over price-bucketed Pareto-preserved candidate pool
  let bestPairPlan: {
    moves: [TransferMove, TransferMove];
    squad: PlayerPrediction[];
    bankRem: number;
    hits: number;
    gross: number;
    net: number;
  } | null = null;

  // Build candidate pool per position with explicit price-bucketed Pareto coverage
  // so optimal mid-budget (£5.5m–£7.5m) targets AND cheap enablers are never dropped!
  const priceCaps = [4.5, 5.5, 6.5, 7.5, 9.0];
  const topPerPos = (pos: Position, limit = 28) => {
    const pool = paretoByPos.get(pos) ?? [];
    const merged = new Map<number, PlayerPrediction>();
    for (const p of pool.slice(0, limit)) merged.set(p.id, p);
    for (const cap of priceCaps) {
      let added = 0;
      for (const p of pool) {
        if (p.price <= cap + 1e-4) {
          merged.set(p.id, p);
          if (++added >= 8) break;
        }
      }
    }
    const byCheap = [...pool]
      .sort((a, b) => a.price - b.price || getRemainingPosScore(b, 0, H) - getRemainingPosScore(a, 0, H))
      .slice(0, 12);
    for (const p of byCheap) merged.set(p.id, p);
    return Array.from(merged.values()).sort((a, b) => getRemainingPosScore(b, 0, H) - getRemainingPosScore(a, 0, H));
  };
  const candByPos: Record<Position, PlayerPrediction[]> = {
    GKP: topPerPos('GKP', 12),
    DEF: topPerPos('DEF', 28),
    MID: topPerPos('MID', 32),
    FWD: topPerPos('FWD', 22),
  };

  const pairHits = Math.max(0, 2 - clampedFT);
  const pairHitCost = pairHits * rules.transferHitCost;

  for (let i = 0; i < squadPlayers.length; i++) {
    for (let j = i + 1; j < squadPlayers.length; j++) {
      const outA = squadPlayers[i];
      const outB = squadPlayers[j];
      const sellA = getSellPrice(outA, initialIds);
      const sellB = getSellPrice(outB, initialIds);
      const pairBudget = round1(sellA + sellB + bank);
      const poolA = candByPos[outA.position];
      const poolB = candByPos[outB.position];
      if (poolA.length === 0 || poolB.length === 0) continue;

      const base13 = scoreWithout(outA.id, outB.id);
      const rem13Gap = holdTotalScore - base13.totalScore;
      const minPriceB = poolB.reduce((m, p) => Math.min(m, p.price), Infinity);

      const liftB = new Array<number>(poolB.length);
      const scoreBTotal = new Array<number>(poolB.length);
      let maxBScore = -Infinity;
      for (let bi = 0; bi < poolB.length; bi++) {
        const pb = poolB[bi];
        const sb = getCachedRemScore(pb);
        const lb = capLiftOf(pb, base13.capByW);
        liftB[bi] = lb;
        const tot = sb + lb;
        scoreBTotal[bi] = tot;
        if (tot > maxBScore) maxBScore = tot;
      }

      for (let ai = 0; ai < poolA.length; ai++) {
        const inA = poolA[ai];
        if (round1(pairBudget - inA.price - minPriceB) < 0) continue;
        const scoreATot = getCachedRemScore(inA) + capLiftOf(inA, base13.capByW);
        // Sound branch-and-bound upper bound covering captain lift + slack (+1.0)
        if (bestPairPlan && scoreATot + maxBScore + 1.0 - rem13Gap - pairHitCost <= bestPairPlan.net + 1e-4) {
          continue;
        }

        const cA = (clubCounts.get(inA.teamId) ?? 0) - (outA.teamId === inA.teamId ? 1 : 0) - (outB.teamId === inA.teamId ? 1 : 0) + 1;
        if (cA > maxPerClub) continue;

        for (let bi = 0; bi < poolB.length; bi++) {
          const inB = poolB[bi];
          if (inB.id === inA.id) continue;
          const remBank = round1(pairBudget - inA.price - inB.price);
          if (remBank < 0) continue;
          if (bestPairPlan && scoreATot + scoreBTotal[bi] + 1.0 - rem13Gap - pairHitCost <= bestPairPlan.net + 1e-4) {
            continue;
          }
          // Inline club-cap check before allocating nextSq
          const cB =
            (clubCounts.get(inB.teamId) ?? 0) -
            (outA.teamId === inB.teamId ? 1 : 0) -
            (outB.teamId === inB.teamId ? 1 : 0) +
            (inA.teamId === inB.teamId ? 1 : 0) +
            1;
          if (cB > maxPerClub) continue;

          const nextSq = squadPlayers.map((p) => (p.id === outA.id ? inA : p.id === outB.id ? inB : p));
          if (!baseSquadLegal && !validateSquadLegality(nextSq, remBank).isLegal) continue;

          let exactSqScore = 0;
          for (let w = 0; w < H; w++) exactSqScore += scoreSquadForWeek(nextSq, w, H, null);
          const gross = round2(exactSqScore - holdTotalScore);
          const net = round2(gross - pairHitCost);
          if (!bestPairPlan || net > bestPairPlan.net) {
            bestPairPlan = {
              moves: [formatMove(outA, inA, sellA, nextGwNumber), formatMove(outB, inB, sellB, nextGwNumber)],
              squad: nextSq,
              bankRem: remBank,
              hits: pairHits,
              gross,
              net,
            };
          }
        }
      }
    }
  }

  if (bestPairPlan) {
    plans.push({
      rank: 0,
      label: `Heuristic 2-Transfer${bestPairPlan.hits > 0 ? ` (-${bestPairPlan.hits * 4} hit)` : ' (free)'}: +${bestPairPlan.moves[0].inPlayer.webName}, +${bestPairPlan.moves[1].inPlayer.webName}`,
      moves: bestPairPlan.moves,
      hitsTaken: bestPairPlan.hits,
      hitCost: bestPairPlan.hits * rules.transferHitCost,
      bankRemaining: bestPairPlan.bankRem,
      freeTransfersUsed: Math.min(2, clampedFT),
      grossGain5GW: bestPairPlan.gross,
      netGain5GW: bestPairPlan.net,
      minutesRiskAvg: calcMinutesRisk(bestPairPlan.squad),
      isLegal: true,
      horizonGWs: H,
      chipRecommended: null,
    });
  }

  // 3) Heuristic Multi-Period 5–6 GW Beam Search Planner (width 6, 3 decision steps)
  interface MultiWeekState {
    squad: PlayerPrediction[];
    ownedInit: Set<number>;
    bank: number;
    fts: number;
    weekScores: number[];
    moves: TransferMove[];
    hits: number;
    ftUsed: number;
  }

  const branchHorizon: MultiWeekState[] = [
    {
      squad: squadPlayers,
      ownedInit: new Set(initialIds),
      bank: round1(bank),
      fts: clampedFT,
      weekScores: [...holdWeeklyScores],
      moves: [],
      hits: 0,
      ftUsed: 0,
    },
  ];

  // Expand 3-stage decision tree over GW+1..GW+3 within H-GW evaluation (capped top 24/pos for fast heuristic beam)
  const beamCandByPos: Record<Position, PlayerPrediction[]> = {
    GKP: candByPos.GKP.slice(0, 12),
    DEF: candByPos.DEF.slice(0, 24),
    MID: candByPos.MID.slice(0, 24),
    FWD: candByPos.FWD.slice(0, 20),
  };
  let beam = branchHorizon;
  const stepHorizon = Math.min(3, H);
  for (let t = 0; t < stepHorizon; t++) {
    const nextBeam: MultiWeekState[] = [];
    const gwNum = nextGwNumber + t;
    for (const st of beam) {
      // Branch 1: Roll this week
      nextBeam.push({
        ...st,
        fts: Math.min(rules.maxBankedFreeTransfers, st.fts + 1),
        weekScores: [...st.weekScores],
        moves: [...st.moves],
      });

      // Branch 2: Best 1-transfer moves at week t over capped beam candidate pool (charging -4 hit when FTs === 0)
      const top1Moves: Array<{ outP: PlayerPrediction; inP: PlayerPrediction; sellP: number; nextSq: PlayerPrediction[]; newBank: number; delta: number; moveHits: number }> = [];
      const curClubs = new Map<number, number>();
      for (const p of st.squad) curClubs.set(p.teamId, (curClubs.get(p.teamId) ?? 0) + 1);
      const curScoreSum = st.weekScores.slice(t).reduce((a, b) => a + b, 0);
      const moveHits = st.fts > 0 ? 0 : 1;

      for (const outP of st.squad) {
        const sellP = getSellPrice(outP, st.ownedInit);
        for (const inP of beamCandByPos[outP.position]) {
          if (st.squad.some((q) => q.id === inP.id)) continue;
          const newBank = round1(st.bank + sellP - inP.price);
          if (newBank < 0) continue;
          const cc = curClubs.get(inP.teamId) ?? 0;
          if ((inP.teamId === outP.teamId ? cc - 1 : cc) >= rules.squadLimits.maxPerClub) continue;
          const nextSq = st.squad.map((p) => (p.id === outP.id ? inP : p));
          let remSum = 0;
          for (let w = t; w < H; w++) {
            remSum += scoreSquadForWeek(nextSq, w, H, null);
          }
          const gain = remSum - curScoreSum;
          const netDelta = gain - moveHits * rules.transferHitCost;
          if (netDelta > 0.5) {
            top1Moves.push({ outP, inP, sellP, nextSq, newBank, delta: netDelta, moveHits });
          }
        }
      }
      top1Moves.sort((a, b) => b.delta - a.delta);
      for (const m of top1Moves.slice(0, 2)) {
        const nextOwned = new Set(st.ownedInit);
        nextOwned.delete(m.outP.id);
        const nextScores = [...st.weekScores];
        for (let w = t; w < H; w++) nextScores[w] = scoreSquadForWeek(m.nextSq, w, H, null);
        nextBeam.push({
          squad: m.nextSq,
          ownedInit: nextOwned,
          bank: m.newBank,
          fts: Math.min(rules.maxBankedFreeTransfers, Math.max(0, st.fts - 1) + 1),
          weekScores: nextScores,
          moves: [...st.moves, formatMove(m.outP, m.inP, m.sellP, gwNum)],
          hits: st.hits + m.moveHits,
          ftUsed: st.ftUsed + (m.moveHits === 0 ? 1 : 0),
        });
      }
    }

    // Deduplicate by sorted squad IDs + fts and keep top 6 states by net objective
    nextBeam.sort((a, b) => {
      const sa = a.weekScores.reduce((s, v) => s + v, 0) - a.hits * 4;
      const sb = b.weekScores.reduce((s, v) => s + v, 0) - b.hits * 4;
      return sb - sa;
    });
    const seen = new Set<string>();
    beam = [];
    for (const st of nextBeam) {
      const sig = `${st.squad.map((p) => p.id).sort((x, y) => x - y).join(',')}|${st.fts}`;
      if (seen.has(sig)) continue;
      if (!validateSquadLegality(st.squad, st.bank).isLegal) continue;
      seen.add(sig);
      beam.push(st);
      if (beam.length >= 6) break;
    }
  }

  const bestMulti = beam[0];
  if (bestMulti && bestMulti.moves.length >= 2) {
    const gross = round2(bestMulti.weekScores.reduce((s, v) => s + v, 0) - holdTotalScore);
    const net = round2(gross - bestMulti.hits * 4);
    const sameAsPair =
      bestPairPlan &&
      bestPairPlan.moves.length === bestMulti.moves.length &&
      bestMulti.moves.every((m) => bestPairPlan!.moves.some((pm) => pm.inPlayer.id === m.inPlayer.id && pm.outPlayer.id === m.outPlayer.id));
    if (!sameAsPair && net > (plans[1]?.netGain5GW ?? 0)) {
      const stepStr = bestMulti.moves.map((m) => `GW${m.gw}: ${m.outPlayer.webName}→${m.inPlayer.webName}`).join(' · ');
      plans.push({
        rank: 0,
        label: `${H}-GW Heuristic Path (${bestMulti.moves.length} moves)`,
        moves: bestMulti.moves,
        hitsTaken: bestMulti.hits,
        hitCost: bestMulti.hits * 4,
        bankRemaining: bestMulti.bank,
        freeTransfersUsed: bestMulti.ftUsed,
        grossGain5GW: gross,
        netGain5GW: net,
        minutesRiskAvg: calcMinutesRisk(bestMulti.squad),
        isLegal: true,
        horizonGWs: H,
        chipRecommended: null,
        scheduleSummary: stepStr,
      });
    }
  }

  // 4) Chip Solver across the full 5–6 GW Horizon (WC, FH, BB, TC)
  // Enforces official GW19/GW38 half-season expiry, no back-to-back FH (incl. GW19->20),
  // preserved FTs through WC/FH, pre-FH squad restoration at w+1, and decaying opportunity reserve.
  const totalSellBudget = squadPlayers.reduce((s, p) => s + getSellPrice(p, initialIds), 0) + bank;
  const halfEndGw = nextGwNumber <= 19 ? 19 : 38;
  let bestChipPlan: MultiGwPlanOption | null = null;
  let bestChipSurplus = -Infinity;

  for (const chip of availableChips) {
    if (chip === 'tcaptain') {
      let bestW = -1;
      let bestSurplus = -Infinity;
      let bestGain = 0;
      for (let w = 0; w < H; w++) {
        const targetGw = nextGwNumber + w;
        if (targetGw > halfEndGw) break;
        const g = scoreSquadForWeek(squadPlayers, w, H, 'tcaptain') - holdWeeklyScores[w];
        const surplus = g - computeChipOpportunityReserve('tcaptain', targetGw);
        if (surplus > bestSurplus) { bestSurplus = surplus; bestGain = g; bestW = w; }
      }
      if (bestW >= 0 && bestSurplus > 0 && bestSurplus > bestChipSurplus) {
        bestChipSurplus = bestSurplus;
        bestChipPlan = {
          rank: 0,
          label: `Chip: Triple Captain in GW${nextGwNumber + bestW}`,
          moves: [],
          hitsTaken: 0,
          hitCost: 0,
          bankRemaining: round1(bank),
          freeTransfersUsed: 0,
          grossGain5GW: round2(bestGain),
          netGain5GW: round2(bestGain),
          minutesRiskAvg: calcMinutesRisk(squadPlayers),
          isLegal: true,
          horizonGWs: H,
          chipRecommended: 'tcaptain',
        };
      }
    } else if (chip === 'bboost') {
      let bestW = -1;
      let bestSurplus = -Infinity;
      let bestGain = 0;
      for (let w = 0; w < H; w++) {
        const targetGw = nextGwNumber + w;
        if (targetGw > halfEndGw) break;
        const g = scoreSquadForWeek(squadPlayers, w, H, 'bboost') - holdWeeklyScores[w];
        const surplus = g - computeChipOpportunityReserve('bboost', targetGw);
        if (surplus > bestSurplus) { bestSurplus = surplus; bestGain = g; bestW = w; }
      }
      if (bestW >= 0 && bestSurplus > 0 && bestSurplus > bestChipSurplus) {
        bestChipSurplus = bestSurplus;
        bestChipPlan = {
          rank: 0,
          label: `Chip: Bench Boost in GW${nextGwNumber + bestW}`,
          moves: [],
          hitsTaken: 0,
          hitCost: 0,
          bankRemaining: round1(bank),
          freeTransfersUsed: 0,
          grossGain5GW: round2(bestGain),
          netGain5GW: round2(bestGain),
          minutesRiskAvg: calcMinutesRisk(squadPlayers),
          isLegal: true,
          horizonGWs: H,
          chipRecommended: 'bboost',
        };
      }
    } else if (chip === 'freehit') {
      for (let w = 0; w < H; w++) {
        const targetGw = nextGwNumber + w;
        if (targetGw > halfEndGw) break;
        // Official rule: no back-to-back Free Hit (including GW19 -> GW20)
        if (lastFreeHitGw !== null && targetGw === lastFreeHitGw + 1) continue;
        const ownedSellMap = new Map<number, number>(squadPlayers.map((p) => [p.id, getSellPrice(p, initialIds)]));
        const fh = buildHeuristicChipSquad(allPlayers, totalSellBudget, w, H, true, ownedSellMap);
        if (!fh) continue;
        // Free Hit reverts to original squad for weeks > w, so net horizon gain is strictly week w delta
        const g = fh.score - holdWeeklyScores[w];
        const surplus = g - computeChipOpportunityReserve('freehit', targetGw);
        if (surplus > 0 && surplus > bestChipSurplus) {
          bestChipSurplus = surplus;
          bestChipPlan = {
            rank: 0,
            label: `Chip (Heuristic): Free Hit GW${targetGw} (+${g.toFixed(1)} net)`,
            moves: [],
            hitsTaken: 0,
            hitCost: 0,
            bankRemaining: fh.bank,
            freeTransfersUsed: 0, // FTs preserved through Free Hit
            grossGain5GW: round2(g),
            netGain5GW: round2(g),
            minutesRiskAvg: calcMinutesRisk(fh.squad),
            isLegal: true,
            horizonGWs: H,
            chipRecommended: 'freehit',
          };
        }
      }
    } else if (chip === 'wildcard') {
      for (let w = 0; w < H; w++) {
        const targetGw = nextGwNumber + w;
        if (targetGw > halfEndGw) break;
        const ownedSellMap = new Map<number, number>(squadPlayers.map((p) => [p.id, getSellPrice(p, initialIds)]));
        const wc = buildHeuristicChipSquad(allPlayers, totalSellBudget, w, H, false, ownedSellMap);
        if (!wc) continue;
        let holdFromW = 0;
        for (let ww = w; ww < H; ww++) holdFromW += holdWeeklyScores[ww];
        const g = wc.score - holdFromW;
        const surplus = g - computeChipOpportunityReserve('wildcard', targetGw);
        if (surplus > 0 && surplus > bestChipSurplus) {
          bestChipSurplus = surplus;
          const wcNewIds = new Set(wc.squad.map((p) => p.id));
          const outList = squadPlayers.filter((p) => !wcNewIds.has(p.id));
          const inList = wc.squad.filter((p) => !initialIds.has(p.id));
          const wcMoves: TransferMove[] = [];
          for (const outP of outList) {
            const idx = inList.findIndex((p) => p.position === outP.position);
            if (idx >= 0) {
              const inP = inList.splice(idx, 1)[0];
              wcMoves.push(formatMove(outP, inP, getSellPrice(outP, initialIds), targetGw));
            }
          }
          bestChipPlan = {
            rank: 0,
            label: `Chip (Heuristic): Wildcard GW${targetGw} (${wcMoves.length} swaps)`,
            moves: wcMoves,
            hitsTaken: 0,
            hitCost: 0,
            bankRemaining: wc.bank,
            freeTransfersUsed: 0, // FTs preserved through Wildcard
            grossGain5GW: round2(g),
            netGain5GW: round2(g),
            minutesRiskAvg: calcMinutesRisk(wc.squad),
            isLegal: validateSquadLegality(wc.squad, wc.bank).isLegal,
            horizonGWs: H,
            chipRecommended: 'wildcard',
          };
        }
      }
    }
  }
  if (bestChipPlan) plans.push(bestChipPlan);

  plans.sort((a, b) => b.netGain5GW - a.netGain5GW);
  plans.forEach((pl, idx) => { pl.rank = idx + 1; });

  const suggestionPool: TransferMove[] = [...allSingleMoves];
  if (suggestionPool.length < 5) {
    for (const sec of secondarySingleMoves) {
      if (suggestionPool.length >= 5) break;
      suggestionPool.push(sec.move);
    }
  }
  const suggestions: TransferSuggestion[] = suggestionPool.slice(0, 5).map((m, idx) => ({
    rank: idx + 1,
    outPlayer: m.outPlayer,
    inPlayer: m.inPlayer,
    delta5GwXPts: m.delta5GwXPts,
    deltaNextGwXPts: round2(m.inPlayer.nextGwXPts - m.outPlayer.nextGwXPts),
    priceDelta: m.priceDelta,
    rationale: m.rationale,
  }));

  return { plans, suggestions, exactOneGwMoves: allSingleMoves };
}
