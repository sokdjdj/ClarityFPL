/**
 * Phase 3 Decision Layer for the FPL Transfer Optimizer:
 *  - Exact stage-2 re-scoring with scoreSquadForWeek (auto-subs + C/VC pair)
 *  - Funding ledger tagging each move as 'funder' vs 'upgrade' (never recommends a funder alone)
 *  - Compares Roll / best 1-move / best free package / best hit package over the same horizon H
 *  - Hit discipline: hit package must clear best no-hit plan by >= hitMargin (default 2.0 xPts)
 *  - 500-scenario correlated robustness Monte Carlo reporting winRate vs Roll & steadier tie-break (<=1.0 xPt)
 *  - ±£0.1m price-risk warnings and plain computed-number explanations
 */
import type {
  PlayerPrediction,
  TransferMoveRole,
  TransferPackage,
  TransferPackageBuy,
  TransferPackageSell,
  ValueSource,
} from '../../src/types/fpl';
import { FPL_2026_27_RULES } from '../scoringConfig';
import { computeChipOpportunityReserve, computeFtOptionValue, scoreSquadForWeek, type FplChipName } from '../transferSolver';
import { fromTenths, toTenths } from './money';
import type { MilpSolveResult, MilpSolutionCandidate, MilpWeekPlan } from './milpSolver';
import { solveFplMilpWithInstance } from './milpSolver';
import type { Highs } from 'highs';

export interface DecisionLayerParams {
  squadPlayers: PlayerPrediction[];
  allPlayers: PlayerPrediction[];
  bankTenths: number;
  freeTransfers: number;
  nextGwNumber: number;
  sellingPricesTenths?: Map<number, number>;
  purchasePricesTenths?: Map<number, number>;
  priceSources?: Map<number, ValueSource>;
  milpResult: MilpSolveResult;
  discount?: number;
  bankValuePerMillion?: number;
  hitMargin?: number; // extra net xPts required for a hit over best no-hit (default 2.0)
  monteCarloDraws?: number; // default 500
  ftTable?: number[];
  seed?: number;
  highsForShadow?: Highs; // optional for +£0.5m shadow value computation
}

export interface DecisionLayerOutput {
  packages: TransferPackage[];
  recommendedPackage: TransferPackage;
  rollPackage: TransferPackage;
  bestOneMove: TransferPackage | null;
  bestFreePackage: TransferPackage | null;
  bestHitPackage: TransferPackage | null;
  shadowBankPlusHalfM: number | null; // extra horizon xPts unlocked by +£0.5m bank
  priceRiskNotes: string[];
  solverEngine: 'milp' | 'heuristic_fallback';
}

/** Deterministic fast PRNG (Mulberry32) for reproducible 500-draw robustness MC. */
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

function r1(v: number): number {
  return Math.round(v * 10) / 10;
}
function r2(v: number): number {
  return Math.round(v * 100) / 100;
}

function getWeekXPts(p: PlayerPrediction, weekIdx: number, H: number): number {
  if (p.horizonGwXPts && p.horizonGwXPts[weekIdx] !== undefined) return p.horizonGwXPts[weekIdx];
  if (weekIdx === 0) return p.nextGwXPts;
  return p.fiveGwXPts / Math.max(1, Math.min(5, H));
}

function playerHorizonSum(p: PlayerPrediction, H: number, delta: number): number {
  let s = 0;
  for (let w = 0; w < H; w++) s += getWeekXPts(p, w, H) * Math.pow(delta, w);
  return s;
}

/**
 * Matches sells to buys by position to label each paired move as 'funder' vs 'upgrade'.
 */
export function buildMoveRoles(
  sells: TransferPackageSell[],
  buys: TransferPackageBuy[],
  playerById: Map<number, PlayerPrediction>,
  H: number,
  delta: number,
): TransferMoveRole[] {
  const remBuys = [...buys];
  const roles: TransferMoveRole[] = [];
  for (const s of sells) {
    const outP = playerById.get(s.playerId);
    if (!outP) continue;
    const bIdx = remBuys.findIndex((b) => playerById.get(b.playerId)?.position === outP.position);
    if (bIdx < 0) continue;
    const b = remBuys.splice(bIdx, 1)[0];
    const inP = playerById.get(b.playerId);
    if (!inP) continue;
    const xDelta = r2(playerHorizonSum(inP, H, delta) - playerHorizonSum(outP, H, delta));
    const cashDeltaTenths = toTenths(b.price) - toTenths(s.sellPrice); // negative => frees cash
    const role: 'funder' | 'upgrade' | 'even' =
      xDelta < -0.25 && cashDeltaTenths < 0
        ? 'funder'
        : xDelta >= 0.25
          ? 'upgrade'
          : cashDeltaTenths < 0
            ? 'funder'
            : 'even';
    roles.push({
      outPlayerId: s.playerId,
      inPlayerId: b.playerId,
      role,
      cashFreed: fromTenths(-cashDeltaTenths),
      xPtsDelta: xDelta,
    });
  }
  return roles;
}

/**
 * Checks whether a week-0 package relies solely on funder moves (must never be recommended alone).
 */
export function isFunderOnlyPackage(pkg: TransferPackage): boolean {
  if (pkg.buys.length === 0 || pkg.moveRoles.length === 0) return false;
  return pkg.moveRoles.every((m) => m.role === 'funder');
}

/**
 * Computes correlated 500-scenario robustness Monte Carlo winRate vs Roll (and std dev of net gain)
 * using shared club-level shock + idiosyncratic player-level shock across the horizon.
 */
function getWeeklyRoleWeights(
  sq: PlayerPrediction[],
  w: number,
  H: number,
  chipPlayed: FplChipName | null = null,
): Map<number, number> {
  const weights = new Map<number, number>();
  const val = (p: PlayerPrediction) => getWeekXPts(p, w, H);
  const byPos = (pos: PlayerPrediction['position']) =>
    sq.filter((p) => p.position === pos).sort((a, b) => val(b) - val(a));
  const gkps = byPos('GKP');
  const defs = byPos('DEF');
  const mids = byPos('MID');
  const fwds = byPos('FWD');

  let bestXI: PlayerPrediction[] = [];
  let bestScore = -Infinity;
  for (const f of FPL_2026_27_RULES.squadLimits.legalFormations) {
    if (gkps.length < 1 || defs.length < f.def || mids.length < f.mid || fwds.length < f.fwd) continue;
    const xi = [...gkps.slice(0, 1), ...defs.slice(0, f.def), ...mids.slice(0, f.mid), ...fwds.slice(0, f.fwd)];
    const sc = xi.reduce((s, p) => s + val(p), 0);
    if (sc > bestScore) {
      bestScore = sc;
      bestXI = xi;
    }
  }
  if (bestXI.length === 0) {
    bestXI = [...sq].sort((a, b) => val(b) - val(a)).slice(0, 11);
  }
  let capId = bestXI[0]?.id ?? -1;
  let capVal = -Infinity;
  for (const p of bestXI) {
    const v = val(p);
    if (v > capVal) {
      capVal = v;
      capId = p.id;
    }
    weights.set(p.id, 1.0);
  }
  if (capId >= 0) weights.set(capId, chipPlayed === 'tcaptain' ? 3.0 : 2.0);
  for (const p of sq) {
    if (!weights.has(p.id)) weights.set(p.id, chipPlayed === 'bboost' ? 1.0 : 0.1);
  }
  return weights;
}

function runRobustnessMc(params: {
  plans: Array<{
    key: string;
    squadByWeek: PlayerPrediction[][];
    chipByWeek: Array<FplChipName | null>;
    hitsByWeek: number[];
    gainByWeekDeterministic: number[];
    ftTerminalBonus: number;
    bankBonus: number;
    chipReservePenalty: number;
  }>;
  holdSquad: PlayerPrediction[];
  H: number;
  delta: number;
  draws: number;
  seed: number;
}): Map<string, { winRate: number; stdDev: number; meanNet: number }> {
  const { plans, holdSquad, H, delta, draws, seed } = params;
  const rng = makeRng(seed);
  const rules = FPL_2026_27_RULES;

  // Collect all unique player IDs and team IDs touched across any plan
  const allP = new Map<number, PlayerPrediction>();
  const allTeams = new Set<number>();
  for (const p of holdSquad) {
    allP.set(p.id, p);
    allTeams.add(p.teamId);
  }
  for (const pl of plans) {
    for (const sq of pl.squadByWeek) {
      for (const p of sq) {
        allP.set(p.id, p);
        allTeams.add(p.teamId);
      }
    }
  }

  // Precompute weekly role weights (C=2x or TC=3x, XI=1x, Bench=0.1x or BB=1x) for holdSquad & each plan
  const holdRoleByWeek = Array.from({ length: H }, (_, w) => getWeeklyRoleWeights(holdSquad, w, H, null));
  const planRoleByWeek = plans.map((pl) =>
    Array.from({ length: H }, (_, w) =>
      getWeeklyRoleWeights(pl.squadByWeek[w] ?? holdSquad, w, H, pl.chipByWeek[w] ?? null),
    ),
  );
  const holdById = new Map(holdSquad.map((p) => [p.id, p]));

  const wins = new Map<string, number>();
  const sums = new Map<string, number>();
  const sumSq = new Map<string, number>();
  for (const pl of plans) {
    wins.set(pl.key, 0);
    sums.set(pl.key, 0);
    sumSq.set(pl.key, 0);
  }

  for (let d = 0; d < draws; d++) {
    const teamShock = new Map<string, number>();
    const playerDelta = new Map<string, number>();
    for (let w = 0; w < H; w++) {
      for (const tid of allTeams) {
        teamShock.set(`${w}:${tid}`, randNormal(rng) * 0.45);
      }
    }

    const getNoise = (p: PlayerPrediction, w: number): number => {
      const k = `${w}:${p.id}`;
      let n = playerDelta.get(k);
      if (n === undefined) {
        const base = Math.max(0.5, getWeekXPts(p, w, H));
        const sd = Math.min(2.6, Math.sqrt(base) * 0.55);
        n = (teamShock.get(`${w}:${p.teamId}`) ?? 0) + randNormal(rng) * sd;
        playerDelta.set(k, n);
      }
      return n;
    };

    for (let pIdx = 0; pIdx < plans.length; pIdx++) {
      const pl = plans[pIdx];
      let net = pl.ftTerminalBonus + pl.bankBonus - pl.chipReservePenalty;
      for (let w = 0; w < H; w++) {
        const disc = Math.pow(delta, w);
        const sq = pl.squadByWeek[w] ?? holdSquad;
        const planRoles = planRoleByWeek[pIdx][w];
        const holdRoles = holdRoleByWeek[w];
        let diffNoise = 0;
        const visited = new Set<number>();

        // Weight noise difference by actual weekly role (C=2x, XI=1x, Bench=0.1x)
        for (const p of sq) {
          visited.add(p.id);
          const wPlan = planRoles.get(p.id) ?? 0.1;
          const wHold = holdRoles.get(p.id) ?? 0;
          const dw = wPlan - wHold;
          if (Math.abs(dw) > 1e-6) {
            diffNoise += getNoise(p, w) * dw;
          }
        }
        for (const [id, hp] of holdById.entries()) {
          if (visited.has(id)) continue;
          const wHold = holdRoles.get(id) ?? 0;
          if (wHold > 1e-6) {
            diffNoise -= getNoise(hp, w) * wHold;
          }
        }
        net += disc * (pl.gainByWeekDeterministic[w] + diffNoise - pl.hitsByWeek[w] * rules.transferHitCost);
      }
      if (net > 0) wins.set(pl.key, (wins.get(pl.key) ?? 0) + 1);
      sums.set(pl.key, (sums.get(pl.key) ?? 0) + net);
      sumSq.set(pl.key, (sumSq.get(pl.key) ?? 0) + net * net);
    }
  }

  const out = new Map<string, { winRate: number; stdDev: number; meanNet: number }>();
  for (const pl of plans) {
    const m = (sums.get(pl.key) ?? 0) / Math.max(1, draws);
    const v = Math.max(0, (sumSq.get(pl.key) ?? 0) / Math.max(1, draws) - m * m);
    out.set(pl.key, {
      winRate: r2((wins.get(pl.key) ?? 0) / Math.max(1, draws)),
      stdDev: r2(Math.sqrt(v)),
      meanNet: r2(m),
    });
  }
  return out;
}

function buildPriceRiskWarnings(pkg: TransferPackage): string[] {
  const warnings: string[] = [];
  if (pkg.buys.length === 0) return warnings;
  if (pkg.bankAfter <= 0.1 + 1e-6) {
    warnings.push(
      `Tight budget (£${pkg.bankAfter.toFixed(1)}m ITB): a £0.1m rise on any buy or drop on any sell could price out this plan.`,
    );
  }
  return warnings;
}

function chipShort(c: FplChipName): string {
  return c === 'wildcard' ? 'WC' : c === 'freehit' ? 'FH' : c === 'bboost' ? 'BB' : 'TC';
}

function buildExplanation(pkg: TransferPackage, H: number, isRecommended: boolean): string {
  const hasFutureMoves = (pkg.provisionalWeeks?.length ?? 0) > 0;
  const hasChips = (pkg.chipSchedule?.length ?? 0) > 0 || Boolean(pkg.chipPlayed);
  if (hasChips) {
    const schedStr = (pkg.chipSchedule ?? (pkg.chipPlayed ? [{ gw: pkg.gw, chip: pkg.chipPlayed }] : []))
      .map((s) => `${chipShort(s.chip)} GW${s.gw}`)
      .join(' · ');
    const actionWord = isRecommended ? 'Recommended' : 'Alternative';
    const moveNote = pkg.buys.length > 0 ? ` + ${pkg.buys.length} GW${pkg.gw} move${pkg.buys.length > 1 ? 's' : ''}` : '';
    const winNote = `${Math.round(pkg.winRate * 100)}% win rate vs Roll`;
    return `${actionWord} chip plan (${schedStr}${moveNote}): ${pkg.gainVsRoll >= 0 ? '+' : ''}${pkg.gainVsRoll.toFixed(1)} net xPts over ${H} GWs (after chip reserve), £${pkg.bankAfter.toFixed(1)}m ITB, ${winNote}.`;
  }
  if (pkg.buys.length === 0) {
    if (hasFutureMoves) {
      const firstLater = pkg.provisionalWeeks![0];
      const laterCount = pkg.provisionalWeeks!.reduce((s, pw) => s + pw.buys.length, 0);
      const laterHits = pkg.provisionalWeeks!.reduce((s, pw) => s + pw.hits, 0);
      const hitNote = laterHits > 0 ? ` (${laterHits > 1 ? `${laterHits} hits` : '-4 hit'} planned later)` : ' with free transfers';
      const winNote = `${Math.round(pkg.winRate * 100)}% win rate vs Hold`;
      return `Roll GW${pkg.gw} to execute ${laterCount} planned move${laterCount === 1 ? '' : 's'} starting GW${firstLater.gw} (${pkg.gainVsRoll >= 0 ? '+' : ''}${pkg.gainVsRoll.toFixed(1)} net xPts over ${H} GWs${hitNote}, ${winNote}).`;
    }
    return `Roll your Free Transfer into GW${pkg.gw + 1}. No transfer package clears your horizon gain bar (${H}-GW view).`;
  }
  const gapNote =
    pkg.solverGap <= 1e-4
      ? 'proven optimal'
      : `within ${(pkg.solverGap * 100).toFixed(1)}% solver gap`;
  const hitNote = pkg.hits > 0 ? ` after a -${pkg.hits * 4} hit` : ' with free transfers';
  const winNote = `${Math.round(pkg.winRate * 100)}% win rate vs Roll`;
  const funderCount = pkg.moveRoles.filter((m) => m.role === 'funder').length;
  const funderNote = funderCount > 0 ? ` (${funderCount} funder move${funderCount > 1 ? 's' : ''} unlocking cash)` : '';
  const actionWord = isRecommended ? 'Recommended GW' : 'Alternative GW';
  return `${actionWord}${pkg.gw} plan: ${pkg.gainVsRoll >= 0 ? '+' : ''}${pkg.gainVsRoll.toFixed(1)} net xPts over ${H} GWs${hitNote}${funderNote}, £${pkg.bankAfter.toFixed(1)}m left ITB, ${winNote} (${gapNote}).`;
}

/**
 * Converts a MILP candidate into a fully re-scored TransferPackage over horizon H.
 */
function reScoreCandidate(params: {
  cand: MilpSolutionCandidate;
  squadPlayers: PlayerPrediction[];
  playerById: Map<number, PlayerPrediction>;
  bankTenths: number;
  freeTransfers: number;
  nextGwNumber: number;
  sellingPricesTenths: Map<number, number>;
  purchasePricesTenths: Map<number, number>;
  priceSources: Map<number, ValueSource>;
  holdWeeklyExact: number[];
  H: number;
  delta: number;
  beta: number;
  ftTable?: number[];
}): {
  pkg: TransferPackage;
  squadByWeek: PlayerPrediction[][];
  chipByWeek: Array<FplChipName | null>;
  hitsByWeek: number[];
  gainByWeekDeterministic: number[];
  ftTerminalBonus: number;
  bankBonus: number;
  chipReservePenalty: number;
  stdDev: number;
} {
  const {
    cand,
    squadPlayers,
    playerById,
    bankTenths,
    freeTransfers,
    nextGwNumber,
    sellingPricesTenths,
    purchasePricesTenths,
    priceSources,
    holdWeeklyExact,
    H,
    delta,
    beta,
    ftTable,
  } = params;
  const rules = FPL_2026_27_RULES;
  const halfEndGw = nextGwNumber <= 19 ? 19 : 38;
  const horizonEndGw = nextGwNumber + H - 1;

  // Simulate week by week with exact integer-tenths bank & exact hits/FTs/chips
  let curBankTenths = bankTenths;
  let curFt = freeTransfers;
  let curSquad = [...squadPlayers];
  const ownedInit = new Set(squadPlayers.map((p) => p.id));

  const squadByWeek: PlayerPrediction[][] = [];
  const chipByWeek: Array<FplChipName | null> = [];
  const hitsByWeek: number[] = [];
  const gainByWeekDeterministic: number[] = [];
  const provisionalWeeks: NonNullable<TransferPackage['provisionalWeeks']> = [];

  let w0Sells: TransferPackageSell[] = [];
  let w0Buys: TransferPackageBuy[] = [];
  let w0BankAfter = curBankTenths;
  let w0FreeUsed = 0;
  let w0Hits = 0;
  let chipReservePenalty = 0;
  const derivedChipSchedule: Array<{ gw: number; chip: FplChipName }> = [];

  for (let w = 0; w < H; w++) {
    const wp: MilpWeekPlan | undefined = cand.weekPlans[w];
    const chipPlayed: FplChipName | null = wp?.chipPlayed ?? null;
    if (chipPlayed) {
      derivedChipSchedule.push({ gw: nextGwNumber + w, chip: chipPlayed });
      if (horizonEndGw < halfEndGw) {
        chipReservePenalty += computeChipOpportunityReserve(chipPlayed, horizonEndGw);
      }
    }

    const sells: TransferPackageSell[] = [];
    const buys: TransferPackageBuy[] = [];
    let activeSquad: PlayerPrediction[] = curSquad;
    let transfers = 0;
    let hits = 0;
    let freeUsed = 0;

    if (chipPlayed === 'freehit') {
      // Permanent squad, bank, and FTs stay frozen across Free Hit week
      const fhPlayers = (wp?.fhSquadIds ?? [])
        .map((id) => playerById.get(id))
        .filter((p): p is PlayerPrediction => Boolean(p));
      if (fhPlayers.length === 15) {
        activeSquad = fhPlayers;
      }
      if (w === 0 && fhPlayers.length === 15) {
        const fhSet = new Set(fhPlayers.map((p) => p.id));
        const curSet = new Set(curSquad.map((p) => p.id));
        for (const outP of curSquad) {
          if (fhSet.has(outP.id)) continue;
          const mktT = toTenths(outP.price);
          const sellT = ownedInit.has(outP.id) ? (sellingPricesTenths.get(outP.id) ?? mktT) : mktT;
          const buyT = ownedInit.has(outP.id) ? (purchasePricesTenths.get(outP.id) ?? mktT) : mktT;
          sells.push({
            playerId: outP.id,
            purchasePrice: fromTenths(buyT),
            marketPrice: fromTenths(mktT),
            sellPrice: fromTenths(sellT),
            source: priceSources.get(outP.id) ?? 'reconstructed',
          });
        }
        for (const inP of fhPlayers) {
          if (curSet.has(inP.id)) continue;
          buys.push({ playerId: inP.id, price: fromTenths(toTenths(inP.price)) });
        }
      }
    } else {
      const buysIds = wp?.buys ?? [];
      const sellsIds = wp?.sells ?? [];
      for (const sId of sellsIds) {
        const p = playerById.get(sId);
        if (!p) continue;
        const mktT = toTenths(p.price);
        const sellT = ownedInit.has(sId) ? (sellingPricesTenths.get(sId) ?? mktT) : mktT;
        const buyT = ownedInit.has(sId) ? (purchasePricesTenths.get(sId) ?? mktT) : mktT;
        curBankTenths += sellT;
        curSquad = curSquad.filter((q) => q.id !== sId);
        ownedInit.delete(sId);
        sells.push({
          playerId: sId,
          purchasePrice: fromTenths(buyT),
          marketPrice: fromTenths(mktT),
          sellPrice: fromTenths(sellT),
          source: priceSources.get(sId) ?? 'reconstructed',
        });
      }
      for (const bId of buysIds) {
        const p = playerById.get(bId);
        if (!p) continue;
        const mktT = toTenths(p.price);
        curBankTenths = Math.max(0, curBankTenths - mktT);
        curSquad.push(p);
        buys.push({
          playerId: bId,
          price: fromTenths(mktT),
        });
      }
      activeSquad = curSquad;
      transfers = buys.length;
      if (chipPlayed === 'wildcard') {
        hits = 0;
        freeUsed = 0;
        // FTs unchanged through Wildcard (do not gain +1)
      } else {
        hits = Math.max(0, transfers - curFt);
        freeUsed = Math.min(transfers, curFt);
        curFt = Math.min(rules.maxBankedFreeTransfers, Math.max(0, curFt - transfers) + 1);
      }
    }

    const exactScore = scoreSquadForWeek(activeSquad, w, H, chipPlayed);
    const gain = r2(exactScore - holdWeeklyExact[w]);

    squadByWeek.push([...activeSquad]);
    chipByWeek.push(chipPlayed);
    hitsByWeek.push(hits);
    gainByWeekDeterministic.push(gain);

    if (w === 0) {
      w0Sells = sells;
      w0Buys = buys;
      w0BankAfter = curBankTenths;
      w0FreeUsed = freeUsed;
      w0Hits = hits;
    } else if (transfers > 0) {
      provisionalWeeks.push({ gw: nextGwNumber + w, sells, buys, hits });
    }
  }

  // Compute exact terminal FT option value delta vs Roll (Roll ends with min(5, ft+H))
  let rollFtEnd = freeTransfers;
  for (let w = 0; w < H; w++) rollFtEnd = Math.min(rules.maxBankedFreeTransfers, rollFtEnd + 1);
  const sumFtTable = (f: number) => {
    let s = 0;
    for (let k = 0; k < f; k++) s += ftTable ? (ftTable[k] ?? 0) : computeFtOptionValue(k);
    return s;
  };
  const ftTerminalBonus = r2(Math.pow(delta, H) * (sumFtTable(curFt) - sumFtTable(rollFtEnd)));
  const bankBonus = r2((beta / 10) * (curBankTenths - bankTenths));
  chipReservePenalty = r2(chipReservePenalty);

  let totalNet = ftTerminalBonus + bankBonus - chipReservePenalty;
  for (let w = 0; w < H; w++) {
    totalNet += Math.pow(delta, w) * (gainByWeekDeterministic[w] - hitsByWeek[w] * rules.transferHitCost);
  }
  totalNet = r2(totalNet);

  const moveRoles = buildMoveRoles(w0Sells, w0Buys, playerById, H, delta);
  const totalHitsAllWeeks = hitsByWeek.reduce((s, h) => s + h, 0);
  const w0Chip = cand.weekPlans[0]?.chipPlayed ?? null;
  const chipSchedule = cand.chipSchedule && cand.chipSchedule.length > 0 ? cand.chipSchedule : derivedChipSchedule;

  const label =
    chipSchedule.length > 0
      ? `Chip Plan: ${chipSchedule.map((s) => `${chipShort(s.chip)} GW${s.gw}`).join(' · ')}${w0Buys.length > 0 && w0Chip !== 'wildcard' && w0Chip !== 'freehit' ? ` + ${w0Buys.length} move${w0Buys.length > 1 ? 's' : ''}` : ''}`
      : w0Buys.length === 0
        ? provisionalWeeks.length > 0
          ? `Roll GW${nextGwNumber} → GW${provisionalWeeks[0].gw} moves${totalHitsAllWeeks > 0 ? ` (${totalHitsAllWeeks} hit${totalHitsAllWeeks > 1 ? 's' : ''} later)` : ' (free)'}`
          : `Roll FT (bank → ${Math.min(rules.maxBankedFreeTransfers, freeTransfers + 1)} FTs)`
        : `${w0Buys.length}-Move${w0Hits > 0 ? ` (-${w0Hits * 4} hit)` : ' (free)'}${totalHitsAllWeeks > w0Hits ? ` · +${totalHitsAllWeeks - w0Hits} later` : ''}`;

  const pkg: TransferPackage = {
    gw: nextGwNumber,
    sells: w0Sells,
    buys: w0Buys,
    bankBefore: fromTenths(bankTenths),
    bankAfter: fromTenths(w0BankAfter),
    freeUsed: w0FreeUsed,
    hits: w0Hits,
    gainVsRollByGw: gainByWeekDeterministic,
    gainVsRoll: totalNet,
    winRate: 0.5,
    solverGap: cand.solverGap,
    moveRoles,
    provisionalWeeks,
    horizonGWs: H,
    solverStatus: cand.status,
    priceRiskWarnings: [],
    explanation: '',
    label,
    chipPlayed: w0Chip,
    chipSchedule: chipSchedule.length > 0 ? chipSchedule : undefined,
  };
  pkg.priceRiskWarnings = buildPriceRiskWarnings(pkg);

  return {
    pkg,
    squadByWeek,
    chipByWeek,
    hitsByWeek,
    gainByWeekDeterministic,
    ftTerminalBonus,
    bankBonus,
    chipReservePenalty,
    stdDev: 0,
  };
}

export interface RankableCandidate {
  pkg: TransferPackage;
  stdDev: number;
}

/**
 * Strictly transitive scalar utility + total-order tie-breakers so ranking
 * never depends on input array ordering (replaces the old ±1.0 tie cycle).
 */
export function decisionCandidateSignature(pkg: TransferPackage): string {
  const b = pkg.buys.map((x) => x.playerId).sort((x, y) => x - y).join(',');
  const s = pkg.sells.map((x) => x.playerId).sort((x, y) => x - y).join(',');
  const pw = (pkg.provisionalWeeks ?? [])
    .map(
      (w) =>
        `${w.gw}:B${w.buys.map((x) => x.playerId).sort((x, y) => x - y).join(',')}/S${w.sells.map((x) => x.playerId).sort((x, y) => x - y).join(',')}`,
    )
    .join(';');
  const cs = (pkg.chipSchedule ?? []).map((c) => `${c.chip}@${c.gw}`).join(',');
  return `${pkg.chipPlayed ?? ''}|${cs}|${pkg.label}|B:${b}|S:${s}|P:${pw}`;
}

export function decisionCandidateUtility(ev: RankableCandidate): number {
  return ev.pkg.gainVsRoll + 0.5 * (ev.pkg.winRate - 0.5) - 0.02 * ev.stdDev;
}

export function rankDecisionCandidates<T extends RankableCandidate>(items: T[]): T[] {
  return [...items].sort((a, b) => {
    const uDiff = decisionCandidateUtility(b) - decisionCandidateUtility(a);
    if (Math.abs(uDiff) > 1e-9) return uDiff;
    if (Math.abs(b.pkg.gainVsRoll - a.pkg.gainVsRoll) > 1e-9) return b.pkg.gainVsRoll - a.pkg.gainVsRoll;
    if (Math.abs(b.pkg.winRate - a.pkg.winRate) > 1e-9) return b.pkg.winRate - a.pkg.winRate;
    if (Math.abs(b.pkg.bankAfter - a.pkg.bankAfter) > 1e-9) return b.pkg.bankAfter - a.pkg.bankAfter;
    if (Math.abs(a.stdDev - b.stdDev) > 1e-9) return a.stdDev - b.stdDev;
    return decisionCandidateSignature(a.pkg).localeCompare(decisionCandidateSignature(b.pkg));
  });
}

export function buildDecisionLayer(params: DecisionLayerParams): DecisionLayerOutput {
  const {
    squadPlayers,
    allPlayers,
    bankTenths,
    freeTransfers,
    nextGwNumber,
    milpResult,
    discount = milpResult.discount ?? 0.9,
    bankValuePerMillion = milpResult.bankValuePerMillion ?? 0.1,
    hitMargin = 2.0,
    monteCarloDraws = 500,
    seed = 20261230,
  } = params;

  const H = milpResult.horizonGWs;
  const playerById = new Map<number, PlayerPrediction>();
  for (const p of allPlayers) playerById.set(p.id, p);
  for (const p of squadPlayers) playerById.set(p.id, p);

  const sellingPricesTenths = params.sellingPricesTenths ?? new Map<number, number>();
  const purchasePricesTenths = params.purchasePricesTenths ?? new Map<number, number>();
  const priceSources = params.priceSources ?? new Map<number, ValueSource>();

  const holdWeeklyExact: number[] = [];
  for (let w = 0; w < H; w++) {
    holdWeeklyExact.push(scoreSquadForWeek(squadPlayers, w, H, null));
  }

  // Always construct Roll baseline explicitly
  const rollCand: MilpSolutionCandidate = {
    weekPlans: Array.from({ length: H }, (_, w) => ({
      weekIdx: w,
      buys: [],
      sells: [],
      squadIds: squadPlayers.map((p) => p.id),
      lineupIds: [],
      captainId: 0,
      bankAfterTenths: bankTenths,
      ftBefore: Math.min(FPL_2026_27_RULES.maxBankedFreeTransfers, freeTransfers + w),
      hits: 0,
      transfers: 0,
    })),
    week0Key: 'B:|S:',
    week0Buys: [],
    week0Sells: [],
    milpObjective: 0,
    solverGap: 0,
    status: 'optimal',
    solveMs: 0,
  };

  const isTrueHoldCand = (c: MilpSolutionCandidate) =>
    c.weekPlans.every((wp) => wp.buys.length === 0 && !wp.chipPlayed) &&
    (c.chipSchedule?.length ?? 0) === 0;
  const hasTrueHold = milpResult.candidates.some(isTrueHoldCand);
  const allCands = hasTrueHold ? milpResult.candidates : [...milpResult.candidates, rollCand];

  const evaluated = allCands.map((cand) =>
    reScoreCandidate({
      cand,
      squadPlayers,
      playerById,
      bankTenths,
      freeTransfers,
      nextGwNumber,
      sellingPricesTenths,
      purchasePricesTenths,
      priceSources,
      holdWeeklyExact,
      H,
      delta: discount,
      beta: bankValuePerMillion,
      ftTable: params.ftTable,
    }),
  );

  // Run 500-scenario correlated robustness Monte Carlo (role-weighted C=2x, XI=1x, Bench=0.1x)
  const mcStats = runRobustnessMc({
    plans: evaluated.map((ev, idx) => ({
      key: `${idx}:${ev.pkg.buys.map((b) => b.playerId).join(',')}`,
      squadByWeek: ev.squadByWeek,
      chipByWeek: ev.chipByWeek,
      hitsByWeek: ev.hitsByWeek,
      gainByWeekDeterministic: ev.gainByWeekDeterministic,
      ftTerminalBonus: ev.ftTerminalBonus,
      bankBonus: ev.bankBonus,
      chipReservePenalty: ev.chipReservePenalty,
    })),
    holdSquad: squadPlayers,
    H,
    delta: discount,
    draws: monteCarloDraws,
    seed,
  });

  const isTrueHoldPkg = (pkg: TransferPackage) =>
    pkg.buys.length === 0 &&
    (pkg.provisionalWeeks?.length ?? 0) === 0 &&
    !pkg.chipPlayed &&
    (pkg.chipSchedule?.length ?? 0) === 0;
  const totalHitsOf = (ev: (typeof evaluated)[number]) => ev.hitsByWeek.reduce((s, h) => s + h, 0);

  evaluated.forEach((ev, idx) => {
    const key = `${idx}:${ev.pkg.buys.map((b) => b.playerId).join(',')}`;
    const st = mcStats.get(key);
    if (isTrueHoldPkg(ev.pkg)) {
      ev.pkg.gainVsRoll = 0;
      ev.pkg.winRate = 0.5;
      ev.stdDev = 0;
    } else if (st) {
      ev.pkg.winRate = st.winRate;
      ev.stdDev = st.stdDev;
    }
  });

  // Never allow a funder-only package to be recommended alone
  const eligibleForRec = evaluated.filter((ev) => !isFunderOnlyPackage(ev.pkg));

  const byGainThenBank = (a: (typeof evaluated)[number], b: (typeof evaluated)[number]) =>
    Math.abs(b.pkg.gainVsRoll - a.pkg.gainVsRoll) > 1e-6
      ? b.pkg.gainVsRoll - a.pkg.gainVsRoll
      : b.pkg.bankAfter - a.pkg.bankAfter;

  const rollEntry = evaluated.find((ev) => isTrueHoldPkg(ev.pkg)) ?? evaluated[evaluated.length - 1];
  const oneMoves = eligibleForRec
    .filter((ev) => ev.pkg.buys.length === 1)
    .sort(byGainThenBank);
  const freePkgs = eligibleForRec
    .filter((ev) => !isTrueHoldPkg(ev.pkg) && totalHitsOf(ev) === 0)
    .sort(byGainThenBank);
  const hitPkgs = eligibleForRec
    .filter((ev) => totalHitsOf(ev) >= 1)
    .sort(byGainThenBank);

  const bestOneMove = oneMoves[0]?.pkg ?? null;
  const bestFreePackage = freePkgs[0]?.pkg ?? null;
  const bestHitPackage = hitPkgs[0]?.pkg ?? null;

  // Apply hit discipline across FULL horizon hits: any plan taking hits in GW0..H-1 must beat best no-hit plan by >= hitMargin
  const bestNoHitGain = Math.max(rollEntry.pkg.gainVsRoll, bestFreePackage?.gainVsRoll ?? -Infinity);
  const candidatesForTop = eligibleForRec.filter((ev) => {
    if (totalHitsOf(ev) >= 1) {
      return ev.pkg.gainVsRoll >= bestNoHitGain + hitMargin;
    }
    return true;
  });

  const rankedForTop = rankDecisionCandidates(candidatesForTop);
  const recommended = rankedForTop[0]?.pkg ?? rollEntry.pkg;
  const runnerUp = rankedForTop[1]?.pkg ?? null;
  if (runnerUp) {
    const margin = r2(recommended.gainVsRoll - runnerUp.gainVsRoll);
    recommended.closeCallMargin = margin;
    recommended.isCloseCall =
      Math.abs(margin) < 0.75 || recommended.winRate < 0.55 || recommended.isFragile === true;
  } else {
    recommended.closeCallMargin = undefined;
    recommended.isCloseCall = recommended.isFragile === true;
  }

  // Sort final comparison list with recommended first, then Roll / best 1-move / free / hit / remaining
  const deduped: TransferPackage[] = [];
  const seenSig = new Set<string>();
  const pushUnique = (pkg: TransferPackage | null) => {
    if (!pkg) return;
    const provSig = (pkg.provisionalWeeks ?? [])
      .map((pw) => `${pw.gw}:B${pw.buys.map((b) => b.playerId).sort((x, y) => x - y).join(',')}/S${pw.sells.map((s) => s.playerId).sort((x, y) => x - y).join(',')}`)
      .join(';');
    const chipSig = (pkg.chipSchedule ?? []).map((c) => `${c.chip}@${c.gw}`).join(',');
    const sig = `${pkg.chipPlayed ?? ''}|${chipSig}|${pkg.buys.map((b) => b.playerId).sort((x, y) => x - y).join(',')}|${pkg.sells.map((s) => s.playerId).sort((x, y) => x - y).join(',')}|${provSig}`;
    if (seenSig.has(sig)) return;
    seenSig.add(sig);
    pkg.explanation = buildExplanation(pkg, H, pkg === recommended);
    deduped.push(pkg);
  };

  pushUnique(recommended);
  pushUnique(rollEntry.pkg);
  pushUnique(bestFreePackage);
  pushUnique(bestOneMove);
  pushUnique(bestHitPackage);
  for (const ev of [...evaluated].sort((a, b) => b.pkg.gainVsRoll - a.pkg.gainVsRoll)) {
    pushUnique(ev.pkg);
  }

  // Optional +£0.5m shadow cash value (fast 1-alternative MILP check)
  let shadowBankPlusHalfM: number | null = null;
  if (params.highsForShadow && milpResult.candidates.length > 0) {
    try {
      const baseObj = milpResult.candidates[0].milpObjective;
      const sh = solveFplMilpWithInstance(params.highsForShadow, {
        squadPlayers,
        allPlayers,
        bankTenths: bankTenths + 5, // +£0.5m
        freeTransfers,
        sellingPricesTenths,
        horizonGWs: H,
        discount,
        bankValuePerMillion,
        maxAlternatives: 1,
        timeLimitSec: 1.5,
      });
      if (sh.candidates[0]) {
        shadowBankPlusHalfM = r2(Math.max(0, sh.candidates[0].milpObjective - baseObj));
      }
    } catch (err) {
      console.error('[decisionLayer] shadow cash +£0.5m MILP check failed:', err);
      shadowBankPlusHalfM = null;
    }
  }

  const priceRiskNotes = recommended.priceRiskWarnings;

  return {
    packages: deduped,
    recommendedPackage: recommended,
    rollPackage: rollEntry.pkg,
    bestOneMove,
    bestFreePackage,
    bestHitPackage,
    shadowBankPlusHalfM,
    priceRiskNotes,
    solverEngine: 'milp',
  };
}
