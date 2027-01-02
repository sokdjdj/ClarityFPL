/**
 * Canonical gameweek decision function shared identically by live serving
 * (`enhanceRecommendationWithMilp`) and headless historical replay (`replay-manager.ts`).
 *
 * Phase 1 preserves the exact shipped live decision behavior (horizon 6, pool 150,
 * 10 alternatives, 10s limit, joint chip MILP with pool 110 / 6s limit, 500-draw MC
 * decision layer) so backtests measure what actually ships.
 */
import type { Highs } from 'highs';
import type {
  MultiGwPlanOption,
  PlayerPrediction,
  TransferMove,
  TransferPackage,
  TransferSuggestion,
  ValueSource,
} from '../../src/types/fpl';
import { FPL_2026_27_RULES } from '../scoringConfig';
import {
  buildHeuristicChipSquad,
  solveMultiGwTransferPlans,
  validateSquadLegality,
  type FplChipName,
} from '../transferSolver';
import { buildDecisionLayer, type DecisionLayerOutput } from './decisionLayer';
import {
  getHighsInstance,
  solveFplMilpWithInstance,
  type MilpParams,
  type MilpSolveResult,
} from './milpSolver';
import { fromTenths, toTenths } from './money';
import { runMilpSensitivityCached, solveMilpCached } from './worker';

export const CANONICAL_PLANNER_DEFAULTS = Object.freeze({
  horizonGWs: 6,
  maxAlternatives: 10,
  maxPoolSize: 120,
  timeLimitSec: 5,
  chipMaxPoolSize: 120,
  chipTimeLimitSec: 5,
  discount: 0.9,
  bankValuePerMillion: 0.1,
  hitMargin: 2.0,
  monteCarloDraws: 500,
  sensitivityDraws: 50,
});

export interface PlanGameweekInput {
  squadPlayers: PlayerPrediction[];
  allPlayers: PlayerPrediction[];
  bank: number;
  freeTransfers: number;
  sellingPrices?: Map<number, number>;
  purchasePrices?: Map<number, number>;
  priceSources?: Map<number, ValueSource>;
  nextGwNumber: number;
  horizonGWs?: number;
  availableChips?: FplChipName[];
  lastFreeHitGw?: number | null;
  discount?: number;
  bankValuePerMillion?: number;
  hitMargin?: number;
  ftTable?: number[];
  maxAlternatives?: number;
  maxPoolSize?: number;
  timeLimitSec?: number;
  chipMaxPoolSize?: number;
  chipTimeLimitSec?: number;
  dataTimestamp?: string;
  scenarioKey?: string;
  useWorker?: boolean;
  highsInstance?: Highs;
  includeShadowCash?: boolean;
  includeSensitivity?: boolean;
  sensitivityDraws?: number;
  monteCarloDraws?: number;
  seed?: number;
}

export interface GameweekAction {
  chip: FplChipName | null;
  moves: TransferMove[];
  hits: number;
  newSquad: PlayerPrediction[];
  newBank: number;
  gainVsRoll: number;
  chipGain: number | null;
  chipSchedule: Array<{ gw: number; chip: FplChipName }>;
  solverEngine: 'milp' | 'heuristic_fallback';
  fallbackReason?: string;
  solverGap: number;
}

export interface GameweekDecisionResult {
  action: GameweekAction;
  decision: DecisionLayerOutput | null;
  milpPlans: MultiGwPlanOption[];
  milpChipPlans: MultiGwPlanOption[];
  heuristicFallback: {
    suggestions: TransferSuggestion[];
    plans: MultiGwPlanOption[];
  } | null;
  timingsMs: {
    normalMilpMs: number;
    decisionLayerMs: number;
    jointChipMilpMs: number;
    sensitivityMs: number;
    totalMs: number;
  };
  horizonGWs: number;
}

export function packageToMultiGwPlanOption(
  pkg: TransferPackage,
  rank: number,
  playerById: Map<number, PlayerPrediction>,
  discount: number = CANONICAL_PLANNER_DEFAULTS.discount,
): MultiGwPlanOption {
  const sellById = new Map(pkg.sells.map((s) => [s.playerId, s]));
  const buyById = new Map(pkg.buys.map((b) => [b.playerId, b]));

  const moves: TransferMove[] = [];
  for (const mr of pkg.moveRoles) {
    const outP = playerById.get(mr.outPlayerId);
    const inP = playerById.get(mr.inPlayerId);
    const s = sellById.get(mr.outPlayerId);
    const b = buyById.get(mr.inPlayerId);
    if (!outP || !inP || !s || !b) continue;
    moves.push({
      gw: pkg.gw,
      outPlayer: outP,
      inPlayer: inP,
      priceDelta: fromTenths(toTenths(b.price) - toTenths(s.sellPrice)),
      delta5GwXPts: mr.xPtsDelta,
      rationale:
        mr.role === 'funder'
          ? `Funder: frees £${Math.max(0, mr.cashFreed).toFixed(1)}m`
          : mr.role === 'upgrade'
            ? `Upgrade: ${mr.xPtsDelta >= 0 ? '+' : ''}${mr.xPtsDelta.toFixed(1)} xPts`
            : `Even swap`,
    });
  }

  const laterHits = (pkg.provisionalWeeks ?? []).reduce((s, pw) => s + pw.hits, 0);
  const totalHits = pkg.hits + laterHits;
  const hitUnit = FPL_2026_27_RULES.transferHitCost;
  const discountedHitCost =
    pkg.hits * hitUnit +
    (pkg.provisionalWeeks ?? []).reduce(
      (s, pw) => s + Math.pow(discount, Math.max(0, pw.gw - pkg.gw)) * pw.hits * hitUnit,
      0,
    );

  const gapLabel = pkg.solverGap > 1e-4 ? ` · gap ${(pkg.solverGap * 100).toFixed(1)}%` : '';
  const robustLabel =
    pkg.robustnessPct !== undefined
      ? ` · ${Math.round(pkg.robustnessPct)}% robust${pkg.isFragile ? ' (fragile)' : ''}`
      : '';
  const winLabel =
    pkg.buys.length > 0 || (pkg.provisionalWeeks?.length ?? 0) > 0
      ? ` · ${Math.round(pkg.winRate * 100)}% win`
      : '';
  const prefix =
    pkg.buys.length === 0
      ? pkg.label
      : `MILP ${pkg.buys.length}-Move${pkg.hits > 0 ? ` (-${pkg.hits * hitUnit} hit)` : ' (free)'}${laterHits > 0 ? ` · +${laterHits} later` : ''}: ${
          moves
            .filter((m) => !m.rationale.startsWith('Funder'))
            .slice(0, 2)
            .map((m) => `+${m.inPlayer.webName}`)
            .join(', ') ||
          moves
            .slice(0, 2)
            .map((m) => `+${m.inPlayer.webName}`)
            .join(', ')
        }`;

  const scheduleSummary =
    pkg.chipSchedule && pkg.chipSchedule.length > 0
      ? `Joint schedule: ${pkg.chipSchedule
          .map((s) => `${s.chip === 'wildcard' ? 'WC' : s.chip === 'freehit' ? 'FH' : s.chip === 'bboost' ? 'BB' : 'TC'} GW${s.gw}`)
          .join(' · ')}`
      : pkg.provisionalWeeks && pkg.provisionalWeeks.length > 0
        ? `Provisional: ${pkg.provisionalWeeks
            .map((pw) => `GW${pw.gw} (${pw.buys.length} move${pw.buys.length === 1 ? '' : 's'})`)
            .join(' · ')}`
        : undefined;

  return {
    rank,
    label: `${prefix}${winLabel}${robustLabel}${gapLabel}`,
    moves,
    hitsTaken: totalHits,
    hitCost: Number(discountedHitCost.toFixed(2)),
    bankRemaining: pkg.bankAfter,
    freeTransfersUsed: pkg.freeUsed,
    grossGain5GW: Number((pkg.gainVsRoll + discountedHitCost).toFixed(2)),
    netGain5GW: pkg.gainVsRoll,
    minutesRiskAvg: 0.1,
    isLegal: true,
    horizonGWs: pkg.horizonGWs,
    chipRecommended: pkg.chipPlayed ?? null,
    chipSchedule: pkg.chipSchedule,
    scheduleSummary,
  };
}

function buildHeuristicFallbackAction(
  opts: PlanGameweekInput,
  H: number,
  fallbackReason: string,
): { action: GameweekAction; suggestions: TransferSuggestion[]; plans: MultiGwPlanOption[] } {
  const effChips =
    opts.lastFreeHitGw === opts.nextGwNumber - 1
      ? (opts.availableChips ?? []).filter((c) => c !== 'freehit')
      : (opts.availableChips ?? []);
  const clampedFts = Math.max(
    0,
    Math.min(FPL_2026_27_RULES.maxBankedFreeTransfers, Math.round(opts.freeTransfers)),
  );
  const solved = solveMultiGwTransferPlans({
    squadPlayers: opts.squadPlayers,
    allPlayers: opts.allPlayers,
    bank: opts.bank,
    freeTransfers: clampedFts,
    sellingPrices: opts.sellingPrices,
    horizonGWs: H,
    nextGwNumber: opts.nextGwNumber,
    availableChips: effChips,
    lastFreeHitGw: opts.lastFreeHitGw ?? null,
  });

  const topPlan = solved.plans[0];
  let chip: FplChipName | null = null;
  let moves: TransferMove[] = [];
  let hits = 0;
  let newSquad = opts.squadPlayers;
  let newBank = opts.bank;

  if (topPlan?.chipRecommended && effChips.includes(topPlan.chipRecommended)) {
    const isThisGw = new RegExp(`\\bGW${opts.nextGwNumber}\\b`).test(topPlan.label);
    if (isThisGw) {
      const c = topPlan.chipRecommended;
      const totBudget =
        opts.squadPlayers.reduce((s, p) => s + (opts.sellingPrices?.get(p.id) ?? p.price), 0) +
        opts.bank;
      const ownedSellMap = new Map<number, number>(
        opts.squadPlayers.map((p) => [p.id, opts.sellingPrices?.get(p.id) ?? p.price]),
      );
      if (c === 'freehit' && opts.lastFreeHitGw !== opts.nextGwNumber - 1) {
        const fh = buildHeuristicChipSquad(opts.allPlayers, totBudget, 0, H, true, ownedSellMap);
        if (fh && validateSquadLegality(fh.squad, Math.max(0, opts.bank)).isLegal) {
          chip = c;
          newSquad = fh.squad;
          newBank = opts.bank;
        }
      } else if (c === 'wildcard') {
        const wc = buildHeuristicChipSquad(opts.allPlayers, totBudget, 0, H, false, ownedSellMap);
        if (wc && validateSquadLegality(wc.squad, Math.max(0, wc.bank)).isLegal) {
          chip = c;
          newSquad = wc.squad;
          newBank = wc.bank;
        }
      } else if (c === 'bboost' || c === 'tcaptain') {
        chip = c;
      }
    }
  }

  if (!chip && topPlan) {
    const nowMoves = topPlan.moves.filter((m) => m.gw === opts.nextGwNumber);
    let curSq = [...opts.squadPlayers];
    let curBankTenths = Math.max(0, toTenths(opts.bank));
    const applied: TransferMove[] = [];
    for (const mv of nowMoves) {
      const outIdx = curSq.findIndex((p) => p.id === mv.outPlayer.id);
      if (outIdx < 0) continue;
      const sellTenths = toTenths(opts.sellingPrices?.get(mv.outPlayer.id) ?? mv.outPlayer.price);
      const nextBankTenths = curBankTenths + sellTenths - toTenths(mv.inPlayer.price);
      const nextSq = curSq.map((p, idx) => (idx === outIdx ? mv.inPlayer : p));
      if (nextBankTenths >= 0 && validateSquadLegality(nextSq, fromTenths(nextBankTenths)).isLegal) {
        curSq = nextSq;
        curBankTenths = nextBankTenths;
        applied.push(mv);
      }
    }
    moves = applied;
    hits = Math.max(0, applied.length - clampedFts);
    newSquad = curSq;
    newBank = fromTenths(curBankTenths);
  }

  return {
    action: {
      chip,
      moves,
      hits,
      newSquad,
      newBank,
      gainVsRoll: topPlan?.netGain5GW ?? 0,
      chipGain: null,
      chipSchedule: chip ? [{ gw: opts.nextGwNumber, chip }] : [],
      solverEngine: 'heuristic_fallback',
      fallbackReason,
      solverGap: 1,
    },
    suggestions: solved.suggestions,
    plans: solved.plans.slice(0, 4),
  };
}

/**
 * Runs the canonical multi-GW HiGHS MILP transfer and joint-chip planner and
 * returns both the immediate week-0 executable action and full UI plan cards.
 */
export async function planGameweekDecision(
  opts: PlanGameweekInput,
): Promise<GameweekDecisionResult> {
  const tTotal0 = Date.now();
  const D = CANONICAL_PLANNER_DEFAULTS;
  const H = Math.max(3, Math.min(8, Math.round(opts.horizonGWs ?? D.horizonGWs)));
  const discount = opts.discount ?? D.discount;
  const bankValuePerMillion = opts.bankValuePerMillion ?? D.bankValuePerMillion;
  const hitMargin = opts.hitMargin ?? D.hitMargin;
  const maxAlternatives = opts.maxAlternatives ?? D.maxAlternatives;
  const maxPoolSize = opts.maxPoolSize ?? D.maxPoolSize;
  const timeLimitSec = opts.timeLimitSec ?? D.timeLimitSec;
  const chipMaxPoolSize = opts.chipMaxPoolSize ?? maxPoolSize;
  const chipTimeLimitSec = opts.chipTimeLimitSec ?? timeLimitSec;
  const useWorker = opts.useWorker ?? true;

  const bankTenths = Math.max(0, toTenths(opts.bank));
  const sellingPricesTenths = new Map<number, number>();
  const purchasePricesTenths = new Map<number, number>();
  const priceSources = opts.priceSources ?? new Map<number, ValueSource>();

  for (const p of opts.squadPlayers) {
    const sp = opts.sellingPrices?.get(p.id) ?? p.price;
    const bp = opts.purchasePrices?.get(p.id) ?? p.price;
    sellingPricesTenths.set(p.id, toTenths(sp));
    purchasePricesTenths.set(p.id, toTenths(bp));
  }

  const runMilp = async (params: MilpParams): Promise<MilpSolveResult> => {
    if (opts.highsInstance && !useWorker) {
      return solveFplMilpWithInstance(opts.highsInstance, params);
    }
    return solveMilpCached(params, opts.dataTimestamp, useWorker, opts.scenarioKey);
  };

  let normalMilpMs = 0;
  let decisionLayerMs = 0;
  let jointChipMilpMs = 0;
  let sensitivityMs = 0;

  try {
    const tNorm0 = Date.now();
    const milpResult = await runMilp({
      squadPlayers: opts.squadPlayers,
      allPlayers: opts.allPlayers,
      bankTenths,
      freeTransfers: opts.freeTransfers,
      sellingPricesTenths,
      horizonGWs: H,
      discount,
      bankValuePerMillion,
      ftMarginals: opts.ftTable,
      maxAlternatives,
      timeLimitSec,
      maxPoolSize,
      mode: 'normal',
    });
    normalMilpMs = Date.now() - tNorm0;

    if (milpResult.candidates.length === 0) {
      const reason = `HiGHS MILP returned no feasible candidates (status=${milpResult.bestStatus}, gap=${(milpResult.bestGap * 100).toFixed(1)}%).`;
      console.error(`[planner] ${reason}`);
      const fb = buildHeuristicFallbackAction(opts, H, reason);
      return {
        action: fb.action,
        decision: null,
        milpPlans: [],
        milpChipPlans: [],
        heuristicFallback: { suggestions: fb.suggestions, plans: fb.plans },
        timingsMs: {
          normalMilpMs,
          decisionLayerMs,
          jointChipMilpMs,
          sensitivityMs,
          totalMs: Date.now() - tTotal0,
        },
        horizonGWs: H,
      };
    }

    const playerById = new Map<number, PlayerPrediction>();
    for (const p of opts.allPlayers) playerById.set(p.id, p);
    for (const p of opts.squadPlayers) playerById.set(p.id, p);

    // Joint multi-chip MILP scheduling across distinct gameweeks up to GW19 (H1) or GW38 (H2)
    // Runs BEFORE buildDecisionLayer so chips, transfers, and Roll compete in ONE unified ranking (Finding #2 fix).
    const availChips = opts.availableChips ?? [];
    const halfEndGw = opts.nextGwNumber <= 19 ? 19 : 38;
    const jointChipCandidates: MilpSolveResult['candidates'] = [];
    if (opts.nextGwNumber <= halfEndGw && availChips.length > 0) {
      const tChip0 = Date.now();
      try {
        const jRes = await runMilp({
          squadPlayers: opts.squadPlayers,
          allPlayers: opts.allPlayers,
          bankTenths,
          freeTransfers: opts.freeTransfers,
          sellingPricesTenths,
          horizonGWs: H,
          discount,
          bankValuePerMillion,
          ftMarginals: opts.ftTable,
          maxAlternatives: 1,
          timeLimitSec: chipTimeLimitSec,
          maxPoolSize: chipMaxPoolSize,
          mode: 'joint_chips',
          nextGwNumber: opts.nextGwNumber,
          availableChips: availChips,
          lastFreeHitGw: opts.lastFreeHitGw ?? null,
        });
        const top = jRes.candidates[0];
        if (top && ((top.chipSchedule?.length ?? 0) > 0 || top.weekPlans.some((wp) => wp.chipPlayed))) {
          jointChipCandidates.push(top);
        }
      } catch (err) {
        console.error('[planner] joint_chips MILP failed (preserving normal MILP plans):', err);
      }
      jointChipMilpMs = Date.now() - tChip0;
    }

    const unifiedMilpResult: MilpSolveResult = {
      ...milpResult,
      candidates: [...milpResult.candidates, ...jointChipCandidates],
    };

    const tDec0 = Date.now();
    const highsForShadow = opts.includeShadowCash
      ? (opts.highsInstance ?? (await getHighsInstance().catch((err) => {
          console.error('[planner] shadow cash HiGHS init failed:', err);
          return undefined;
        })))
      : undefined;
    const decision = buildDecisionLayer({
      squadPlayers: opts.squadPlayers,
      allPlayers: opts.allPlayers,
      bankTenths,
      freeTransfers: opts.freeTransfers,
      nextGwNumber: opts.nextGwNumber,
      sellingPricesTenths,
      purchasePricesTenths,
      priceSources,
      milpResult: unifiedMilpResult,
      discount,
      bankValuePerMillion,
      hitMargin,
      ftTable: opts.ftTable,
      monteCarloDraws: opts.monteCarloDraws ?? D.monteCarloDraws,
      seed: opts.seed,
      highsForShadow,
    });
    decisionLayerMs = Date.now() - tDec0;

    // True perturbed-input MILP sensitivity (annotates robustness % without altering ranking)
    if (opts.includeSensitivity !== false && milpResult.candidates.length > 0) {
      const tSens0 = Date.now();
      try {
        const sens = await runMilpSensitivityCached(
          {
            squadPlayers: opts.squadPlayers,
            allPlayers: opts.allPlayers,
            bankTenths,
            freeTransfers: opts.freeTransfers,
            sellingPricesTenths,
            horizonGWs: H,
            discount,
            bankValuePerMillion,
            maxPoolSize,
          },
          { draws: opts.sensitivityDraws ?? D.sensitivityDraws, maxTotalMs: 4200, maxPoolSize },
          opts.dataTimestamp,
          useWorker,
          opts.scenarioKey,
        );
        for (const pkg of decision.packages) {
          const bKey = pkg.buys
            .map((b) => b.playerId)
            .sort((a, b) => a - b)
            .join(',');
          const sKey = pkg.sells
            .map((s) => s.playerId)
            .sort((a, b) => a - b)
            .join(',');
          const w0Key = `B:${bKey}|S:${sKey}`;
          pkg.robustnessPct = sens.actionRobustnessPct.get(w0Key) ?? 0;
          pkg.isFragile = sens.isActionFragile(w0Key, pkg.gainVsRoll);
          if (pkg.isFragile) pkg.isCloseCall = true;
        }
      } catch (err) {
        console.error('[planner] sensitivity analysis failed (non-fatal):', err);
      }
      sensitivityMs = Date.now() - tSens0;
    }

    const milpPlans: MultiGwPlanOption[] = decision.packages
      .slice(0, 4)
      .map((pkg, idx) => packageToMultiGwPlanOption(pkg, idx + 1, playerById, discount));

    const milpChipPlans: MultiGwPlanOption[] = decision.packages
      .filter((pkg) => Boolean(pkg.chipPlayed || (pkg.chipSchedule?.length ?? 0) > 0))
      .slice(0, 2)
      .map((pkg, idx) => packageToMultiGwPlanOption(pkg, idx + 1, playerById, discount));

    // Derive executable week-0 action directly from the single unified winner (bestPkg)
    const bestPkg = decision.recommendedPackage;
    const chipSchedule = bestPkg.chipSchedule ?? [];
    const buildMovesFromPkg = (pkg: TransferPackage, rationaleOverride?: string): TransferMove[] => {
      const moves: TransferMove[] = [];
      for (const mr of pkg.moveRoles) {
        const outP = playerById.get(mr.outPlayerId);
        const inP = playerById.get(mr.inPlayerId);
        if (!outP || !inP) continue;
        const sellP = fromTenths(sellingPricesTenths.get(outP.id) ?? toTenths(outP.price));
        moves.push({
          gw: opts.nextGwNumber,
          outPlayer: outP,
          inPlayer: inP,
          priceDelta: fromTenths(toTenths(inP.price) - toTenths(sellP)),
          delta5GwXPts: mr.xPtsDelta,
          rationale:
            rationaleOverride ??
            (mr.role === 'funder'
              ? `Funder: frees £${Math.max(0, mr.cashFreed).toFixed(1)}m`
              : mr.role === 'upgrade'
                ? `Upgrade: ${mr.xPtsDelta >= 0 ? '+' : ''}${mr.xPtsDelta.toFixed(1)} xPts`
                : `Even swap`),
        });
      }
      return moves;
    };

    const applyMovesToSquad = (
      pkg: TransferPackage,
    ): { squad: PlayerPrediction[]; bank: number; bankTenths: number; legal: boolean } => {
      let curSq = [...opts.squadPlayers];
      let curBankTenths = bankTenths;
      const sellSet = new Set(pkg.sells.map((s) => s.playerId));
      curSq = curSq.filter((p) => !sellSet.has(p.id));
      for (const s of pkg.sells) {
        curBankTenths += sellingPricesTenths.get(s.playerId) ?? toTenths(s.sellPrice);
      }
      for (const b of pkg.buys) {
        const inP = playerById.get(b.playerId);
        if (!inP) continue;
        curSq.push(inP);
        curBankTenths -= toTenths(inP.price);
      }
      const nextBank = fromTenths(curBankTenths);
      const legal = curBankTenths >= 0 && curSq.length === 15 && validateSquadLegality(curSq, nextBank).isLegal;
      return { squad: curSq, bank: nextBank, bankTenths: curBankTenths, legal };
    };

    let action: GameweekAction;
    if (bestPkg.chipPlayed === 'freehit') {
      const fhCand = jointChipCandidates.find((c) => c.weekPlans[0]?.chipPlayed === 'freehit');
      const fhPlayers = (fhCand?.weekPlans[0]?.fhSquadIds ?? [])
        .map((id) => playerById.get(id))
        .filter((p): p is PlayerPrediction => Boolean(p));
      if (fhPlayers.length === 15 && validateSquadLegality(fhPlayers, opts.bank).isLegal) {
        action = {
          chip: 'freehit',
          moves: buildMovesFromPkg(bestPkg, 'Free Hit swap'),
          hits: 0,
          newSquad: fhPlayers,
          newBank: opts.bank,
          gainVsRoll: bestPkg.gainVsRoll,
          chipGain: bestPkg.gainVsRoll,
          chipSchedule,
          solverEngine: 'milp',
          solverGap: bestPkg.solverGap,
        };
      } else {
        console.error(
          `[planner] unified recommendedPackage FH squad invalid at GW${opts.nextGwNumber} (len=${fhPlayers.length}); holding current squad.`,
        );
        action = {
          chip: null,
          moves: [],
          hits: 0,
          newSquad: opts.squadPlayers,
          newBank: opts.bank,
          gainVsRoll: bestPkg.gainVsRoll,
          chipGain: null,
          chipSchedule,
          solverEngine: 'milp',
          solverGap: bestPkg.solverGap,
        };
      }
    } else if (bestPkg.chipPlayed === 'wildcard') {
      const applied = applyMovesToSquad(bestPkg);
      if (applied.legal) {
        action = {
          chip: 'wildcard',
          moves: buildMovesFromPkg(bestPkg, 'Wildcard swap'),
          hits: 0,
          newSquad: applied.squad,
          newBank: applied.bank,
          gainVsRoll: bestPkg.gainVsRoll,
          chipGain: bestPkg.gainVsRoll,
          chipSchedule,
          solverEngine: 'milp',
          solverGap: bestPkg.solverGap,
        };
      } else {
        console.error(
          `[planner] unified recommendedPackage WC squad invalid at GW${opts.nextGwNumber} (len=${applied.squad.length}, bankTenths=${applied.bankTenths}); holding current squad.`,
        );
        action = {
          chip: null,
          moves: [],
          hits: 0,
          newSquad: opts.squadPlayers,
          newBank: opts.bank,
          gainVsRoll: bestPkg.gainVsRoll,
          chipGain: null,
          chipSchedule,
          solverEngine: 'milp',
          solverGap: bestPkg.solverGap,
        };
      }
    } else if (bestPkg.buys.length === 0) {
      action = {
        chip: bestPkg.chipPlayed ?? null,
        moves: [],
        hits: 0,
        newSquad: opts.squadPlayers,
        newBank: opts.bank,
        gainVsRoll: bestPkg.gainVsRoll,
        chipGain: bestPkg.chipPlayed ? bestPkg.gainVsRoll : null,
        chipSchedule,
        solverEngine: 'milp',
        solverGap: bestPkg.solverGap,
      };
    } else {
      const applied = applyMovesToSquad(bestPkg);
      if (applied.legal) {
        action = {
          chip: bestPkg.chipPlayed ?? null,
          moves: buildMovesFromPkg(
            bestPkg,
            bestPkg.chipPlayed ? `Chip-week transfer (${bestPkg.chipPlayed})` : undefined,
          ),
          hits: Math.max(0, bestPkg.hits),
          newSquad: applied.squad,
          newBank: applied.bank,
          gainVsRoll: bestPkg.gainVsRoll,
          chipGain: bestPkg.chipPlayed ? bestPkg.gainVsRoll : null,
          chipSchedule,
          solverEngine: 'milp',
          solverGap: bestPkg.solverGap,
        };
      } else {
        console.error(
          `[planner] recommendedPackage produced invalid squad at GW${opts.nextGwNumber} (len=${applied.squad.length}, bankTenths=${applied.bankTenths}); holding current squad.`,
        );
        action = {
          chip: bestPkg.chipPlayed ?? null,
          moves: [],
          hits: 0,
          newSquad: opts.squadPlayers,
          newBank: opts.bank,
          gainVsRoll: bestPkg.gainVsRoll,
          chipGain: bestPkg.chipPlayed ? bestPkg.gainVsRoll : null,
          chipSchedule,
          solverEngine: 'milp',
          solverGap: bestPkg.solverGap,
        };
      }
    }

    return {
      action,
      decision,
      milpPlans,
      milpChipPlans,
      heuristicFallback: null,
      timingsMs: {
        normalMilpMs,
        decisionLayerMs,
        jointChipMilpMs,
        sensitivityMs,
        totalMs: Date.now() - tTotal0,
      },
      horizonGWs: H,
    };
  } catch (err) {
    const reason = `HiGHS MILP threw an error: ${err instanceof Error ? err.message : String(err)}`;
    console.error('[planner] normal MILP failed, falling back to heuristic solver:', err);
    const fb = buildHeuristicFallbackAction(opts, H, reason);
    return {
      action: fb.action,
      decision: null,
      milpPlans: [],
      milpChipPlans: [],
      heuristicFallback: { suggestions: fb.suggestions, plans: fb.plans },
      timingsMs: {
        normalMilpMs,
        decisionLayerMs,
        jointChipMilpMs,
        sensitivityMs,
        totalMs: Date.now() - tTotal0,
      },
      horizonGWs: H,
    };
  }
}
