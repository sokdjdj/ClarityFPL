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
  maxPoolSize: 150,
  timeLimitSec: 10,
  chipMaxPoolSize: 110,
  chipTimeLimitSec: 6,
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
    pkg.provisionalWeeks && pkg.provisionalWeeks.length > 0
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
    chipRecommended: null,
    scheduleSummary,
  };
}

function buildHeuristicFallbackAction(
  opts: PlanGameweekInput,
  H: number,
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
  const chipMaxPoolSize = opts.chipMaxPoolSize ?? D.chipMaxPoolSize;
  const chipTimeLimitSec = opts.chipTimeLimitSec ?? Math.min(D.chipTimeLimitSec, timeLimitSec);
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
      maxAlternatives,
      timeLimitSec,
      maxPoolSize,
      mode: 'normal',
    });
    normalMilpMs = Date.now() - tNorm0;

    if (milpResult.candidates.length === 0) {
      const fb = buildHeuristicFallbackAction(opts, H);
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
      milpResult,
      discount,
      bankValuePerMillion,
      hitMargin,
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
            horizonGWs: Math.min(4, H),
            discount,
            bankValuePerMillion,
          },
          { draws: opts.sensitivityDraws ?? D.sensitivityDraws, maxTotalMs: 4200, maxPoolSize: 60 },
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
        }
      } catch (err) {
        console.error('[planner] sensitivity analysis failed (non-fatal):', err);
      }
      sensitivityMs = Date.now() - tSens0;
    }

    const playerById = new Map<number, PlayerPrediction>();
    for (const p of opts.allPlayers) playerById.set(p.id, p);
    for (const p of opts.squadPlayers) playerById.set(p.id, p);

    const milpPlans: MultiGwPlanOption[] = decision.packages
      .slice(0, 4)
      .map((pkg, idx) => packageToMultiGwPlanOption(pkg, idx + 1, playerById, discount));

    // Joint multi-chip MILP scheduling across distinct gameweeks up to GW19 (H1) or GW38 (H2)
    const milpChipPlans: MultiGwPlanOption[] = [];
    const availChips = opts.availableChips ?? [];
    const halfEndGw = opts.nextGwNumber <= 19 ? 19 : 38;
    let week0Chip: FplChipName | null = null;
    let week0ChipGain: number | null = null;
    let week0ChipHits = 0;
    let week0ChipMoves: TransferMove[] = [];
    let week0ChipSquad: PlayerPrediction[] | null = null;
    let week0ChipBank: number | null = null;
    let chipSchedule: Array<{ gw: number; chip: FplChipName }> = [];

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
          maxAlternatives: 1,
          timeLimitSec: chipTimeLimitSec,
          maxPoolSize: chipMaxPoolSize,
          mode: 'joint_chips',
          nextGwNumber: opts.nextGwNumber,
          availableChips: availChips,
          lastFreeHitGw: opts.lastFreeHitGw ?? null,
        });
        const top = jRes.candidates[0];
        const sched = top?.chipSchedule ?? [];
        const baseObj = milpResult.candidates[0]?.milpObjective ?? 0;
        if (top && sched.length > 0 && top.milpObjective > baseObj + 0.05) {
          const gain = Number((top.milpObjective - baseObj).toFixed(2));
          chipSchedule = sched;
          const chipLabelShort = (c: FplChipName) =>
            c === 'wildcard' ? 'WC' : c === 'freehit' ? 'FH' : c === 'bboost' ? 'BB' : 'TC';
          const schedText = sched.map((s) => `${chipLabelShort(s.chip)} GW${s.gw}`).join(' · ');
          const wp0 = top.weekPlans[0];
          const w0Chip = wp0?.chipPlayed ?? sched[0].chip;

          const chipMoves: TransferMove[] = [];
          const pairMovesByPos = (
            outList: PlayerPrediction[],
            inListSrc: PlayerPrediction[],
            rationale: string,
          ) => {
            const inList = [...inListSrc];
            for (const outP of outList) {
              const idx = inList.findIndex((p) => p.position === outP.position);
              if (idx >= 0) {
                const inP = inList.splice(idx, 1)[0];
                const sellP = fromTenths(sellingPricesTenths.get(outP.id) ?? toTenths(outP.price));
                chipMoves.push({
                  gw: opts.nextGwNumber,
                  outPlayer: outP,
                  inPlayer: inP,
                  priceDelta: fromTenths(toTenths(inP.price) - toTenths(sellP)),
                  delta5GwXPts: Number((inP.fiveGwXPts - outP.fiveGwXPts).toFixed(2)),
                  rationale,
                });
              }
            }
          };

          if (wp0 && (wp0.chipPlayed === 'wildcard' || wp0.chipPlayed === 'freehit')) {
            const chipTargetIds =
              wp0.chipPlayed === 'wildcard' ? wp0.squadIds : (wp0.fhSquadIds ?? []);
            if (chipTargetIds.length > 0) {
              const rationale = wp0.chipPlayed === 'freehit' ? 'Free Hit swap' : 'Wildcard swap';
              const chipIds = new Set(chipTargetIds);
              const ownedIds = new Set(opts.squadPlayers.map((p) => p.id));
              const outList = opts.squadPlayers.filter((p) => !chipIds.has(p.id));
              const inList = chipTargetIds
                .filter((id) => !ownedIds.has(id))
                .map((id) => playerById.get(id))
                .filter((p): p is PlayerPrediction => Boolean(p));
              pairMovesByPos(outList, inList, rationale);
            }
          } else if (wp0 && wp0.buys.length > 0) {
            const outList = wp0.sells
              .map((id) => playerById.get(id))
              .filter((p): p is PlayerPrediction => Boolean(p));
            const inList = wp0.buys
              .map((id) => playerById.get(id))
              .filter((p): p is PlayerPrediction => Boolean(p));
            pairMovesByPos(
              outList,
              inList,
              wp0.chipPlayed ? `Chip-week transfer (${wp0.chipPlayed})` : 'Chip-plan week-0 transfer',
            );
          }

          milpChipPlans.push({
            rank: 0,
            label: `Chip Plan (MILP): ${schedText} (+${gain.toFixed(1)} net)`,
            moves: chipMoves,
            hitsTaken: top.weekPlans.reduce((s, wp) => s + wp.hits, 0),
            hitCost: top.weekPlans.reduce(
              (s, wp) => s + wp.hits * FPL_2026_27_RULES.transferHitCost,
              0,
            ),
            bankRemaining: wp0 ? fromTenths(wp0.bankAfterTenths) : fromTenths(bankTenths),
            freeTransfersUsed: wp0 ? Math.min(opts.freeTransfers, wp0.transfers) : 0,
            grossGain5GW: gain,
            netGain5GW: gain,
            minutesRiskAvg: 0.1,
            isLegal: true,
            horizonGWs: H,
            chipRecommended: w0Chip,
            chipSchedule: sched,
            scheduleSummary: `Joint schedule: ${schedText}`,
          });

          // Faithful Phase 1 action extraction: execute week-0 chip when wp0.chipPlayed is non-null.
          // (Phase 2 Finding #1 will test & fix dropped wp0.buys on BB/TC weeks.)
          if (wp0?.chipPlayed) {
            if (wp0.chipPlayed === 'wildcard') {
              const candSq = wp0.squadIds
                .map((id) => playerById.get(id))
                .filter((p): p is PlayerPrediction => Boolean(p));
              const candBank = fromTenths(wp0.bankAfterTenths);
              if (candSq.length === 15 && validateSquadLegality(candSq, candBank).isLegal) {
                week0Chip = 'wildcard';
                week0ChipGain = gain;
                week0ChipHits = 0;
                week0ChipMoves = chipMoves;
                week0ChipSquad = candSq;
                week0ChipBank = candBank;
              } else {
                console.error(
                  `[planner] joint_chips returned invalid WC squad at GW${opts.nextGwNumber} (len=${candSq.length}, bank=${candBank}); falling back to no-chip action.`,
                );
              }
            } else if (wp0.chipPlayed === 'freehit') {
              const candSq = (wp0.fhSquadIds ?? [])
                .map((id) => playerById.get(id))
                .filter((p): p is PlayerPrediction => Boolean(p));
              if (candSq.length === 15 && validateSquadLegality(candSq, opts.bank).isLegal) {
                week0Chip = 'freehit';
                week0ChipGain = gain;
                week0ChipHits = 0;
                week0ChipMoves = chipMoves;
                week0ChipSquad = candSq;
                week0ChipBank = opts.bank;
              } else {
                console.error(
                  `[planner] joint_chips returned invalid FH squad at GW${opts.nextGwNumber} (len=${candSq.length}); falling back to no-chip action.`,
                );
              }
            } else {
              // 'bboost' or 'tcaptain': preserve and legally apply any week-0 transfers (Finding #1 fix)
              if (wp0.buys.length > 0) {
                const sellSet = new Set(wp0.sells);
                const candSq = opts.squadPlayers.filter((p) => !sellSet.has(p.id));
                let candBankTenths = bankTenths;
                for (const sId of wp0.sells) {
                  const sp = playerById.get(sId);
                  candBankTenths += sellingPricesTenths.get(sId) ?? (sp ? toTenths(sp.price) : 0);
                }
                for (const bId of wp0.buys) {
                  const bp = playerById.get(bId);
                  if (!bp) continue;
                  candSq.push(bp);
                  candBankTenths -= toTenths(bp.price);
                }
                const candBank = fromTenths(candBankTenths);
                if (candBankTenths >= 0 && candSq.length === 15 && validateSquadLegality(candSq, candBank).isLegal) {
                  week0Chip = wp0.chipPlayed;
                  week0ChipGain = gain;
                  week0ChipHits = Math.max(0, wp0.hits);
                  week0ChipMoves = chipMoves;
                  week0ChipSquad = candSq;
                  week0ChipBank = candBank;
                } else {
                  console.error(
                    `[planner] joint_chips ${wp0.chipPlayed} week-0 transfers produced invalid squad at GW${opts.nextGwNumber} (len=${candSq.length}, bankTenths=${candBankTenths}); keeping current squad with chip.`,
                  );
                  week0Chip = wp0.chipPlayed;
                  week0ChipGain = gain;
                  week0ChipHits = 0;
                  week0ChipMoves = [];
                  week0ChipSquad = opts.squadPlayers;
                  week0ChipBank = opts.bank;
                }
              } else {
                week0Chip = wp0.chipPlayed;
                week0ChipGain = gain;
                week0ChipHits = 0;
                week0ChipMoves = [];
                week0ChipSquad = opts.squadPlayers;
                week0ChipBank = opts.bank;
              }
            }
          }
        }
      } catch (err) {
        console.error('[planner] joint_chips MILP failed (preserving normal MILP plans):', err);
      }
      jointChipMilpMs = Date.now() - tChip0;
    }

    const bestPkg = decision.recommendedPackage;
    let action: GameweekAction;

    if (week0Chip && week0ChipSquad) {
      action = {
        chip: week0Chip,
        moves: week0ChipMoves,
        hits: week0ChipHits,
        newSquad: week0ChipSquad,
        newBank: week0ChipBank ?? opts.bank,
        gainVsRoll: bestPkg.gainVsRoll,
        chipGain: week0ChipGain,
        chipSchedule,
        solverEngine: 'milp',
        solverGap: bestPkg.solverGap,
      };
    } else if (bestPkg.buys.length === 0) {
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
    } else {
      let curSq = [...opts.squadPlayers];
      let curBankTenths = bankTenths;
      const sellSet = new Set(bestPkg.sells.map((s) => s.playerId));
      curSq = curSq.filter((p) => !sellSet.has(p.id));
      for (const s of bestPkg.sells) {
        curBankTenths += sellingPricesTenths.get(s.playerId) ?? toTenths(s.sellPrice);
      }
      for (const b of bestPkg.buys) {
        const inP = playerById.get(b.playerId);
        if (!inP) continue;
        curSq.push(inP);
        curBankTenths -= toTenths(inP.price);
      }
      const nextBank = fromTenths(curBankTenths);
      if (curBankTenths >= 0 && curSq.length === 15 && validateSquadLegality(curSq, nextBank).isLegal) {
        const moves: TransferMove[] = [];
        for (const mr of bestPkg.moveRoles) {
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
              mr.role === 'funder'
                ? `Funder: frees £${Math.max(0, mr.cashFreed).toFixed(1)}m`
                : mr.role === 'upgrade'
                  ? `Upgrade: ${mr.xPtsDelta >= 0 ? '+' : ''}${mr.xPtsDelta.toFixed(1)} xPts`
                  : `Even swap`,
          });
        }
        action = {
          chip: null,
          moves,
          hits: Math.max(0, bestPkg.buys.length - opts.freeTransfers),
          newSquad: curSq,
          newBank: nextBank,
          gainVsRoll: bestPkg.gainVsRoll,
          chipGain: null,
          chipSchedule,
          solverEngine: 'milp',
          solverGap: bestPkg.solverGap,
        };
      } else {
        console.error(
          `[planner] recommendedPackage produced invalid squad at GW${opts.nextGwNumber} (len=${curSq.length}, bankTenths=${curBankTenths}); holding current squad.`,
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
    console.error('[planner] normal MILP failed, falling back to heuristic solver:', err);
    const fb = buildHeuristicFallbackAction(opts, H);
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
