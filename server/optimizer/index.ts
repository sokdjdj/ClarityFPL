/**
 * End-to-end exact multi-GW transfer optimizer orchestrator:
 *   1. Runs HiGHS MILP in worker_threads (with LRU cache)
 *   2. Evaluates Wildcard / Free Hit chips with the same sell-price-aware MILP
 *   3. Runs Phase 3 Decision Layer (funding ledger, hit discipline, 500-draw MC robustness, shadow cash)
 *   4. Merges output into SquadRecommendation while keeping heuristic fallback labeled honestly.
 */
import type {
  MultiGwPlanOption,
  PlayerPrediction,
  SquadRecommendation,
  TransferMove,
  TransferPackage,
  TransferSuggestion,
  ValueSource,
} from '../../src/types/fpl';
import { FPL_2026_27_RULES } from '../scoringConfig';
import { solveMultiGwTransferPlans, type FplChipName } from '../transferSolver';
import { fromTenths, toTenths } from './money';
import { runMilpSensitivityCached, solveMilpCached } from './worker';
import { buildDecisionLayer } from './decisionLayer';
import { getHighsInstance } from './milpSolver';

export interface OptimizeSquadOptions {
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
  dataTimestamp?: string;
  discount?: number;
  bankValuePerMillion?: number;
  hitMargin?: number;
  useWorker?: boolean;
  timeLimitSec?: number;
  includeShadowCash?: boolean;
  includeSensitivity?: boolean;
  sensitivityDraws?: number;
  scenarioKey?: string;
}

export async function enhanceRecommendationWithMilp(
  baseRec: SquadRecommendation,
  opts: OptimizeSquadOptions,
): Promise<SquadRecommendation> {
  const H = Math.max(3, Math.min(8, Math.round(opts.horizonGWs ?? 6)));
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

  try {
    const milpResult = await solveMilpCached(
      {
        squadPlayers: opts.squadPlayers,
        allPlayers: opts.allPlayers,
        bankTenths,
        freeTransfers: opts.freeTransfers,
        sellingPricesTenths,
        horizonGWs: H,
        discount: opts.discount ?? 0.9,
        bankValuePerMillion: opts.bankValuePerMillion ?? 0.1,
        maxAlternatives: 10,
        timeLimitSec: opts.timeLimitSec ?? 12,
        maxPoolSize: 150,
        mode: 'normal',
      },
      opts.dataTimestamp,
      opts.useWorker ?? true,
      opts.scenarioKey,
    );

    const fallbackWithHeuristic = (): SquadRecommendation => {
      if (baseRec.multiGwPlans.length > 0) {
        return {
          ...baseRec,
          solverEngine: 'heuristic_fallback',
          horizonGWs: H,
        };
      }
      const solved = solveMultiGwTransferPlans({
        squadPlayers: opts.squadPlayers,
        allPlayers: opts.allPlayers,
        bank: opts.bank,
        freeTransfers: Math.max(0, Math.min(FPL_2026_27_RULES.maxBankedFreeTransfers, Math.round(opts.freeTransfers))),
        sellingPrices: opts.sellingPrices,
        horizonGWs: H,
        nextGwNumber: opts.nextGwNumber,
        availableChips: opts.availableChips ?? [],
        lastFreeHitGw: opts.lastFreeHitGw ?? null,
      });
      return {
        ...baseRec,
        transferSuggestions: solved.suggestions,
        multiGwPlans: solved.plans.slice(0, 4),
        netGain5GW: solved.plans[0]?.netGain5GW ?? 0,
        recommendRoll: solved.plans[0]?.moves.length === 0,
        solverEngine: 'heuristic_fallback',
        horizonGWs: H,
      };
    };

    if (milpResult.candidates.length === 0) {
      return fallbackWithHeuristic();
    }

    const highs = opts.includeShadowCash ? await getHighsInstance().catch(() => undefined) : undefined;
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
      discount: opts.discount ?? 0.9,
      bankValuePerMillion: opts.bankValuePerMillion ?? 0.1,
      hitMargin: opts.hitMargin ?? 2.0,
      monteCarloDraws: 500,
      highsForShadow: highs,
    });

    // Phase 3.2: True perturbed-input MILP sensitivity analysis (worker-thread offloaded & cached)
    if (opts.includeSensitivity !== false && milpResult.candidates.length > 0) {
      try {
        const sens = await runMilpSensitivityCached(
          {
            squadPlayers: opts.squadPlayers,
            allPlayers: opts.allPlayers,
            bankTenths,
            freeTransfers: opts.freeTransfers,
            sellingPricesTenths,
            horizonGWs: Math.min(4, H),
            discount: opts.discount ?? 0.9,
            bankValuePerMillion: opts.bankValuePerMillion ?? 0.1,
          },
          { draws: opts.sensitivityDraws ?? 50, maxTotalMs: 4200, maxPoolSize: 60 },
          opts.dataTimestamp,
          opts.useWorker ?? true,
          opts.scenarioKey,
        );
        for (const pkg of decision.packages) {
          const bKey = pkg.buys.map((b) => b.playerId).sort((a, b) => a - b).join(',');
          const sKey = pkg.sells.map((s) => s.playerId).sort((a, b) => a - b).join(',');
          const w0Key = `B:${bKey}|S:${sKey}`;
          const pct = sens.actionRobustnessPct.get(w0Key) ?? 0;
          pkg.robustnessPct = pct;
          pkg.isFragile = sens.isActionFragile(w0Key, pkg.gainVsRoll);
        }
      } catch {
        // non-fatal if sensitivity times out or fails
      }
    }

    const playerById = new Map<number, PlayerPrediction>();
    for (const p of opts.allPlayers) playerById.set(p.id, p);
    for (const p of opts.squadPlayers) playerById.set(p.id, p);

    const discount = opts.discount ?? 0.9;
    // Map top packages to backward-compatible MultiGwPlanOption cards
    const milpPlans: MultiGwPlanOption[] = decision.packages.slice(0, 4).map((pkg, idx) =>
      packageToMultiGwPlanOption(pkg, idx + 1, playerById, discount),
    );

    // Joint multi-chip MILP scheduling across distinct gameweeks up to GW19 (H1) or GW38 (H2)
    const milpChipPlans: MultiGwPlanOption[] = [];
    const availChips = opts.availableChips ?? [];
    const halfEndGw = opts.nextGwNumber <= 19 ? 19 : 38;
    if (opts.nextGwNumber <= halfEndGw && availChips.length > 0) {
      try {
        const jRes = await solveMilpCached(
          {
            squadPlayers: opts.squadPlayers,
            allPlayers: opts.allPlayers,
            bankTenths,
            freeTransfers: opts.freeTransfers,
            sellingPricesTenths,
            horizonGWs: H,
            discount,
            bankValuePerMillion: opts.bankValuePerMillion ?? 0.1,
            maxAlternatives: 1,
            timeLimitSec: Math.min(6, opts.timeLimitSec ?? 8),
            maxPoolSize: 110,
            mode: 'joint_chips',
            nextGwNumber: opts.nextGwNumber,
            availableChips: availChips,
            lastFreeHitGw: opts.lastFreeHitGw ?? null,
          },
          opts.dataTimestamp,
          opts.useWorker ?? true,
          opts.scenarioKey,
        );
        const top = jRes.candidates[0];
        const sched = top?.chipSchedule ?? [];
        const baseObj = milpResult.candidates[0]?.milpObjective ?? 0;
        if (top && sched.length > 0 && top.milpObjective > baseObj + 0.05) {
          const gain = Number((top.milpObjective - baseObj).toFixed(2));
          const chipLabelShort = (c: FplChipName) =>
            c === 'wildcard' ? 'WC' : c === 'freehit' ? 'FH' : c === 'bboost' ? 'BB' : 'TC';
          const schedText = sched.map((s) => `${chipLabelShort(s.chip)} GW${s.gw}`).join(' · ');
          const wp0 = top.weekPlans[0];
          const w0Chip = wp0?.chipPlayed ?? sched[0].chip;

          const chipMoves: TransferMove[] = [];
          const chipTargetIds =
            wp0?.chipPlayed === 'wildcard'
              ? wp0.squadIds
              : wp0?.chipPlayed === 'freehit'
                ? (wp0.fhSquadIds ?? [])
                : [];
          if (wp0 && chipTargetIds.length > 0 && (wp0.chipPlayed === 'wildcard' || wp0.chipPlayed === 'freehit')) {
            const rationale = wp0.chipPlayed === 'freehit' ? 'Free Hit swap' : 'Wildcard swap';
            const chipIds = new Set(chipTargetIds);
            const ownedIds = new Set(opts.squadPlayers.map((p) => p.id));
            const outList = opts.squadPlayers.filter((p) => !chipIds.has(p.id));
            const inList = chipTargetIds
              .filter((id) => !ownedIds.has(id))
              .map((id) => playerById.get(id))
              .filter((p): p is PlayerPrediction => Boolean(p));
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
          }

          milpChipPlans.push({
            rank: 0,
            label: `Chip Plan (MILP): ${schedText} (+${gain.toFixed(1)} net)`,
            moves: chipMoves,
            hitsTaken: top.weekPlans.reduce((s, wp) => s + wp.hits, 0),
            hitCost: top.weekPlans.reduce((s, wp) => s + wp.hits * FPL_2026_27_RULES.transferHitCost, 0),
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
        }
      } catch {
        // ignore joint chip MILP failure and preserve normal MILP plans
      }
    }

    const coveredChips = new Set(milpChipPlans.map((p) => p.chipRecommended));
    const baseChipPlans = baseRec.multiGwPlans.filter(
      (pl) => pl.chipRecommended && !coveredChips.has(pl.chipRecommended),
    );
    const mergedPlans = [...milpPlans, ...milpChipPlans, ...baseChipPlans].slice(0, 5);

    const bestPkg = decision.recommendedPackage;
    // gainVsRoll already accounts for terminal FT option value, so recommendRoll must stay 100% consistent with bestPkg
    const recommendRoll = bestPkg.buys.length === 0;

    const transferSuggestions: TransferSuggestion[] =
      baseRec.transferSuggestions.length > 0
        ? baseRec.transferSuggestions
        : milpPlans
            .flatMap((pl) => pl.moves)
            .slice(0, 6)
            .map((m, idx) => ({
              rank: idx + 1,
              outPlayer: m.outPlayer,
              inPlayer: m.inPlayer,
              priceDelta: m.priceDelta,
              deltaNextGwXPts: Number((m.inPlayer.nextGwXPts - m.outPlayer.nextGwXPts).toFixed(2)),
              delta5GwXPts: m.delta5GwXPts,
              rationale: m.rationale,
            }));

    return {
      ...baseRec,
      transferSuggestions,
      multiGwPlans: mergedPlans,
      netGain5GW: bestPkg.gainVsRoll,
      recommendRoll,
      transferPackages: decision.packages.slice(0, 6),
      shadowBankPlusHalfM: decision.shadowBankPlusHalfM,
      priceRiskNotes: decision.priceRiskNotes,
      solverEngine: 'milp',
      solverGap: bestPkg.solverGap,
      horizonGWs: H,
    };
  } catch {
    if (baseRec.multiGwPlans.length > 0) {
      return {
        ...baseRec,
        solverEngine: 'heuristic_fallback',
        horizonGWs: H,
      };
    }
    const solved = solveMultiGwTransferPlans({
      squadPlayers: opts.squadPlayers,
      allPlayers: opts.allPlayers,
      bank: opts.bank,
      freeTransfers: Math.max(0, Math.min(FPL_2026_27_RULES.maxBankedFreeTransfers, Math.round(opts.freeTransfers))),
      sellingPrices: opts.sellingPrices,
      horizonGWs: H,
      nextGwNumber: opts.nextGwNumber,
      availableChips: opts.availableChips ?? [],
      lastFreeHitGw: opts.lastFreeHitGw ?? null,
    });
    return {
      ...baseRec,
      transferSuggestions: solved.suggestions,
      multiGwPlans: solved.plans.slice(0, 4),
      netGain5GW: solved.plans[0]?.netGain5GW ?? 0,
      recommendRoll: solved.plans[0]?.moves.length === 0,
      solverEngine: 'heuristic_fallback',
      horizonGWs: H,
    };
  }
}

function packageToMultiGwPlanOption(
  pkg: TransferPackage,
  rank: number,
  playerById: Map<number, PlayerPrediction>,
  discount = 0.9,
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
      : `MILP ${pkg.buys.length}-Move${pkg.hits > 0 ? ` (-${pkg.hits * hitUnit} hit)` : ' (free)'}${laterHits > 0 ? ` · +${laterHits} later` : ''}: ${moves
          .filter((m) => !m.rationale.startsWith('Funder'))
          .slice(0, 2)
          .map((m) => `+${m.inPlayer.webName}`)
          .join(', ') || moves.slice(0, 2).map((m) => `+${m.inPlayer.webName}`).join(', ')}`;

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
