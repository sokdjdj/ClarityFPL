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
  ValueSource,
} from '../../src/types/fpl';
import { FPL_2026_27_RULES } from '../scoringConfig';
import { computeChipOpportunityReserve, scoreSquadForWeek, type FplChipName } from '../transferSolver';
import { fromTenths, toTenths } from './money';
import { solveMilpCached } from './worker';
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

    if (milpResult.candidates.length === 0) {
      return {
        ...baseRec,
        solverEngine: 'heuristic_fallback',
        horizonGWs: H,
      };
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

    const playerById = new Map<number, PlayerPrediction>();
    for (const p of opts.allPlayers) playerById.set(p.id, p);
    for (const p of opts.squadPlayers) playerById.set(p.id, p);

    const discount = opts.discount ?? 0.9;
    // Map top packages to backward-compatible MultiGwPlanOption cards
    const milpPlans: MultiGwPlanOption[] = decision.packages.slice(0, 4).map((pkg, idx) =>
      packageToMultiGwPlanOption(pkg, idx + 1, playerById, discount),
    );

    // Evaluate available Wildcard / Free Hit chips with sell-price-aware MILP against opportunity reserve
    const milpChipPlans: MultiGwPlanOption[] = [];
    const availChips = opts.availableChips ?? [];
    const halfEndGw = opts.nextGwNumber <= 19 ? 19 : 38;
    if (opts.nextGwNumber <= halfEndGw && (availChips.includes('freehit') || availChips.includes('wildcard'))) {
      const holdW0 = scoreSquadForWeek(opts.squadPlayers, 0, H, null);
      let holdSum = 0;
      for (let w = 0; w < H; w++) holdSum += scoreSquadForWeek(opts.squadPlayers, w, H, null) * Math.pow(discount, w);

      const evaluateChip = async (chip: 'freehit' | 'wildcard') => {
        if (!availChips.includes(chip)) return;
        if (chip === 'freehit' && opts.lastFreeHitGw != null && opts.nextGwNumber === opts.lastFreeHitGw + 1) return;
        try {
          const cRes = await solveMilpCached(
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
              timeLimitSec: Math.min(4, opts.timeLimitSec ?? 8),
              maxPoolSize: 120,
              mode: chip,
              chipWeek: 0,
            },
            opts.dataTimestamp,
            opts.useWorker ?? true,
            opts.scenarioKey,
          );
          const top = cRes.candidates[0];
          const wp0 = top?.weekPlans[0];
          if (!top || !wp0) return;
          const chipSquad = wp0.squadIds
            .map((id) => playerById.get(id))
            .filter((p): p is PlayerPrediction => Boolean(p));
          if (chipSquad.length < 11) return;

          let gain = 0;
          if (chip === 'freehit') {
            gain = scoreSquadForWeek(chipSquad, 0, H, null) - holdW0;
          } else {
            let wcSum = 0;
            for (let w = 0; w < H; w++) wcSum += scoreSquadForWeek(chipSquad, w, H, null) * Math.pow(discount, w);
            gain = wcSum - holdSum;
          }
          const reserve = computeChipOpportunityReserve(chip, opts.nextGwNumber);
          if (gain - reserve > 0) {
            const chipIds = new Set(chipSquad.map((p) => p.id));
            const ownedIds = new Set(opts.squadPlayers.map((p) => p.id));
            const outList = opts.squadPlayers.filter((p) => !chipIds.has(p.id));
            const inList = chipSquad.filter((p) => !ownedIds.has(p.id));
            const wcMoves: TransferMove[] = [];
            if (chip === 'wildcard') {
              for (const outP of outList) {
                const idx = inList.findIndex((p) => p.position === outP.position);
                if (idx >= 0) {
                  const inP = inList.splice(idx, 1)[0];
                  const sellP = fromTenths(sellingPricesTenths.get(outP.id) ?? toTenths(outP.price));
                  wcMoves.push({
                    gw: opts.nextGwNumber,
                    outPlayer: outP,
                    inPlayer: inP,
                    priceDelta: fromTenths(toTenths(inP.price) - toTenths(sellP)),
                    delta5GwXPts: Number((inP.fiveGwXPts - outP.fiveGwXPts).toFixed(2)),
                    rationale: `Wildcard swap`,
                  });
                }
              }
            }
            milpChipPlans.push({
              rank: 0,
              label:
                chip === 'freehit'
                  ? `Chip (MILP): Free Hit GW${opts.nextGwNumber} (+${gain.toFixed(1)} net)`
                  : `Chip (MILP): Wildcard GW${opts.nextGwNumber} (${wcMoves.length} swaps)`,
              moves: wcMoves,
              hitsTaken: 0,
              hitCost: 0,
              bankRemaining: fromTenths(wp0.bankAfterTenths),
              freeTransfersUsed: 0,
              grossGain5GW: Number(gain.toFixed(2)),
              netGain5GW: Number(gain.toFixed(2)),
              minutesRiskAvg: 0.1,
              isLegal: true,
              horizonGWs: H,
              chipRecommended: chip,
            });
          }
        } catch {
          // ignore chip MILP failure and fall back to baseRec chip plan below
        }
      };

      await evaluateChip('freehit');
      await evaluateChip('wildcard');
    }

    const coveredChips = new Set(milpChipPlans.map((p) => p.chipRecommended));
    const baseChipPlans = baseRec.multiGwPlans.filter(
      (pl) => pl.chipRecommended && !coveredChips.has(pl.chipRecommended),
    );
    const mergedPlans = [...milpPlans, ...milpChipPlans, ...baseChipPlans].slice(0, 5);

    const bestPkg = decision.recommendedPackage;
    // gainVsRoll already accounts for terminal FT option value, so recommendRoll must stay 100% consistent with bestPkg
    const recommendRoll = bestPkg.buys.length === 0;

    return {
      ...baseRec,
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
    return {
      ...baseRec,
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
    label: `${prefix}${winLabel}${gapLabel}`,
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
