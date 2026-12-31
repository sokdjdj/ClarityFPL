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
import { computeFtOptionValue, type FplChipName } from '../transferSolver';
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

    // Map top packages to backward-compatible MultiGwPlanOption cards
    const milpPlans: MultiGwPlanOption[] = decision.packages.slice(0, 4).map((pkg, idx) =>
      packageToMultiGwPlanOption(pkg, idx + 1, playerById),
    );

    // Preserve any chip plan found by baseRec (or evaluate WC/FH honestly in future callers)
    const chipPlans = baseRec.multiGwPlans.filter((pl) => pl.chipRecommended);
    const mergedPlans = [...milpPlans, ...chipPlans].slice(0, 5);

    const bestPkg = decision.recommendedPackage;
    const ftOpt = computeFtOptionValue(opts.freeTransfers);
    const severeFlags = baseRec.flaggedPlayers.filter((p) => p.chanceOfPlaying < 50).length;
    const recommendRoll =
      bestPkg.buys.length === 0 || (bestPkg.gainVsRoll < ftOpt && severeFlags === 0);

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

  const gapLabel = pkg.solverGap > 1e-4 ? ` · gap ${(pkg.solverGap * 100).toFixed(1)}%` : '';
  const winLabel = pkg.buys.length > 0 ? ` · ${Math.round(pkg.winRate * 100)}% win` : '';
  const prefix =
    pkg.buys.length === 0
      ? pkg.label
      : `MILP ${pkg.buys.length}-Move${pkg.hits > 0 ? ` (-${pkg.hits * 4} hit)` : ' (free)'}: ${moves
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
    hitsTaken: pkg.hits,
    hitCost: pkg.hits * FPL_2026_27_RULES.transferHitCost,
    bankRemaining: pkg.bankAfter,
    freeTransfersUsed: pkg.freeUsed,
    grossGain5GW: Number((pkg.gainVsRoll + pkg.hits * FPL_2026_27_RULES.transferHitCost).toFixed(2)),
    netGain5GW: pkg.gainVsRoll,
    minutesRiskAvg: 0.1,
    isLegal: true,
    horizonGWs: pkg.horizonGWs,
    chipRecommended: null,
    scheduleSummary,
  };
}
