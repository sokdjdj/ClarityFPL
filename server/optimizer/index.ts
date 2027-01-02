/**
 * End-to-end exact multi-GW transfer optimizer orchestrator:
 * Delegates all optimization & decision logic to the canonical `planGameweekDecision`
 * shared with `scripts/replay-manager.ts`, then merges the result into SquadRecommendation.
 */
import type {
  SquadRecommendation,
  TransferSuggestion,
  ValueSource,
} from '../../src/types/fpl';
import type { FplChipName } from '../transferSolver';
import type { PlayerPrediction } from '../../src/types/fpl';
import {
  CANONICAL_PLANNER_DEFAULTS,
  packageToMultiGwPlanOption,
  planGameweekDecision,
  type GameweekAction,
  type GameweekDecisionResult,
  type PlanGameweekInput,
} from './planner';

export {
  CANONICAL_PLANNER_DEFAULTS,
  packageToMultiGwPlanOption,
  planGameweekDecision,
  type GameweekAction,
  type GameweekDecisionResult,
  type PlanGameweekInput,
};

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
  chipTimeLimitSec?: number;
  includeShadowCash?: boolean;
  includeSensitivity?: boolean;
  sensitivityDraws?: number;
  monteCarloDraws?: number;
  seed?: number;
  scenarioKey?: string;
}

export async function enhanceRecommendationWithMilp(
  baseRec: SquadRecommendation,
  opts: OptimizeSquadOptions,
): Promise<SquadRecommendation> {
  const result = await planGameweekDecision({
    squadPlayers: opts.squadPlayers,
    allPlayers: opts.allPlayers,
    bank: opts.bank,
    freeTransfers: opts.freeTransfers,
    sellingPrices: opts.sellingPrices,
    purchasePrices: opts.purchasePrices,
    priceSources: opts.priceSources,
    nextGwNumber: opts.nextGwNumber,
    horizonGWs: opts.horizonGWs,
    availableChips: opts.availableChips,
    lastFreeHitGw: opts.lastFreeHitGw,
    discount: opts.discount,
    bankValuePerMillion: opts.bankValuePerMillion,
    hitMargin: opts.hitMargin,
    useWorker: opts.useWorker,
    timeLimitSec: opts.timeLimitSec,
    chipTimeLimitSec: opts.chipTimeLimitSec,
    includeShadowCash: opts.includeShadowCash,
    includeSensitivity: opts.includeSensitivity,
    sensitivityDraws: opts.sensitivityDraws,
    monteCarloDraws: opts.monteCarloDraws,
    seed: opts.seed,
    dataTimestamp: opts.dataTimestamp,
    scenarioKey: opts.scenarioKey,
  });

  if (result.action.solverEngine === 'heuristic_fallback' || !result.decision) {
    const fallbackReason =
      result.action.fallbackReason ?? 'HiGHS MILP did not produce a valid decision; used heuristic fallback.';
    if (baseRec.multiGwPlans.length > 0) {
      return {
        ...baseRec,
        solverEngine: 'heuristic_fallback',
        solverFallbackReason: fallbackReason,
        horizonGWs: result.horizonGWs,
      };
    }
    const fb = result.heuristicFallback;
    return {
      ...baseRec,
      transferSuggestions: fb?.suggestions ?? [],
      multiGwPlans: fb?.plans ?? [],
      netGain5GW: fb?.plans[0]?.netGain5GW ?? 0,
      recommendRoll: fb?.plans[0]?.moves.length === 0,
      solverEngine: 'heuristic_fallback',
      solverFallbackReason: fallbackReason,
      horizonGWs: result.horizonGWs,
    };
  }

  const coveredChips = new Set(result.milpChipPlans.map((p) => p.chipRecommended));
  const baseChipPlans = baseRec.multiGwPlans.filter(
    (pl) => pl.chipRecommended && !coveredChips.has(pl.chipRecommended),
  );
  const mergedPlans = [...result.milpPlans, ...result.milpChipPlans, ...baseChipPlans].slice(0, 5);

  const bestPkg = result.decision.recommendedPackage;
  // gainVsRoll already accounts for terminal FT option value & chip reserve, so recommendRoll stays consistent with bestPkg
  const recommendRoll = bestPkg.buys.length === 0 && !bestPkg.chipPlayed;

  const transferSuggestions: TransferSuggestion[] =
    baseRec.transferSuggestions.length > 0
      ? baseRec.transferSuggestions
      : result.milpPlans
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
    transferPackages: result.decision.packages.slice(0, 6),
    shadowBankPlusHalfM: result.decision.shadowBankPlusHalfM,
    priceRiskNotes: result.decision.priceRiskNotes,
    solverEngine: 'milp',
    solverGap: bestPkg.solverGap,
    horizonGWs: result.horizonGWs,
  };
}
