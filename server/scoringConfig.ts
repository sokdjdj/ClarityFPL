import type { Position } from '../src/types/fpl';

export interface SeasonScoringRules {
  season: string;
  version: string;
  appearanceUnder60: number;
  appearance60Plus: number;
  goalPoints: Record<Position, number>;
  assistPoints: number;
  cleanSheetPoints: Record<Position, number>;
  savesPerPoint: number;
  penaltySavePoints: number;
  goalsConcededPerPenalty: Record<Position, number>;
  penaltyMissPoints: number;
  ownGoalPoints: number;
  yellowCardPoints: number;
  redCardPoints: number;
  bonusMax: number;
  bpsWeights: {
    playUnder60: number;
    play60Plus: number;
    goal: Record<Position, number>;
    assist: number;
    cleanSheetGkpDef: number;
    /** Blended effective save BPS when box-location split is unavailable (~60% inside-box -> 2.6). */
    save: number;
    saveInsideBox: number;
    saveOutsideBox: number;
    bigChanceSave: number;
    penaltySave: number;
    cbiPerBps: number;
    tackledDeduction: number;
    penaltyMiss: number;
    ownGoal: number;
    yellowCard: number;
    redCard: number;
    goalConcededGkpDef: number;
  };
  defConThreshold: Record<Position, number>;
  defConPoints: number;
  squadLimits: {
    size: number;
    maxPerClub: number;
    budget: number;
    counts: Record<Position, number>;
    legalFormations: Array<{ def: number; mid: number; fwd: number }>;
  };
  transferHitCost: number;
  maxBankedFreeTransfers: number;
}

export const FPL_2026_27_RULES: SeasonScoringRules = {
  season: '2026/27',
  version: '2026-27.v1',
  appearanceUnder60: 1,
  appearance60Plus: 2,
  goalPoints: { GKP: 10, DEF: 6, MID: 5, FWD: 4 },
  assistPoints: 3,
  cleanSheetPoints: { GKP: 4, DEF: 4, MID: 1, FWD: 0 },
  savesPerPoint: 3,
  penaltySavePoints: 5,
  goalsConcededPerPenalty: { GKP: 2, DEF: 2, MID: 0, FWD: 0 },
  penaltyMissPoints: -2,
  ownGoalPoints: -2,
  yellowCardPoints: -1,
  redCardPoints: -3,
  bonusMax: 3,
  bpsWeights: {
    playUnder60: 3,
    play60Plus: 6,
    goal: { GKP: 12, DEF: 12, MID: 18, FWD: 24 },
    assist: 9,
    cleanSheetGkpDef: 12,
    // Approximation: historical FPL/vaastav feeds lack inside- vs outside-box & big-chance save splits.
    // Using ~60% inside-box PL save share: 0.60 * 3 + 0.40 * 2 = 2.6 BPS/save (before +1 big-chance save).
    save: 2.6,
    saveInsideBox: 3,
    saveOutsideBox: 2,
    bigChanceSave: 1,
    // 2026/27 rule: penalty save base BPS dropped 8 -> 7 because penalties now also trigger +1 bigChanceSave (7+1=8).
    penaltySave: 7,
    cbiPerBps: 3, // 2026/27 rule: 1 BPS per 3 CBI (previously 2)
    tackledDeduction: 0, // 2026/27 rule: removed -1 BPS deduction for being tackled
    penaltyMiss: -6,
    ownGoal: -6,
    yellowCard: -3,
    redCard: -9,
    goalConcededGkpDef: -4,
  },
  defConThreshold: { GKP: 999, DEF: 10, MID: 12, FWD: 12 },
  defConPoints: 2,
  squadLimits: {
    size: 15,
    maxPerClub: 3,
    budget: 100.0,
    counts: { GKP: 2, DEF: 5, MID: 5, FWD: 3 },
    legalFormations: [
      { def: 3, mid: 4, fwd: 3 },
      { def: 3, mid: 5, fwd: 2 },
      { def: 4, mid: 3, fwd: 3 },
      { def: 4, mid: 4, fwd: 2 },
      { def: 4, mid: 5, fwd: 1 },
      { def: 5, mid: 2, fwd: 3 },
      { def: 5, mid: 3, fwd: 2 },
      { def: 5, mid: 4, fwd: 1 },
    ],
  },
  transferHitCost: 4,
  maxBankedFreeTransfers: 5,
};

export function elementTypeToPosition(elementType: number): Position {
  switch (elementType) {
    case 1:
      return 'GKP';
    case 2:
      return 'DEF';
    case 3:
      return 'MID';
    default:
      return 'FWD';
  }
}

export interface MatchStatInput {
  position: Position;
  minutes: number;
  goalsScored: number;
  assists: number;
  cleanSheet: boolean;
  saves: number;
  penaltiesSaved: number;
  goalsConceded: number;
  penaltiesMissed: number;
  ownGoals: number;
  yellowCards: number;
  redCards: number;
  bonus: number;
  defensiveContribution: number;
}

export function calculateMatchPoints(
  stats: MatchStatInput,
  rules: SeasonScoringRules = FPL_2026_27_RULES,
): number {
  let pts = 0;
  if (stats.minutes >= 60) pts += rules.appearance60Plus;
  else if (stats.minutes > 0) pts += rules.appearanceUnder60;

  pts += stats.goalsScored * rules.goalPoints[stats.position];
  pts += stats.assists * rules.assistPoints;

  if (stats.minutes >= 60 && stats.cleanSheet) pts += rules.cleanSheetPoints[stats.position];
  if (stats.position === 'GKP') pts += Math.floor(stats.saves / rules.savesPerPoint);
  pts += stats.penaltiesSaved * rules.penaltySavePoints;

  const gcStep = rules.goalsConcededPerPenalty[stats.position];
  if (gcStep > 0 && stats.goalsConceded >= gcStep) pts -= Math.floor(stats.goalsConceded / gcStep);

  pts += stats.penaltiesMissed * rules.penaltyMissPoints;
  pts += stats.ownGoals * rules.ownGoalPoints;
  pts += stats.yellowCards * rules.yellowCardPoints;
  pts += stats.redCards * rules.redCardPoints;
  pts += Math.min(rules.bonusMax, Math.max(0, stats.bonus));

  if (stats.defensiveContribution >= rules.defConThreshold[stats.position]) pts += rules.defConPoints;
  return pts;
}
