export type Position = 'GKP' | 'DEF' | 'MID' | 'FWD';
export type TimeWindow = 'recent_3' | 'recent_5' | 'recent_8' | 'season_ewma';

export interface UpcomingFixture {
  event: number;
  opponentId: number;
  opponentShort: string;
  isHome: boolean;
  fdr: number;
  kickoffTime: string | null;
}

export interface PointBreakdown {
  appearance: number;
  xG: number;
  xA: number;
  xCS: number;
  defCon: number;
  bonusSaves: number;
  cardsMomentum: number;
}

export interface PlayerPrediction {
  id: number;
  code: number;
  webName: string;
  fullName: string;
  teamId: number;
  teamName: string;
  teamShort: string;
  position: Position;
  price: number;
  ownershipPct: number;
  status: string;
  chanceOfPlaying: number;
  news: string;
  totalPoints: number;
  form: number;
  minutes: number;
  starts: number;
  goalsScored: number;
  assists: number;
  cleanSheets: number;
  goalsConceded: number;
  saves: number;
  yellowCards: number;
  redCards: number;
  bonus: number;
  bps: number;
  defCon: number;
  xGPer90: number;
  xAPer90: number;
  xGCPer90: number;
  defConPer90: number;
  bpsPer90: number;
  expectedMinutes: number;
  pPlay: number;
  pStart: number;
  p60Plus: number;
  defConProb: number;
  cleanSheetProb: number;
  nextGwXPts: number;
  fiveGwXPts: number;
  horizonGwXPts?: number[];
  /** Per-horizon play probabilities (aligned with horizonGwXPts, Stage 4/5). */
  horizonPPlay?: number[];
  ptsPerMillion5GW: number;
  rating10: number;
  // Stage 6 Monte Carlo 10,000-draw outputs
  simMeanXPts: number;
  intervalLow: number; // p10
  intervalHigh: number; // p90
  pBlank2OrLess: number;
  pHaul10Plus: number;
  consistencyPct: number;
  setPieceRoles: string[];
  teamFitnessScore: number;
  restDaysNext: number;
  opponentStrengthMult: number;
  nextOpponentLabel: string;
  nextFixtures: UpcomingFixture[];
  isBlankNext: boolean;
  isDgwNext: boolean;
  breakdown: PointBreakdown;
  hasMultiSeasonPrior: boolean;
  matchMethod: 'code' | 'name' | 'none';
  transfersInEvent: number;
  transfersOutEvent: number;
  isManualOverride?: boolean;
  originalNextGwXPts?: number;
  originalExpectedMinutes?: number;
  originalPStart?: number;
}

export interface RecentMatchSummary {
  competition: string;
  opponentShort: string;
  isHome: boolean;
  date: string;
  isCup: boolean;
  result: string;
}

export interface TeamStanding {
  id: number;
  name: string;
  shortName: string;
  position: number;
  played: number;
  wins: number;
  draws: number;
  losses: number;
  gf: number;
  ga: number;
  cs: number;
  points: number;
  xG: number;
  xGC: number;
  attackMult: number;
  defenceMult: number;
  teamFitnessScore: number;
  restDaysNext: number;
  matchesLast7Days: number;
  matchesLast14Days: number;
  recentAllCompMatches: RecentMatchSummary[];
  nextFixtures: UpcomingFixture[];
}

export interface GameweekAuditRow {
  gw: number;
  isLive: boolean;
  postponedCount: number;
  fixturesPlayed: number;
  fixturesTotal: number;
  activePlayers: number;
  totalSquadPlayers: number;
  preWithin2Pct: number;
  preMedAE: number;
  rmse: number;
  baselineRmse: number;
  mae: number;
  spearman: number;
  bias: number;
  topPickName: string;
  topPickProj: number;
  topPickActual: number;
  actualTopName: string;
  actualTopPts: number;
  top5CapturePct: number;
  notes: string;
  status: 'finalized' | 'live';
}

export interface CalibrationBandRow {
  label: string;
  n: number;
  meanPred: number;
  meanActual: number;
  bias: number;
  rmse: number;
  coverage80Pct?: number;
}

export interface PositionCalibrationRow {
  position: Position;
  n: number;
  trainRows: number;
  rmse: number;
  within2Pct: number;
  medAE: number;
  spearman: number;
  meanPred: number;
  meanActual: number;
  bias: number;
  coverage80Pct?: number;
}

export interface ComponentBiasRow {
  component: string;
  meanPred: number;
  meanActual: number;
  bias: number;
}

export interface BrierMetricDetail {
  label: string;
  brier: number;
  baseRate: number;
  brierRef: number;
  skillScore: number;
}

export interface PositionModelFactors {
  position: Position;
  trainRows: number;
  effectiveSampleSize: number;
  ridgeLambda: number;
  decayFactor: number;
  rmse: number;
  within2Pct: number;
  medAE: number;
  spearman: number;
  meanPred: number;
  meanActual: number;
  bias: number;
  defConDispersion: number;
  assistConversion: number;
  bonusScale: number;
  coefficients: Record<string, number>;
}

export interface SeasonCoverageSummary {
  season: string;
  rows: number;
  players: number;
  withCode: number;
  withDefCon: number;
  withXG: number;
  defConMismatchFixed: number;
}

export interface ModelSummary {
  modelName: string;
  selectedReason: string;
  window: TimeWindow;
  evalRowCount: number;
  rmse: number;
  baselineRmse: number;
  rmseDelta: number;
  bootstrapVsBaseCI95: [number, number];
  bootstrapTopBandBiasCI95: [number, number];
  within2Pct: number;
  baselineWithin2Pct: number;
  medAE: number;
  mae: number;
  spearman: number;
  top5CapturePct: number;
  captainRawPtsAvg: number;
  captainBonusAvg: number;
  captainPtsAvg: number;
  calibrationBias: number;
  calibrationSlope: number;
  brierStart: number;
  brier60Plus: number;
  brierCleanSheet: number;
  brierHaul10: number;
  brierDefCon: number;
  brierDetails: BrierMetricDetail[];
  updateCount: number;
  auditRows: GameweekAuditRow[];
  positionFactors: Record<Position, PositionModelFactors>;
  positionCalibration: PositionCalibrationRow[];
  calibrationBands: CalibrationBandRow[];
  componentAudit: ComponentBiasRow[];
  historicalSources: string[];
  multiSeasonPriorPlayers: number;
  codeMatchedPlayers: number;
  nameFallbackPlayers: number;
  unmatchedPlayers: number;
  multiSeasonRowsUsed: number;
  defConDispersions: Record<Position, number>;
  coverage: SeasonCoverageSummary[];
  auditNotes: string[];
}

export type ValueSource = 'official' | 'reconstructed' | 'manual';

export interface TransferMove {
  gw: number;
  outPlayer: PlayerPrediction;
  inPlayer: PlayerPrediction;
  priceDelta: number;
  delta5GwXPts: number;
  rationale: string;
}

export interface MultiGwPlanOption {
  rank: number;
  label: string;
  moves: TransferMove[];
  hitsTaken: number;
  hitCost: number;
  bankRemaining: number;
  freeTransfersUsed: number;
  grossGain5GW: number;
  netGain5GW: number;
  minutesRiskAvg: number;
  isLegal: boolean;
  horizonGWs?: number;
  chipRecommended?: 'wildcard' | 'freehit' | 'bboost' | 'tcaptain' | null;
  chipSchedule?: Array<{ gw: number; chip: 'wildcard' | 'freehit' | 'bboost' | 'tcaptain' }>;
  scheduleSummary?: string;
}

export interface TransferSuggestion {
  rank: number;
  outPlayer: PlayerPrediction;
  inPlayer: PlayerPrediction;
  delta5GwXPts: number;
  deltaNextGwXPts: number;
  priceDelta: number;
  rationale: string;
}

export interface TransferPackageSell {
  playerId: number;
  purchasePrice: number;
  marketPrice: number;
  sellPrice: number;
  source: ValueSource;
}

export interface TransferPackageBuy {
  playerId: number;
  price: number;
}

export interface TransferMoveRole {
  outPlayerId: number;
  inPlayerId: number;
  role: 'funder' | 'upgrade' | 'even';
  cashFreed: number;
  xPtsDelta: number;
}

export interface TransferPackage {
  gw: number;
  sells: TransferPackageSell[];
  buys: TransferPackageBuy[];
  bankBefore: number;
  bankAfter: number;
  freeUsed: number;
  hits: number;
  gainVsRollByGw: number[];
  gainVsRoll: number;
  winRate: number;
  solverGap: number;
  moveRoles: TransferMoveRole[];
  provisionalWeeks?: Array<{
    gw: number;
    sells: TransferPackageSell[];
    buys: TransferPackageBuy[];
    hits: number;
  }>;
  horizonGWs: number;
  solverStatus: 'optimal' | 'gap' | 'timeout' | 'infeasible' | 'error' | 'heuristic';
  priceRiskWarnings: string[];
  explanation: string;
  label: string;
  robustnessPct?: number; // True perturbed-MILP selection frequency [0..100]
  isFragile?: boolean;
  isCloseCall?: boolean;
  closeCallMargin?: number;
  chipPlayed?: 'wildcard' | 'freehit' | 'bboost' | 'tcaptain' | null;
  chipSchedule?: Array<{ gw: number; chip: 'wildcard' | 'freehit' | 'bboost' | 'tcaptain' }>;
}

export interface SquadRecommendation {
  formation: string;
  startingXI: PlayerPrediction[];
  benchOrder: PlayerPrediction[];
  captainId: number;
  viceCaptainId: number;
  totalNextGwXPts: number;
  totalFiveGwXPts: number;
  autoSubExpectedPts: number;
  squadValue: number;
  bank: number;
  freeTransfers: number;
  flaggedPlayers: PlayerPrediction[];
  transferSuggestions: TransferSuggestion[];
  multiGwPlans: MultiGwPlanOption[];
  netGain5GW: number;
  recommendRoll: boolean;
  /** Exact multi-GW MILP output contract (optional for backward compatibility). */
  transferPackages?: TransferPackage[];
  shadowBankPlusHalfM?: number | null;
  priceRiskNotes?: string[];
  solverEngine?: 'milp' | 'heuristic_fallback';
  solverFallbackReason?: string;
  solverGap?: number;
  horizonGWs?: number;
}

export interface CaptainCandidate {
  rank: number;
  player: PlayerPrediction;
  captainRating: number; // 10 * xPts / max(xPts in view)
  expectedPts: number;
  doubledPts: number;
  tripleCaptainGain: number;
  gapToTop: number;
  pPlay: number;
  p60Plus: number;
  pBlank2OrLess: number;
  pHaul10Plus: number;
  intervalLow: number;
  intervalHigh: number;
  ownershipPct: number;
  reasons: string[];
  labels: Array<'Captain' | 'Vice' | 'Safer pick' | 'Differential'>;
  injuryWarning: string | null;
}

export interface CaptainRecommendationBundle {
  scope: 'squad' | 'all';
  captain: CaptainCandidate | null;
  viceCaptain: CaptainCandidate | null;
  pairExpectedPts: number;
  isCloseCall: boolean;
  closeCallDelta: number;
  uncertaintyThreshold: number;
  tripleCaptainGain: number;
  lastUpdated: string;
  candidates: CaptainCandidate[];
}

export interface UncertainStarterItem {
  playerId: number;
  webName: string;
  teamShort: string;
  position: Position;
  price: number;
  pStart: number;
  expectedMinutes: number;
  nextGwXPts: number;
  evAt90: number;
  evGainIfNailed: number;
  inManagerSquad: boolean;
  news: string;
}

export interface DashboardPayload {
  seasonLabel: string;
  scoringConfigVersion: string;
  currentCompletedGW: number;
  nextGW: number;
  nextGWDeadline: string | null;
  isLiveGWInProgress: boolean;
  liveGWNumber: number;
  liveFixturesFinished: number;
  liveFixturesInPlay: number;
  liveFixturesUpcoming: number;
  liveFixturesTotal: number;
  liveActivePlayers: number;
  postponedFixturesCount: number;
  activeEventName: string;
  lastSyncedAt: string;
  window: TimeWindow;
  players: PlayerPrediction[];
  teams: TeamStanding[];
  mostTransferredIn: PlayerPrediction[];
  mostTransferredOut: PlayerPrediction[];
  uncertainStarters?: UncertainStarterItem[];
  oddsStatus?: {
    active: boolean;
    source: string;
    weight: number;
    region: string;
    matchedFixtures: number;
    totalNextGwFixtures: number;
    bookmakers: string[];
    fetchedAt: string | null;
    creditsRemaining: number | null;
  };
  oddsFixtures?: Array<{
    fixtureId: number | null;
    homeTeamId: number;
    awayTeamId: number;
    homeShort: string;
    awayShort: string;
    modelLambdaHome: number;
    modelLambdaAway: number;
    marketLambdaHome: number;
    marketLambdaAway: number;
    blendedLambdaHome: number;
    blendedLambdaAway: number;
    bookmakerCount: number;
  }>;
  model: ModelSummary;
}

export interface PlayerHistoryRow {
  round: number;
  opponentShort: string;
  wasHome: boolean;
  minutes: number;
  totalPoints: number;
  goalsScored: number;
  assists: number;
  cleanSheets: number;
  goalsConceded: number;
  saves: number;
  yellowCards: number;
  redCards: number;
  bonus: number;
  bps: number;
  defCon: number;
  xG: number;
  xA: number;
  xGC: number;
  kickoffTime: string | null;
}

export interface PlayerHistoryPastRow {
  seasonName: string;
  minutes: number;
  totalPoints: number;
  goalsScored: number;
  assists: number;
  cleanSheets: number;
  xG: number;
  xA: number;
  endCost: number;
}

export interface PlayerDetailData {
  playerId: number;
  history: PlayerHistoryRow[];
  historyPast: PlayerHistoryPastRow[];
  fixtures: UpcomingFixture[];
}

export interface AiScoutingBrief {
  headline: string;
  tacticalSummary: string;
  topCaptainPick: { player: string; reason: string };
  differentialPick: { player: string; reason: string };
  marketWarning: { title: string; detail: string };
  keyRecommendations: string[];
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
}

export interface ChatSession {
  id: string;
  title: string;
  messages: ChatMessage[];
  updatedAt: string;
}

export interface ManagerProfileResponse {
  entryId: number;
  teamName: string;
  playerName: string;
  overallPoints: number;
  overallRank: number | null;
  eventPoints: number;
  bank: number;
  bankSource?: ValueSource;
  teamValue: number;
  freeTransfers: number;
  ftSource?: ValueSource;
  activeChip: string | null;
  availableChips?: Array<'wildcard' | 'freehit' | 'bboost' | 'tcaptain'>;
  lastFreeHitGw?: number | null;
  restoredFromFreeHit?: boolean;
  classicLeagues: Array<{
    id: number;
    name: string;
    rank: number | null;
    lastRank: number | null;
  }>;
  picks: Array<{
    element: number;
    position: number;
    multiplier: number;
    isCaptain: boolean;
    isViceCaptain: boolean;
    sellingPrice: number;
    purchasePrice?: number;
    priceSource?: ValueSource;
  }>;
  picksGW: number;
  recentGWs: Array<{
    event: number;
    points: number;
    totalPoints: number;
    overallRank: number;
    transfers: number;
    transfersCost: number;
  }>;
  pastSeasons: Array<{
    seasonName: string;
    totalPoints: number;
    rank: number;
  }>;
  recentTransfers: Array<{
    event: number;
    elementIn: number;
    elementOut: number;
    elementInCost: number;
    elementOutCost: number;
    time: string;
  }>;
  syncedAt?: string;
  reconciledTransfersCount?: number;
  pendingTransfersSummary?: string[];
  recommendation: SquadRecommendation;
  captainsSquad: CaptainRecommendationBundle;
}

export interface PendingTransfer {
  id: string;
  entryId: number;
  targetGW: number;
  outPlayerId: number;
  inPlayerId: number;
  outPrice: number;
  inPrice: number;
  createdAt: string;
}

export interface LeagueStandingsResponse {
  leagueId: number;
  leagueName: string;
  standings: Array<{
    entryId: number;
    entryName: string;
    playerName: string;
    rank: number;
    lastRank: number;
    total: number;
    eventTotal: number;
  }>;
}

export interface SnapshotChangeItem {
  category: 'fixture' | 'status' | 'chance';
  label: string;
  detail: string;
  before: string;
  after: string;
  severity: 'high' | 'medium';
}

export interface SnapshotChangesResponse {
  hasSnapshot: boolean;
  snapshotTag: string | null;
  snapshotCapturedAt: string | null;
  targetGW: number | null;
  totalChanges: number;
  fixtureChanges: number;
  statusChanges: number;
  chanceChanges: number;
  items: SnapshotChangeItem[];
  checkedAt: string;
}

export interface ManualPlayerOverride {
  pStart: number; // 0..1
  expectedMinutes: number; // 0..90
  presetLabel?: string;
}

export type WhatIfScheduleMap = Record<string, 'blank' | 'double'>; // key: `${teamId}:${gw}`

