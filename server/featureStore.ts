/**
 * OpenFPL-Style Multi-Horizon Pre-Deadline Feature Store (Phase 1.3).
 *
 * Strictly lagged (t - 1: event < cutoffEvent) rolling features symmetric across
 * 2023/24, 2024/25, 2025/26, and live 2026/27:
 *   - Rolling windows: 1, 3, 5, 10, and 38 matches
 *   - Home/away venue splits
 *   - Team & opponent lagged xG / xGA (using max player xGC per match to avoid rebound double-counting)
 *   - Injury-return ramps (consecutiveGwsMissed, minutesSinceReturn)
 *   - Congestion lookahead (daysUntilNextMatch) & manager rotation index
 *   - Strictly lagged price (laggedValue)
 *
 * Explicit external data gap notes (Rule 5):
 *   - Understat match-level npxG/xGChain/xGBuildup/PPDA/Deep exist in vaastav for 2024/25 only
 *     (missing for 2025/26), so they are NOT ingested asymmetrically into dev-season training.
 *   - Non-PL cup schedules (UCL/UEL/UECL/FA/EFL) are absent from pinned archives; daysUntilNextMatch
 *     uses official PL fixture timestamps symmetrically across all seasons.
 */
import type { FixtureRecord, HistoricalPlayerMatch } from './predictionEngine';
import { isFixtureComplete } from './predictionEngine';

export const ROLLING_WINDOWS = [1, 3, 5, 10, 38] as const;

export interface PlayerLagFeatures {
  // Multi-horizon rolling means (1, 3, 5, 10, 38 matches prior to cutoffEvent)
  ptsRoll1: number;
  ptsRoll3: number;
  ptsRoll5: number;
  ptsRoll10: number;
  ptsRoll38: number;
  minsRoll1: number;
  minsRoll3: number;
  minsRoll5: number;
  minsRoll10: number;
  minsRoll38: number;
  startsRoll3: number;
  startsRoll5: number;
  startsRoll10: number;
  played60Roll5: number;
  played60Roll10: number;
  xGRoll3: number;
  xGRoll5: number;
  xGRoll10: number;
  xGRoll38: number;
  xARoll3: number;
  xARoll5: number;
  xARoll10: number;
  xARoll38: number;
  xGCRoll5: number;
  xGCRoll10: number;
  bpsRoll5: number;
  bpsRoll10: number;
  bpsRoll38: number;
  defConRoll5: number;
  defConRoll10: number;
  threatRoll5: number;
  creativityRoll5: number;
  influenceRoll5: number;
  goalsMinusXGRoll10: number;
  assistsMinusXARoll10: number;
  // Venue-matched splits (last 10 venue-matching matches)
  venuePtsAvg: number;
  venueMinsAvg: number;
  venueXGRate: number;
  venueXARate: number;
  venueMatchCount: number;
  // Team & opponent lagged underlying stats (5- & 10-match)
  teamXGRoll5: number;
  teamXGARoll5: number;
  teamXGRoll10: number;
  teamXGARoll10: number;
  oppXGRoll5: number;
  oppXGARoll5: number;
  oppXGRoll10: number;
  oppXGARoll10: number;
  // Injury-return ramp, congestion lookahead & manager rotation
  consecutiveGwsMissed: number;
  minutesSinceReturn: number;
  daysUntilNextMatch: number;
  teamManagerRotationIndex: number;
  // Strictly lagged price (t - 1)
  laggedValue: number;
  matchesPlayedPrior: number;
}

function meanRange(arr: HistoricalPlayerMatch[], end: number, count: number, fn: (m: HistoricalPlayerMatch) => number): number {
  const start = Math.max(0, end - count);
  const n = end - start;
  if (n <= 0) return 0;
  let s = 0;
  for (let i = start; i < end; i++) s += fn(arr[i]);
  return s / n;
}

export interface FeatureStoreIndex {
  byPlayerAsc: Map<number, HistoricalPlayerMatch[]>;
  teamMatchStats: Map<number, Array<{ event: number; xG: number; xGA: number; starters: Set<number> }>>;
  teamFixtureTimesMs: Map<number, number[]>;
  teamCompletedGws: Map<number, number[]>;
}

/**
 * Builds an index strictly partitioned by event so queries at cutoffEvent can filter `< cutoffEvent`
 * without ever seeing future match outcomes.
 */
export function buildFeatureStoreIndex(
  allMatches: HistoricalPlayerMatch[],
  fixtures: FixtureRecord[],
): FeatureStoreIndex {
  const byPlayerAsc = new Map<number, HistoricalPlayerMatch[]>();
  const teamEventAgg = new Map<string, { teamId: number; event: number; xG: number; xGA: number; starters: Set<number> }>();

  for (const m of allMatches) {
    let pArr = byPlayerAsc.get(m.playerId);
    if (!pArr) { pArr = []; byPlayerAsc.set(m.playerId, pArr); }
    pArr.push(m);

    const tk = `${m.teamId}:${m.event}:${m.opponentId}:${m.wasHome ? 1 : 0}`;
    let ta = teamEventAgg.get(tk);
    if (!ta) {
      ta = { teamId: m.teamId, event: m.event, xG: 0, xGA: 0, starters: new Set<number>() };
      teamEventAgg.set(tk, ta);
    }
    ta.xG += m.xG;
    if (m.xGC > ta.xGA) ta.xGA = m.xGC; // max(player.xGC) avoids rebound double-counting
    if (m.starts > 0) ta.starters.add(m.playerId);
  }

  for (const arr of byPlayerAsc.values()) {
    arr.sort((a, b) => a.event - b.event || (a.kickoffTime ?? '').localeCompare(b.kickoffTime ?? ''));
  }

  const teamMatchStats = new Map<number, Array<{ event: number; xG: number; xGA: number; starters: Set<number> }>>();
  const teamCompletedGws = new Map<number, number[]>();
  for (const ta of teamEventAgg.values()) {
    let list = teamMatchStats.get(ta.teamId);
    if (!list) { list = []; teamMatchStats.set(ta.teamId, list); }
    list.push({ event: ta.event, xG: ta.xG, xGA: ta.xGA, starters: ta.starters });
  }
  for (const [tid, list] of teamMatchStats.entries()) {
    list.sort((a, b) => a.event - b.event);
    teamCompletedGws.set(tid, Array.from(new Set(list.map((x) => x.event))).sort((a, b) => a - b));
  }

  const teamFixtureTimesMs = new Map<number, number[]>();
  for (const f of fixtures) {
    if (!f.kickoffTime) continue;
    const ms = Date.parse(f.kickoffTime);
    if (!Number.isFinite(ms)) continue;
    for (const tid of [f.teamH, f.teamA]) {
      let arr = teamFixtureTimesMs.get(tid);
      if (!arr) { arr = []; teamFixtureTimesMs.set(tid, arr); }
      arr.push(ms);
    }
    // Note: keep all scheduled kickoff times for forward congestion lookahead (schedule is known pre-deadline)
    void isFixtureComplete;
  }
  for (const arr of teamFixtureTimesMs.values()) arr.sort((a, b) => a - b);

  return { byPlayerAsc, teamMatchStats, teamFixtureTimesMs, teamCompletedGws };
}

function teamRollingStats(
  list: Array<{ event: number; xG: number; xGA: number; starters: Set<number> }> | undefined,
  cutoffEvent: number,
  window: number,
): { xG: number; xGA: number } {
  if (!list || list.length === 0) return { xG: 1.35, xGA: 1.35 };
  let end = list.length;
  while (end > 0 && list[end - 1].event >= cutoffEvent) end--;
  const start = Math.max(0, end - window);
  const n = end - start;
  if (n <= 0) return { xG: 1.35, xGA: 1.35 };
  let sx = 0, sa = 0;
  for (let i = start; i < end; i++) { sx += list[i].xG; sa += list[i].xGA; }
  return { xG: sx / n, xGA: sa / n };
}

function computeManagerRotationIndex(
  list: Array<{ event: number; starters: Set<number> }> | undefined,
  cutoffEvent: number,
  window = 5,
): number {
  if (!list || list.length < 2) return 0.18;
  let end = list.length;
  while (end > 0 && list[end - 1].event >= cutoffEvent) end--;
  const start = Math.max(1, end - window);
  if (end <= start) return 0.18;
  let turnoverSum = 0;
  let pairs = 0;
  for (let i = start; i < end; i++) {
    const prev = list[i - 1].starters;
    const cur = list[i].starters;
    if (prev.size < 8 || cur.size < 8) continue;
    let overlap = 0;
    for (const pid of cur) if (prev.has(pid)) overlap++;
    turnoverSum += Math.max(0, 1 - overlap / Math.max(1, Math.min(prev.size, cur.size)));
    pairs++;
  }
  return pairs > 0 ? turnoverSum / pairs : 0.18;
}

/**
 * Extracts strictly lagged (event < cutoffEvent) multi-horizon features for a player-fixture.
 */
export function extractLagFeatures(
  index: FeatureStoreIndex,
  params: {
    playerId: number;
    teamId: number;
    opponentId: number;
    wasHome: boolean;
    cutoffEvent: number;
    targetKickoffTime: string | null;
    fallbackValue?: number;
  },
): PlayerLagFeatures {
  const { playerId, teamId, opponentId, wasHome, cutoffEvent, targetKickoffTime, fallbackValue } = params;
  const histAll = index.byPlayerAsc.get(playerId) ?? [];
  let end = histAll.length;
  while (end > 0 && histAll[end - 1].event >= cutoffEvent) end--;

  // Venue-matched subset (last 10)
  let vCnt = 0, vPts = 0, vMins = 0, vXG = 0, vXA = 0;
  for (let i = end - 1; i >= 0 && vCnt < 10; i--) {
    const m = histAll[i];
    if (m.wasHome !== wasHome) continue;
    vCnt++;
    vPts += m.totalPoints;
    vMins += m.minutes;
    vXG += m.xG;
    vXA += m.xA;
  }

  // Strictly lagged price (t - 1); fall back to current price in live serving when history omits m.value
  let laggedValue = 0;
  for (let i = end - 1; i >= 0; i--) {
    if (histAll[i].value && histAll[i].value! > 0) {
      laggedValue = histAll[i].value!;
      break;
    }
  }
  if (laggedValue <= 0 && fallbackValue !== undefined && Number.isFinite(fallbackValue) && fallbackValue > 0) {
    laggedValue = fallbackValue;
  }

  // Injury-return ramp features: consecutiveGwsMissed & minutesSinceReturn
  const teamGws = index.teamCompletedGws.get(teamId) ?? [];
  const minsByGw = new Map<number, number>();
  for (let i = 0; i < end; i++) {
    minsByGw.set(histAll[i].event, (minsByGw.get(histAll[i].event) ?? 0) + histAll[i].minutes);
  }
  let consecutiveGwsMissed = 0;
  let tEnd = teamGws.length;
  while (tEnd > 0 && teamGws[tEnd - 1] >= cutoffEvent) tEnd--;
  for (let i = tEnd - 1; i >= 0; i--) {
    if ((minsByGw.get(teamGws[i]) ?? 0) > 0) break;
    consecutiveGwsMissed++;
  }
  let minutesSinceReturn = 0;
  if (consecutiveGwsMissed === 0 && tEnd >= 3) {
    // Look at last 1-2 GWs played; check if immediately preceded by >= 2 missed team GWs
    let backPlayed = 0;
    let recentMins = 0;
    let i = tEnd - 1;
    while (i >= 0 && (minsByGw.get(teamGws[i]) ?? 0) > 0 && backPlayed < 2) {
      recentMins += minsByGw.get(teamGws[i]) ?? 0;
      backPlayed++;
      i--;
    }
    let gap = 0;
    while (i >= 0 && (minsByGw.get(teamGws[i]) ?? 0) === 0) { gap++; i--; }
    if (gap >= 2) minutesSinceReturn = recentMins;
  }

  // Forward schedule congestion lookahead (days until next PL fixture after targetKickoffTime)
  let daysUntilNextMatch = 7.0;
  if (targetKickoffTime) {
    const tMs = Date.parse(targetKickoffTime);
    const times = index.teamFixtureTimesMs.get(teamId) ?? [];
    if (Number.isFinite(tMs)) {
      for (const ft of times) {
        if (ft > tMs + 6 * 3600_000) {
          daysUntilNextMatch = Math.max(2, Math.min(21, (ft - tMs) / (24 * 3600_000)));
          break;
        }
      }
    }
  }

  const team5 = teamRollingStats(index.teamMatchStats.get(teamId), cutoffEvent, 5);
  const team10 = teamRollingStats(index.teamMatchStats.get(teamId), cutoffEvent, 10);
  const opp5 = teamRollingStats(index.teamMatchStats.get(opponentId), cutoffEvent, 5);
  const opp10 = teamRollingStats(index.teamMatchStats.get(opponentId), cutoffEvent, 10);
  const teamManagerRotationIndex = computeManagerRotationIndex(index.teamMatchStats.get(teamId), cutoffEvent, 5);

  const xg10 = meanRange(histAll, end, 10, (m) => m.xG);
  const xa10 = meanRange(histAll, end, 10, (m) => m.xA);
  const g10 = meanRange(histAll, end, 10, (m) => m.goalsScored);
  const a10 = meanRange(histAll, end, 10, (m) => m.assists);

  return {
    ptsRoll1: meanRange(histAll, end, 1, (m) => m.totalPoints),
    ptsRoll3: meanRange(histAll, end, 3, (m) => m.totalPoints),
    ptsRoll5: meanRange(histAll, end, 5, (m) => m.totalPoints),
    ptsRoll10: meanRange(histAll, end, 10, (m) => m.totalPoints),
    ptsRoll38: meanRange(histAll, end, 38, (m) => m.totalPoints),
    minsRoll1: meanRange(histAll, end, 1, (m) => m.minutes),
    minsRoll3: meanRange(histAll, end, 3, (m) => m.minutes),
    minsRoll5: meanRange(histAll, end, 5, (m) => m.minutes),
    minsRoll10: meanRange(histAll, end, 10, (m) => m.minutes),
    minsRoll38: meanRange(histAll, end, 38, (m) => m.minutes),
    startsRoll3: meanRange(histAll, end, 3, (m) => (m.starts > 0 ? 1 : 0)),
    startsRoll5: meanRange(histAll, end, 5, (m) => (m.starts > 0 ? 1 : 0)),
    startsRoll10: meanRange(histAll, end, 10, (m) => (m.starts > 0 ? 1 : 0)),
    played60Roll5: meanRange(histAll, end, 5, (m) => (m.minutes >= 60 ? 1 : 0)),
    played60Roll10: meanRange(histAll, end, 10, (m) => (m.minutes >= 60 ? 1 : 0)),
    xGRoll3: meanRange(histAll, end, 3, (m) => m.xG),
    xGRoll5: meanRange(histAll, end, 5, (m) => m.xG),
    xGRoll10: xg10,
    xGRoll38: meanRange(histAll, end, 38, (m) => m.xG),
    xARoll3: meanRange(histAll, end, 3, (m) => m.xA),
    xARoll5: meanRange(histAll, end, 5, (m) => m.xA),
    xARoll10: xa10,
    xARoll38: meanRange(histAll, end, 38, (m) => m.xA),
    xGCRoll5: meanRange(histAll, end, 5, (m) => m.xGC),
    xGCRoll10: meanRange(histAll, end, 10, (m) => m.xGC),
    bpsRoll5: meanRange(histAll, end, 5, (m) => m.bps),
    bpsRoll10: meanRange(histAll, end, 10, (m) => m.bps),
    bpsRoll38: meanRange(histAll, end, 38, (m) => m.bps),
    defConRoll5: meanRange(histAll, end, 5, (m) => m.defCon),
    defConRoll10: meanRange(histAll, end, 10, (m) => m.defCon),
    threatRoll5: meanRange(histAll, end, 5, (m) => m.threat),
    creativityRoll5: meanRange(histAll, end, 5, (m) => m.creativity),
    influenceRoll5: meanRange(histAll, end, 5, (m) => m.influence),
    goalsMinusXGRoll10: g10 - xg10,
    assistsMinusXARoll10: a10 - xa10,
    venuePtsAvg: vCnt > 0 ? vPts / vCnt : 0,
    venueMinsAvg: vCnt > 0 ? vMins / vCnt : 0,
    venueXGRate: vMins > 0 ? (vXG * 90) / vMins : 0,
    venueXARate: vMins > 0 ? (vXA * 90) / vMins : 0,
    venueMatchCount: vCnt,
    teamXGRoll5: team5.xG,
    teamXGARoll5: team5.xGA,
    teamXGRoll10: team10.xG,
    teamXGARoll10: team10.xGA,
    oppXGRoll5: opp5.xG,
    oppXGARoll5: opp5.xGA,
    oppXGRoll10: opp10.xG,
    oppXGARoll10: opp10.xGA,
    consecutiveGwsMissed,
    minutesSinceReturn,
    daysUntilNextMatch,
    teamManagerRotationIndex,
    laggedValue,
    matchesPlayedPrior: end,
  };
}
