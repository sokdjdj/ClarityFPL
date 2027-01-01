import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type {
  DashboardPayload,
  LeagueStandingsResponse,
  ManagerProfileResponse,
  ManualPlayerOverride,
  PlayerDetailData,
  PlayerPrediction,
  RecentMatchSummary,
  SnapshotChangeItem,
  SnapshotChangesResponse,
  TeamStanding,
  TimeWindow,
  UncertainStarterItem,
  UpcomingFixture,
  ValueSource,
  WhatIfScheduleMap,
} from '../src/types/fpl';
import { fromTenths, sellingPriceMillions, sellingPriceTenths, toTenths } from './optimizer/money';
import {
  computeFreeTransfers,
  resolveEffectiveBasePicks,
  resolvePickPrices,
} from './optimizer/state';
import { enhanceRecommendationWithMilp } from './optimizer/index';
import {
  analyzeSquad,
  buildCaptainRecommendations,
  buildRating10,
  clamp,
  computeAnalyticPointDistribution,
  computeTeamRestStats,
  computeTeammatesAheadPosMap,
  computeTeamStrengthsPreDeadline,
  convolveAnalyticDistributions,
  extractPlayerFixtureFeatures,
  isFixtureComplete,
  isFixtureOfficial,
  isReturningRegularPlayer,
  normalizeClubStartProbs,
  predictFromModel,
  recomputeFromMinutes,
  round1,
  round2,
  runWalkForwardBacktest,
  scoreFixturePrediction,
  type FeatureVector,
  type FixtureRecord,
  type HistoricalPlayerMatch,
  type TeamStrengths,
  type WalkForwardResult,
} from './predictionEngine';
import type { FplChipName } from './transferSolver';
import { getMultiSeasonPriors, normalizePlayerName, type MultiSeasonPlayerPrior } from './historyArchive';
import { elementTypeToPosition, FPL_2026_27_RULES } from './scoringConfig';
import { buildFeatureStoreIndex, extractLagFeatures } from './featureStore';
import {
  deriveHorizonAvailabilityFactor,
  extractAvailabilityFeatureMap,
  parseFplReturnDateMs,
} from './availabilityArchive';
export { deriveHorizonAvailabilityFactor, parseFplReturnDateMs };
import {
  applyGbdtMinutesBlend,
  applyGbdtResidualAdjustment,
  buildHorizonMinutesFeatureArray,
  buildMinutesFeatureArray,
  buildResidualFeatureArray,
  horizonMinutesBucketOf,
  loadGbdtHorizonMinutesModel,
  loadGbdtMinutesModel,
  loadGbdtResidualsModel,
} from './models/index';
import {
  fetchLiveEplMarketOdds,
  resolveConfiguredOddsBlendWeight,
} from './oddsService';
import { matchOddsFixtureToFpl } from './oddsTeamMap';
import { blendTeamGoalLambdas } from './oddsModel';
import { computeFixtureGoalLambdas } from './predictionEngine';

const FPL_BASE = 'https://fantasy.premierleague.com/api';
const UA_HEADER = {
  'User-Agent': 'PitchMetric-FPL/1.0 (+analytics-client)',
  Accept: 'application/json',
};

interface FplRawBundle {
  fetchedAt: number;
  bootstrap: any;
  fixtures: any[];
  allMatches: HistoricalPlayerMatch[];
  latestGW: number;
  completedGW: number;
  nextGW: number;
  isLiveGWInProgress: boolean;
  activeEventName: string;
  nextGWDeadline: string | null;
  liveGWNumber: number;
  liveFixturesFinished: number;
  liveFixturesInPlay: number;
  liveFixturesUpcoming: number;
  liveFixturesTotal: number;
  liveActivePlayers: number;
  postponedFixturesCount: number;
}

const RAW_TTL_MS = 120_000;
const RAW_LIVE_TTL_MS = 25_000;
const DASH_TTL_MS = 90_000;
const DASH_LIVE_TTL_MS = 25_000;
const DASH_STALE_MAX_MS = 10 * 60_000;

let rawBundleCache: FplRawBundle | null = null;
let inFlightRawBundle: Promise<FplRawBundle> | null = null;
const finalizedGwLiveCache = new Map<string, any>();
const LIVE_GW_CACHE_DIR = path.resolve(process.cwd(), '.cache', 'live-gw');
const LIVE_GW_FETCH_BATCH_SIZE = 5;
const dashboardCache = new Map<string, { payload: DashboardPayload; expiresAt: number }>();
const dashboardCacheKey = (window: TimeWindow, oddsWeightOverride?: number) =>
  oddsWeightOverride !== undefined && Number.isFinite(oddsWeightOverride)
    ? `${window}:w=${Number(oddsWeightOverride.toFixed(4))}`
    : `${window}:w=env`;
const walkForwardCache = new Map<string, WalkForwardResult>();
const playerDetailCache = new Map<number, { data: PlayerDetailData; expiresAt: number }>();

/**
 * Season-scoped key derived from GW1 deadline (YYYY-MM) so cached finalized gameweeks
 * never collide across Premier League seasons.
 */
export function deriveSeasonCacheKey(events: any[]): string {
  const ev1 = events.find((e) => Number(e?.id) === 1) ?? events[0];
  const raw = typeof ev1?.deadline_time === 'string' ? ev1.deadline_time.slice(0, 7) : '';
  const sanitized = raw.replace(/[^0-9a-zA-Z_-]/g, '');
  return sanitized || 'season';
}

/**
 * Returns true strictly when a gameweek is officially finalized post-Opta lockdown
 * (`event.finished === true`, `data_checked !== false`, >=1 fixture, and every fixture `finished === true`).
 * Never treats `finished_provisional` as permanently finalized.
 */
export function isGwPermanentlyFinalized(gw: number, events: any[], fixtures: any[]): boolean {
  const ev = events.find((e) => Number(e?.id) === gw);
  if (!ev || !Boolean(ev.finished)) return false;
  if (ev.data_checked !== undefined && !Boolean(ev.data_checked)) return false;
  const gwFixtures = fixtures.filter((f) => Number(f?.event) === gw);
  if (gwFixtures.length === 0) return false;
  return gwFixtures.every((f) => Boolean(f.finished));
}

/**
 * Fetches `/event/{gw}/live/` using memory + disk caching for permanently finalized gameweeks.
 * On explicit refresh (`forceRefresh = true`), `latestGW` always re-fetches to pick up any late Opta edits,
 * while strictly finalized earlier GWs serve instantaneously from cache.
 */
export async function fetchGwLiveCached(params: {
  gw: number;
  seasonKey: string;
  isFinalized: boolean;
  forceRefresh: boolean;
  isLatestGw: boolean;
  fetcher?: (gw: number, noStore: boolean) => Promise<any>;
  cacheDir?: string;
}): Promise<{ gw: number; data: any; source: 'memory' | 'disk' | 'network' }> {
  const {
    gw,
    seasonKey,
    isFinalized,
    forceRefresh,
    isLatestGw,
    fetcher,
    cacheDir = LIVE_GW_CACHE_DIR,
  } = params;

  const cacheKey = `${seasonKey}-gw${gw}`;
  const canUseCache = isFinalized && !(forceRefresh && isLatestGw);
  const filePath = path.join(cacheDir, `${cacheKey}.json`);

  if (canUseCache) {
    const mem = finalizedGwLiveCache.get(cacheKey);
    if (mem && Array.isArray(mem.elements)) {
      return { gw, data: mem, source: 'memory' };
    }
    try {
      if (fs.existsSync(filePath)) {
        const parsed = JSON.parse(fs.readFileSync(filePath, 'utf8'));
        if (parsed && Array.isArray(parsed.elements)) {
          finalizedGwLiveCache.set(cacheKey, parsed);
          return { gw, data: parsed, source: 'disk' };
        }
      }
    } catch {
      // Ignore corrupt cache file and fall through to network fetch
    }
  }

  const runFetch = fetcher ?? ((g: number, ns: boolean) => fetchFplJson<any>(`/event/${g}/live/`, ns));
  const data = await runFetch(gw, forceRefresh);

  if (isFinalized && data && Array.isArray(data.elements)) {
    finalizedGwLiveCache.set(cacheKey, data);
    try {
      fs.mkdirSync(cacheDir, { recursive: true });
      fs.writeFileSync(filePath, JSON.stringify(data), 'utf8');
    } catch {
      // Non-fatal disk cache write failure
    }
  }

  return { gw, data, source: 'network' };
}

async function fetchFplJson<T = any>(path: string, noStore = false): Promise<T> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 14_000);
  try {
    const res = await fetch(`${FPL_BASE}${path}`, {
      headers: noStore
        ? { ...UA_HEADER, 'Cache-Control': 'no-cache, no-store', Pragma: 'no-cache' }
        : UA_HEADER,
      cache: noStore ? 'no-store' : 'default',
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(`FPL API returned ${res.status} for ${path}`);
    }
    return (await res.json()) as T;
  } finally {
    clearTimeout(timeout);
  }
}

export interface GameweekProgress {
  completedGW: number;
  latestGW: number;
  nextGW: number;
  isLiveGWInProgress: boolean;
  liveGWNumber: number;
  liveFixturesFinished: number;
  liveFixturesInPlay: number;
  liveFixturesUpcoming: number;
  liveFixturesTotal: number;
  activeEventName: string;
  nextGWDeadline: string | null;
  postponedFixturesCount: number;
}

export function deriveGameweekProgress(events: any[], fixtures: any[]): GameweekProgress {
  const finishedEvents = events.filter((e) => Boolean(e.finished));
  const rawCompletedGW = finishedEvents.length > 0 ? Math.max(...finishedEvents.map((e) => Number(e.id))) : 0;
  const currentEv = events.find((e) => Boolean(e.is_current)) ?? null;
  const nextEv = events.find((e) => Boolean(e.is_next)) ?? null;
  const latestGW = currentEv ? Number(currentEv.id) : rawCompletedGW;

  const currentFixtures = currentEv
    ? fixtures.filter((f) => Number(f.event) === Number(currentEv.id))
    : [];
  // FPL sets finished_provisional=true at full-time and only flips finished=true after bonus/lockdown
  const currentFinished = currentFixtures.filter(
    (f) => Boolean(f.finished) || Boolean(f.finished_provisional),
  ).length;
  const currentInPlay = currentFixtures.filter(
    (f) => Boolean(f.started) && !Boolean(f.finished) && !Boolean(f.finished_provisional),
  ).length;
  const currentTotal = currentFixtures.length;
  const currentUpcoming = Math.max(0, currentTotal - currentFinished - currentInPlay);

  // If every scheduled fixture in the current GW has been played (e.g. 10/10 FT), finalize the GW immediately
  const allCurrentFixturesPlayed = Boolean(
    currentEv &&
      currentTotal > 0 &&
      currentFinished === currentTotal &&
      currentInPlay === 0 &&
      currentUpcoming === 0,
  );

  const isLiveGWInProgress = Boolean(currentEv && !currentEv.finished && !allCurrentFixturesPlayed);
  const completedGW =
    currentEv && (Boolean(currentEv.finished) || allCurrentFixturesPlayed)
      ? Math.max(rawCompletedGW, Number(currentEv.id))
      : rawCompletedGW;
  const nextGW = nextEv ? Number(nextEv.id) : Math.min(38, completedGW + 1);
  const activeEventName = currentEv?.name ?? (nextEv ? nextEv.name : `Gameweek ${latestGW}`);
  const nextGWDeadline = nextEv?.deadline_time ?? null;

  const liveGWNumber = isLiveGWInProgress ? latestGW : completedGW;
  const liveFixtures =
    currentEv && liveGWNumber === Number(currentEv.id)
      ? currentFixtures
      : fixtures.filter((f) => Number(f.event) === liveGWNumber);
  const liveFixturesFinished = liveFixtures.filter(
    (f) => Boolean(f.finished) || Boolean(f.finished_provisional),
  ).length;
  const liveFixturesInPlay = liveFixtures.filter(
    (f) => Boolean(f.started) && !Boolean(f.finished) && !Boolean(f.finished_provisional),
  ).length;
  const liveFixturesTotal = liveFixtures.length;
  const liveFixturesUpcoming = Math.max(0, liveFixturesTotal - liveFixturesFinished - liveFixturesInPlay);
  const postponedFixturesCount = fixtures.filter((f) => f.event === null).length;

  return {
    completedGW,
    latestGW,
    nextGW,
    isLiveGWInProgress,
    liveGWNumber,
    liveFixturesFinished,
    liveFixturesInPlay,
    liveFixturesUpcoming,
    liveFixturesTotal,
    activeEventName,
    nextGWDeadline,
    postponedFixturesCount,
  };
}

/**
 * Parses a live FPL `/event/{gw}/live/` element entry into per-fixture HistoricalPlayerMatch records.
 * Uses exact per-fixture `explain[].stats` counts for Double Gameweeks (instead of blindly dividing
 * GW totals by fixture count), allocates `starts` strictly to fixtures with minutes > 0, and splits
 * non-explain continuous metrics (xG/xA/xGC/ICT) proportionally by minutes played.
 */
export interface MatchFixtureTeamOverride {
  teamId: number;
  opponentId: number;
  wasHome: boolean;
}

function resolveMatchSide(
  fx: any,
  metaTeamId: number,
  override?: MatchFixtureTeamOverride,
): { teamId: number; opponentId: number; wasHome: boolean } | null {
  const homeId = Number(fx.team_h);
  const awayId = Number(fx.team_a);
  if (override && (override.teamId === homeId || override.teamId === awayId)) {
    return override;
  }
  if (homeId === metaTeamId) return { teamId: homeId, opponentId: awayId, wasHome: true };
  if (awayId === metaTeamId) return { teamId: awayId, opponentId: homeId, wasHome: false };
  // Transferred player played this fixture for a former club and no override was supplied: skip instead of misattributing opponent/venue
  return null;
}

/**
 * Parses a live FPL `/event/{gw}/live/` element entry into per-fixture HistoricalPlayerMatch records.
 * Resolves true match-time club/opponent/venue (supporting mid-season transfers via element-summary overrides),
 * uses exact per-fixture `explain[].stats` counts for Double Gameweeks while proportionally splitting any
 * stat identifier omitted from ALL explain arrays (e.g. `bps`, non-threshold `defensive_contribution`),
 * and splits non-explain continuous metrics (xG/xA/xGC/ICT) proportionally by minutes played.
 */
export function parseLiveElementFixtureMatches(
  entry: any,
  meta: { teamId: number; position: ReturnType<typeof elementTypeToPosition> },
  gw: number,
  fixtureById: Map<number, any>,
  matchTeamOverrideByFixture?: Map<number, MatchFixtureTeamOverride>,
): HistoricalPlayerMatch[] {
  const playerId = Number(entry?.id);
  const st = entry?.stats ?? {};
  const explainArr: any[] = Array.isArray(entry?.explain) ? entry.explain : [];
  if (explainArr.length === 0) return [];

  const validExplain: Array<{ exp: any; fx: any }> = [];
  for (const exp of explainArr) {
    const fx = fixtureById.get(Number(exp?.fixture));
    if (!fx) continue;
    // Phase 0.2.1: Admit ONLY finished or finished_provisional fixtures into historical match data.
    // Started/in-play fixtures (partial minutes) contaminate rolling minutes models and collapse nailed starters' pStart mid-match.
    if (!fx.finished && !fx.finished_provisional) continue;
    validExplain.push({ exp, fx });
  }
  if (validExplain.length === 0) return [];

  const out: HistoricalPlayerMatch[] = [];
  if (validExplain.length === 1) {
    const { fx } = validExplain[0];
    const side = resolveMatchSide(fx, meta.teamId, matchTeamOverrideByFixture?.get(Number(fx.id)));
    if (!side) return [];
    out.push({
      playerId,
      teamId: side.teamId,
      opponentId: side.opponentId,
      position: meta.position,
      event: gw,
      wasHome: side.wasHome,
      minutes: Number(st.minutes ?? 0),
      starts: Number(st.starts ?? 0) > 0 ? 1 : 0,
      totalPoints: Number(st.total_points ?? 0),
      goalsScored: Number(st.goals_scored ?? 0),
      assists: Number(st.assists ?? 0),
      cleanSheets: Number(st.clean_sheets ?? 0) > 0 ? 1 : 0,
      goalsConceded: Number(st.goals_conceded ?? 0),
      saves: Number(st.saves ?? 0),
      yellowCards: Number(st.yellow_cards ?? 0),
      redCards: Number(st.red_cards ?? 0),
      bonus: Number(st.bonus ?? 0),
      bps: Number(st.bps ?? 0),
      creativity: Number(st.creativity ?? 0),
      threat: Number(st.threat ?? 0),
      influence: Number(st.influence ?? 0),
      defCon: Number(st.defensive_contribution ?? 0),
      xG: Number(st.expected_goals ?? 0),
      xA: Number(st.expected_assists ?? 0),
      xGC: Number(st.expected_goals_conceded ?? 0),
      ownGoals: Number(st.own_goals ?? 0),
      penaltiesSaved: Number(st.penalties_saved ?? 0),
      penaltiesMissed: Number(st.penalties_missed ?? 0),
      kickoffTime: fx.kickoff_time ?? null,
    });
    return out;
  }

  // Multi-fixture DGW handling using exact per-fixture explain[].stats
  const hasPerFxStats = validExplain.some((e) => Array.isArray(e.exp?.stats) && e.exp.stats.length > 0);
  const presentStatKeys = new Set<string>();
  const parsedFx = validExplain.map(({ fx, exp }) => {
    const statMap = new Map<string, { value: number; points: number }>();
    let expPts = 0;
    if (Array.isArray(exp?.stats)) {
      for (const s of exp.stats) {
        const id = String(s?.identifier ?? '');
        if (!id) continue;
        presentStatKeys.add(id);
        const val = Number(s?.value ?? 0);
        const pts = Number(s?.points ?? 0);
        const prev = statMap.get(id);
        statMap.set(id, prev ? { value: prev.value + val, points: prev.points + pts } : { value: val, points: pts });
        expPts += pts;
      }
    }
    const fxMinutes = hasPerFxStats
      ? Math.round(statMap.get('minutes')?.value ?? 0)
      : Math.round(Number(st.minutes ?? 0) / validExplain.length);
    return { fx, statMap, expPts, fxMinutes };
  });

  const totalFxMins = parsedFx.reduce((s, p) => s + p.fxMinutes, 0);
  const totalStarts = Math.max(0, Math.round(Number(st.starts ?? 0)));
  const startsAlloc = new Array<number>(parsedFx.length).fill(0);
  if (totalStarts >= parsedFx.length) {
    for (let i = 0; i < parsedFx.length; i++) startsAlloc[i] = parsedFx[i].fxMinutes > 0 ? 1 : 0;
  } else if (totalStarts > 0) {
    const ranked = parsedFx
      .map((p, i) => ({ i, mins: p.fxMinutes }))
      .filter((x) => x.mins > 0)
      .sort((a, b) => b.mins - a.mins);
    for (let k = 0; k < Math.min(totalStarts, ranked.length); k++) startsAlloc[ranked[k].i] = 1;
  }

  for (let i = 0; i < parsedFx.length; i++) {
    const { fx, statMap, expPts, fxMinutes } = parsedFx[i];
    const side = resolveMatchSide(fx, meta.teamId, matchTeamOverrideByFixture?.get(Number(fx.id)));
    if (!side) continue;
    const minShare = totalFxMins > 0 ? fxMinutes / totalFxMins : 1 / parsedFx.length;
    // If explain[].stats omits a key across ALL fixtures (live API omits `bps` and non-threshold `defensive_contribution`),
    // split the GW total proportionally by minutes instead of silently zeroing it out.
    const getStat = (key: string, fallbackGW: number) => {
      if (!hasPerFxStats) return fallbackGW * minShare;
      if (presentStatKeys.has(key)) return statMap.get(key)?.value ?? 0;
      return fallbackGW * minShare;
    };

    out.push({
      playerId,
      teamId: side.teamId,
      opponentId: side.opponentId,
      position: meta.position,
      event: gw,
      wasHome: side.wasHome,
      minutes: fxMinutes,
      starts: startsAlloc[i],
      totalPoints: hasPerFxStats ? expPts : Number(st.total_points ?? 0) * minShare,
      goalsScored: getStat('goals_scored', Number(st.goals_scored ?? 0)),
      assists: getStat('assists', Number(st.assists ?? 0)),
      cleanSheets: hasPerFxStats
        ? ((statMap.get('clean_sheets')?.value ?? 0) > 0 ? 1 : 0)
        : (fxMinutes >= 60 && Number(st.clean_sheets ?? 0) > 0 ? 1 : 0),
      goalsConceded: getStat('goals_conceded', Number(st.goals_conceded ?? 0)),
      saves: getStat('saves', Number(st.saves ?? 0)),
      yellowCards: getStat('yellow_cards', Number(st.yellow_cards ?? 0)),
      redCards: getStat('red_cards', Number(st.red_cards ?? 0)),
      bonus: getStat('bonus', Number(st.bonus ?? 0)),
      bps: getStat('bps', Number(st.bps ?? 0)),
      creativity: Number(st.creativity ?? 0) * minShare,
      threat: Number(st.threat ?? 0) * minShare,
      influence: Number(st.influence ?? 0) * minShare,
      defCon: getStat('defensive_contribution', Number(st.defensive_contribution ?? 0)),
      xG: Number(st.expected_goals ?? 0) * minShare,
      xA: Number(st.expected_assists ?? 0) * minShare,
      xGC: Number(st.expected_goals_conceded ?? 0) * minShare,
      ownGoals: getStat('own_goals', Number(st.own_goals ?? 0)),
      penaltiesSaved: getStat('penalties_saved', Number(st.penalties_saved ?? 0)),
      penaltiesMissed: getStat('penalties_missed', Number(st.penalties_missed ?? 0)),
      kickoffTime: fx.kickoff_time ?? null,
    });
  }
  return out;
}

async function getRawBundle(forceRefresh = false): Promise<FplRawBundle> {
  const activeRawTtl = rawBundleCache?.isLiveGWInProgress ? RAW_LIVE_TTL_MS : RAW_TTL_MS;
  if (!forceRefresh && rawBundleCache && Date.now() - rawBundleCache.fetchedAt < activeRawTtl) {
    return rawBundleCache;
  }
  if (!forceRefresh && inFlightRawBundle) {
    return inFlightRawBundle;
  }

  const loadPromise = (async (): Promise<FplRawBundle> => {
    const [bootstrap, fixtures] = await Promise.all([
      fetchFplJson<any>('/bootstrap-static/', forceRefresh),
      fetchFplJson<any[]>('/fixtures/', forceRefresh),
    ]);

    const events: any[] = Array.isArray(bootstrap.events) ? bootstrap.events : [];
    const {
      completedGW,
      latestGW,
      nextGW,
      isLiveGWInProgress,
      liveGWNumber,
      liveFixturesFinished,
      liveFixturesInPlay,
      liveFixturesUpcoming,
      liveFixturesTotal,
      activeEventName,
      nextGWDeadline,
      postponedFixturesCount,
    } = deriveGameweekProgress(events, fixtures);

    // Map element metadata and fixture metadata
    const elMeta = new Map<number, { teamId: number; position: ReturnType<typeof elementTypeToPosition> }>();
    for (const el of bootstrap.elements ?? []) {
      elMeta.set(Number(el.id), {
        teamId: Number(el.team),
        position: elementTypeToPosition(Number(el.element_type)),
      });
    }

    const fixtureById = new Map<number, any>();
    for (const f of fixtures) {
      fixtureById.set(Number(f.id), f);
    }

    // Serve permanently finalized GWs from memory/disk cache; fetch uncached/active GWs in bounded batches of 5
    const maxFetchGW = Math.max(1, latestGW);
    const seasonKey = deriveSeasonCacheKey(events);
    const gwResults: Array<{ gw: number; data: any }> = [];
    const uncachedGws: Array<{ gw: number; isFinalized: boolean; isLatestGw: boolean }> = [];

    for (let gw = 1; gw <= maxFetchGW; gw++) {
      const isFinalized = isGwPermanentlyFinalized(gw, events, fixtures);
      const isLatestGw = gw === maxFetchGW;
      const canUseCache = isFinalized && !(forceRefresh && isLatestGw);
      const cacheKey = `${seasonKey}-gw${gw}`;

      if (canUseCache) {
        const mem = finalizedGwLiveCache.get(cacheKey);
        if (mem && Array.isArray(mem.elements)) {
          gwResults.push({ gw, data: mem });
          continue;
        }
        const diskPath = path.join(LIVE_GW_CACHE_DIR, `${cacheKey}.json`);
        try {
          if (fs.existsSync(diskPath)) {
            const parsed = JSON.parse(fs.readFileSync(diskPath, 'utf8'));
            if (parsed && Array.isArray(parsed.elements)) {
              finalizedGwLiveCache.set(cacheKey, parsed);
              gwResults.push({ gw, data: parsed });
              continue;
            }
          }
        } catch {
          // Corrupt cache entry: re-fetch in batch below
        }
      }

      uncachedGws.push({ gw, isFinalized, isLatestGw });
    }

    for (let i = 0; i < uncachedGws.length; i += LIVE_GW_FETCH_BATCH_SIZE) {
      const batch = uncachedGws.slice(i, i + LIVE_GW_FETCH_BATCH_SIZE);
      const settledBatch = await Promise.allSettled(
        batch.map((item) =>
          fetchGwLiveCached({
            gw: item.gw,
            seasonKey,
            isFinalized: item.isFinalized,
            forceRefresh,
            isLatestGw: item.isLatestGw,
          }),
        ),
      );
      for (const settled of settledBatch) {
        if (settled.status === 'fulfilled') {
          gwResults.push({ gw: settled.value.gw, data: settled.value.data });
        }
      }
    }

    gwResults.sort((a, b) => a.gw - b.gw);

    // Identify any mid-season transferred players whose past fixture doesn't involve their current club,
    // and fetch their element-summary once to reconstruct true match-time teamId / opponentId / wasHome.
    const transferredPlayerIds = new Set<number>();
    for (const { data } of gwResults) {
      for (const entry of data?.elements ?? []) {
        const playerId = Number(entry.id);
        const meta = elMeta.get(playerId);
        if (!meta) continue;
        for (const exp of entry?.explain ?? []) {
          const fx = fixtureById.get(Number(exp?.fixture));
          if (!fx) continue;
          if (Number(fx.team_h) !== meta.teamId && Number(fx.team_a) !== meta.teamId) {
            transferredPlayerIds.add(playerId);
          }
        }
      }
    }

    const matchOverridesByPlayer = new Map<number, Map<number, MatchFixtureTeamOverride>>();
    if (transferredPlayerIds.size > 0) {
      const ids = Array.from(transferredPlayerIds);
      for (let i = 0; i < ids.length; i += 6) {
        const settled = await Promise.allSettled(
          ids.slice(i, i + 6).map(async (pid) => ({ pid, summary: await fetchFplJson<any>(`/element-summary/${pid}/`, false) })),
        );
        for (const s of settled) {
          if (s.status !== 'fulfilled') continue;
          const map = new Map<number, MatchFixtureTeamOverride>();
          for (const h of s.value.summary?.history ?? []) {
            const fxId = Number(h?.fixture);
            const oppId = Number(h?.opponent_team);
            const wasHome = Boolean(h?.was_home);
            const fx = fixtureById.get(fxId);
            if (!fx) continue;
            const trueTeamId = wasHome ? Number(fx.team_h) : Number(fx.team_a);
            if (oppId === (wasHome ? Number(fx.team_a) : Number(fx.team_h))) {
              map.set(fxId, { teamId: trueTeamId, opponentId: oppId, wasHome });
            }
          }
          matchOverridesByPlayer.set(s.value.pid, map);
        }
      }
    }

    const allMatches: HistoricalPlayerMatch[] = [];
    for (const { gw, data } of gwResults) {
      const els: any[] = Array.isArray(data?.elements) ? data.elements : [];

      for (const entry of els) {
        const playerId = Number(entry.id);
        const meta = elMeta.get(playerId);
        if (!meta) continue;
        const parsed = parseLiveElementFixtureMatches(entry, meta, gw, fixtureById, matchOverridesByPlayer.get(playerId));
        for (const m of parsed) allMatches.push(m);
      }
    }

    const liveActivePlayerIds = new Set<number>();
    const liveGwData = gwResults.find((r) => r.gw === liveGWNumber)?.data;
    if (Array.isArray(liveGwData?.elements)) {
      for (const entry of liveGwData.elements) {
        if (Number(entry?.stats?.minutes ?? 0) > 0) liveActivePlayerIds.add(Number(entry.id));
      }
    }

    rawBundleCache = {
      fetchedAt: Date.now(),
      bootstrap,
      fixtures,
      allMatches,
      latestGW,
      completedGW,
      nextGW,
      isLiveGWInProgress,
      activeEventName,
      nextGWDeadline,
      liveGWNumber,
      liveFixturesFinished,
      liveFixturesInPlay,
      liveFixturesUpcoming,
      liveFixturesTotal,
      liveActivePlayers: liveActivePlayerIds.size,
      postponedFixturesCount,
    };
    return rawBundleCache;
  })();

  if (!forceRefresh) {
    inFlightRawBundle = loadPromise;
  }
  try {
    return await loadPromise;
  } finally {
    if (inFlightRawBundle === loadPromise) {
      inFlightRawBundle = null;
    }
  }
}

function buildFixtureRecords(rawFixtures: any[]): FixtureRecord[] {
  return rawFixtures.map((f) => ({
    id: Number(f.id),
    event: f.event !== null && f.event !== undefined ? Number(f.event) : null,
    teamH: Number(f.team_h),
    teamA: Number(f.team_a),
    teamHScore: f.team_h_score !== null ? Number(f.team_h_score) : null,
    teamAScore: f.team_a_score !== null ? Number(f.team_a_score) : null,
    teamHDifficulty: Number(f.team_h_difficulty ?? 3),
    teamADifficulty: Number(f.team_a_difficulty ?? 3),
    finished: Boolean(f.finished),
    finishedProvisional: Boolean(f.finished_provisional),
    started: Boolean(f.started),
    minutes: Number(f.minutes ?? 0),
    kickoffTime: f.kickoff_time ?? null,
  }));
}

function getTeamUpcomingFixtures(
  fixtures: FixtureRecord[],
  teamId: number,
  fromGW: number,
  teamShortById: Map<number, string>,
  limit = 6,
): UpcomingFixture[] {
  return fixtures
    .filter(
      (f) =>
        (f.teamH === teamId || f.teamA === teamId) &&
        f.event !== null &&
        f.event >= fromGW &&
        !isFixtureComplete(f),
    )
    .sort((a, b) => (a.event ?? 99) - (b.event ?? 99))
    .slice(0, limit)
    .map((f) => {
      const isHome = f.teamH === teamId;
      const oppId = isHome ? f.teamA : f.teamH;
      return {
        event: f.event ?? 0,
        opponentId: oppId,
        opponentShort: teamShortById.get(oppId) ?? 'TBD',
        isHome,
        fdr: isHome ? f.teamHDifficulty : f.teamADifficulty,
        kickoffTime: f.kickoffTime,
      };
    });
}

export function deriveAvailabilityFactor(el: any): { chance: number; factor: number } {
  const status = String(el?.status ?? 'a');
  const rawChance = el?.chance_of_playing_next_round;
  const hasChance =
    rawChance !== null &&
    rawChance !== undefined &&
    String(rawChance).trim() !== '' &&
    Number.isFinite(Number(rawChance));
  if (status === 'i' || status === 's' || status === 'u' || status === 'n') {
    const chance = hasChance ? clamp(Number(rawChance), 0, 100) : 0;
    return { chance, factor: chance <= 0 ? 0 : chance / 100 };
  }
  if (hasChance) {
    const chance = clamp(Number(rawChance), 0, 100);
    return { chance, factor: chance / 100 };
  }
  if (status === 'd') {
    // Conservative fallback when FPL marks a player doubtful ('d') without a numeric percentage
    return { chance: 50, factor: 0.5 };
  }
  return { chance: 100, factor: 1.0 };
}

/**
 * Exact official FPL selling-price formula (in £0.1m ticks):
 * if current price <= purchase price, sell at current price;
 * if current price > purchase price, keep half the rise floored to the nearest £0.1m.
 */
export function reconstructSellingPrice(nowPrice: number, purchasePrice: number): number {
  return sellingPriceMillions(nowPrice, purchasePrice);
}

/**
 * Derives remaining available chips for the current half-season (GW1-19 vs GW20-38),
 * enforcing the official FPL rule against back-to-back Free Hits (including GW19 -> GW20).
 */
export function deriveAvailableChips(
  chipsUsed: Array<{ name?: string; event?: number }>,
  nextGW: number,
): FplChipName[] {
  const isSecondHalf = nextGW >= 20;
  const usedInCurrentHalf = new Set(
    chipsUsed
      .filter((c) => {
        const ev = Number(c?.event ?? 0);
        if (!Number.isFinite(ev) || ev <= 0) return !isSecondHalf;
        return isSecondHalf ? ev >= 20 : ev <= 19;
      })
      .map((c) => String(c?.name ?? '')),
  );
  const usedFreeHitPrevGW = chipsUsed.some(
    (c) => String(c?.name ?? '') === 'freehit' && Number(c?.event ?? 0) === nextGW - 1,
  );
  const allChips: FplChipName[] = ['wildcard', 'freehit', 'bboost', 'tcaptain'];
  return allChips.filter((c) => !usedInCurrentHalf.has(c) && !(c === 'freehit' && usedFreeHitPrevGW));
}

/**
 * Opt-in immutable pre-deadline snapshot writer for future live GWs.
 * Never overwrites an existing snapshot for the same GW.
 */
export function savePreDeadlineSnapshot(
  bootstrap: any,
  fixtures: any[],
  targetGW: number,
  snapshotDir = path.resolve(process.cwd(), '.cache', 'snapshots'),
): string | null {
  try {
    fs.mkdirSync(snapshotDir, { recursive: true });
    const filePath = path.join(snapshotDir, `gw${targetGW}-predeadline.json`);
    if (fs.existsSync(filePath)) return filePath;
    fs.writeFileSync(
      filePath,
      JSON.stringify({ capturedAt: new Date().toISOString(), targetGW, bootstrap, fixtures }),
      'utf8',
    );
    return filePath;
  } catch {
    return null;
  }
}

function formatSetPieceRoles(el: any): { roles: string[]; primary: string | null } {
  const roles: string[] = [];
  if (el.penalties_order === 1) roles.push('Pens #1');
  else if (el.penalties_order === 2) roles.push('Pens #2');
  if (el.corners_and_indirect_freekicks_order === 1) roles.push('Corners #1');
  if (el.direct_freekicks_order === 1) roles.push('DFK #1');
  return { roles, primary: roles[0] ?? null };
}

export async function getDashboardPayload(
  window: TimeWindow = 'season_ewma',
  retrain = false,
  options?: { oddsWeightOverride?: number },
): Promise<DashboardPayload> {
  const cacheKey = dashboardCacheKey(window, options?.oddsWeightOverride);
  if (retrain) {
    dashboardCache.clear();
    walkForwardCache.clear();
    playerDetailCache.clear();
  } else {
    const cached = dashboardCache.get(cacheKey);
    if (cached && Date.now() < cached.expiresAt) {
      return cached.payload;
    }
  }

  const [bundle, archive, liveOddsBundle] = await Promise.all([
    getRawBundle(retrain),
    getMultiSeasonPriors(false),
    fetchLiveEplMarketOdds(retrain),
  ]);
  const { bootstrap, allMatches } = bundle;
  const fixtureRecords = buildFixtureRecords(bundle.fixtures);
  const teamsRaw: any[] = Array.isArray(bootstrap.teams) ? bootstrap.teams : [];
  const elementsRaw: any[] = Array.isArray(bootstrap.elements) ? bootstrap.elements : [];

  const teamShortById = new Map<number, string>();
  const teamNameById = new Map<number, string>();
  const priorSeasonTeamStrengthsByTeamId = new Map<number, TeamStrengths>();
  const teamIds: number[] = [];
  for (const t of teamsRaw) {
    const id = Number(t.id);
    const code = Number(t.code ?? 0);
    teamIds.push(id);
    teamShortById.set(id, String(t.short_name));
    teamNameById.set(id, String(t.name));
    if (code > 0 && archive.priorSeasonTeamStrengthsByCode?.has(code)) {
      priorSeasonTeamStrengthsByTeamId.set(id, archive.priorSeasonTeamStrengthsByCode.get(code)!);
    }
  }

  const playerNames = new Map<number, string>();
  const multiSeasonPriorsByPlayerId = new Map<number, MultiSeasonPlayerPrior>();
  const matchMethodByPlayerId = new Map<number, 'code' | 'name' | 'none'>();
  let codeMatchedPlayers = 0;
  let nameFallbackPlayers = 0;
  let unmatchedPlayers = 0;
  for (const el of elementsRaw) {
    const id = Number(el.id);
    const code = Number(el.code ?? 0);
    playerNames.set(id, String(el.web_name));
    const codeMatch = code > 0 ? archive.priorsByCode.get(code) : undefined;
    if (codeMatch) {
      multiSeasonPriorsByPlayerId.set(id, codeMatch);
      matchMethodByPlayerId.set(id, 'code');
      codeMatchedPlayers++;
    } else {
      const normFull = normalizePlayerName(`${el.first_name ?? ''} ${el.second_name ?? ''}`);
      const nameMatch = archive.priorsByName.get(normFull);
      if (nameMatch) {
        multiSeasonPriorsByPlayerId.set(id, nameMatch);
        matchMethodByPlayerId.set(id, 'name');
        nameFallbackPlayers++;
      } else {
        matchMethodByPlayerId.set(id, 'none');
        unmatchedPlayers++;
      }
    }
  }

  // Gate walk-forward training/calibration on officially finished GWs (post Opta BPS/DefCon lock) when available
  const officialEvents = (bootstrap.events ?? []).filter((e: any) => Boolean(e.finished)).map((e: any) => Number(e.id));
  const officialCompletedGW = officialEvents.length > 0 ? Math.max(...officialEvents) : bundle.completedGW;
  const evalLatestGW = bundle.isLiveGWInProgress
    ? Math.min(bundle.completedGW, officialCompletedGW)
    : Math.max(officialCompletedGW, bundle.completedGW);
  const liveAuditGW =
    bundle.isLiveGWInProgress && bundle.liveGWNumber > evalLatestGW ? bundle.liveGWNumber : null;
  const seasonCacheKey = deriveSeasonCacheKey(bootstrap.events ?? []);
  const wfCacheKey = `${seasonCacheKey}:${Math.max(4, evalLatestGW)}:${liveAuditGW ?? 'none'}:${window}`;
  let wf = retrain ? undefined : walkForwardCache.get(wfCacheKey);
  if (!wf) {
    wf = runWalkForwardBacktest({
      allMatches,
      fixtures: fixtureRecords,
      playerNames,
      teamIds,
      latestGW: Math.max(4, evalLatestGW),
      isLiveGWInProgress: bundle.isLiveGWInProgress,
      liveAuditGW,
      window,
      multiSeasonPriorsByPlayerId,
      defConDispersions: archive.defConDispersions,
      priorSeasonTeamStrengths: priorSeasonTeamStrengthsByTeamId,
    });
    walkForwardCache.set(wfCacheKey, wf);
  }

  // Compute current pre-nextGW team strengths with prior-season carryover & 65% xG/xGC blend (official-finality gated)
  const liveStrengths = computeTeamStrengthsPreDeadline(
    fixtureRecords,
    bundle.nextGW,
    teamIds,
    wf.models.MID.decay,
    priorSeasonTeamStrengthsByTeamId,
    allMatches,
    0.65,
    fixtureRecords.some((f) => isFixtureOfficial(f)),
  );

  // Build real Premier League team standings from actual finished fixtures + player xG/xGC totals
  const teamXGMap = new Map<number, number>();
  const teamXGCMap = new Map<number, number>();
  for (const m of allMatches) {
    teamXGMap.set(m.teamId, (teamXGMap.get(m.teamId) ?? 0) + m.xG);
  }
  // Use max player xGC per fixture per team (DGW-safe key) to approximate team xGC accurately
  const matchTeamXGC = new Map<string, number>();
  for (const m of allMatches) {
    const key = `${m.event}-${m.teamId}-${m.opponentId}-${m.wasHome ? 1 : 0}`;
    const cur = matchTeamXGC.get(key) ?? 0;
    if (m.xGC > cur) matchTeamXGC.set(key, m.xGC);
  }
  for (const [k, v] of matchTeamXGC.entries()) {
    const tId = Number(k.split('-')[1]);
    teamXGCMap.set(tId, (teamXGCMap.get(tId) ?? 0) + v);
  }

  const teamStatsMap = new Map<
    number,
    { p: number; w: number; d: number; l: number; gf: number; ga: number; cs: number; pts: number }
  >();
  for (const id of teamIds) {
    teamStatsMap.set(id, { p: 0, w: 0, d: 0, l: 0, gf: 0, ga: 0, cs: 0, pts: 0 });
  }
  for (const fx of fixtureRecords) {
    if (!isFixtureComplete(fx) || fx.teamHScore === null || fx.teamAScore === null) continue;
    const h = teamStatsMap.get(fx.teamH);
    const a = teamStatsMap.get(fx.teamA);
    if (!h || !a) continue;
    h.p++;
    a.p++;
    h.gf += fx.teamHScore;
    h.ga += fx.teamAScore;
    a.gf += fx.teamAScore;
    a.ga += fx.teamHScore;
    if (fx.teamAScore === 0) h.cs++;
    if (fx.teamHScore === 0) a.cs++;
    if (fx.teamHScore > fx.teamAScore) {
      h.w++;
      h.pts += 3;
      a.l++;
    } else if (fx.teamHScore < fx.teamAScore) {
      a.w++;
      a.pts += 3;
      h.l++;
    } else {
      h.d++;
      a.d++;
      h.pts += 1;
      a.pts += 1;
    }
  }

  const teams: TeamStanding[] = teamsRaw
    .map((t) => {
      const id = Number(t.id);
      const st = teamStatsMap.get(id) ?? { p: 0, w: 0, d: 0, l: 0, gf: 0, ga: 0, cs: 0, pts: 0 };
      const str = liveStrengths.get(id) ?? {
        attackHome: 1,
        attackAway: 1,
        defenceHome: 1,
        defenceAway: 1,
        leagueAvgGoals: 1.38,
      };
      const upcoming = getTeamUpcomingFixtures(fixtureRecords, id, bundle.nextGW, teamShortById, 5);
      const restStats = computeTeamRestStats(
        fixtureRecords,
        id,
        upcoming[0]?.kickoffTime ?? bundle.nextGWDeadline,
        bundle.nextGW,
      );

      // Recent completed PL matches (including provisional full-time results during live GW)
      const recentMatches: RecentMatchSummary[] = fixtureRecords
        .filter((f) => isFixtureComplete(f) && (f.teamH === id || f.teamA === id) && f.kickoffTime)
        .sort((a, b) => new Date(b.kickoffTime!).getTime() - new Date(a.kickoffTime!).getTime())
        .slice(0, 4)
        .map((f) => {
          const isHome = f.teamH === id;
          const oppId = isHome ? f.teamA : f.teamH;
          const ownScore = isHome ? f.teamHScore ?? 0 : f.teamAScore ?? 0;
          const oppScore = isHome ? f.teamAScore ?? 0 : f.teamHScore ?? 0;
          const dateStr = new Date(f.kickoffTime!).toLocaleDateString('en-GB', {
            day: 'numeric',
            month: 'short',
          });
          return {
            competition: 'PL',
            opponentShort: teamShortById.get(oppId) ?? 'OPP',
            isHome,
            date: dateStr,
            isCup: false,
            result: `${ownScore}-${oppScore}`,
          };
        });

      return {
        id,
        name: String(t.name),
        shortName: String(t.short_name),
        position: 0,
        played: st.p,
        wins: st.w,
        draws: st.d,
        losses: st.l,
        gf: st.gf,
        ga: st.ga,
        cs: st.cs,
        points: st.pts,
        xG: round1(teamXGMap.get(id) ?? 0),
        xGC: round1(teamXGCMap.get(id) ?? 0),
        attackMult: round2((str.attackHome + str.attackAway) / 2),
        defenceMult: round2(2 - (str.defenceHome + str.defenceAway) / 2), // >1 means stronger defense
        teamFitnessScore: restStats.fitnessScore,
        restDaysNext: restStats.restDays,
        matchesLast7Days: restStats.matchesLast7Days,
        matchesLast14Days: restStats.matchesLast14Days,
        recentAllCompMatches: recentMatches,
        nextFixtures: upcoming.slice(0, 3),
      };
    })
    .sort((a, b) => b.points - a.points || b.gf - b.ga - (a.gf - a.ga) || b.gf - a.gf);

  teams.forEach((t, idx) => {
    t.position = idx + 1;
  });

  const teamFitnessById = new Map<number, number>(teams.map((t) => [t.id, t.teamFitnessScore]));

  // Index player history for fast feature generation
  const matchesByPlayer = new Map<number, HistoricalPlayerMatch[]>();
  for (const m of allMatches) {
    const arr = matchesByPlayer.get(m.playerId);
    if (arr) arr.push(m);
    else matchesByPlayer.set(m.playerId, [m]);
  }

  // Stage 1: Compute per-fixture inputs and exact discrete analytic scenario-mixture PMFs (replaces live 10k MC)
  const nextGwFixtureRecords = fixtureRecords.filter(
    (f) => f.event === bundle.nextGW && !isFixtureComplete(f),
  );
  const perPlayerUpcomingMap = new Map<number, UpcomingFixture[]>();
  const perPlayerBaseFv = new Map<number, ReturnType<typeof extractPlayerFixtureFeatures>>();
  const perPlayerAnalytical = new Map<number, {
    nextGwXPts: number;
    fiveGwXPts: number;
    horizonGwXPts: number[];
    horizonPPlay: number[];
    combinedPPlay: number;
    combinedPStart: number;
    combinedP60Plus: number;
    breakdown: PlayerPrediction['breakdown'];
    avail: { chance: number; factor: number };
    setPieces: { roles: string[]; primary: string | null };
    matchMethod: 'code' | 'name' | 'none';
    msPrior: MultiSeasonPlayerPrior | null;
    prior: HistoricalPlayerMatch[];
  }>();
  const fixtureIdByMatchKey = new Map<string, number>();
  for (const fx of nextGwFixtureRecords) {
    fixtureIdByMatchKey.set(`${fx.event}-${fx.teamH}-${fx.teamA}`, fx.id);
  }

  // Match optional live pre-deadline bookmaker odds to next-GW FPL fixtures (h = 1 ONLY)
  const fplTeamRefs = teamsRaw.map((t) => ({
    id: Number(t.id),
    name: String(t.name ?? ''),
    shortName: String(t.short_name ?? ''),
  }));
  const matchedOdds = liveOddsBundle
    ? matchOddsFixtureToFpl(liveOddsBundle.fixtures, fplTeamRefs, nextGwFixtureRecords)
    : null;
  if (matchedOdds && matchedOdds.unmatchedTeams.length > 0) {
    console.warn(`[ClarityFPL Odds] Unmatched team names: ${matchedOdds.unmatchedTeams.join(', ')}`);
  }
  const matchedOddsCount = matchedOdds?.byFixtureId.size ?? 0;
  const oddsWeight = resolveConfiguredOddsBlendWeight(matchedOddsCount > 0, options?.oddsWeightOverride);
  const allOddsBooks = new Set<string>();
  const oddsFixturesSummary: NonNullable<DashboardPayload['oddsFixtures']> = [];
  if (matchedOdds && matchedOddsCount > 0) {
    for (const fx of nextGwFixtureRecords) {
      const mkt = matchedOdds.byFixtureId.get(fx.id) ?? matchedOdds.byFixtureKey.get(`${fx.teamH}-${fx.teamA}`);
      if (!mkt) continue;
      for (const bk of mkt.bookmakers) allOddsBooks.add(bk);
      const hStr = liveStrengths.get(fx.teamH) ?? { attackHome: 1, attackAway: 1, defenceHome: 1, defenceAway: 1, leagueAvgGoals: 1.38 };
      const aStr = liveStrengths.get(fx.teamA) ?? { attackHome: 1, attackAway: 1, defenceHome: 1, defenceAway: 1, leagueAvgGoals: 1.38 };
      const dcL = computeFixtureGoalLambdas(hStr, aStr);
      const blL = blendTeamGoalLambdas(dcL, mkt.lambdas, oddsWeight);
      oddsFixturesSummary.push({
        fixtureId: fx.id,
        homeTeamId: fx.teamH,
        awayTeamId: fx.teamA,
        homeShort: teamShortById.get(fx.teamH) ?? String(fx.teamH),
        awayShort: teamShortById.get(fx.teamA) ?? String(fx.teamA),
        modelLambdaHome: round2(dcL.lambdaHome),
        modelLambdaAway: round2(dcL.lambdaAway),
        marketLambdaHome: round2(mkt.lambdas.lambdaHome),
        marketLambdaAway: round2(mkt.lambdas.lambdaAway),
        blendedLambdaHome: round2(blL.lambdaHome),
        blendedLambdaAway: round2(blL.lambdaAway),
        bookmakerCount: mkt.bookmakerCount,
      });
    }
  }

  const teamRestCache = new Map<string, ReturnType<typeof computeTeamRestStats>>();
  const teammatesAheadMap = computeTeammatesAheadPosMap(allMatches, bundle.nextGW);

  interface PendingPlayerNext {
    el: any;
    id: number;
    teamId: number;
    position: ReturnType<typeof elementTypeToPosition>;
    avail: { chance: number; factor: number };
    setPieces: { roles: string[]; primary: string | null };
    prior: HistoricalPlayerMatch[];
    upcomingAll: UpcomingFixture[];
    isBlankNext: boolean;
    msPrior: MultiSeasonPlayerPrior | null;
    matchMethod: 'code' | 'name' | 'none';
    nextFxEntries: Array<{ fx: UpcomingFixture; fxId: number | undefined; fv: FeatureVector }>;
    baseFv: FeatureVector;
  }

  // Pass A: Build raw feature vectors for every player's nextGW fixture(s) and group by (fixtureId, teamId)
  const pendingPlayers: PendingPlayerNext[] = [];
  const clubFxNormGroups = new Map<string, Array<{ position: ReturnType<typeof elementTypeToPosition>; fv: FeatureVector }>>();

  for (const el of elementsRaw) {
    const id = Number(el.id);
    const teamId = Number(el.team);
    const position = elementTypeToPosition(Number(el.element_type));
    const avail = deriveAvailabilityFactor(el);
    const setPieces = formatSetPieceRoles(el);
    const prior = matchesByPlayer.get(id) ?? [];

    const upcomingAll = getTeamUpcomingFixtures(fixtureRecords, teamId, bundle.nextGW, teamShortById, 10);
    perPlayerUpcomingMap.set(id, upcomingAll);
    const nextGwFixtures = upcomingAll.filter((f) => f.event === bundle.nextGW);
    const isBlankNext = nextGwFixtures.length === 0;
    const msPrior = multiSeasonPriorsByPlayerId.get(id) ?? null;
    const matchMethod = matchMethodByPlayerId.get(id) ?? 'none';

    const nextFxEntries: Array<{ fx: UpcomingFixture; fxId: number | undefined; fv: FeatureVector }> = [];
    let baseFv: FeatureVector;

    if (!isBlankNext) {
      for (const fx of nextGwFixtures) {
        const homeId = fx.isHome ? teamId : fx.opponentId;
        const awayId = fx.isHome ? fx.opponentId : teamId;
        const fxId = fixtureIdByMatchKey.get(`${fx.event}-${homeId}-${awayId}`);
        const matchedOdd =
          (fxId !== undefined ? matchedOdds?.byFixtureId.get(fxId) : undefined) ??
          matchedOdds?.byFixtureKey.get(`${homeId}-${awayId}`) ??
          null;
        const fv = extractPlayerFixtureFeatures({
          playerId: id, teamId, position, opponentId: fx.opponentId, wasHome: fx.isHome,
          cutoffEvent: bundle.nextGW, targetKickoffTime: fx.kickoffTime, priorMatches: prior,
          teamStrengths: liveStrengths, fixtures: fixtureRecords, window, liveAvailabilityFactor: avail.factor,
          multiSeasonPrior: msPrior, defConDispersions: archive.defConDispersions,
          physicsScales: wf.physicsScales, minutesModel: wf.minutesModel, teamRestCache,
          horizon: 1, teammatesAheadPosMins: teammatesAheadMap.get(id) ?? 0, bpsRuleEra: '2026_27',
          penaltiesOrder: el.penalties_order ?? null,
          marketFixtureLambdas: matchedOdd?.lambdas ?? null,
          marketBlendWeight: matchedOdd ? oddsWeight : 0,
        });
        nextFxEntries.push({ fx, fxId, fv });

        const hasRecentMinutes = prior.some((h) => h.event >= bundle.nextGW - 4 && h.minutes > 0);
        const isReturning = !hasRecentMinutes && position !== 'GKP' && isReturningRegularPlayer(prior, bundle.nextGW);
        if (hasRecentMinutes || isReturning) {
          const normKey = `${fxId ?? `${fx.event}:${fx.opponentId}:${fx.isHome ? 1 : 0}`}:${teamId}`;
          const grp = clubFxNormGroups.get(normKey);
          if (grp) grp.push({ position, fv });
          else clubFxNormGroups.set(normKey, [{ position, fv }]);
        }
      }
      baseFv = nextFxEntries[0].fv;
    } else {
      const fallbackFixture = upcomingAll[0] ?? null;
      baseFv = fallbackFixture
        ? extractPlayerFixtureFeatures({
            playerId: id, teamId, position, opponentId: fallbackFixture.opponentId, wasHome: fallbackFixture.isHome,
            cutoffEvent: bundle.nextGW, targetKickoffTime: fallbackFixture.kickoffTime, priorMatches: prior,
            teamStrengths: liveStrengths, fixtures: fixtureRecords, window, liveAvailabilityFactor: avail.factor,
            multiSeasonPrior: msPrior, defConDispersions: archive.defConDispersions,
            physicsScales: wf.physicsScales, minutesModel: wf.minutesModel, teamRestCache,
          })
        : extractPlayerFixtureFeatures({
            playerId: id, teamId, position, opponentId: teamId, wasHome: true,
            cutoffEvent: bundle.nextGW, targetKickoffTime: null, priorMatches: prior,
            teamStrengths: liveStrengths, fixtures: fixtureRecords, window, liveAvailabilityFactor: 0,
            multiSeasonPrior: msPrior, defConDispersions: archive.defConDispersions,
            physicsScales: wf.physicsScales, minutesModel: wf.minutesModel, teamRestCache,
          });
    }

    pendingPlayers.push({
      el, id, teamId, position, avail, setPieces, prior, upcomingAll, isBlankNext, msPrior, matchMethod, nextFxEntries, baseFv,
    });
  }

  // Phase 2.4 & Task 2/3: Load Rule-3-validated HistGBDT models & build availability-aware feature store
  const gbdtMinutesModel = loadGbdtMinutesModel();
  const gbdtHorizonMinutesModel = loadGbdtHorizonMinutesModel();
  const gbdtResidualsModel = loadGbdtResidualsModel();
  const liveFsIdx =
    gbdtMinutesModel || gbdtHorizonMinutesModel || gbdtResidualsModel
      ? buildFeatureStoreIndex(allMatches, fixtureRecords)
      : null;
  const totalPlayersLive = Number(bootstrap?.total_players ?? 0);

  const runLiveGbdtMinutesBlend = () => {
    if (!gbdtMinutesModel || !liveFsIdx) return;
    const minFeatNames = gbdtMinutesModel.started?.model.featureNames;
    for (const item of pendingPlayers) {
      const hasRecent = item.prior.some((h) => h.event >= bundle.nextGW - 4 && h.minutes > 0);
      const isReturning = !hasRecent && item.position !== 'GKP' && isReturningRegularPlayer(item.prior, bundle.nextGW);
      if ((!hasRecent && !isReturning) || item.avail.factor <= 0) continue;
      for (const { fx, fv } of item.nextFxEntries) {
        const lag = extractLagFeatures(liveFsIdx, {
          playerId: item.id,
          teamId: item.teamId,
          opponentId: fx.opponentId,
          wasHome: fx.isHome,
          cutoffEvent: bundle.nextGW,
          targetKickoffTime: fx.kickoffTime,
          fallbackValue: round1(Number(item.el.now_cost ?? 40) / 10),
        });
        const liveAv = extractAvailabilityFeatureMap(
          {
            status: String(item.el.status ?? 'a'),
            chance:
              item.el.chance_of_playing_next_round !== null && item.el.chance_of_playing_next_round !== undefined && item.el.chance_of_playing_next_round !== ''
                ? Number(item.el.chance_of_playing_next_round)
                : item.el.chance_of_playing_this_round !== null && item.el.chance_of_playing_this_round !== undefined && item.el.chance_of_playing_this_round !== ''
                  ? Number(item.el.chance_of_playing_this_round)
                  : null,
            news: String(item.el.news ?? ''),
            sel: Number(item.el.selected_by_percent ?? 0),
            trIn: Number(item.el.transfers_in_event ?? 0),
            trOut: Number(item.el.transfers_out_event ?? 0),
            penOrder: item.el.penalties_order !== null && item.el.penalties_order !== undefined ? Number(item.el.penalties_order) : null,
            cost: round1(Number(item.el.now_cost ?? 40) / 10),
          },
          totalPlayersLive,
          round1(Number(item.el.now_cost ?? 40) / 10),
        );
        const mf = buildMinutesFeatureArray({
          position: item.position,
          wasHome: fx.isHome,
          logPStart: fv.pStart,
          logP60: fv.p60Plus,
          logPPlay: fv.pPlay,
          expectedMinutes: fv.expectedMinutes,
          restDays: fv.restDays,
          teammatesAheadPosMins: teammatesAheadMap.get(item.id) ?? 0,
          lag,
          availability: liveAv,
          isReturningRegular: isReturning ? 1 : 0,
          featureNames: minFeatNames,
        });
        const blended = applyGbdtMinutesBlend(
          gbdtMinutesModel,
          mf,
          { pStart: fv.pStart, p60Plus: fv.p60Plus, pPlay: fv.pPlay },
          item.position === 'GKP' ? 0.95 : 0.93,
          item.avail.factor,
        );
        recomputeFromMinutes(fv, blended, FPL_2026_27_RULES);
      }
    }
  };

  // Blend GBDT minutes FIRST (availability-aware v6 model), then normalize healthy club totals
  runLiveGbdtMinutesBlend();
  for (const clubEntries of clubFxNormGroups.values()) {
    normalizeClubStartProbs(clubEntries, FPL_2026_27_RULES);
  }

  // Pass C: Score normalized nextGW projections, populate 10k match-sim inputs, and build normalized 6-GW horizon
  const refIso = bundle.nextGWDeadline ?? new Date(bundle.fetchedAt).toISOString();
  const horizonFvByPlayer = new Map<number, Array<FeatureVector[]>>();
  const horizonNormGroups = new Map<string, Array<{ position: ReturnType<typeof elementTypeToPosition>; fv: FeatureVector }>>();

  // Pass C1: Extract horizon feature vectors for offsets 1..5 and group per (targetEvent, fixture, team) for pStart normalization
  for (const item of pendingPlayers) {
    const { el, id, teamId, position, avail, prior, upcomingAll, msPrior } = item;
    const hasRecentMinutes = prior.some((h) => h.event >= bundle.nextGW - 4 && h.minutes > 0);
    const isReturning = !hasRecentMinutes && position !== 'GKP' && isReturningRegularPlayer(prior, bundle.nextGW);
    const weeks: Array<FeatureVector[]> = [[]]; // index 0 reserved for nextGW
    for (let offset = 1; offset < 6; offset++) {
      const targetEvent = bundle.nextGW + offset;
      const gFx = upcomingAll.filter((f) => f.event === targetEvent);
      const weekFvs: FeatureVector[] = [];
      for (const fx of gFx) {
        const futureAvail = deriveHorizonAvailabilityFactor(el, avail.factor, fx.kickoffTime, offset, refIso);
        const fv = extractPlayerFixtureFeatures({
          playerId: id, teamId, position, opponentId: fx.opponentId, wasHome: fx.isHome,
          cutoffEvent: bundle.nextGW, targetKickoffTime: fx.kickoffTime, priorMatches: prior,
          teamStrengths: liveStrengths, fixtures: fixtureRecords, window, liveAvailabilityFactor: futureAvail,
          multiSeasonPrior: msPrior, defConDispersions: archive.defConDispersions,
          physicsScales: wf.physicsScales, minutesModel: wf.minutesModel, teamRestCache,
          horizon: offset + 1, teammatesAheadPosMins: teammatesAheadMap.get(id) ?? 0, bpsRuleEra: '2026_27',
          penaltiesOrder: el.penalties_order ?? null,
        });
        weekFvs.push(fv);
        if (hasRecentMinutes || isReturning) {
          const normKey = `${targetEvent}:${fx.opponentId}:${fx.isHome ? 1 : 0}:${teamId}`;
          const grp = horizonNormGroups.get(normKey);
          if (grp) grp.push({ position, fv });
          else horizonNormGroups.set(normKey, [{ position, fv }]);
        }
      }
      weeks.push(weekFvs);
    }
    horizonFvByPlayer.set(id, weeks);
  }

  // Pass C2: Blend validated Task 3 horizon minutes GBDT (h56) BEFORE club-level pStart normalization
  if (gbdtHorizonMinutesModel && liveFsIdx) {
    for (const item of pendingPlayers) {
      const hasRecent = item.prior.some((h) => h.event >= bundle.nextGW - 4 && h.minutes > 0);
      const isReturning = !hasRecent && item.position !== 'GKP' && isReturningRegularPlayer(item.prior, bundle.nextGW);
      if (!hasRecent && !isReturning) continue;
      const weeks = horizonFvByPlayer.get(item.id);
      if (!weeks) continue;
      const liveAv = extractAvailabilityFeatureMap(
        {
          status: String(item.el.status ?? 'a'),
          chance:
            item.el.chance_of_playing_next_round !== null && item.el.chance_of_playing_next_round !== undefined && item.el.chance_of_playing_next_round !== ''
              ? Number(item.el.chance_of_playing_next_round)
              : item.el.chance_of_playing_this_round !== null && item.el.chance_of_playing_this_round !== undefined && item.el.chance_of_playing_this_round !== ''
                ? Number(item.el.chance_of_playing_this_round)
                : null,
          news: String(item.el.news ?? ''),
          sel: Number(item.el.selected_by_percent ?? 0),
          trIn: Number(item.el.transfers_in_event ?? 0),
          trOut: Number(item.el.transfers_out_event ?? 0),
          penOrder: item.el.penalties_order !== null && item.el.penalties_order !== undefined ? Number(item.el.penalties_order) : null,
          cost: round1(Number(item.el.now_cost ?? 40) / 10),
        },
        totalPlayersLive,
        round1(Number(item.el.now_cost ?? 40) / 10),
      );
      for (let offset = 1; offset < 6; offset++) {
        const h = offset + 1;
        const bk = horizonMinutesBucketOf(h);
        const hzBundle = bk ? gbdtHorizonMinutesModel[bk] : undefined;
        if (!hzBundle) continue;
        const targetEvent = bundle.nextGW + offset;
        const gFx = item.upcomingAll.filter((f) => f.event === targetEvent);
        const weekFvs = weeks[offset] ?? [];
        for (let fi = 0; fi < weekFvs.length && fi < gFx.length; fi++) {
          const fv = weekFvs[fi];
          const fx = gFx[fi];
          const futureAvail = deriveHorizonAvailabilityFactor(item.el, item.avail.factor, fx.kickoffTime, offset, refIso);
          if (futureAvail <= 0) continue;
          const lag = extractLagFeatures(liveFsIdx, {
            playerId: item.id,
            teamId: item.teamId,
            opponentId: fx.opponentId,
            wasHome: fx.isHome,
            cutoffEvent: bundle.nextGW,
            targetKickoffTime: fx.kickoffTime,
            fallbackValue: round1(Number(item.el.now_cost ?? 40) / 10),
          });
          const hf = buildHorizonMinutesFeatureArray({
            position: item.position,
            wasHome: fx.isHome,
            horizon: h,
            logPStart: fv.pStart,
            logP60: fv.p60Plus,
            logPPlay: fv.pPlay,
            expectedMinutes: fv.expectedMinutes,
            targetKickoffIso: fx.kickoffTime,
            referenceIso: refIso,
            horizonAvailFactor: futureAvail,
            availability: liveAv,
            news: String(item.el.news ?? ''),
            isReturningRegular: isReturning ? 1 : 0,
            lag,
          });
          const blended = applyGbdtMinutesBlend(
            hzBundle,
            hf,
            { pStart: fv.pStart, p60Plus: fv.p60Plus, pPlay: fv.pPlay },
            item.position === 'GKP' ? 0.95 : 0.93,
            futureAvail,
          );
          recomputeFromMinutes(fv, blended, FPL_2026_27_RULES);
        }
      }
    }
  }

  // Pass C3: Apply shared club-level pStart normalization identically to horizon weeks 1..5 (attrition-preserving)
  for (const [normKey, clubEntries] of horizonNormGroups.entries()) {
    const targetEv = Number(normKey.split(':')[0]);
    const h = Math.max(2, targetEv - bundle.nextGW + 1);
    normalizeClubStartProbs(clubEntries, FPL_2026_27_RULES, h);
  }

  // Pass C3: Score normalized nextGW and horizon weeks 1..5
  const playerNextDistMap = new Map<number, ReturnType<typeof convolveAnalyticDistributions>>();
  for (const item of pendingPlayers) {
    const { el, id, position, avail, setPieces, prior, isBlankNext, msPrior, matchMethod, nextFxEntries, baseFv } = item;
    const model = wf.models[position];
    perPlayerBaseFv.set(id, baseFv);

    let nextGwXPts = 0;
    const combinedBreakdown = {
      appearance: 0, xG: 0, xA: 0, xCS: 0, defCon: 0, bonusSaves: 0, cardsMomentum: 0,
    };

    if (!isBlankNext) {
      const fxDists = [];
      for (const { fx, fv } of nextFxEntries) {
        const pred = scoreFixturePrediction(model, fv);
        let adjPts = pred.expectedPoints;
        if (gbdtResidualsModel && liveFsIdx && fv.pPlay > 0.001) {
          const lag = extractLagFeatures(liveFsIdx, {
            playerId: id,
            teamId: item.teamId,
            opponentId: fx.opponentId,
            wasHome: fx.isHome,
            cutoffEvent: bundle.nextGW,
            targetKickoffTime: fx.kickoffTime,
            fallbackValue: round1(Number(el.now_cost ?? 40) / 10),
          });
          const rf = buildResidualFeatureArray({
            wasHome: fx.isHome,
            nFx: nextFxEntries.length,
            yPhysics: pred.expectedPoints,
            fv,
            lag,
          });
          adjPts = applyGbdtResidualAdjustment(
            gbdtResidualsModel,
            position,
            pred.expectedPoints,
            rf,
            avail.factor,
          );
        }
        nextGwXPts += adjPts;
        combinedBreakdown.appearance += pred.breakdown.appearance;
        combinedBreakdown.xG += pred.breakdown.xG;
        combinedBreakdown.xA += pred.breakdown.xA;
        combinedBreakdown.xCS += pred.breakdown.xCS;
        combinedBreakdown.defCon += pred.breakdown.defCon;
        combinedBreakdown.bonusSaves += pred.breakdown.bonusSaves;
        combinedBreakdown.cardsMomentum += pred.breakdown.cardsMomentum;
        fxDists.push(computeAnalyticPointDistribution(fv, FPL_2026_27_RULES));
      }
      playerNextDistMap.set(id, convolveAnalyticDistributions(fxDists));
    }

    const combineProb = (probs: number[]): number =>
      probs.length === 0 ? 0 : 1 - probs.reduce((acc, pr) => acc * (1 - clamp(pr, 0, 1)), 1);

    const nextCombinedPPlay = isBlankNext ? 0 : combineProb(nextFxEntries.map((e) => e.fv.pPlay));
    const nextCombinedPStart = isBlankNext ? 0 : combineProb(nextFxEntries.map((e) => e.fv.pStart));
    const nextCombinedP60Plus = isBlankNext ? 0 : combineProb(nextFxEntries.map((e) => e.fv.p60Plus));

    let fiveGwXPts = 0;
    const horizonGwXPts: number[] = [];
    const horizonPPlay: number[] = [];
    const playerHorizonFvs = horizonFvByPlayer.get(id) ?? [];
    for (let offset = 0; offset < 6; offset++) {
      // Offset 0 ALWAYS matches exact nextGwXPts (including 0 when ruled out / avail === 0 / blank)
      if (offset === 0) {
        horizonGwXPts.push(round2(nextGwXPts));
        horizonPPlay.push(isBlankNext ? 0 : round2(nextCombinedPPlay));
        fiveGwXPts += nextGwXPts;
        continue;
      }
      const weekFvs = playerHorizonFvs[offset] ?? [];
      if (weekFvs.length === 0) {
        horizonGwXPts.push(0);
        horizonPPlay.push(0);
        continue;
      }
      let weekPts = 0;
      for (const fv of weekFvs) {
        weekPts += predictFromModel(model, fv).expectedPoints;
      }
      const weekCombinedPPlay = combineProb(weekFvs.map((fv) => fv.pPlay));
      horizonGwXPts.push(round2(weekPts));
      horizonPPlay.push(round2(weekCombinedPPlay));
      if (offset < 5) fiveGwXPts += weekPts;
    }

    perPlayerAnalytical.set(id, {
      nextGwXPts: round2(nextGwXPts),
      fiveGwXPts: round2(fiveGwXPts),
      horizonGwXPts,
      horizonPPlay,
      combinedPPlay: round2(nextCombinedPPlay),
      combinedPStart: round2(nextCombinedPStart),
      combinedP60Plus: round2(nextCombinedP60Plus),
      breakdown: combinedBreakdown,
      avail,
      setPieces,
      matchMethod,
      msPrior,
      prior,
    });
  }

  // Assemble PlayerPrediction records combining analytical xPts with exact convolved discrete PMF quantiles/probs
  const players: PlayerPrediction[] = elementsRaw.map((el) => {
    const id = Number(el.id);
    const teamId = Number(el.team);
    const position = elementTypeToPosition(Number(el.element_type));
    const price = round1(Number(el.now_cost ?? 40) / 10);
    const upcomingAll = perPlayerUpcomingMap.get(id) ?? [];
    const nextGwFixtures = upcomingAll.filter((f) => f.event === bundle.nextGW);
    const isBlankNext = nextGwFixtures.length === 0;
    const isDgwNext = nextGwFixtures.length >= 2;
    const primaryFixture = nextGwFixtures[0] ?? upcomingAll[0] ?? null;

    const ana = perPlayerAnalytical.get(id)!;
    const baseFv = perPlayerBaseFv.get(id)!;
    const { nextGwXPts, fiveGwXPts, breakdown: combinedBreakdown, avail, setPieces, matchMethod, msPrior } = ana;

    const ptsPerMillion5GW = price > 0 ? round2(fiveGwXPts / price) : 0;
    const rating10 = buildRating10(nextGwXPts, fiveGwXPts, position);

    const pmfSummary =
      isBlankNext || ana.combinedPPlay <= 0.001
        ? { mean: 0, p10: 0, p90: 0, pBlank2OrLess: 1, pHaul10Plus: 0 }
        : (playerNextDistMap.get(id) ?? { mean: 0, p10: 0, p90: 0, pBlank2OrLess: 1, pHaul10Plus: 0 });

    const simMeanXPts = pmfSummary.mean;
    const intervalLow = pmfSummary.p10;
    const intervalHigh = pmfSummary.p90;
    const pBlank2OrLess = round2(pmfSummary.pBlank2OrLess);
    const pHaul10Plus = round2(pmfSummary.pHaul10Plus);

    const teamFit = teamFitnessById.get(teamId) ?? 82;
    const oppShort = primaryFixture?.opponentShort ?? '—';
    const oppVenue = primaryFixture ? (primaryFixture.isHome ? 'H' : 'A') : '';
    const oppStrMult = primaryFixture
      ? round2(
          (liveStrengths.get(primaryFixture.opponentId)?.[
            primaryFixture.isHome ? 'defenceAway' : 'defenceHome'
          ] ?? 1),
        )
      : 1;

    return {
      id,
      code: Number(el.code ?? 0),
      webName: String(el.web_name),
      fullName: `${el.first_name ?? ''} ${el.second_name ?? ''}`.trim() || String(el.web_name),
      teamId,
      teamName: teamNameById.get(teamId) ?? 'Unknown',
      teamShort: teamShortById.get(teamId) ?? 'UNK',
      position,
      price,
      ownershipPct: round1(Number(el.selected_by_percent ?? 0)),
      status: String(el.status ?? 'a'),
      chanceOfPlaying: avail.chance,
      news: String(el.news ?? ''),
      totalPoints: Number(el.total_points ?? 0),
      form: round1(Number(el.form ?? 0)),
      minutes: Number(el.minutes ?? 0),
      starts: Number(el.starts ?? 0),
      goalsScored: Number(el.goals_scored ?? 0),
      assists: Number(el.assists ?? 0),
      cleanSheets: Number(el.clean_sheets ?? 0),
      goalsConceded: Number(el.goals_conceded ?? 0),
      saves: Number(el.saves ?? 0),
      yellowCards: Number(el.yellow_cards ?? 0),
      redCards: Number(el.red_cards ?? 0),
      bonus: Number(el.bonus ?? 0),
      bps: Number(el.bps ?? 0),
      defCon: Number(el.defensive_contribution ?? 0),
      xGPer90: round2(baseFv.xGPer90),
      xAPer90: round2(baseFv.xAPer90),
      xGCPer90: round2(baseFv.xGCPer90),
      defConPer90: round1(baseFv.defConPer90),
      bpsPer90: round1(baseFv.bpsPer90),
      expectedMinutes: baseFv.expectedMinutes,
      pPlay: ana.combinedPPlay,
      pStart: ana.combinedPStart,
      p60Plus: ana.combinedP60Plus,
      defConProb: round2(baseFv.defConProb),
      cleanSheetProb: round2(baseFv.cleanSheetProb),
      nextGwXPts,
      fiveGwXPts,
      horizonGwXPts: ana.horizonGwXPts,
      horizonPPlay: ana.horizonPPlay,
      ptsPerMillion5GW,
      rating10,
      simMeanXPts,
      intervalLow,
      intervalHigh,
      pBlank2OrLess,
      pHaul10Plus,
      consistencyPct: baseFv.consistencyPct,
      setPieceRoles: setPieces.roles,
      teamFitnessScore: teamFit,
      restDaysNext: baseFv.restDays,
      opponentStrengthMult: oppStrMult,
      nextOpponentLabel: isBlankNext ? 'Blank' : `${oppShort} (${oppVenue})${isDgwNext ? ' + DGW' : ''}`,
      nextFixtures: upcomingAll.slice(0, 3),
      isBlankNext,
      isDgwNext,
      breakdown: {
        appearance: round2(combinedBreakdown.appearance),
        xG: round2(combinedBreakdown.xG),
        xA: round2(combinedBreakdown.xA),
        xCS: round2(combinedBreakdown.xCS),
        defCon: round2(combinedBreakdown.defCon),
        bonusSaves: round2(combinedBreakdown.bonusSaves),
        cardsMomentum: round2(combinedBreakdown.cardsMomentum),
      },
      hasMultiSeasonPrior: Boolean(msPrior),
      matchMethod,
      transfersInEvent: Number(el.transfers_in_event ?? 0),
      transfersOutEvent: Number(el.transfers_out_event ?? 0),
    };
  });

  players.sort((a, b) => b.nextGwXPts - a.nextGwXPts);

  // Phase 0.2.1: Data-hygiene assertion flagging any club with next-GW outfield pStart sum < 9.0
  const hygieneWarnings = checkClubPStartHygiene(
    players.filter((p) => !p.isBlankNext).map((p) => ({
      teamId: p.teamId,
      teamShort: p.teamShort,
      position: p.position,
      pStart: p.pStart,
    })),
    9.0,
  );
  if (hygieneWarnings.length > 0) {
    for (const hw of hygieneWarnings) {
      console.warn(`[ClarityFPL Hygiene] ${hw.message}`);
    }
  }

  const mostTransferredIn = [...players]
    .sort((a, b) => b.transfersInEvent - a.transfersInEvent)
    .slice(0, 6);
  const mostTransferredOut = [...players]
    .sort((a, b) => b.transfersOutEvent - a.transfersOutEvent)
    .slice(0, 6);

  const lastSyncedAt = new Date(bundle.fetchedAt).toISOString();

  const payload: DashboardPayload = {
    seasonLabel: FPL_2026_27_RULES.season,
    scoringConfigVersion: FPL_2026_27_RULES.version,
    currentCompletedGW: bundle.completedGW,
    nextGW: bundle.nextGW,
    nextGWDeadline: bundle.nextGWDeadline,
    isLiveGWInProgress: bundle.isLiveGWInProgress,
    liveGWNumber: bundle.liveGWNumber,
    liveFixturesFinished: bundle.liveFixturesFinished,
    liveFixturesInPlay: bundle.liveFixturesInPlay,
    liveFixturesUpcoming: bundle.liveFixturesUpcoming,
    liveFixturesTotal: bundle.liveFixturesTotal,
    liveActivePlayers: bundle.liveActivePlayers,
    postponedFixturesCount: bundle.postponedFixturesCount,
    activeEventName: bundle.activeEventName,
    lastSyncedAt,
    window,
    players,
    teams,
    mostTransferredIn,
    mostTransferredOut,
    uncertainStarters: buildUncertainStartersTriage(players),
    oddsStatus: {
      active: matchedOddsCount > 0 && oddsWeight > 0,
      source: matchedOddsCount > 0 ? 'the-odds-api' : 'none',
      weight: oddsWeight,
      region: liveOddsBundle?.region ?? (process.env.ODDS_API_REGION?.trim() || 'eu'),
      matchedFixtures: matchedOddsCount,
      totalNextGwFixtures: nextGwFixtureRecords.length,
      bookmakers: Array.from(allOddsBooks).sort(),
      fetchedAt: liveOddsBundle?.fetchedAt ?? null,
      creditsRemaining: liveOddsBundle?.creditsRemaining ?? null,
    },
    oddsFixtures: oddsFixturesSummary,
    model: {
      ...wf.summary,
      window,
      auditRows: wf.auditRows,
      positionFactors: wf.positionFactors,
      positionCalibration: wf.positionCalibration,
      calibrationBands: wf.calibrationBands,
      componentAudit: wf.componentAudit,
      historicalSources: archive.sources,
      multiSeasonPriorPlayers: multiSeasonPriorsByPlayerId.size,
      codeMatchedPlayers,
      nameFallbackPlayers,
      unmatchedPlayers,
      multiSeasonRowsUsed: archive.totalRowsLoaded,
      defConDispersions: archive.defConDispersions,
      coverage: archive.coverage.map((c) => ({
        season: c.season,
        rows: c.rows,
        players: c.players,
        withCode: c.withCode,
        withDefCon: c.withDefCon,
        withXG: c.withXG,
        defConMismatchFixed: c.defConMismatchFixed,
      })),
      auditNotes: [
        `Primary production model: v6.1-physics-gbdt-avail-odds (opponent-adjusted iterative Poisson team ratings, availability-aware Set-A HistGBDT minutes + h56 horizon GBDT blended pre-normalization, returning-regular restoration, shipped MID residual, optional h=1 sharp-weighted bookmaker odds blend [${matchedOddsCount > 0 && oddsWeight > 0 ? `active w=${oddsWeight} across ${matchedOddsCount} fx` : 'w=0 / Dixon-Coles only'}], and exact discrete analytic scenario-mixture PMFs).`,
        'Discrete analytic PMF [p10, p90] spans ~85–90% empirical coverage due to integer point mass (DGWs combined by exact discrete convolution; offline 10k match MC reserved for diagnostics).',
        'Card penalty is strictly ≤0, GKP def-con is fixed at 0, and analytical (C, VC) pair EV ranks captains identically in live serving and backtests.',
        archive.unmatchedWarning ?? '2025/26 defensive contributions rebuilt directly from raw CBIT (DEF) / CBIRT (MID/FWD) actions.',
        ...hygieneWarnings.map((hw) => hw.message),
      ],
    },
  };

  const dashTtl = bundle.isLiveGWInProgress ? DASH_LIVE_TTL_MS : DASH_TTL_MS;
  dashboardCache.set(cacheKey, { payload, expiresAt: Date.now() + dashTtl });
  return payload;
}

export async function getPlayerDetail(playerId: number): Promise<PlayerDetailData> {
  const cached = playerDetailCache.get(playerId);
  if (cached && Date.now() < cached.expiresAt) return cached.data;

  const bundle = await getRawBundle(false);
  const teamShortById = new Map<number, string>();
  for (const t of bundle.bootstrap.teams ?? []) {
    teamShortById.set(Number(t.id), String(t.short_name));
  }

  const raw = await fetchFplJson<any>(`/element-summary/${playerId}/`);
  const history = (Array.isArray(raw.history) ? raw.history : []).map((h: any) => ({
    round: Number(h.round),
    opponentShort: teamShortById.get(Number(h.opponent_team)) ?? 'OPP',
    wasHome: Boolean(h.was_home),
    minutes: Number(h.minutes ?? 0),
    totalPoints: Number(h.total_points ?? 0),
    goalsScored: Number(h.goals_scored ?? 0),
    assists: Number(h.assists ?? 0),
    cleanSheets: Number(h.clean_sheets ?? 0),
    goalsConceded: Number(h.goals_conceded ?? 0),
    saves: Number(h.saves ?? 0),
    yellowCards: Number(h.yellow_cards ?? 0),
    redCards: Number(h.red_cards ?? 0),
    bonus: Number(h.bonus ?? 0),
    bps: Number(h.bps ?? 0),
    defCon: Number(h.defensive_contribution ?? 0),
    xG: round2(Number(h.expected_goals ?? 0)),
    xA: round2(Number(h.expected_assists ?? 0)),
    xGC: round2(Number(h.expected_goals_conceded ?? 0)),
    kickoffTime: h.kickoff_time ?? null,
  }));

  const historyPast = (Array.isArray(raw.history_past) ? raw.history_past : []).map((hp: any) => ({
    seasonName: String(hp.season_name),
    minutes: Number(hp.minutes ?? 0),
    totalPoints: Number(hp.total_points ?? 0),
    goalsScored: Number(hp.goals_scored ?? 0),
    assists: Number(hp.assists ?? 0),
    cleanSheets: Number(hp.clean_sheets ?? 0),
    xG: round2(Number(hp.expected_goals ?? 0)),
    xA: round2(Number(hp.expected_assists ?? 0)),
    endCost: round1(Number(hp.end_cost ?? 0) / 10),
  }));

  const fixtures = (Array.isArray(raw.fixtures) ? raw.fixtures : []).slice(0, 8).map((f: any) => {
    const isHome = Boolean(f.is_home);
    const oppId = isHome ? Number(f.team_a) : Number(f.team_h);
    return {
      event: f.event !== null && f.event !== undefined ? Number(f.event) : null,
      opponentId: oppId,
      opponentShort: teamShortById.get(oppId) ?? 'TBD',
      isHome,
      fdr: Number(f.difficulty ?? 3),
      kickoffTime: f.kickoff_time ?? null,
    };
  });

  const data: PlayerDetailData = { playerId, history, historyPast, fixtures };
  playerDetailCache.set(playerId, { data, expiresAt: Date.now() + 180_000 });
  return data;
}

export function extractEntryId(urlOrId: string): number | null {
  const cleaned = String(urlOrId ?? '').trim();
  if (/^\d+$/.test(cleaned)) {
    const num = Number(cleaned);
    return Number.isSafeInteger(num) && num > 0 ? num : null;
  }
  const match = cleaned.match(/entry\/(\d+)/i);
  if (match) {
    const num = Number(match[1]);
    return Number.isSafeInteger(num) && num > 0 ? num : null;
  }
  return null;
}

export function resolveLatestPicksGW(
  dash: { currentCompletedGW: number; isLiveGWInProgress: boolean },
  entryCurrentEvent: unknown,
): number {
  const dashGW = dash.isLiveGWInProgress ? dash.currentCompletedGW + 1 : dash.currentCompletedGW;
  const entryGW = Number(entryCurrentEvent ?? 0);
  return Math.max(1, dashGW, Number.isFinite(entryGW) ? entryGW : 0);
}

export interface ReconciledPick {
  element: number;
  position: number;
  isCaptain: boolean;
  isViceCaptain: boolean;
  multiplier: number;
  sellingPrice: number;
  purchasePrice?: number;
  priceSource?: ValueSource;
}

export function reconcilePostPicksTransfers(params: {
  picks: ReconciledPick[];
  picksGW: number;
  bank: number;
  transfersRaw: any[];
  playerById: Map<number, PlayerPrediction>;
  sellingPrices: Map<number, number>;
}): {
  picks: ReconciledPick[];
  bank: number;
  appliedTransfersCount: number;
} {
  const { picksGW, transfersRaw, playerById, sellingPrices } = params;
  const picks = params.picks.map((pk) => ({ ...pk }));
  let bankTenths = toTenths(params.bank);
  let appliedTransfersCount = 0;

  if (!Array.isArray(transfersRaw) || transfersRaw.length === 0) {
    return { picks, bank: fromTenths(bankTenths), appliedTransfersCount };
  }

  const futureTransfers = transfersRaw
    .filter((tr: any) => Number(tr?.event ?? 0) > picksGW)
    .sort((a: any, b: any) => Date.parse(String(a?.time ?? '')) - Date.parse(String(b?.time ?? '')));

  for (const tr of futureTransfers) {
    const outId = Number(tr?.element_out);
    const inId = Number(tr?.element_in);
    if (!Number.isFinite(outId) || !Number.isFinite(inId) || outId === inId) continue;

    const outIdx = picks.findIndex((pk) => pk.element === outId);
    if (outIdx < 0) continue;
    if (picks.some((pk) => pk.element === inId)) continue;

    const inPlayer = playerById.get(inId);
    if (!inPlayer) continue;
    const outPlayer = playerById.get(outId);

    const outCostTenths =
      Number(tr?.element_out_cost) > 0
        ? Math.round(Number(tr.element_out_cost))
        : toTenths(sellingPrices.get(outId) ?? outPlayer?.price ?? 0);
    const inCostTenths =
      Number(tr?.element_in_cost) > 0 ? Math.round(Number(tr.element_in_cost)) : toTenths(inPlayer.price);

    const nextSellingTenths = sellingPriceTenths(toTenths(inPlayer.price), inCostTenths);
    const nextSellingPrice = fromTenths(nextSellingTenths);
    picks[outIdx] = {
      ...picks[outIdx],
      element: inId,
      sellingPrice: nextSellingPrice,
      purchasePrice: fromTenths(inCostTenths),
      priceSource: 'reconstructed',
    };
    sellingPrices.delete(outId);
    sellingPrices.set(inId, nextSellingPrice);
    bankTenths = Math.max(0, bankTenths + outCostTenths - inCostTenths);
    appliedTransfersCount++;
  }

  return { picks, bank: fromTenths(bankTenths), appliedTransfersCount };
}

export async function getManagerProfile(
  urlOrId: string,
  window: TimeWindow = 'season_ewma',
  forceRefresh = false,
): Promise<ManagerProfileResponse> {
  const entryId = extractEntryId(urlOrId);
  if (!entryId) {
    throw new Error('Please enter a valid numeric FPL Manager ID or entry URL.');
  }

  const dash = await getDashboardPayload(window, forceRefresh);
  const entry = await fetchFplJson<any>(`/entry/${entryId}/`, true);
  const targetPicksGW = resolveLatestPicksGW(dash, entry?.current_event);

  let resolvedPicksGW = targetPicksGW;
  const [picksRaw, historyRaw, transfersRaw, bootstrapRaw] = await Promise.all([
    fetchFplJson<any>(`/entry/${entryId}/event/${targetPicksGW}/picks/`, true).catch(() => {
      resolvedPicksGW = Math.max(1, targetPicksGW - 1);
      return fetchFplJson<any>(`/entry/${entryId}/event/${resolvedPicksGW}/picks/`, true);
    }),
    fetchFplJson<any>(`/entry/${entryId}/history/`, true),
    fetchFplJson<any[]>(`/entry/${entryId}/transfers/`, true).catch(() => []),
    fetchFplJson<any>('/bootstrap-static/', false).catch(() => null),
  ]);

  // If latest picks represent a Free Hit squad, fetch previous GW picks to restore permanent squad & bank
  let prevPicksRaw: any = null;
  let prevPicksGW: number | null = null;
  if (String(picksRaw?.active_chip ?? '').toLowerCase() === 'freehit' && resolvedPicksGW > 1) {
    prevPicksGW = resolvedPicksGW - 1;
    prevPicksRaw = await fetchFplJson<any>(`/entry/${entryId}/event/${prevPicksGW}/picks/`, true).catch(() => null);
  }

  const effective = resolveEffectiveBasePicks({
    latestPicksRaw: picksRaw,
    latestPicksGW: resolvedPicksGW,
    prevPicksRaw,
    prevPicksGW,
  });

  const effectivePicksRaw = effective.picksPayload;
  const effectivePicksGW = effective.picksGW;
  const picksList: any[] = Array.isArray(effectivePicksRaw?.picks) ? effectivePicksRaw.picks : [];
  const playerById = new Map<number, PlayerPrediction>(dash.players.map((p) => [p.id, p]));
  const sellingPrices = new Map<number, number>();

  const histCurrent: any[] = Array.isArray(historyRaw?.current) ? historyRaw.current : [];
  const chipsUsed: any[] = Array.isArray(historyRaw?.chips) ? historyRaw.chips : [];
  const startedEvent = Math.max(1, Math.round(Number(entry?.started_event ?? 1) || 1));

  // Build integer-tenths market price & GW1 start price maps (now_cost - cost_change_start)
  const marketPriceTenthsById = new Map<number, number>();
  const gw1StartPriceTenthsById = new Map<number, number>();
  for (const p of dash.players) {
    marketPriceTenthsById.set(p.id, toTenths(p.price));
  }
  for (const el of bootstrapRaw?.elements ?? []) {
    const id = Number(el?.id);
    const nowCost = Number(el?.now_cost);
    const changeStart = Number(el?.cost_change_start ?? 0);
    if (Number.isFinite(id) && Number.isFinite(nowCost) && nowCost > 0) {
      marketPriceTenthsById.set(id, Math.round(nowCost));
      gw1StartPriceTenthsById.set(id, Math.round(nowCost - (Number.isFinite(changeStart) ? changeStart : 0)));
    }
  }

  // For late entrants (started_event > 1), fetch element-summary history value at started_event
  // only for original players that lack a non-FH transfer in.
  const lateEntrantStartPriceTenthsById = new Map<number, number>();
  if (startedEvent > 1) {
    const fhEvents = new Set<number>(
      chipsUsed.filter((c: any) => String(c?.name ?? '').toLowerCase() === 'freehit').map((c: any) => Number(c?.event ?? 0)),
    );
    const boughtIds = new Set<number>(
      (Array.isArray(transfersRaw) ? transfersRaw : [])
        .filter((tr: any) => !fhEvents.has(Number(tr?.event ?? 0)) && Number(tr?.element_in_cost ?? 0) > 0)
        .map((tr: any) => Number(tr?.element_in)),
    );
    const needLookup = picksList
      .filter((pk: any) => !pk?.selling_price && !boughtIds.has(Number(pk?.element)))
      .map((pk: any) => Number(pk?.element))
      .filter((id: number) => Number.isFinite(id) && id > 0);
    await Promise.all(
      needLookup.map(async (id: number) => {
        try {
          const summary = await fetchFplJson<any>(`/element-summary/${id}/`, false);
          const hist: any[] = Array.isArray(summary?.history) ? summary.history : [];
          const atStart = hist.find((h: any) => Number(h?.round) === startedEvent)
            ?? hist.filter((h: any) => Number(h?.round) <= startedEvent).slice(-1)[0];
          const val = Number(atStart?.value ?? 0);
          if (Number.isFinite(val) && val > 0) lateEntrantStartPriceTenthsById.set(id, Math.round(val));
        } catch {
          // Leave absent; resolvePickPrices will fall back to market price labeled reconstructed
        }
      }),
    );
  }

  const priceMap = resolvePickPrices({
    picks: picksList,
    marketPriceTenthsById,
    gw1StartPriceTenthsById,
    lateEntrantStartPriceTenthsById,
    startedEvent,
    transfersRaw: Array.isArray(transfersRaw) ? transfersRaw : [],
    chipsUsed,
  });

  const basePicks: ReconciledPick[] = [];
  for (const pk of picksList) {
    const id = Number(pk.element);
    const p = playerById.get(id);
    if (!p) continue;
    const pm = priceMap.get(id);
    const sellPrice = pm ? fromTenths(pm.sellPriceTenths) : p.price;
    sellingPrices.set(p.id, sellPrice);
    basePicks.push({
      element: id,
      position: Number(pk.position),
      isCaptain: Boolean(pk.is_captain),
      isViceCaptain: Boolean(pk.is_vice_captain),
      multiplier: Number(pk.multiplier ?? 1),
      sellingPrice: sellPrice,
      purchasePrice: pm ? fromTenths(pm.purchasePriceTenths) : p.price,
      priceSource: pm?.source ?? 'reconstructed',
    });
  }

  const rawBankTenths = effectivePicksRaw?.entry_history?.bank ?? entry.last_deadline_bank ?? 0;
  const bankSource: ValueSource =
    effectivePicksRaw?.entry_history?.bank !== undefined && effectivePicksRaw?.entry_history?.bank !== null
      ? (effective.restoredFromFreeHit ? 'reconstructed' : 'official')
      : 'reconstructed';
  const baseBank = fromTenths(Math.round(Number(rawBankTenths)));

  const reconciled = reconcilePostPicksTransfers({
    picks: basePicks,
    picksGW: effective.restoredFromFreeHit ? resolvedPicksGW : effectivePicksGW,
    bank: baseBank,
    transfersRaw,
    playerById,
    sellingPrices,
  });

  const finalPicks = reconciled.picks;
  const squadPlayers = finalPicks
    .map((pk) => playerById.get(pk.element))
    .filter((p): p is PlayerPrediction => Boolean(p));

  const bank = reconciled.bank;
  const teamValue = fromTenths(
    Math.round(Number(effectivePicksRaw?.entry_history?.value ?? entry.last_deadline_value ?? 1000)),
  );

  // Exact banked free transfers under 2026/27 FPL rules (skips entry GW, unchanged on WC/FH, capped at 5)
  const freeTransfers = computeFreeTransfers({
    histCurrent,
    chipsUsed,
    startedEvent,
    appliedFutureTransfersCount: reconciled.appliedTransfersCount,
  });
  const ftSource: ValueSource = 'reconstructed';

  // Derive remaining unused chips for the manager in the current half-season (GW1-19 vs GW20-38)
  const availableChips = deriveAvailableChips(chipsUsed, dash.nextGW);

  const baseRecommendation = analyzeSquad({
    squadPlayers,
    allPlayers: dash.players,
    bank,
    freeTransfers,
    sellingPrices,
    availableChips,
    horizonGWs: 6,
    lastFreeHitGw: effective.lastFreeHitGw,
    nextGwNumber: dash.nextGW,
    skipTransferSolver: true,
  });

  const purchasePrices = new Map<number, number>(
    finalPicks.map((pk) => [pk.element, pk.purchasePrice ?? pk.sellingPrice]),
  );
  const priceSources = new Map<number, ValueSource>(
    finalPicks.map((pk) => [pk.element, pk.priceSource ?? 'reconstructed']),
  );

  const recommendation = await enhanceRecommendationWithMilp(baseRecommendation, {
    squadPlayers,
    allPlayers: dash.players,
    bank,
    freeTransfers,
    sellingPrices,
    purchasePrices,
    priceSources,
    nextGwNumber: dash.nextGW,
    horizonGWs: 6,
    availableChips,
    lastFreeHitGw: effective.lastFreeHitGw,
    dataTimestamp: dash.lastSyncedAt,
    useWorker: true,
    timeLimitSec: 10,
    includeShadowCash: false,
  });

  const captainsSquad = buildCaptainRecommendations(squadPlayers, 'squad', dash.lastSyncedAt, 0.35);

  const classicLeagues = (Array.isArray(entry?.leagues?.classic) ? entry.leagues.classic : [])
    .slice(0, 20)
    .map((l: any) => ({
      id: Number(l.id),
      name: String(l.name),
      rank: l.entry_rank !== null && l.entry_rank !== undefined ? Number(l.entry_rank) : null,
      lastRank: l.entry_last_rank !== null && l.entry_last_rank !== undefined ? Number(l.entry_last_rank) : null,
    }));

  const pastSeasons = (Array.isArray(historyRaw?.past) ? historyRaw.past : [])
    .slice()
    .reverse()
    .map((ps: any) => ({
      seasonName: String(ps.season_name),
      totalPoints: Number(ps.total_points ?? 0),
      rank: Number(ps.rank ?? 0),
    }));

  const recentGWs = histCurrent
    .slice(-6)
    .map((cg: any) => ({
      event: Number(cg.event),
      points: Number(cg.points ?? 0),
      totalPoints: Number(cg.total_points ?? 0),
      overallRank: Number(cg.overall_rank ?? 0),
      transfers: Number(cg.event_transfers ?? 0),
      transfersCost: Number(cg.event_transfers_cost ?? 0),
    }));

  return {
    entryId,
    teamName: String(entry.name ?? 'FPL Squad'),
    playerName: `${entry.player_first_name ?? ''} ${entry.player_last_name ?? ''}`.trim() || 'Manager',
    overallPoints: Number(entry.summary_overall_points ?? 0),
    overallRank: entry.summary_overall_rank !== null && entry.summary_overall_rank !== undefined ? Number(entry.summary_overall_rank) : null,
    eventPoints: Number(picksRaw?.entry_history?.points ?? entry.summary_event_points ?? 0),
    bank,
    bankSource,
    teamValue,
    freeTransfers,
    ftSource,
    activeChip: effective.activeChip,
    availableChips,
    lastFreeHitGw: effective.lastFreeHitGw,
    restoredFromFreeHit: effective.restoredFromFreeHit,
    classicLeagues,
    picksGW: resolvedPicksGW,
    picks: finalPicks,
    pastSeasons,
    recentGWs,
    recentTransfers: (Array.isArray(transfersRaw) ? transfersRaw : []).slice(0, 8).map((tr: any) => ({
      event: Number(tr.event),
      elementIn: Number(tr.element_in),
      elementOut: Number(tr.element_out),
      elementInCost: fromTenths(Math.round(Number(tr.element_in_cost ?? 0))),
      elementOutCost: fromTenths(Math.round(Number(tr.element_out_cost ?? 0))),
      time: String(tr.time ?? ''),
    })),
    syncedAt: new Date().toISOString(),
    reconciledTransfersCount: reconciled.appliedTransfersCount,
    recommendation,
    captainsSquad,
  };
}

export function diffSnapshotChanges(
  snapshot: any,
  liveBootstrap: any,
  liveFixtures: any[],
): SnapshotChangesResponse {
  const checkedAt = new Date().toISOString();
  if (!snapshot || !Array.isArray(snapshot.players)) {
    return {
      hasSnapshot: false,
      snapshotTag: null,
      snapshotCapturedAt: null,
      targetGW: null,
      totalChanges: 0,
      fixtureChanges: 0,
      statusChanges: 0,
      chanceChanges: 0,
      items: [],
      checkedAt,
    };
  }

  const targetGW = Number(snapshot.targetGW ?? 0);
  const items: SnapshotChangeItem[] = [];
  let fixtureChanges = 0;
  let statusChanges = 0;
  let chanceChanges = 0;

  const teamShortById = new Map<number, string>();
  for (const t of Array.isArray(liveBootstrap?.teams) ? liveBootstrap.teams : []) {
    teamShortById.set(Number(t.id), String(t.short_name ?? t.name ?? `T${t.id}`));
  }

  // 1) Detect Blank/Double/Postponed fixture changes for targetGW per club
  if (targetGW > 0 && Array.isArray(liveFixtures)) {
    const liveCountByTeam = new Map<number, number>();
    for (const fx of liveFixtures) {
      if (Number(fx?.event) !== targetGW) continue;
      const th = Number(fx.team_h);
      const ta = Number(fx.team_a);
      liveCountByTeam.set(th, (liveCountByTeam.get(th) ?? 0) + 1);
      liveCountByTeam.set(ta, (liveCountByTeam.get(ta) ?? 0) + 1);
    }

    const snapTeamFixtureState = new Map<number, { short: string; count: number; label: string }>();
    for (const sp of snapshot.players) {
      const tid = Number(sp.teamId);
      if (!Number.isFinite(tid) || snapTeamFixtureState.has(tid)) continue;
      const snapCount = sp.isBlankNext ? 0 : sp.isDgwNext ? 2 : 1;
      snapTeamFixtureState.set(tid, {
        short: String(sp.teamShort ?? teamShortById.get(tid) ?? `T${tid}`),
        count: snapCount,
        label: String(sp.nextOpponentLabel ?? (snapCount === 0 ? 'Blank' : '1 fixture')),
      });
    }

    for (const [tid, snapState] of snapTeamFixtureState.entries()) {
      const liveCount = liveCountByTeam.get(tid) ?? 0;
      if (liveCount !== snapState.count) {
        fixtureChanges++;
        const fmt = (c: number) => (c === 0 ? 'Blank (0)' : c === 1 ? 'Single (1)' : `Double (${c})`);
        items.push({
          category: 'fixture',
          label: `${snapState.short} GW${targetGW} schedule`,
          detail: liveCount === 0 ? 'Fixture postponed / blank' : liveCount >= 2 ? 'Double Gameweek added' : 'Fixture count updated',
          before: fmt(snapState.count),
          after: fmt(liveCount),
          severity: 'high',
        });
      }
    }
  }

  // 2) Detect player status & chance_of_playing_next_round changes
  const liveById = new Map<number, any>();
  for (const el of Array.isArray(liveBootstrap?.elements) ? liveBootstrap.elements : []) {
    liveById.set(Number(el.id), el);
  }

  const statusLabel = (s: string) =>
    s === 'a' ? 'Available' : s === 'd' ? 'Doubtful' : s === 'i' ? 'Injured' : s === 's' ? 'Suspended' : s === 'u' ? 'Unavailable' : s.toUpperCase();

  for (const sp of snapshot.players) {
    const id = Number(sp.id);
    const live = liveById.get(id);
    if (!live) continue;
    const isRelevant =
      Number(sp.expectedMinutes ?? 0) >= 15 ||
      Number(sp.ownershipPct ?? 0) >= 1.5 ||
      String(sp.status ?? 'a') !== 'a' ||
      String(live.status ?? 'a') !== 'a';
    if (!isRelevant) continue;

    const snapStatus = String(sp.status ?? 'a');
    const liveStatus = String(live.status ?? 'a');
    const snapChance = Number(sp.chanceOfPlaying ?? 100);
    const liveAvail = deriveAvailabilityFactor(live);
    const liveChance = liveAvail.chance;
    const name = `${sp.webName} (${sp.teamShort})`;

    if (snapStatus !== liveStatus) {
      statusChanges++;
      items.push({
        category: 'status',
        label: name,
        detail: String(live.news ?? '').trim() || `Status changed from ${statusLabel(snapStatus)} to ${statusLabel(liveStatus)}`,
        before: `${statusLabel(snapStatus)} (${snapChance}%)`,
        after: `${statusLabel(liveStatus)} (${liveChance}%)`,
        severity: Number(sp.ownershipPct ?? 0) >= 5 || Number(sp.expectedMinutes ?? 0) >= 50 ? 'high' : 'medium',
      });
    } else if (Math.abs(liveChance - snapChance) >= 25) {
      chanceChanges++;
      items.push({
        category: 'chance',
        label: name,
        detail: String(live.news ?? '').trim() || 'Chance of playing updated',
        before: `${snapChance}%`,
        after: `${liveChance}%`,
        severity: Number(sp.ownershipPct ?? 0) >= 5 ? 'high' : 'medium',
      });
    }
  }

  items.sort((a, b) => {
    const catRank = (c: SnapshotChangeItem['category']) => (c === 'fixture' ? 0 : c === 'status' ? 1 : 2);
    const sevRank = (s: SnapshotChangeItem['severity']) => (s === 'high' ? 0 : 1);
    return catRank(a.category) - catRank(b.category) || sevRank(a.severity) - sevRank(b.severity);
  });

  return {
    hasSnapshot: true,
    snapshotTag: typeof snapshot.tag === 'string' ? snapshot.tag : null,
    snapshotCapturedAt: typeof snapshot.capturedAt === 'string' ? snapshot.capturedAt : null,
    targetGW: targetGW > 0 ? targetGW : null,
    totalChanges: fixtureChanges + statusChanges + chanceChanges,
    fixtureChanges,
    statusChanges,
    chanceChanges,
    items: items.slice(0, 60),
    checkedAt,
  };
}

export async function getSnapshotChanges(): Promise<SnapshotChangesResponse> {
  const bundle = await getRawBundle(false);
  const snapshotsDir = path.resolve(process.cwd(), 'snapshots');
  const preferredPath = path.join(snapshotsDir, `gw${bundle.nextGW}-predictions-predeadline.json`);
  let chosenPath: string | null = null;
  if (fs.existsSync(preferredPath)) {
    chosenPath = preferredPath;
  } else if (fs.existsSync(snapshotsDir)) {
    const files = fs
      .readdirSync(snapshotsDir)
      .filter((f) => f.endsWith('.json'))
      .sort()
      .reverse();
    if (files.length > 0) chosenPath = path.join(snapshotsDir, files[0]);
  }
  if (!chosenPath) {
    return diffSnapshotChanges(null, bundle.bootstrap, bundle.fixtures);
  }
  try {
    const snapshot = JSON.parse(fs.readFileSync(chosenPath, 'utf8'));
    return diffSnapshotChanges(snapshot, bundle.bootstrap, bundle.fixtures);
  } catch {
    return diffSnapshotChanges(null, bundle.bootstrap, bundle.fixtures);
  }
}

/**
 * Phase 2.2: Pre-deadline triage list of uncertain high-EV starters (0.20 <= pStart <= 0.85)
 * among top-40 EV players or the user's squad, ranked by upside EV gap if confirmed nailed (90').
 */
export function buildUncertainStartersTriage(
  players: PlayerPrediction[],
  squadIds?: Set<number>,
  limit = 15,
): UncertainStarterItem[] {
  const top40Ids = new Set(
    [...players]
      .filter((p) => !p.isBlankNext)
      .sort((a, b) => b.nextGwXPts - a.nextGwXPts)
      .slice(0, 40)
      .map((p) => p.id),
  );
  const items: UncertainStarterItem[] = [];
  for (const p of players) {
    if (p.isBlankNext) continue;
    if (p.pStart < 0.2 || p.pStart > 0.85) continue;
    const inSquad = squadIds ? squadIds.has(p.id) : false;
    if (!inSquad && !top40Ids.has(p.id)) continue;
    const scale90 = p.expectedMinutes > 10 ? clamp(90 / p.expectedMinutes, 1.0, 2.8) : 1.5;
    const evAt90 = round2(clamp(p.nextGwXPts * scale90, 0, 25.0));
    items.push({
      playerId: p.id,
      webName: p.webName,
      teamShort: p.teamShort,
      position: p.position,
      price: p.price,
      pStart: round2(p.pStart),
      expectedMinutes: round1(p.expectedMinutes),
      nextGwXPts: round2(p.nextGwXPts),
      evAt90,
      evGainIfNailed: round2(Math.max(0, evAt90 - p.nextGwXPts)),
      inManagerSquad: inSquad,
      news: p.news ?? '',
    });
  }
  return items
    .sort((a, b) => Number(b.inManagerSquad) - Number(a.inManagerSquad) || b.evGainIfNailed - a.evGainIfNailed)
    .slice(0, limit);
}

export interface ClubPStartHygieneWarning {
  teamId: number;
  teamShort: string;
  outfieldPStartSum: number;
  gkpPStartSum: number;
  message: string;
}

/**
 * Flags any club whose next-GW outfield pStart sum falls below 9.0 (signaling possible
 * in-play data contamination, missing starters, or mis-calibrated availability gating).
 */
export function checkClubPStartHygiene(
  entries: Array<{ teamId: number; teamShort: string; position: ReturnType<typeof elementTypeToPosition>; pStart: number }>,
  minOutfieldSum = 9.0,
): ClubPStartHygieneWarning[] {
  const byTeam = new Map<number, { teamShort: string; outfield: number; gkp: number }>();
  for (const e of entries) {
    let acc = byTeam.get(e.teamId);
    if (!acc) {
      acc = { teamShort: e.teamShort, outfield: 0, gkp: 0 };
      byTeam.set(e.teamId, acc);
    }
    if (e.position === 'GKP') acc.gkp += e.pStart;
    else acc.outfield += e.pStart;
  }
  const warnings: ClubPStartHygieneWarning[] = [];
  for (const [teamId, acc] of byTeam.entries()) {
    if (acc.outfield < minOutfieldSum) {
      warnings.push({
        teamId,
        teamShort: acc.teamShort,
        outfieldPStartSum: round2(acc.outfield),
        gkpPStartSum: round2(acc.gkp),
        message: `Data hygiene warning: ${acc.teamShort} next-GW outfield pStart sum is ${acc.outfield.toFixed(2)} (< ${minOutfieldSum.toFixed(1)}). Check for in-play contamination or injury clusters.`,
      });
    }
  }
  return warnings;
}

/**
 * Pure server-side manual override helper:
 *  - Removes stale 14.5 xPts cap (aligned to 25.0)
 *  - Recomputes components non-linearly from targetPPlay / targetP60 / expMins
 *  - Propagates overrides across horizon weeks w = 1..H-1 via smooth recovery attenuation
 */
export function applyManualOverridesServer(
  players: PlayerPrediction[],
  manualOverrides: Record<number, ManualPlayerOverride>,
): PlayerPrediction[] {
  if (!manualOverrides || Object.keys(manualOverrides).length === 0) return players;

  return players.map((p) => {
    const ov = manualOverrides[p.id];
    if (!ov || !Number.isFinite(ov.pStart) || !Number.isFinite(ov.expectedMinutes)) return p;

    const defaultHorizon = p.horizonGwXPts
      ? [...p.horizonGwXPts]
      : [p.nextGwXPts, p.nextGwXPts, p.nextGwXPts, p.nextGwXPts, p.nextGwXPts, p.nextGwXPts];
    const defaultHorizonPPlay = p.horizonPPlay
      ? [...p.horizonPPlay]
      : Array.from({ length: defaultHorizon.length }, () => p.pPlay);

    const clone: PlayerPrediction = {
      ...p,
      horizonGwXPts: defaultHorizon,
      horizonPPlay: defaultHorizonPPlay,
      breakdown: { ...p.breakdown },
    };

    const pStart = clamp(Number(ov.pStart), 0, 1);
    const expMins = clamp(Number(ov.expectedMinutes), 0, 90);

    if (pStart <= 0.001 && expMins <= 0.5) {
      clone.pPlay = 0;
      clone.pStart = 0;
      clone.p60Plus = 0;
      clone.expectedMinutes = 0;
      clone.nextGwXPts = 0;
      clone.horizonGwXPts![0] = 0;
      clone.horizonPPlay![0] = 0;
      // Propagate smooth injury/availability recovery curve to w >= 1 (never jump straight back to 100%)
      for (let w = 1; w < clone.horizonGwXPts!.length; w++) {
        const recFactor = 1 - Math.pow(0.55, w);
        clone.horizonGwXPts![w] = round2(clone.horizonGwXPts![w] * recFactor);
        clone.horizonPPlay![w] = round2(clone.horizonPPlay![w] * recFactor);
      }
      clone.breakdown = {
        appearance: 0, xG: 0, xA: 0, xCS: 0, defCon: 0, bonusSaves: 0, cardsMomentum: 0,
      };
      clone.fiveGwXPts = round2(clone.horizonGwXPts!.slice(0, 5).reduce((s, v) => s + v, 0));
      return clone;
    }

    const targetPPlay = clamp(
      Math.max(pStart, expMins >= 10 ? Math.min(0.98, pStart + 0.15) : expMins / 25),
      0,
      0.99,
    );
    const targetP60 = clamp(
      pStart * (expMins >= 60 ? clamp(expMins / 84, 0.72, 0.96) : clamp(expMins / 70, 0.15, 0.7)),
      0,
      p.position === 'GKP' ? 0.98 : 0.96,
    );
    const isRecoveringFromZero = p.nextGwXPts <= 0.05 || p.expectedMinutes <= 2;
    const minsFrac = expMins / 90;
    const csPts = FPL_2026_27_RULES.cleanSheetPoints[p.position];
    const condCsProb =
      p.p60Plus > 0.05
        ? clamp(p.cleanSheetProb / p.p60Plus, 0, 0.75)
        : clamp(Math.exp(-Math.max(0.6, p.xGCPer90 > 0 ? p.xGCPer90 : 1.35)), 0.08, 0.55);
    const defConThresh = FPL_2026_27_RULES.defConThreshold[p.position];
    const condDcProb =
      p.position === 'GKP'
        ? 0
        : p.p60Plus > 0.05
          ? clamp(p.defConProb / p.p60Plus, 0, 0.9)
          : clamp(((p.defConPer90 * minsFrac) / defConThresh) * 0.45, 0, 0.75);

    let adjNext = 0;
    if (isRecoveringFromZero && !p.isBlankNext) {
      const goalPts = FPL_2026_27_RULES.goalPoints[p.position];
      const app = round2(targetPPlay * 1 + targetP60 * 1);
      const xg = round2(p.xGPer90 * minsFrac * goalPts);
      const xa = round2(p.xAPer90 * minsFrac * 3);
      const xcs = round2(targetP60 * condCsProb * csPts);
      const dc = p.position === 'GKP' ? 0 : round2(targetP60 * condDcProb * FPL_2026_27_RULES.defConPoints);
      const savesPer90 =
        p.position === 'GKP' && p.minutes > 90
          ? (p.saves * 90) / p.minutes
          : p.position === 'GKP'
            ? 2.6
            : 0;
      const savePts = p.position === 'GKP' ? savesPer90 * minsFrac * (1 / 3) : 0;
      const bon = round2(clamp((p.bpsPer90 / 28) * targetPPlay * 0.65 + savePts, 0, 2.2));
      const cards = round2(-0.12 * targetPPlay);
      clone.breakdown = {
        appearance: app, xG: xg, xA: xa, xCS: xcs, defCon: dc, bonusSaves: bon, cardsMomentum: cards,
      };
      adjNext = round2(clamp(app + xg + xa + xcs + dc + bon + cards, 0, 25.0));
    } else {
      const baseMins = Math.max(8, p.expectedMinutes);
      const basePPlay = Math.max(0.08, p.pPlay);
      const baseP60 = Math.max(0.08, p.p60Plus);
      const minsScaleCap = baseMins < 35 ? Math.min(6.0, 90 / baseMins) : 2.5;
      const minsScale = clamp(expMins / baseMins, 0, minsScaleCap);
      const playScale = clamp(targetPPlay / basePPlay, 0, 2.2);
      const p60Scale = clamp(targetP60 / baseP60, 0, 2.2);
      const promotedFromCameo = p.p60Plus <= 0.05 && targetP60 > 0.15;
      const app = round2(targetPPlay * 1 + targetP60 * 1);
      const xCS = promotedFromCameo
        ? round2(targetP60 * condCsProb * csPts)
        : round2(p.breakdown.xCS * p60Scale);
      const defCon = promotedFromCameo && p.position !== 'GKP'
        ? round2(targetP60 * condDcProb * FPL_2026_27_RULES.defConPoints)
        : round2(p.breakdown.defCon * p60Scale);
      clone.breakdown = {
        appearance: app,
        xG: round2(p.breakdown.xG * minsScale),
        xA: round2(p.breakdown.xA * minsScale),
        xCS,
        defCon,
        bonusSaves: round2(p.breakdown.bonusSaves * minsScale),
        cardsMomentum: round2(p.breakdown.cardsMomentum * playScale),
      };
      const compSum =
        clone.breakdown.appearance +
        clone.breakdown.xG +
        clone.breakdown.xA +
        clone.breakdown.xCS +
        clone.breakdown.defCon +
        clone.breakdown.bonusSaves +
        clone.breakdown.cardsMomentum;
      adjNext = round2(clamp(compSum, 0, 25.0));
    }

    // Propagate override delta to future horizon weeks with decaying weight (0.55^w)
    const ratio = p.nextGwXPts > 0.05 ? clamp(adjNext / p.nextGwXPts, 0, 2.0) : 1;
    const pPlayDelta = targetPPlay - p.pPlay;
    clone.pStart = round2(pStart);
    clone.pPlay = round2(targetPPlay);
    clone.p60Plus = round2(targetP60);
    clone.expectedMinutes = round1(expMins);
    clone.nextGwXPts = adjNext;
    clone.horizonGwXPts![0] = adjNext;
    clone.horizonPPlay![0] = round2(targetPPlay);
    if (isRecoveringFromZero) {
      for (let w = 1; w < clone.horizonGwXPts!.length; w++) {
        const hw = clone.horizonGwXPts![w];
        if (hw > 0.05 && hw < adjNext) {
          const decay = Math.pow(0.55, w);
          clone.horizonGwXPts![w] = round2(clamp(hw + (adjNext - hw) * decay, 0, 25.0));
          const hp = clone.horizonPPlay![w];
          if (hp < targetPPlay) {
            clone.horizonPPlay![w] = round2(clamp(hp + (targetPPlay - hp) * decay, 0, 0.99));
          }
        }
      }
    } else if (Math.abs(ratio - 1) > 0.02) {
      for (let w = 1; w < clone.horizonGwXPts!.length; w++) {
        const decay = Math.pow(0.55, w);
        const wkMult = 1 + (ratio - 1) * decay;
        clone.horizonGwXPts![w] = round2(clamp(clone.horizonGwXPts![w] * wkMult, 0, 25.0));
        clone.horizonPPlay![w] = round2(clamp(clone.horizonPPlay![w] + pPlayDelta * decay, 0, 0.99));
      }
    }
    clone.fiveGwXPts = round2(clone.horizonGwXPts!.slice(0, 5).reduce((s, v) => s + v, 0));
    return clone;
  });
}

export async function analyzeCustomSquad(
  playerIds: number[],
  bank: number,
  window: TimeWindow = 'season_ewma',
  options?: {
    whatIfSchedule?: WhatIfScheduleMap;
    manualOverrides?: Record<number, ManualPlayerOverride>;
    freeTransfers?: number;
    sellingPrices?: Record<number, number>;
    availableChips?: FplChipName[];
  },
) {
  // Stale-while-revalidate: serve recently cached dashboard immediately (up to 10 min stale)
  // so interactive pending transfers never block on a full live FPL refetch.
  const cachedDash = dashboardCache.get(dashboardCacheKey(window));
  let dash: DashboardPayload;
  if (cachedDash && Date.now() < cachedDash.expiresAt + DASH_STALE_MAX_MS) {
    dash = cachedDash.payload;
    if (Date.now() >= cachedDash.expiresAt) {
      getDashboardPayload(window, false).catch(() => {});
    }
  } else {
    dash = await getDashboardPayload(window, false);
  }
  const whatIf = options?.whatIfSchedule ?? {};
  const manualOv = options?.manualOverrides ?? {};
  const hasWhatIf = Object.keys(whatIf).length > 0;
  const hasOverrides = Object.keys(manualOv).length > 0;

  // Strictly stateless in-memory clone: NEVER mutates dash.players, dashboardCache, or training data
  const afterOverrides = hasOverrides ? applyManualOverridesServer(dash.players, manualOv) : dash.players;
  const workingPlayers: PlayerPrediction[] = hasWhatIf
    ? afterOverrides.map((p) => {
        const defaultHorizon = p.horizonGwXPts
          ? [...p.horizonGwXPts]
          : [p.nextGwXPts, p.nextGwXPts, p.nextGwXPts, p.nextGwXPts, p.nextGwXPts, p.nextGwXPts];
        const defaultHorizonPPlay = p.horizonPPlay
          ? [...p.horizonPPlay]
          : Array.from({ length: defaultHorizon.length }, () => p.pPlay);

        const clone: PlayerPrediction = {
          ...p,
          horizonGwXPts: defaultHorizon,
          horizonPPlay: defaultHorizonPPlay,
          breakdown: { ...p.breakdown },
        };

        const nonZeroPts = clone.horizonGwXPts!.filter((v) => v > 0.1);
        const avgNonZero =
          nonZeroPts.reduce((s, v) => s + v, 0) / Math.max(1, nonZeroPts.length);
        const nonZeroPlay = (clone.horizonPPlay ?? []).filter((v) => v > 0.05);
        const avgNonZeroPlay =
          nonZeroPlay.length > 0
            ? nonZeroPlay.reduce((s, v) => s + v, 0) / nonZeroPlay.length
            : clone.pPlay;
        for (let offset = 0; offset < clone.horizonGwXPts!.length; offset++) {
          const gw = dash.nextGW + offset;
          const mode = whatIf[`${p.teamId}:${gw}`];
          if (mode === 'blank') {
            clone.horizonGwXPts![offset] = 0;
            if (clone.horizonPPlay) clone.horizonPPlay[offset] = 0;
            if (offset === 0) {
              clone.isBlankNext = true;
              clone.isDgwNext = false;
              clone.pPlay = 0;
              clone.pStart = 0;
              clone.p60Plus = 0;
              clone.expectedMinutes = 0;
            }
          } else if (mode === 'double') {
            const base = clone.horizonGwXPts![offset] > 0.05 ? clone.horizonGwXPts![offset] : avgNonZero;
            const basePPlay =
              clone.horizonPPlay && clone.horizonPPlay[offset] > 0.05
                ? clone.horizonPPlay[offset]
                : avgNonZeroPlay;
            const doubledPlay = round2(1 - Math.pow(1 - clamp(basePPlay, 0, 1), 2));
            clone.horizonGwXPts![offset] = round2(base * 1.92);
            if (clone.horizonPPlay) clone.horizonPPlay[offset] = doubledPlay;
            if (offset === 0) {
              clone.isBlankNext = false;
              clone.isDgwNext = true;
              clone.pPlay = doubledPlay;
            }
          }
        }
        clone.nextGwXPts = round2(clone.horizonGwXPts![0] ?? 0);
        clone.fiveGwXPts = round2(clone.horizonGwXPts!.slice(0, 5).reduce((s, v) => s + v, 0));
        return clone;
      })
    : afterOverrides;

  const byId = new Map(workingPlayers.map((p) => [p.id, p]));
  const uniqueIds = Array.from(new Set(playerIds.map(Number).filter((id) => Number.isFinite(id))));
  const squadPlayers = uniqueIds.map((id) => byId.get(id)).filter((p): p is PlayerPrediction => Boolean(p));

  if (squadPlayers.length < 11) {
    throw new Error('At least 11 valid Premier League player IDs are required for squad optimization.');
  }

  const sellingPricesMap = new Map<number, number>();
  if (options?.sellingPrices) {
    for (const [k, v] of Object.entries(options.sellingPrices)) {
      const id = Number(k);
      const val = Number(v);
      if (Number.isFinite(id) && Number.isFinite(val) && val > 0) sellingPricesMap.set(id, round1(val));
    }
  }

  const freeTransfersVal = options?.freeTransfers !== undefined ? clamp(Math.round(options.freeTransfers), 0, 5) : 1;
  const bankVal = Math.max(0, Number.isFinite(bank) ? bank : 0);
  const scenarioKey =
    hasWhatIf || hasOverrides
      ? crypto
          .createHash('sha1')
          .update(
            JSON.stringify({
              w: Object.keys(whatIf)
                .sort()
                .map((k) => [k, whatIf[k]]),
              m: Object.keys(manualOv)
                .sort((a, b) => Number(a) - Number(b))
                .map((k) => {
                  const ov = manualOv[Number(k)];
                  return [Number(k), ov?.pStart ?? null, ov?.expectedMinutes ?? null];
                }),
            }),
          )
          .digest('hex')
      : undefined;

  const baseRecommendations = analyzeSquad({
    squadPlayers,
    allPlayers: workingPlayers,
    bank: bankVal,
    freeTransfers: freeTransfersVal,
    sellingPrices: sellingPricesMap.size > 0 ? sellingPricesMap : undefined,
    availableChips: options?.availableChips,
    horizonGWs: 6,
    nextGwNumber: dash.nextGW,
    skipTransferSolver: true,
  });

  const recommendations = await enhanceRecommendationWithMilp(baseRecommendations, {
    squadPlayers,
    allPlayers: workingPlayers,
    bank: bankVal,
    freeTransfers: freeTransfersVal,
    sellingPrices: sellingPricesMap.size > 0 ? sellingPricesMap : undefined,
    nextGwNumber: dash.nextGW,
    horizonGWs: 6,
    availableChips: options?.availableChips,
    dataTimestamp: dash.lastSyncedAt,
    useWorker: true,
    timeLimitSec: 8,
    includeShadowCash: false,
    scenarioKey,
  });

  const captainsSquad = buildCaptainRecommendations(squadPlayers, 'squad', dash.lastSyncedAt, 0.35);

  return {
    recommendations,
    captainsSquad,
    isWhatIfScenario: hasWhatIf || hasOverrides,
  };
}

export async function getLeagueStandings(leagueId: number): Promise<LeagueStandingsResponse> {
  if (!Number.isSafeInteger(leagueId) || leagueId <= 0) {
    throw new Error('Please provide a valid classic league ID.');
  }
  const raw = await fetchFplJson<any>(`/leagues-classic/${leagueId}/standings/`);
  return {
    leagueId: Number(raw?.league?.id ?? leagueId),
    leagueName: String(raw?.league?.name ?? `League #${leagueId}`),
    standings: (Array.isArray(raw?.standings?.results) ? raw.standings.results : [])
      .slice(0, 25)
      .map((r: any) => ({
        entryId: Number(r.entry),
        entryName: String(r.entry_name ?? ''),
        playerName: String(r.player_name ?? ''),
        rank: Number(r.rank ?? 0),
        lastRank: Number(r.last_rank ?? r.rank ?? 0),
        eventTotal: Number(r.event_total ?? 0),
        total: Number(r.total ?? 0),
      })),
  };
}
