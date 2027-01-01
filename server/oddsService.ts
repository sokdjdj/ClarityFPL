/**
 * Optional Live Bookmaker Odds Adapter (The Odds API v4).
 * Reads ODDS_API_KEY from environment; gracefully returns null when unset or unavailable.
 *
 * Free-tier friendly:
 *   - Default region='eu' (includes Pinnacle & Betfair Exchange; 2 credits/call for h2h+totals)
 *   - 4-hour memory + safe disk cache (.cache/live-odds-cache.json, read-only FS safe)
 *   - Per-bookmaker power de-vigging with sharp-book weighting
 */
import fs from 'node:fs';
import path from 'node:path';
import { devigOddsPower, solveMarketGoalLambdas, type MarketGoalLambdas } from './oddsModel';

export interface LiveFixtureMarketOdds {
  homeTeam: string;
  awayTeam: string;
  commenceTime: string;
  bookmakerCount: number;
  bookmakers: string[];
  fetchedAt: string;
  lambdas: MarketGoalLambdas;
}

export interface LiveMarketOddsBundle {
  fixtures: LiveFixtureMarketOdds[];
  fetchedAt: string;
  region: string;
  creditsRemaining: number | null;
}

const CACHE_TTL_MS = 4 * 60 * 60_000;
const FORCE_REFRESH_COOLDOWN_MS = 15 * 60_000;
const FETCH_TIMEOUT_MS = 8_000;
const DISK_CACHE_PATH = path.resolve(process.cwd(), '.cache', 'live-odds-cache.json');
let liveOddsCache: { key: string; fetchedAtMs: number; bundle: LiveMarketOddsBundle } | null = null;

export function shouldReuseCachedOdds(
  fetchedAtMs: number,
  nowMs: number,
  forceRefresh: boolean,
): boolean {
  if (!Number.isFinite(fetchedAtMs) || !Number.isFinite(nowMs)) return false;
  const ageMs = nowMs - fetchedAtMs;
  if (ageMs < 0) return false;
  return forceRefresh ? ageMs < FORCE_REFRESH_COOLDOWN_MS : ageMs < CACHE_TTL_MS;
}

export function parseCreditsRemainingHeader(raw: string | null): number | null {
  if (raw === null) return null;
  const trimmed = raw.trim();
  if (trimmed === '') return null;
  const num = Number(trimmed);
  return Number.isFinite(num) ? num : null;
}

const SHARP_WEIGHTS: Record<string, number> = {
  pinnacle: 3.0,
  betfair_ex_eu: 2.5,
  betfair_ex_uk: 2.5,
  betfair: 2.5,
  matchbook: 1.5,
  smarkets: 1.5,
};

function bookWeight(key: string): number {
  return SHARP_WEIGHTS[String(key ?? '').toLowerCase()] ?? 1.0;
}

export function resolveConfiguredOddsBlendWeight(hasMatchedOdds: boolean, override?: number): number {
  if (!hasMatchedOdds) return 0;
  if (override !== undefined && Number.isFinite(override)) {
    return Math.max(0, Math.min(1, override));
  }
  const raw = process.env.ODDS_BLEND_WEIGHT?.trim();
  if (raw !== undefined && raw !== '') {
    const parsed = Number(raw);
    if (Number.isFinite(parsed)) return Math.max(0, Math.min(1, parsed));
  }
  return 0.5;
}

/**
 * De-vigs each bookmaker independently via the power method, then computes a
 * sharp-weighted average of fair probabilities before solving Dixon-Coles lambdas.
 */
export function computeSharpWeightedMarketLambdas(
  bookmakers: any[],
  homeTeam: string,
  awayTeam: string,
  rho = -0.065,
): { lambdas: MarketGoalLambdas; bookmakerCount: number; bookmakerKeys: string[] } | null {
  let wSum1x2 = 0;
  let pHSum = 0;
  let pDSum = 0;
  let pASum = 0;
  let wSumTotals = 0;
  let pOverSum = 0;
  const usedBooks = new Set<string>();

  for (const bm of bookmakers ?? []) {
    const bKey = String(bm?.key ?? bm?.title ?? 'unknown').toLowerCase();
    const w = bookWeight(bKey);
    for (const mkt of bm?.markets ?? []) {
      if (mkt?.key === 'h2h') {
        const h = Number(mkt.outcomes?.find((o: any) => o.name === homeTeam)?.price ?? 0);
        const a = Number(mkt.outcomes?.find((o: any) => o.name === awayTeam)?.price ?? 0);
        const d = Number(mkt.outcomes?.find((o: any) => o.name === 'Draw')?.price ?? 0);
        if (h > 1.01 && d > 1.01 && a > 1.01) {
          const dv = devigOddsPower([h, d, a]).probs;
          pHSum += w * dv[0];
          pDSum += w * dv[1];
          pASum += w * dv[2];
          wSum1x2 += w;
          usedBooks.add(bKey);
        }
      } else if (mkt?.key === 'totals') {
        const over = Number(mkt.outcomes?.find((o: any) => o.name === 'Over' && Number(o.point) === 2.5)?.price ?? 0);
        const under = Number(mkt.outcomes?.find((o: any) => o.name === 'Under' && Number(o.point) === 2.5)?.price ?? 0);
        if (over > 1.01 && under > 1.01) {
          const dv = devigOddsPower([over, under]).probs;
          pOverSum += w * dv[0];
          wSumTotals += w;
          usedBooks.add(bKey);
        }
      }
    }
  }

  if (wSum1x2 <= 0) return null;
  const pH = pHSum / wSum1x2;
  const pD = pDSum / wSum1x2;
  const pA = pASum / wSum1x2;
  const pOver = wSumTotals > 0 ? pOverSum / wSumTotals : null;

  return {
    lambdas: solveMarketGoalLambdas(pH, pD, pA, pOver, rho),
    bookmakerCount: usedBooks.size,
    bookmakerKeys: Array.from(usedBooks),
  };
}

function readDiskCache(cacheKey: string): { fetchedAtMs: number; bundle: LiveMarketOddsBundle } | null {
  try {
    if (!fs.existsSync(DISK_CACHE_PATH)) return null;
    const raw = JSON.parse(fs.readFileSync(DISK_CACHE_PATH, 'utf8'));
    if (raw?.key !== cacheKey || !Number.isFinite(raw?.fetchedAtMs) || !raw?.bundle?.fixtures) return null;
    if (Date.now() - raw.fetchedAtMs >= CACHE_TTL_MS) return null;
    return { fetchedAtMs: raw.fetchedAtMs, bundle: raw.bundle as LiveMarketOddsBundle };
  } catch {
    return null;
  }
}

function writeDiskCache(cacheKey: string, fetchedAtMs: number, bundle: LiveMarketOddsBundle): void {
  try {
    fs.mkdirSync(path.dirname(DISK_CACHE_PATH), { recursive: true });
    fs.writeFileSync(DISK_CACHE_PATH, JSON.stringify({ key: cacheKey, fetchedAtMs, bundle }), 'utf8');
  } catch {
    // Non-fatal on read-only / ephemeral hosts (e.g., AI Studio / Cloud Run)
  }
}

/**
 * Fetches upcoming EPL pre-deadline 1X2 (h2h) + totals (2.5) odds via The Odds API.
 * Strictly filters to matches whose commence_time is in the future (pre-kickoff).
 */
export async function fetchLiveEplMarketOdds(forceRefresh = false): Promise<LiveMarketOddsBundle | null> {
  const apiKey = process.env.ODDS_API_KEY?.trim();
  if (!apiKey) return null;

  const region = process.env.ODDS_API_REGION?.trim() || 'eu';
  const sport = process.env.ODDS_API_SPORT?.trim() || 'soccer_epl';
  const cacheKey = `${sport}:${region}`;

  const nowCheckMs = Date.now();
  if (liveOddsCache && liveOddsCache.key === cacheKey && shouldReuseCachedOdds(liveOddsCache.fetchedAtMs, nowCheckMs, forceRefresh)) {
    return liveOddsCache.bundle;
  }
  const disk = readDiskCache(cacheKey);
  if (disk && shouldReuseCachedOdds(disk.fetchedAtMs, nowCheckMs, forceRefresh)) {
    liveOddsCache = { key: cacheKey, fetchedAtMs: disk.fetchedAtMs, bundle: disk.bundle };
    return disk.bundle;
  }

  const url =
    `https://api.the-odds-api.com/v4/sports/${encodeURIComponent(sport)}/odds/` +
    `?apiKey=${encodeURIComponent(apiKey)}&regions=${encodeURIComponent(region)}&markets=h2h,totals&oddsFormat=decimal`;

  try {
    const res = await fetch(url, {
      headers: { Accept: 'application/json' },
      signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
    });
    if (!res.ok) return null;
    const creditsRemaining = parseCreditsRemainingHeader(res.headers.get('x-requests-remaining'));
    const raw = (await res.json()) as any[];
    if (!Array.isArray(raw)) return null;

    const nowMs = Date.now();
    const fetchedAt = new Date(nowMs).toISOString();
    const fixtures: LiveFixtureMarketOdds[] = [];
    for (const ev of raw) {
      const commenceMs = Date.parse(String(ev?.commence_time ?? ''));
      if (!Number.isFinite(commenceMs) || commenceMs <= nowMs) continue; // strictly pre-kickoff only
      const homeTeam = String(ev?.home_team ?? '').trim();
      const awayTeam = String(ev?.away_team ?? '').trim();
      if (!homeTeam || !awayTeam) continue;

      const solved = computeSharpWeightedMarketLambdas(ev?.bookmakers ?? [], homeTeam, awayTeam, -0.065);
      if (!solved) continue;
      fixtures.push({
        homeTeam,
        awayTeam,
        commenceTime: String(ev.commence_time),
        bookmakerCount: solved.bookmakerCount,
        bookmakers: solved.bookmakerKeys,
        fetchedAt,
        lambdas: solved.lambdas,
      });
    }

    const bundle: LiveMarketOddsBundle = { fixtures, fetchedAt, region, creditsRemaining };
    liveOddsCache = { key: cacheKey, fetchedAtMs: nowMs, bundle };
    writeDiskCache(cacheKey, nowMs, bundle);
    return bundle;
  } catch {
    return null;
  }
}
