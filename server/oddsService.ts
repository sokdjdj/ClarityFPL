/**
 * Optional Live Bookmaker Odds Adapter (The Odds API).
 * Reads ODDS_API_KEY from .env; gracefully returns null when unset or unavailable.
 */
import { devigOddsPower, solveMarketGoalLambdas, type MarketGoalLambdas } from './oddsModel';

export interface LiveFixtureMarketOdds {
  homeTeam: string;
  awayTeam: string;
  commenceTime: string;
  bookmakerCount: number;
  lambdas: MarketGoalLambdas;
}

const CACHE_TTL_MS = 30 * 60_000;
let liveOddsCache: { fetchedAt: number; data: LiveFixtureMarketOdds[] } | null = null;

function avg(arr: number[]): number {
  return arr.length > 0 ? arr.reduce((s, v) => s + v, 0) / arr.length : 0;
}

/**
 * Fetches upcoming EPL pre-deadline 1X2 (h2h) + totals (2.5) odds via The Odds API.
 * Strictly filters to matches whose commence_time is in the future (pre-kickoff).
 */
export async function fetchLiveEplMarketOdds(forceRefresh = false): Promise<LiveFixtureMarketOdds[] | null> {
  const apiKey = process.env.ODDS_API_KEY?.trim();
  if (!apiKey) return null;

  if (!forceRefresh && liveOddsCache && Date.now() - liveOddsCache.fetchedAt < CACHE_TTL_MS) {
    return liveOddsCache.data;
  }

  const region = process.env.ODDS_API_REGION?.trim() || 'uk';
  const sport = process.env.ODDS_API_SPORT?.trim() || 'soccer_epl';
  const url =
    `https://api.the-odds-api.com/v4/sports/${encodeURIComponent(sport)}/odds/` +
    `?apiKey=${encodeURIComponent(apiKey)}&regions=${encodeURIComponent(region)}&markets=h2h,totals&oddsFormat=decimal`;

  try {
    const res = await fetch(url, { headers: { Accept: 'application/json' } });
    if (!res.ok) return null;
    const raw = (await res.json()) as any[];
    if (!Array.isArray(raw)) return null;

    const nowMs = Date.now();
    const out: LiveFixtureMarketOdds[] = [];
    for (const ev of raw) {
      const commenceMs = Date.parse(String(ev?.commence_time ?? ''));
      if (!Number.isFinite(commenceMs) || commenceMs <= nowMs) continue; // strictly pre-kickoff only
      const homeTeam = String(ev?.home_team ?? '').trim();
      const awayTeam = String(ev?.away_team ?? '').trim();
      if (!homeTeam || !awayTeam) continue;

      const hs: number[] = [];
      const ds: number[] = [];
      const as: number[] = [];
      const overs: number[] = [];
      const unders: number[] = [];
      for (const bm of ev?.bookmakers ?? []) {
        for (const mkt of bm?.markets ?? []) {
          if (mkt?.key === 'h2h') {
            const h = Number(mkt.outcomes?.find((o: any) => o.name === homeTeam)?.price ?? 0);
            const a = Number(mkt.outcomes?.find((o: any) => o.name === awayTeam)?.price ?? 0);
            const d = Number(mkt.outcomes?.find((o: any) => o.name === 'Draw')?.price ?? 0);
            if (h > 1.01 && d > 1.01 && a > 1.01) { hs.push(h); ds.push(d); as.push(a); }
          } else if (mkt?.key === 'totals') {
            const over = Number(mkt.outcomes?.find((o: any) => o.name === 'Over' && Number(o.point) === 2.5)?.price ?? 0);
            const under = Number(mkt.outcomes?.find((o: any) => o.name === 'Under' && Number(o.point) === 2.5)?.price ?? 0);
            if (over > 1.01 && under > 1.01) { overs.push(over); unders.push(under); }
          }
        }
      }
      if (hs.length === 0) continue;
      const p1x2 = devigOddsPower([avg(hs), avg(ds), avg(as)]).probs;
      const pOver = overs.length > 0 ? devigOddsPower([avg(overs), avg(unders)]).probs[0] : null;
      out.push({
        homeTeam,
        awayTeam,
        commenceTime: String(ev.commence_time),
        bookmakerCount: hs.length,
        lambdas: solveMarketGoalLambdas(p1x2[0], p1x2[1], p1x2[2], pOver, -0.065),
      });
    }
    liveOddsCache = { fetchedAt: Date.now(), data: out };
    return out;
  } catch {
    return null;
  }
}
