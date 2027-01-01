/**
 * Canonical team-name alias mapper connecting external bookmaker feeds
 * (e.g., The Odds API) to live FPL bootstrap teams & fixtures.
 */
export interface FplTeamRef {
  id: number;
  name: string;
  shortName: string;
}

export interface FplFixtureRef {
  id: number;
  event: number | null;
  teamH: number;
  teamA: number;
  kickoffTime: string | null;
}

export interface OddsFixtureRef {
  homeTeam: string;
  awayTeam: string;
  commenceTime: string;
}

const CANONICAL_ALIASES: Record<string, string> = {
  arsenal: 'arsenal',
  'arsenal fc': 'arsenal',
  'aston villa': 'aston villa',
  'aston villa fc': 'aston villa',
  bournemouth: 'bournemouth',
  'afc bournemouth': 'bournemouth',
  brentford: 'brentford',
  'brentford fc': 'brentford',
  brighton: 'brighton',
  'brighton and hove albion': 'brighton',
  'brighton hove albion': 'brighton',
  'brighton & hove albion': 'brighton',
  burnley: 'burnley',
  'burnley fc': 'burnley',
  chelsea: 'chelsea',
  'chelsea fc': 'chelsea',
  'crystal palace': 'crystal palace',
  everton: 'everton',
  'everton fc': 'everton',
  fulham: 'fulham',
  'fulham fc': 'fulham',
  ipswich: 'ipswich',
  'ipswich town': 'ipswich',
  leeds: 'leeds',
  'leeds united': 'leeds',
  'leeds utd': 'leeds',
  leicester: 'leicester',
  'leicester city': 'leicester',
  liverpool: 'liverpool',
  'liverpool fc': 'liverpool',
  luton: 'luton',
  'luton town': 'luton',
  'man city': 'manchester city',
  'manchester city': 'manchester city',
  'manchester city fc': 'manchester city',
  'man utd': 'manchester united',
  'man united': 'manchester united',
  'manchester utd': 'manchester united',
  'manchester united': 'manchester united',
  'manchester united fc': 'manchester united',
  newcastle: 'newcastle',
  'newcastle united': 'newcastle',
  'newcastle utd': 'newcastle',
  'nottm forest': 'nottingham forest',
  'nottingham forest': 'nottingham forest',
  'sheffield utd': 'sheffield united',
  'sheffield united': 'sheffield united',
  southampton: 'southampton',
  'southampton fc': 'southampton',
  sunderland: 'sunderland',
  'sunderland afc': 'sunderland',
  spurs: 'tottenham',
  tottenham: 'tottenham',
  'tottenham hotspur': 'tottenham',
  'west ham': 'west ham',
  'west ham united': 'west ham',
  'west ham utd': 'west ham',
  wolves: 'wolverhampton',
  wolverhampton: 'wolverhampton',
  'wolverhampton wanderers': 'wolverhampton',
};

export function normalizeOddsTeamName(raw: string): string {
  const cleaned = String(raw ?? '')
    .toLowerCase()
    .replace(/['’.]/g, '')
    .replace(/&/g, 'and')
    .replace(/\s+/g, ' ')
    .trim();
  return CANONICAL_ALIASES[cleaned] ?? cleaned;
}

export interface MatchedOddsResult<T extends OddsFixtureRef> {
  byFixtureKey: Map<string, T>; // keyed by `${homeTeamId}-${awayTeamId}`
  byFixtureId: Map<number, T>;
  unmatchedTeams: string[];
}

const MAX_KICKOFF_DIFF_MS = 48 * 3_600_000;

/**
 * Matches external odds fixtures to upcoming FPL fixtures by canonical team names
 * and kickoff proximity (<= 48h when both timestamps exist, avoiding DGW collisions).
 */
export function matchOddsFixtureToFpl<T extends OddsFixtureRef>(
  oddsFixtures: T[],
  fplTeams: FplTeamRef[],
  targetFixtures: FplFixtureRef[],
): MatchedOddsResult<T> {
  const teamIdByCanon = new Map<string, number>();
  for (const t of fplTeams) {
    teamIdByCanon.set(normalizeOddsTeamName(t.name), t.id);
    if (t.shortName) {
      const shortKey = normalizeOddsTeamName(t.shortName);
      if (shortKey && !teamIdByCanon.has(shortKey)) {
        // Keep shortName only if it resolves via explicit alias (e.g., "Spurs" / "Wolves")
        if (CANONICAL_ALIASES[shortKey]) teamIdByCanon.set(CANONICAL_ALIASES[shortKey], t.id);
      }
    }
  }

  const byFixtureKey = new Map<string, T>();
  const byFixtureId = new Map<number, T>();
  const unmatched = new Set<string>();

  for (const odd of oddsFixtures) {
    const hCanon = normalizeOddsTeamName(odd.homeTeam);
    const aCanon = normalizeOddsTeamName(odd.awayTeam);
    const homeId = teamIdByCanon.get(hCanon);
    const awayId = teamIdByCanon.get(aCanon);
    if (homeId === undefined) unmatched.add(odd.homeTeam);
    if (awayId === undefined) unmatched.add(odd.awayTeam);
    if (homeId === undefined || awayId === undefined) continue;

    const oddKoMs = Date.parse(odd.commenceTime);
    const candidates = targetFixtures.filter((f) => f.teamH === homeId && f.teamA === awayId);
    if (candidates.length === 0) continue;

    let bestFx: FplFixtureRef | null = null;
    let bestDist = Infinity;
    for (const fx of candidates) {
      const fxKoMs = fx.kickoffTime ? Date.parse(fx.kickoffTime) : NaN;
      if (Number.isFinite(oddKoMs) && Number.isFinite(fxKoMs)) {
        const dist = Math.abs(oddKoMs - fxKoMs);
        if (dist <= MAX_KICKOFF_DIFF_MS && dist < bestDist) {
          bestDist = dist;
          bestFx = fx;
        }
      } else if (!bestFx) {
        bestFx = fx;
      }
    }
    if (!bestFx) continue;
    byFixtureId.set(bestFx.id, odd);
    byFixtureKey.set(`${homeId}-${awayId}`, odd);
  }

  return {
    byFixtureKey,
    byFixtureId,
    unmatchedTeams: Array.from(unmatched),
  };
}
