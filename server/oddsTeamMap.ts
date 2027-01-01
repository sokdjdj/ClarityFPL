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
  birmingham: 'birmingham',
  'birmingham city': 'birmingham',
  blackburn: 'blackburn',
  'blackburn rovers': 'blackburn',
  'bristol city': 'bristol city',
  charlton: 'charlton',
  'charlton athletic': 'charlton',
  chelsea: 'chelsea',
  'chelsea fc': 'chelsea',
  coventry: 'coventry',
  'coventry city': 'coventry',
  'crystal palace': 'crystal palace',
  derby: 'derby',
  'derby county': 'derby',
  everton: 'everton',
  'everton fc': 'everton',
  fulham: 'fulham',
  'fulham fc': 'fulham',
  hull: 'hull',
  'hull city': 'hull',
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
  middlesbrough: 'middlesbrough',
  millwall: 'millwall',
  newcastle: 'newcastle',
  'newcastle united': 'newcastle',
  'newcastle utd': 'newcastle',
  norwich: 'norwich',
  'norwich city': 'norwich',
  'nottm forest': 'nottingham forest',
  'nottingham forest': 'nottingham forest',
  oxford: 'oxford',
  'oxford united': 'oxford',
  portsmouth: 'portsmouth',
  qpr: 'queens park rangers',
  'queens park rangers': 'queens park rangers',
  'sheffield utd': 'sheffield united',
  'sheffield united': 'sheffield united',
  'sheffield wednesday': 'sheffield wednesday',
  'sheffield wed': 'sheffield wednesday',
  southampton: 'southampton',
  'southampton fc': 'southampton',
  stoke: 'stoke',
  'stoke city': 'stoke',
  sunderland: 'sunderland',
  'sunderland afc': 'sunderland',
  swansea: 'swansea',
  'swansea city': 'swansea',
  spurs: 'tottenham',
  tottenham: 'tottenham',
  'tottenham hotspur': 'tottenham',
  watford: 'watford',
  'west brom': 'west bromwich',
  'west bromwich': 'west bromwich',
  'west bromwich albion': 'west bromwich',
  'west ham': 'west ham',
  'west ham united': 'west ham',
  'west ham utd': 'west ham',
  wolves: 'wolverhampton',
  wolverhampton: 'wolverhampton',
  'wolverhampton wanderers': 'wolverhampton',
  wrexham: 'wrexham',
};

const SUFFIX_RE = /\b(fc|afc|city|united|utd|town|albion|rovers|wanderers|hotspur|athletic|county)\b/g;

function stripClubSuffixes(canon: string): string {
  return canon.replace(SUFFIX_RE, '').replace(/\s+/g, ' ').trim();
}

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
  const strippedCounts = new Map<string, number[]>();
  for (const t of fplTeams) {
    const canon = normalizeOddsTeamName(t.name);
    teamIdByCanon.set(canon, t.id);
    const stripped = stripClubSuffixes(canon);
    if (stripped) {
      const arr = strippedCounts.get(stripped) ?? [];
      arr.push(t.id);
      strippedCounts.set(stripped, arr);
    }
    if (t.shortName) {
      const shortKey = normalizeOddsTeamName(t.shortName);
      if (shortKey && !teamIdByCanon.has(shortKey)) {
        // Keep shortName only if it resolves via explicit alias (e.g., "Spurs" / "Wolves")
        if (CANONICAL_ALIASES[shortKey]) teamIdByCanon.set(CANONICAL_ALIASES[shortKey], t.id);
      }
    }
  }
  const uniqueStripped = new Map<string, number>();
  for (const [k, ids] of strippedCounts.entries()) {
    if (ids.length === 1) uniqueStripped.set(k, ids[0]);
  }
  const resolveTeamId = (rawName: string): number | undefined => {
    const canon = normalizeOddsTeamName(rawName);
    const direct = teamIdByCanon.get(canon);
    if (direct !== undefined) return direct;
    const stripped = stripClubSuffixes(canon);
    return stripped ? uniqueStripped.get(stripped) : undefined;
  };

  const byFixtureKey = new Map<string, T>();
  const byFixtureId = new Map<number, T>();
  const unmatched = new Set<string>();

  for (const odd of oddsFixtures) {
    const homeId = resolveTeamId(odd.homeTeam);
    const awayId = resolveTeamId(odd.awayTeam);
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
