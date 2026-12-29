import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import type { Position } from '../src/types/fpl';
import { calculateMatchPoints, FPL_2026_27_RULES } from './scoringConfig';
import { computeTeamStrengthsPreDeadline, type FixtureRecord, type HistoricalPlayerMatch, type TeamStrengths } from './predictionEngine';

export interface MultiSeasonPlayerPrior {
  code: number | null;
  normName: string;
  seasonCount: number;
  matches: number;
  minutes: number;
  starts: number;
  played60Plus: number;
  totalPoints2026: number;
  goals?: number;
  xG: number;
  xA: number;
  xGC: number;
  defCon: number;
  defConAvailable: boolean;
  bps: number;
  saves: number;
  yellowCards: number;
  redCards: number;
  xGPer90: number;
  xAPer90: number;
  xGCPer90: number;
  defConPer90: number | null;
  bpsPer90: number;
  savesPer90: number;
  yellowPer90: number;
  redPer90: number;
  lastPosition: Position;
}

export interface SeasonCoverageRow {
  season: string;
  rows: number;
  players: number;
  withCode: number;
  withDefCon: number;
  withXG: number;
  byPosition: Record<Position, number>;
  defConMismatchFixed: number;
}

export interface MultiSeasonArchiveBundle {
  loadedAt: string;
  sources: string[];
  totalRowsLoaded: number;
  unmatchedWarning: string | null;
  priorsByCode: Map<number, MultiSeasonPlayerPrior>;
  priorsByName: Map<string, MultiSeasonPlayerPrior>;
  defConDispersions: Record<Position, number>;
  rawRowsByPos: Record<Position, { count: number; meanDefCon: number; varDefCon: number }>;
  coverage: SeasonCoverageRow[];
  priorSeasonTeamStrengthsByCode?: Map<number, TeamStrengths>;
}

export interface SeasonWalkForwardDataset {
  season: string;
  teamIds: number[];
  fixtures: FixtureRecord[];
  allMatches: HistoricalPlayerMatch[]; // playerId is persistent FPL code
  playerNamesByCode: Map<number, string>;
  maxGW: number;
  defConDispersions: Record<Position, number>;
}

export const VAASTAV_COMMIT_SHA = '7ca01d3821a68ced454cd1f2195be40ed697629b';
export const FORBIDDEN_ARCHIVE_COLUMNS = ['xp'] as const;

export function verifyArchiveSha256(text: string, expectedSha256: string, label: string): void {
  const actual = crypto.createHash('sha256').update(text, 'utf8').digest('hex');
  if (actual !== expectedSha256) {
    throw new Error(
      `Archive checksum mismatch for ${label}: expected ${expectedSha256}, got ${actual} (pinned SHA ${VAASTAV_COMMIT_SHA})`,
    );
  }
}

export function assertNoIngestedForbiddenColumns(usedColumns: string[]): void {
  const forbidden = new Set<string>(FORBIDDEN_ARCHIVE_COLUMNS);
  for (const col of usedColumns) {
    if (forbidden.has(col.trim().toLowerCase())) {
      throw new Error(`Forbidden leakage column "${col}" must never be ingested from historical archives.`);
    }
  }
}

const SEASON_URLS: Array<{
  season: string;
  gwUrl: string;
  gwSha256: string;
  playersUrl: string;
  playersSha256: string;
  fixturesUrl: string;
  fixturesSha256: string;
  teamsUrl: string;
  teamsSha256: string;
  seasonWeight: number;
}> = [
  {
    season: '2025/26',
    gwUrl: `https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/${VAASTAV_COMMIT_SHA}/data/2025-26/gws/merged_gw.csv`,
    gwSha256: '0d09f1f1cb1b5520ec8e2f25238aa652efe2a263d8ca7cb2b6538b27bf86727d',
    playersUrl: `https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/${VAASTAV_COMMIT_SHA}/data/2025-26/players_raw.csv`,
    playersSha256: '412ce0172016f8f98f25177dc6de9f3cd2a8ec7a6135f9aa638d7fdee784d67b',
    fixturesUrl: `https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/${VAASTAV_COMMIT_SHA}/data/2025-26/fixtures.csv`,
    fixturesSha256: '2d7e3950d346df14ca486cb09e9b9ba406d37d943775244eed06cdc021ffb3a9',
    teamsUrl: `https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/${VAASTAV_COMMIT_SHA}/data/2025-26/teams.csv`,
    teamsSha256: 'b29df099cb0ad25413e284e53116099b0e0496874f99743dbc0870d8241b46c5',
    seasonWeight: 1.0,
  },
  {
    season: '2024/25',
    gwUrl: `https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/${VAASTAV_COMMIT_SHA}/data/2024-25/gws/merged_gw.csv`,
    gwSha256: '5bbbcba6353b4c72ad273adcc8e3aa451946a826564679788f45b1cb3325b84e',
    playersUrl: `https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/${VAASTAV_COMMIT_SHA}/data/2024-25/players_raw.csv`,
    playersSha256: '75686051b265cbe7755ac71213ecaad21b26ee1cc46a8bafbba19c39ce894b05',
    fixturesUrl: `https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/${VAASTAV_COMMIT_SHA}/data/2024-25/fixtures.csv`,
    fixturesSha256: 'ce696e187569ca7c45da2562811d3c38f525b58e65575531be37bebd0769ee28',
    teamsUrl: `https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/${VAASTAV_COMMIT_SHA}/data/2024-25/teams.csv`,
    teamsSha256: 'd10a6db8feca6db9e44a3ba50b15168396667ea387fee9235d6b211c7f598c3b',
    seasonWeight: 0.55,
  },
];

const CACHE_DIR = path.resolve(process.cwd(), '.cache');
const CACHE_FILE = path.join(CACHE_DIR, 'fpl-multiseason-priors-v4.json');
const WF_2526_CACHE_FILE = path.join(CACHE_DIR, 'fpl-2025-26-walkforward-v3.json');
const WF_2526_LEGACY_CACHE_FILE = path.join(CACHE_DIR, 'fpl-2025-26-walkforward-v2.json');
const CACHE_TTL_MS = 24 * 60 * 60 * 1000;

let memoryBundle: MultiSeasonArchiveBundle | null = null;
let inflightPromise: Promise<MultiSeasonArchiveBundle> | null = null;

export function normalizePlayerName(name: string): string {
  return String(name ?? '')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-zA-Z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .toLowerCase();
}

export function rebuildDefCon(pos: Position, cbi: number, tackles: number, recoveries: number): number {
  if (pos === 'GKP') return 0;
  // DEF strictly counts CBIT (clearances, blocks, interceptions, tackles) — never recoveries!
  if (pos === 'DEF') return Math.max(0, cbi) + Math.max(0, tackles);
  return Math.max(0, cbi) + Math.max(0, tackles) + Math.max(0, recoveries);
}

/**
 * Computes within-player Negative Binomial dispersion alpha_pos using sample moments
 * over players with >=4 appearances of 60+ mins, explicitly excluding absent seasons (hasDefCon = false).
 * Avoids pooling between-player tactical variance into match-to-match overdispersion.
 */
export function computeWithinPlayerDefConDispersions(
  rows: Array<{ playerKey: string; position: Position; minutes: number; defCon: number; hasDefCon: boolean }>,
): Record<Position, number> {
  const fallback: Record<Position, number> = { GKP: 0.01, DEF: 0.054, MID: 0.051, FWD: 0.05 };
  const out: Record<Position, number> = { ...fallback };

  for (const pos of ['DEF', 'MID', 'FWD'] as Position[]) {
    const byPlayer = new Map<string, number[]>();
    for (const r of rows) {
      if (!r.hasDefCon || r.position !== pos || r.minutes < 60) continue;
      const arr = byPlayer.get(r.playerKey);
      if (arr) arr.push(r.defCon);
      else byPlayer.set(r.playerKey, [r.defCon]);
    }
    let num = 0;
    let den = 0;
    for (const vals of byPlayer.values()) {
      const ni = vals.length;
      if (ni < 4) continue;
      const mui = vals.reduce((s, v) => s + v, 0) / ni;
      if (mui <= 0.5) continue;
      const s2 = vals.reduce((s, v) => s + (v - mui) ** 2, 0) / (ni - 1);
      num += (ni - 1) * (s2 - mui);
      den += (ni - 1) * mui * mui;
    }
    if (den > 1) {
      out[pos] = Number(Math.max(0.01, Math.min(0.65, num / den)).toFixed(3));
    }
  }
  return out;
}

function parseCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      inQuotes = !inQuotes;
    } else if (ch === ',' && !inQuotes) {
      out.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out;
}

function parsePos(raw: string): Position | null {
  const u = String(raw ?? '').trim().toUpperCase();
  if (u === 'GK' || u === 'GKP') return 'GKP';
  if (u === 'DEF') return 'DEF';
  if (u === 'MID') return 'MID';
  if (u === 'FWD') return 'FWD';
  return null;
}

async function fetchTextSafe(url: string, timeoutMs = 18_000): Promise<string | null> {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const res = await fetch(url, { signal: controller.signal });
    clearTimeout(timer);
    if (!res.ok) return null;
    return await res.text();
  } catch {
    return null;
  }
}

async function fetchTextVerified(url: string, expectedSha256: string, label: string, timeoutMs = 20_000): Promise<string | null> {
  const text = await fetchTextSafe(url, timeoutMs);
  if (text === null) return null;
  verifyArchiveSha256(text, expectedSha256, label);
  return text;
}

function parseElementCodeMap(playersCsv: string | null): Map<number, { code: number; name: string; team: number }> {
  const out = new Map<number, { code: number; name: string; team: number }>();
  if (!playersCsv) return out;
  const lines = playersCsv.split(/\r?\n/);
  if (lines.length < 2) return out;
  const header = parseCsvLine(lines[0]).map((h) => h.trim());
  const iId = header.indexOf('id');
  const iCode = header.indexOf('code');
  const iFirst = header.indexOf('first_name');
  const iSecond = header.indexOf('second_name');
  const iTeam = header.indexOf('team');
  if (iId < 0 || iCode < 0) return out;
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i]) continue;
    const cols = parseCsvLine(lines[i]);
    const id = Number(cols[iId]);
    const code = Number(cols[iCode]);
    if (!Number.isFinite(id) || !Number.isFinite(code) || code <= 0) continue;
    out.set(id, {
      code,
      name: `${cols[iFirst] ?? ''} ${cols[iSecond] ?? ''}`.trim(),
      team: iTeam >= 0 ? Number(cols[iTeam] ?? 0) : 0,
    });
  }
  return out;
}

function serializeBundle(b: MultiSeasonArchiveBundle) {
  return {
    loadedAt: b.loadedAt,
    sources: b.sources,
    totalRowsLoaded: b.totalRowsLoaded,
    unmatchedWarning: b.unmatchedWarning,
    defConDispersions: b.defConDispersions,
    rawRowsByPos: b.rawRowsByPos,
    coverage: b.coverage,
    priorsByCode: Array.from(b.priorsByCode.entries()),
    priorsByName: Array.from(b.priorsByName.entries()),
    priorSeasonTeamStrengthsByCode: Array.from(b.priorSeasonTeamStrengthsByCode?.entries() ?? []),
  };
}

function deserializeBundle(raw: any): MultiSeasonArchiveBundle | null {
  if (!raw || !Array.isArray(raw.priorsByCode) || !raw.defConDispersions) return null;
  const loadedAtMs = new Date(raw.loadedAt).getTime();
  if (!Number.isFinite(loadedAtMs) || Date.now() - loadedAtMs > CACHE_TTL_MS) return null;
  return {
    loadedAt: String(raw.loadedAt),
    sources: Array.isArray(raw.sources) ? raw.sources : [],
    totalRowsLoaded: Number(raw.totalRowsLoaded ?? 0),
    unmatchedWarning: raw.unmatchedWarning ?? null,
    priorsByCode: new Map<number, MultiSeasonPlayerPrior>(raw.priorsByCode),
    priorsByName: new Map<string, MultiSeasonPlayerPrior>(raw.priorsByName ?? []),
    defConDispersions: raw.defConDispersions,
    rawRowsByPos: raw.rawRowsByPos,
    coverage: Array.isArray(raw.coverage) ? raw.coverage : [],
    priorSeasonTeamStrengthsByCode: new Map<number, TeamStrengths>(raw.priorSeasonTeamStrengthsByCode ?? []),
  };
}

function buildEmptyBundle(reason: string): MultiSeasonArchiveBundle {
  return {
    loadedAt: new Date().toISOString(),
    sources: ['2026/27 (live official FPL API)'],
    totalRowsLoaded: 0,
    unmatchedWarning: reason,
    priorsByCode: new Map(),
    priorsByName: new Map(),
    defConDispersions: { GKP: 0.01, DEF: 0.054, MID: 0.051, FWD: 0.05 },
    rawRowsByPos: {
      GKP: { count: 0, meanDefCon: 0, varDefCon: 0 },
      DEF: { count: 0, meanDefCon: 0, varDefCon: 0 },
      MID: { count: 0, meanDefCon: 0, varDefCon: 0 },
      FWD: { count: 0, meanDefCon: 0, varDefCon: 0 },
    },
    coverage: [],
  };
}

export interface SeasonSourceText {
  season: string;
  seasonWeight: number;
  gwText: string | null;
  playersText: string | null;
  fixturesText?: string | null;
  teamsText?: string | null;
  /** Build prior-season team strengths (keyed by persistent team code) from this season's fixtures. */
  computeTeamStrengths?: boolean;
}

async function fetchAndParseArchives(): Promise<MultiSeasonArchiveBundle> {
  try {
    if (fs.existsSync(CACHE_FILE)) {
      const parsed = JSON.parse(fs.readFileSync(CACHE_FILE, 'utf8'));
      const restored = deserializeBundle(parsed);
      if (restored && restored.totalRowsLoaded > 0) return restored;
    }
  } catch {
    // Refetch on corrupt cache
  }

  const inputs: SeasonSourceText[] = [];
  for (let si = 0; si < SEASON_URLS.length; si++) {
    const cfg = SEASON_URLS[si];
    const isLatest = si === 0;
    const [gwText, playersText, fixturesText, teamsText] = await Promise.all([
      fetchTextVerified(cfg.gwUrl, cfg.gwSha256, `${cfg.season} merged_gw.csv`),
      fetchTextVerified(cfg.playersUrl, cfg.playersSha256, `${cfg.season} players_raw.csv`),
      isLatest ? fetchTextVerified(cfg.fixturesUrl, cfg.fixturesSha256, `${cfg.season} fixtures.csv`) : Promise.resolve(null),
      isLatest ? fetchTextVerified(cfg.teamsUrl, cfg.teamsSha256, `${cfg.season} teams.csv`) : Promise.resolve(null),
    ]);
    inputs.push({ season: cfg.season, seasonWeight: cfg.seasonWeight, gwText, playersText, fixturesText, teamsText, computeTeamStrengths: isLatest });
  }

  const bundle = buildMultiSeasonBundleFromTexts(inputs, ['2026/27 (live official FPL API)']);
  if (bundle.totalRowsLoaded > 0) {
    try {
      fs.mkdirSync(CACHE_DIR, { recursive: true });
      fs.writeFileSync(CACHE_FILE, JSON.stringify(serializeBundle(bundle)), 'utf8');
    } catch {
      // Non-fatal
    }
  }
  return bundle;
}

/**
 * Pure (no I/O) multi-season prior builder. Used by live serving (fetched vaastav CSVs) and by the
 * offline leak-free evaluation harness (local CSVs from seasons strictly before the evaluated season).
 */
export function buildMultiSeasonBundleFromTexts(
  inputs: SeasonSourceText[],
  baseSources: string[] = [],
): MultiSeasonArchiveBundle {
  interface Agg {
    code: number | null;
    normName: string;
    seasons: Set<string>;
    wMatches: number;
    wMinutes: number;
    wStarts: number;
    w60: number;
    wPts26: number;
    wGoals: number;
    wXG: number;
    wXA: number;
    wXGC: number;
    wDefCon: number;
    wDefConMinMass: number;
    wBPS: number;
    wSaves: number;
    wYellow: number;
    wRed: number;
    lastPosition: Position;
  }

  const aggByCode = new Map<number, Agg>();
  const aggByName = new Map<string, Agg>();
  const sources: string[] = [...baseSources];
  const coverage: SeasonCoverageRow[] = [];
  let totalRowsLoaded = 0;
  let priorSeasonTeamStrengthsByCode = new Map<number, TeamStrengths>();

  const dcStats: Record<Position, { n: number; sum: number; sumSq: number }> = {
    GKP: { n: 0, sum: 0, sumSq: 0 },
    DEF: { n: 0, sum: 0, sumSq: 0 },
    MID: { n: 0, sum: 0, sumSq: 0 },
    FWD: { n: 0, sum: 0, sumSq: 0 },
  };
  const dcRows: Array<{ playerKey: string; position: Position; minutes: number; defCon: number; hasDefCon: boolean }> = [];

  for (const cfg of inputs) {
    const { gwText, playersText } = cfg;
    const fixturesText = cfg.fixturesText ?? null;
    const teamsText = cfg.teamsText ?? null;
    if (!gwText) continue;

    // Build prior-season team strengths keyed by persistent FPL team code for early-season carryover
    if (cfg.computeTeamStrengths && fixturesText && teamsText) {
      const tLines = teamsText.split(/\r?\n/);
      const th = parseCsvLine(tLines[0] ?? '').map((h) => h.trim());
      const iTId = th.indexOf('id');
      const iTCode = th.indexOf('code');
      const codeByTeamId = new Map<number, number>();
      if (iTId >= 0 && iTCode >= 0) {
        for (let i = 1; i < tLines.length; i++) {
          if (!tLines[i]) continue;
          const tc = parseCsvLine(tLines[i]);
          const tid = Number(tc[iTId]);
          const tcode = Number(tc[iTCode]);
          if (Number.isFinite(tid) && Number.isFinite(tcode) && tcode > 0) codeByTeamId.set(tid, tcode);
        }
      }
      const fLines = fixturesText.split(/\r?\n/);
      const fh = parseCsvLine(fLines[0] ?? '').map((h) => h.trim());
      const fc = (n: string) => fh.indexOf(n);
      const priorFixtures: FixtureRecord[] = [];
      const priorTeamIds = new Set<number>();
      for (let i = 1; i < fLines.length; i++) {
        if (!fLines[i]) continue;
        const colsF = parseCsvLine(fLines[i]);
        const id = Number(colsF[fc('id')]);
        const teamH = Number(colsF[fc('team_h')]);
        const teamA = Number(colsF[fc('team_a')]);
        if (!Number.isFinite(id) || !Number.isFinite(teamH) || !Number.isFinite(teamA)) continue;
        priorTeamIds.add(teamH);
        priorTeamIds.add(teamA);
        priorFixtures.push({
          id,
          event: colsF[fc('event')] !== '' ? Number(colsF[fc('event')]) : null,
          teamH,
          teamA,
          teamHScore: colsF[fc('team_h_score')] !== '' ? Number(colsF[fc('team_h_score')]) : null,
          teamAScore: colsF[fc('team_a_score')] !== '' ? Number(colsF[fc('team_a_score')]) : null,
          teamHDifficulty: Number(colsF[fc('team_h_difficulty')] || 3),
          teamADifficulty: Number(colsF[fc('team_a_difficulty')] || 3),
          finished: colsF[fc('finished')] === 'True' || colsF[fc('finished')] === 'true',
          started: colsF[fc('started')] === 'True' || colsF[fc('started')] === 'true',
          kickoffTime: colsF[fc('kickoff_time')] || null,
        });
      }
      if (priorFixtures.length > 0 && codeByTeamId.size > 0) {
        const strById = computeTeamStrengthsPreDeadline(priorFixtures, 39, Array.from(priorTeamIds), 0.96);
        const mapped = new Map<number, TeamStrengths>();
        for (const [tid, str] of strById.entries()) {
          const tcode = codeByTeamId.get(tid);
          if (tcode) mapped.set(tcode, str);
        }
        priorSeasonTeamStrengthsByCode = mapped;
      }
    }

    const codeByElement = parseElementCodeMap(playersText);
    const lines = gwText.split(/\r?\n/);
    if (lines.length < 2) continue;

    const header = parseCsvLine(lines[0]).map((h) => h.trim());
    const col = (name: string) => header.indexOf(name);

    const iEl = col('element');
    const iName = col('name');
    const iPos = col('position');
    const iMins = col('minutes');
    const iStarts = col('starts');
    const iGoals = col('goals_scored');
    const iAssists = col('assists');
    const iCS = col('clean_sheets');
    const iGC = col('goals_conceded');
    const iSaves = col('saves');
    const iPenSaved = col('penalties_saved');
    const iPenMissed = col('penalties_missed');
    const iOG = col('own_goals');
    const iYellow = col('yellow_cards');
    const iRed = col('red_cards');
    const iBonus = col('bonus');
    const iBps = col('bps');
    const iXG = col('expected_goals');
    const iXA = col('expected_assists');
    const iXGC = col('expected_goals_conceded');
    const iCBI = col('clearances_blocks_interceptions');
    const iTackles = col('tackles');
    const iRecoveries = col('recoveries');
    const iRawDC = col('defensive_contribution');

    if (iName < 0 || iPos < 0 || iMins < 0) continue;
    const hasRawDefCon = iCBI >= 0 && iTackles >= 0 && iRecoveries >= 0;

    let seasonRows = 0;
    let withCode = 0;
    let withDefCon = 0;
    let withXG = 0;
    let defConMismatchFixed = 0;
    const uniquePlayers = new Set<string>();
    const seenElFx = new Set<string>();
    const iFixture = col('fixture');
    const byPosition: Record<Position, number> = { GKP: 0, DEF: 0, MID: 0, FWD: 0 };

    for (let i = 1; i < lines.length; i++) {
      const line = lines[i];
      if (!line) continue;
      const cols = parseCsvLine(line);
      const pos = parsePos(cols[iPos]);
      if (!pos) continue;

      const normName = normalizePlayerName(cols[iName]);
      if (!normName) continue;
      const elId = iEl >= 0 ? Number(cols[iEl]) : -1;
      if (iEl >= 0 && iFixture >= 0) {
        const dedupKey = `${elId}:${cols[iFixture]}`;
        if (seenElFx.has(dedupKey)) continue;
        seenElFx.add(dedupKey);
      }
      const code = codeByElement.get(elId)?.code ?? null;
      if (code !== null) withCode++;
      uniquePlayers.add(code !== null ? `c:${code}` : `n:${normName}`);
      byPosition[pos]++;

      const minutes = Number(cols[iMins] ?? 0);
      const starts = Number(cols[iStarts] ?? 0) > 0 ? 1 : 0;
      const goals = Number(cols[iGoals] ?? 0);
      const assists = Number(cols[iAssists] ?? 0);
      const cs = Number(cols[iCS] ?? 0) > 0;
      const gc = Number(cols[iGC] ?? 0);
      const saves = Number(cols[iSaves] ?? 0);
      const penSaved = Number(cols[iPenSaved] ?? 0);
      const penMissed = Number(cols[iPenMissed] ?? 0);
      const og = Number(cols[iOG] ?? 0);
      const yellow = Number(cols[iYellow] ?? 0);
      const red = Number(cols[iRed] ?? 0);
      const bonus = Number(cols[iBonus] ?? 0);
      const bps = Number(cols[iBps] ?? 0);
      const xG = iXG >= 0 ? Number(cols[iXG] ?? 0) : 0;
      const xA = iXA >= 0 ? Number(cols[iXA] ?? 0) : 0;
      const xGC = iXGC >= 0 ? Number(cols[iXGC] ?? 0) : 0;
      if (iXG >= 0 && cols[iXG] !== '') withXG++;

      // Rebuild defensive contribution strictly from separate raw actions (never trusting DEF recoveries)
      let defCon = 0;
      if (hasRawDefCon) {
        defCon = rebuildDefCon(
          pos,
          Number(cols[iCBI] ?? 0),
          Number(cols[iTackles] ?? 0),
          Number(cols[iRecoveries] ?? 0),
        );
        withDefCon++;
        if (iRawDC >= 0 && pos === 'DEF' && minutes > 0) {
          const rawVal = Number(cols[iRawDC] ?? 0);
          if (Math.abs(rawVal - defCon) > 0.1) defConMismatchFixed++;
        }
      }

      const pts26 = calculateMatchPoints(
        {
          position: pos,
          minutes,
          goalsScored: goals,
          assists,
          cleanSheet: cs,
          saves,
          penaltiesSaved: penSaved,
          goalsConceded: gc,
          penaltiesMissed: penMissed,
          ownGoals: og,
          yellowCards: yellow,
          redCards: red,
          bonus,
          defensiveContribution: hasRawDefCon ? defCon : 0,
        },
        FPL_2026_27_RULES,
      );

      const makeEmpty = (): Agg => ({
        code,
        normName,
        seasons: new Set(),
        wMatches: 0,
        wMinutes: 0,
        wStarts: 0,
        w60: 0,
        wPts26: 0,
        wGoals: 0,
        wXG: 0,
        wXA: 0,
        wXGC: 0,
        wDefCon: 0,
        wDefConMinMass: 0,
        wBPS: 0,
        wSaves: 0,
        wYellow: 0,
        wRed: 0,
        lastPosition: pos,
      });

      const addInto = (agg: Agg) => {
        const sw = cfg.seasonWeight;
        agg.seasons.add(cfg.season);
        agg.lastPosition = pos;
        agg.wMatches += sw;
        agg.wMinutes += sw * minutes;
        agg.wStarts += sw * starts;
        agg.w60 += sw * (minutes >= 60 ? 1 : 0);
        agg.wPts26 += sw * pts26;
        if (minutes > 0) {
          agg.wGoals += sw * goals;
          agg.wXG += sw * xG;
          agg.wXA += sw * xA;
          agg.wXGC += sw * xGC;
          agg.wBPS += sw * bps;
          agg.wSaves += sw * saves;
          agg.wYellow += sw * yellow;
          agg.wRed += sw * red;
          if (hasRawDefCon) {
            agg.wDefCon += sw * defCon;
            agg.wDefConMinMass += sw * (minutes / 90);
          }
        }
      };

      if (code !== null) {
        let a = aggByCode.get(code);
        if (!a) {
          a = makeEmpty();
          aggByCode.set(code, a);
        }
        addInto(a);
      }
      let aName = aggByName.get(normName);
      if (!aName) {
        aName = makeEmpty();
        aggByName.set(normName, aName);
      }
      addInto(aName);

      if (hasRawDefCon && minutes >= 60 && pos !== 'GKP') {
        dcStats[pos].n++;
        dcStats[pos].sum += defCon;
        dcStats[pos].sumSq += defCon * defCon;
      }
      dcRows.push({
        playerKey: code !== null ? `c:${code}` : `n:${normName}`,
        position: pos,
        minutes,
        defCon,
        hasDefCon: hasRawDefCon,
      });

      seasonRows++;
    }

    totalRowsLoaded += seasonRows;
    coverage.push({
      season: cfg.season,
      rows: seasonRows,
      players: uniquePlayers.size,
      withCode,
      withDefCon,
      withXG,
      byPosition,
      defConMismatchFixed,
    });
    sources.push(
      `${cfg.season} (vaastav · ${seasonRows.toLocaleString()} rows · code-matched · ${hasRawDefCon ? 'rebuilt CBIT/CBIRT' : 'xG/xA/mins priors, pre-Def-Con rule'})`,
    );
  }

  if (totalRowsLoaded === 0) {
    return buildEmptyBundle('Historical archive unreachable — running 2026/27 live FPL API data only.');
  }

  const rawRowsByPos: Record<Position, { count: number; meanDefCon: number; varDefCon: number }> = {
    GKP: { count: 0, meanDefCon: 0, varDefCon: 0 },
    DEF: { count: 0, meanDefCon: 0, varDefCon: 0 },
    MID: { count: 0, meanDefCon: 0, varDefCon: 0 },
    FWD: { count: 0, meanDefCon: 0, varDefCon: 0 },
  };
  const defConDispersions = computeWithinPlayerDefConDispersions(dcRows);

  for (const pos of ['DEF', 'MID', 'FWD'] as Position[]) {
    const st = dcStats[pos];
    if (st.n >= 100) {
      const mean = st.sum / st.n;
      const variance = Math.max(mean, st.sumSq / st.n - mean * mean);
      rawRowsByPos[pos] = {
        count: st.n,
        meanDefCon: Number(mean.toFixed(2)),
        varDefCon: Number(variance.toFixed(2)),
      };
    }
  }

  const toPrior = (agg: Agg): MultiSeasonPlayerPrior | null => {
    const minMass = agg.wMinutes / 90;
    if (minMass < 0.5) return null;
    return {
      code: agg.code,
      normName: agg.normName,
      seasonCount: agg.seasons.size,
      matches: Math.round(agg.wMatches),
      minutes: Math.round(agg.wMinutes),
      starts: Math.round(agg.wStarts),
      played60Plus: Math.round(agg.w60),
      totalPoints2026: Number(agg.wPts26.toFixed(1)),
      goals: Number(agg.wGoals.toFixed(2)),
      xG: Number(agg.wXG.toFixed(2)),
      xA: Number(agg.wXA.toFixed(2)),
      xGC: Number(agg.wXGC.toFixed(2)),
      defCon: Number(agg.wDefCon.toFixed(1)),
      defConAvailable: agg.wDefConMinMass > 0,
      bps: Number(agg.wBPS.toFixed(1)),
      saves: Number(agg.wSaves.toFixed(1)),
      yellowCards: Number(agg.wYellow.toFixed(2)),
      redCards: Number(agg.wRed.toFixed(2)),
      xGPer90: Number((agg.wXG / minMass).toFixed(3)),
      xAPer90: Number((agg.wXA / minMass).toFixed(3)),
      xGCPer90: Number((agg.wXGC / minMass).toFixed(3)),
      defConPer90: agg.wDefConMinMass > 0.5 ? Number((agg.wDefCon / agg.wDefConMinMass).toFixed(2)) : null,
      bpsPer90: Number((agg.wBPS / minMass).toFixed(2)),
      savesPer90: Number((agg.wSaves / minMass).toFixed(2)),
      yellowPer90: Number((agg.wYellow / minMass).toFixed(3)),
      redPer90: Number((agg.wRed / minMass).toFixed(4)),
      lastPosition: agg.lastPosition,
    };
  };

  const priorsByCode = new Map<number, MultiSeasonPlayerPrior>();
  for (const [code, agg] of aggByCode.entries()) {
    const p = toPrior(agg);
    if (p) priorsByCode.set(code, p);
  }
  const priorsByName = new Map<string, MultiSeasonPlayerPrior>();
  for (const [name, agg] of aggByName.entries()) {
    const p = toPrior(agg);
    if (p) priorsByName.set(name, p);
  }

  const bundle: MultiSeasonArchiveBundle = {
    loadedAt: new Date().toISOString(),
    sources,
    totalRowsLoaded,
    unmatchedWarning: null,
    priorsByCode,
    priorsByName,
    defConDispersions,
    rawRowsByPos,
    coverage,
    priorSeasonTeamStrengthsByCode,
  };
  return bundle;
}

export async function getMultiSeasonPriors(forceRefresh = false): Promise<MultiSeasonArchiveBundle> {
  if (!forceRefresh && memoryBundle) return memoryBundle;
  if (!forceRefresh && inflightPromise) return inflightPromise;

  inflightPromise = fetchAndParseArchives()
    .then((bundle) => {
      memoryBundle = bundle;
      inflightPromise = null;
      return bundle;
    })
    .catch(() => {
      inflightPromise = null;
      const empty = buildEmptyBundle('Historical archive fetch failed; running 2026/27 live data only.');
      memoryBundle = empty;
      return empty;
    });

  return inflightPromise;
}

/**
 * Loads full 2025/26 season fixtures + player-match rows (keyed by persistent FPL `code`)
 * for leak-free Stage 4/5 multi-season walk-forward evaluation and ablation.
 */
export async function getSeason202526WalkForwardDataset(): Promise<SeasonWalkForwardDataset | null> {
  try {
    if (fs.existsSync(WF_2526_CACHE_FILE)) {
      const parsed = JSON.parse(fs.readFileSync(WF_2526_CACHE_FILE, 'utf8'));
      if (parsed && Array.isArray(parsed.allMatches) && parsed.allMatches.length > 5000) {
        return {
          ...parsed,
          playerNamesByCode: new Map<number, string>(parsed.playerNamesByCode ?? []),
        };
      }
    }
  } catch {
    // Refetch on corrupt cache
  }

  const localGwPath = path.join(CACHE_DIR, 'vaastav-2526-gw.csv');
  const localPlayersPath = path.join(CACHE_DIR, 'vaastav-2526-players.csv');
  const localFixturesPath = path.join(CACHE_DIR, 'vaastav-2526-fixtures.csv');
  const hasLocal2526 =
    fs.existsSync(localGwPath) && fs.existsSync(localPlayersPath) && fs.existsSync(localFixturesPath);

  const cfg = SEASON_URLS[0];
  let gwText: string | null = null;
  let playersText: string | null = null;
  let fixturesText: string | null = null;

  if (hasLocal2526) {
    gwText = fs.readFileSync(localGwPath, 'utf8');
    playersText = fs.readFileSync(localPlayersPath, 'utf8');
    fixturesText = fs.readFileSync(localFixturesPath, 'utf8');
    verifyArchiveSha256(gwText, cfg.gwSha256, 'local 2025/26 merged_gw.csv');
    verifyArchiveSha256(playersText, cfg.playersSha256, 'local 2025/26 players_raw.csv');
    verifyArchiveSha256(fixturesText, cfg.fixturesSha256, 'local 2025/26 fixtures.csv');
  } else {
    [gwText, playersText, fixturesText] = await Promise.all([
      fetchTextVerified(cfg.gwUrl, cfg.gwSha256, '2025/26 merged_gw.csv'),
      fetchTextVerified(cfg.playersUrl, cfg.playersSha256, '2025/26 players_raw.csv'),
      fetchTextVerified(cfg.fixturesUrl, cfg.fixturesSha256, '2025/26 fixtures.csv'),
    ]);
  }
  if (!gwText || !playersText || !fixturesText) {
    // Graceful fallback to legacy v2 cache when offline without local CSVs
    try {
      if (fs.existsSync(WF_2526_LEGACY_CACHE_FILE)) {
        const parsed = JSON.parse(fs.readFileSync(WF_2526_LEGACY_CACHE_FILE, 'utf8'));
        if (parsed && Array.isArray(parsed.allMatches) && parsed.allMatches.length > 5000) {
          return { ...parsed, playerNamesByCode: new Map<number, string>(parsed.playerNamesByCode ?? []) };
        }
      }
    } catch {
      // ignore
    }
    return null;
  }

  const codeByElement = parseElementCodeMap(playersText);
  const fLines = fixturesText.split(/\r?\n/);
  const fh = parseCsvLine(fLines[0]).map((h) => h.trim());
  const fCol = (n: string) => fh.indexOf(n);
  const fixtures: FixtureRecord[] = [];
  const fxById = new Map<number, FixtureRecord>();
  const teamSet = new Set<number>();

  for (let i = 1; i < fLines.length; i++) {
    if (!fLines[i]) continue;
    const c = parseCsvLine(fLines[i]);
    const id = Number(c[fCol('id')]);
    const teamH = Number(c[fCol('team_h')]);
    const teamA = Number(c[fCol('team_a')]);
    if (!Number.isFinite(id) || !Number.isFinite(teamH) || !Number.isFinite(teamA)) continue;
    teamSet.add(teamH);
    teamSet.add(teamA);
    const fx: FixtureRecord = {
      id,
      event: c[fCol('event')] !== '' ? Number(c[fCol('event')]) : null,
      teamH,
      teamA,
      teamHScore: c[fCol('team_h_score')] !== '' ? Number(c[fCol('team_h_score')]) : null,
      teamAScore: c[fCol('team_a_score')] !== '' ? Number(c[fCol('team_a_score')]) : null,
      teamHDifficulty: Number(c[fCol('team_h_difficulty')] || 3),
      teamADifficulty: Number(c[fCol('team_a_difficulty')] || 3),
      finished: c[fCol('finished')] === 'True' || c[fCol('finished')] === 'true',
      started: c[fCol('started')] === 'True' || c[fCol('started')] === 'true',
      kickoffTime: c[fCol('kickoff_time')] || null,
    };
    fixtures.push(fx);
    fxById.set(id, fx);
  }

  const lines = gwText.split(/\r?\n/);
  const h = parseCsvLine(lines[0]).map((x) => x.trim());
  const col = (n: string) => h.indexOf(n);

  const allMatches: HistoricalPlayerMatch[] = [];
  const playerNamesByCode = new Map<number, string>();
  const seenElFx = new Set<string>();
  let maxGW = 0;

  for (let i = 1; i < lines.length; i++) {
    if (!lines[i]) continue;
    const c = parseCsvLine(lines[i]);
    const pos = parsePos(c[col('position')]);
    if (!pos) continue;
    const elId = Number(c[col('element')]);
    const elInfo = codeByElement.get(elId);
    if (!elInfo) continue;
    const fxId = Number(c[col('fixture')]);
    const fx = fxById.get(fxId);
    if (!fx) continue;
    const dedupKey = `${elId}:${fxId}`;
    if (seenElFx.has(dedupKey)) continue;
    seenElFx.add(dedupKey);

    const gw = Number(c[col('GW')]);
    if (gw > maxGW) maxGW = gw;
    const wasHome = c[col('was_home')] === 'True' || c[col('was_home')] === 'true';
    const teamId = wasHome ? fx.teamH : fx.teamA;
    const opponentId = wasHome ? fx.teamA : fx.teamH;
    const minutes = Number(c[col('minutes')] ?? 0);
    const goalsScored = Number(c[col('goals_scored')] ?? 0);
    const assists = Number(c[col('assists')] ?? 0);
    const cs = Number(c[col('clean_sheets')] ?? 0) > 0;
    const gc = Number(c[col('goals_conceded')] ?? 0);
    const saves = Number(c[col('saves')] ?? 0);
    const penSaved = Number(c[col('penalties_saved')] ?? 0);
    const penMissed = Number(c[col('penalties_missed')] ?? 0);
    const og = Number(c[col('own_goals')] ?? 0);
    const yc = Number(c[col('yellow_cards')] ?? 0);
    const rc = Number(c[col('red_cards')] ?? 0);
    const bonus = Number(c[col('bonus')] ?? 0);
    const defCon = rebuildDefCon(
      pos,
      Number(c[col('clearances_blocks_interceptions')] ?? 0),
      Number(c[col('tackles')] ?? 0),
      Number(c[col('recoveries')] ?? 0),
    );

    const pts26 = calculateMatchPoints(
      {
        position: pos,
        minutes,
        goalsScored,
        assists,
        cleanSheet: cs,
        saves,
        penaltiesSaved: penSaved,
        goalsConceded: gc,
        penaltiesMissed: penMissed,
        ownGoals: og,
        yellowCards: yc,
        redCards: rc,
        bonus,
        defensiveContribution: defCon,
      },
      FPL_2026_27_RULES,
    );

    playerNamesByCode.set(elInfo.code, c[col('name')] || elInfo.name);
    allMatches.push({
      playerId: elInfo.code,
      teamId,
      opponentId,
      position: pos,
      event: gw,
      wasHome,
      minutes,
      starts: Number(c[col('starts')] ?? 0) > 0 ? 1 : 0,
      totalPoints: pts26,
      goalsScored,
      assists,
      cleanSheets: cs ? 1 : 0,
      goalsConceded: gc,
      saves,
      yellowCards: yc,
      redCards: rc,
      bonus,
      bps: Number(c[col('bps')] ?? 0),
      creativity: Number(c[col('creativity')] ?? 0),
      threat: Number(c[col('threat')] ?? 0),
      influence: Number(c[col('influence')] ?? 0),
      defCon,
      xG: Number(c[col('expected_goals')] ?? 0),
      xA: Number(c[col('expected_assists')] ?? 0),
      xGC: Number(c[col('expected_goals_conceded')] ?? 0),
      ownGoals: og,
      penaltiesSaved: penSaved,
      penaltiesMissed: penMissed,
      value: col('value') >= 0 && c[col('value')] !== '' ? Number(c[col('value')]) / 10 : undefined,
      kickoffTime: fx.kickoffTime,
    });
  }

  // Within-player dispersion for 2025/26 (strips between-player heterogeneity)
  const defConDispersions = computeWithinPlayerDefConDispersions(
    allMatches.map((m) => ({
      playerKey: String(m.playerId),
      position: m.position,
      minutes: m.minutes,
      defCon: m.defCon,
      hasDefCon: true,
    })),
  );
  const ds: SeasonWalkForwardDataset = {
    season: '2025/26',
    teamIds: Array.from(teamSet).sort((a, b) => a - b),
    fixtures,
    allMatches,
    playerNamesByCode,
    maxGW,
    defConDispersions,
  };

  try {
    fs.mkdirSync(CACHE_DIR, { recursive: true });
    fs.writeFileSync(
      WF_2526_CACHE_FILE,
      JSON.stringify({ ...ds, playerNamesByCode: Array.from(playerNamesByCode.entries()) }),
      'utf8',
    );
  } catch {
    // Non-fatal
  }

  return ds;
}
