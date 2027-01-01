/**
 * Exports strictly pre-deadline (event < k) horizon minutes datasets (h = 2, 3-4, 5-6)
 * for Task 3 evaluation with deadline-k availability flags, parsed return dates, and days to kickoff.
 */
import fs from 'node:fs';
import path from 'node:path';
import { buildMultiSeasonBundleFromTexts, getSeason202526WalkForwardDataset } from '../server/historyArchive';
import {
  buildTeamMatchXGIndex,
  computeTeammatesAheadPosMap,
  computeTeamStrengthsPreDeadline,
  DEFAULT_DEFCON_DISPERSION,
  estimatePreDeadlineScales,
  extractMinutesLogisticFeatures,
  extractPlayerFixtureFeatures,
  fitMinutesLogisticModel,
  horizonBucketOf,
  isFixtureOfficial,
  isReturningRegularPlayer,
  type FixtureRecord,
  type HistoricalPlayerMatch,
  type TeamStrengths,
} from '../server/predictionEngine';
import { buildFeatureStoreIndex, extractLagFeatures } from '../server/featureStore';
import {
  deriveAvailabilityFactorFromRecord,
  extractAvailabilityFeatureMap,
  loadAvailabilityArchive,
} from '../server/availabilityArchive';
import { deriveHorizonAvailabilityFactor, parseFplReturnDateMs } from '../server/fplService';
import type { Position } from '../src/types/fpl';

const CACHE = path.resolve(process.cwd(), '.cache');
const readCache = (f: string) => {
  const p = path.join(CACHE, f);
  return fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : null;
};

function parseCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '', inQ = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') inQ = !inQ;
    else if (ch === ',' && !inQ) { out.push(cur); cur = ''; }
    else cur += ch;
  }
  out.push(cur);
  return out;
}

function loadCsvSeason(gwFile: string, _playersFile: string, fixturesFile: string) {
  const fText = readCache(fixturesFile);
  const gText = readCache(gwFile);
  if (!fText || !gText) return null;
  const fLines = fText.split(/\r?\n/);
  const fh = parseCsvLine(fLines[0]).map((s) => s.trim());
  const fixtures: FixtureRecord[] = [];
  const fxById = new Map<number, FixtureRecord>();
  const teamSet = new Set<number>();
  for (let i = 1; i < fLines.length; i++) {
    if (!fLines[i]) continue;
    const c = parseCsvLine(fLines[i]);
    const id = Number(c[fh.indexOf('id')]);
    const teamH = Number(c[fh.indexOf('team_h')]);
    const teamA = Number(c[fh.indexOf('team_a')]);
    if (!Number.isFinite(id) || !Number.isFinite(teamH)) continue;
    teamSet.add(teamH); teamSet.add(teamA);
    const fx: FixtureRecord = {
      id, event: Number(c[fh.indexOf('event')]) || null, teamH, teamA,
      teamHScore: Number(c[fh.indexOf('team_h_score')]), teamAScore: Number(c[fh.indexOf('team_a_score')]),
      teamHDifficulty: Number(c[fh.indexOf('team_h_difficulty')]) || 3,
      teamADifficulty: Number(c[fh.indexOf('team_a_difficulty')]) || 3,
      finished: (c[fh.indexOf('finished')] ?? '').toLowerCase() === 'true',
      started: (c[fh.indexOf('started')] ?? '').toLowerCase() === 'true',
      kickoffTime: c[fh.indexOf('kickoff_time')] || null,
    };
    fixtures.push(fx); fxById.set(id, fx);
  }
  const gLines = gText.split(/\r?\n/);
  const gh = parseCsvLine(gLines[0]).map((s) => s.trim());
  const idx = (k: string) => gh.indexOf(k);
  const seen = new Set<string>();
  const allMatches: HistoricalPlayerMatch[] = [];
  let maxGW = 1;
  for (let i = 1; i < gLines.length; i++) {
    if (!gLines[i]) continue;
    const c = parseCsvLine(gLines[i]);
    const rawPos = (c[idx('position')] ?? '').trim().toUpperCase();
    const pos: Position | null = rawPos === 'GK' || rawPos === 'GKP' ? 'GKP' : rawPos === 'DEF' || rawPos === 'MID' || rawPos === 'FWD' ? rawPos : null;
    if (!pos) continue;
    const pid = Number(c[idx('element')]);
    const fxId = Number(c[idx('fixture')]);
    const ev = Number(c[idx('round')]);
    if (!Number.isFinite(pid) || !Number.isFinite(fxId) || !Number.isFinite(ev)) continue;
    const dedup = `${pid}:${fxId}`;
    if (seen.has(dedup)) continue;
    seen.add(dedup);
    const fx = fxById.get(fxId);
    if (!fx) continue;
    const wasHome = (c[idx('was_home')] ?? '').toLowerCase() === 'true';
    const rawVal = Number(c[idx('value')]);
    if (ev > maxGW) maxGW = ev;
    allMatches.push({
      playerId: pid, teamId: wasHome ? fx.teamH : fx.teamA, opponentId: wasHome ? fx.teamA : fx.teamH,
      position: pos, event: ev, wasHome,
      minutes: Number(c[idx('minutes')]) || 0, starts: Number(c[idx('starts')]) || 0,
      totalPoints: Number(c[idx('total_points')]) || 0,
      goalsScored: Number(c[idx('goals_scored')]) || 0, assists: Number(c[idx('assists')]) || 0,
      cleanSheets: Number(c[idx('clean_sheets')]) || 0, goalsConceded: Number(c[idx('goals_conceded')]) || 0,
      saves: Number(c[idx('saves')]) || 0, yellowCards: Number(c[idx('yellow_cards')]) || 0,
      redCards: Number(c[idx('red_cards')]) || 0, bonus: Number(c[idx('bonus')]) || 0,
      bps: Number(c[idx('bps')]) || 0, creativity: Number(c[idx('creativity')]) || 0,
      threat: Number(c[idx('threat')]) || 0, influence: Number(c[idx('influence')]) || 0,
      defCon: idx('defensive_contribution') >= 0 ? Number(c[idx('defensive_contribution')]) || 0 : 0,
      xG: Number(c[idx('expected_goals')]) || 0, xA: Number(c[idx('expected_assists')]) || 0,
      xGC: Number(c[idx('expected_goals_conceded')]) || 0,
      value: Number.isFinite(rawVal) && rawVal > 0 ? rawVal / 10 : undefined,
      kickoffTime: fx.kickoffTime,
    });
  }
  return { teamIds: [...teamSet].sort((a, b) => a - b), fixtures, allMatches, maxGW };
}

export const HORIZON_MINUTES_FEATURES = [
  'posCode', 'wasHome', 'horizonOffset', 'logPStart', 'logP60', 'logPPlay', 'expectedMinutes',
  'daysUntilMatch', 'horizonAvailFactor', 'availChance', 'statusA', 'statusD', 'statusI', 'statusS',
  'hasNews', 'hasUnknownReturn', 'hasReturnDate', 'daysAfterReturn', 'isReturningRegular',
  'consecutiveGwsMissed', 'minutesSinceReturn', 'matchesPlayedPrior', 'teamManagerRotationIndex',
  'minsRoll1', 'minsRoll3', 'minsRoll5', 'minsRoll10', 'minsRoll38',
  'startsRoll3', 'startsRoll5', 'startsRoll10', 'played60Roll5', 'played60Roll10',
  'laggedValue',
] as const;

const posCodeOf = (p: Position) => (p === 'GKP' ? 0 : p === 'DEF' ? 1 : p === 'MID' ? 2 : 3);
const bucketName = (h: number) => (h === 2 ? 'h2' : h <= 4 ? 'h34' : 'h56');

function exportSeason(params: {
  season: string;
  seasonSlug: '2324' | '2425' | '2526';
  outName: string;
  allMatches: HistoricalPlayerMatch[];
  fixtures: FixtureRecord[];
  teamIds: number[];
  maxGW: number;
  priorsById: Map<number, any>;
  priorStrengths: Map<number, TeamStrengths>;
}) {
  const { season, seasonSlug, outName, allMatches, fixtures, teamIds, maxGW, priorsById, priorStrengths } = params;
  const availArchive = loadAvailabilityArchive(seasonSlug, 'near');
  const fsIdx = buildFeatureStoreIndex(allMatches, fixtures);
  const byPlayer = new Map<number, HistoricalPlayerMatch[]>();
  const byEvent = new Map<number, HistoricalPlayerMatch[]>();
  for (const m of allMatches) {
    let pa = byPlayer.get(m.playerId); if (!pa) { pa = []; byPlayer.set(m.playerId, pa); } pa.push(m);
    let ea = byEvent.get(m.event); if (!ea) { ea = []; byEvent.set(m.event, ea); } ea.push(m);
  }
  for (const arr of byPlayer.values()) arr.sort((a, b) => a.event - b.event);
  const fixturesByEvent = new Map<number, FixtureRecord[]>();
  for (const f of fixtures) {
    if (f.event === null) continue;
    let fa = fixturesByEvent.get(f.event); if (!fa) { fa = []; fixturesByEvent.set(f.event, fa); } fa.push(f);
  }

  const matchXGIndex = buildTeamMatchXGIndex(fixtures, allMatches);
  const teamRestCache = new Map<string, any>();
  const bonusAcc: Record<Position, { predSum: number; actSum: number }> = {
    GKP: { predSum: 0, actSum: 0 }, DEF: { predSum: 0, actSum: 0 }, MID: { predSum: 0, actSum: 0 }, FWD: { predSum: 0, actSum: 0 },
  };
  const minRowsByB: Record<number, Array<{ targetGw: number; x: number[]; started: 0 | 1; played60: 0 | 1; played: 0 | 1 }>> = {
    1: [], 2: [], 3: [], 5: [],
  };
  const priorAll: HistoricalPlayerMatch[] = [...(byEvent.get(1) ?? [])];
  const rows: any[] = [];

  for (let k = 2; k <= maxGW; k++) {
    const scales = estimatePreDeadlineScales(priorAll, bonusAcc);
    const fitB = (b: number) => {
      const el = minRowsByB[b].filter((r) => r.targetGw < k);
      if (el.length < 150) return null;
      return fitMinutesLogisticModel(
        el.map((r) => ({ x: r.x, started: r.started, played60: r.played60, played: r.played, weight: Math.pow(0.95, Math.max(0, k - 1 - r.targetGw)) })),
        14,
      );
    };
    const mm = k >= 4 ? fitB(1) : null;
    if (mm) {
      const m2 = fitB(2), m3 = fitB(3), m5 = fitB(5);
      mm.byHorizon = { ...(m2 ? { 2: m2 } : {}), ...(m3 ? { 3: m3 } : {}), ...(m5 ? { 5: m5 } : {}) };
    }
    const teammatesAheadMap = computeTeammatesAheadPosMap(priorAll, k);
    const strengths = computeTeamStrengthsPreDeadline(fixtures, k, teamIds, 0.95, priorStrengths, matchXGIndex, 0.65, true, true);
    const prevGwCompleted = (fixturesByEvent.get(k - 1) ?? []).filter((f) => isFixtureOfficial(f));
    const teamsPlayedPrev = new Set<number>();
    for (const f of prevGwCompleted) { teamsPlayedPrev.add(f.teamH); teamsPlayedPrev.add(f.teamA); }
    const availSnap = availArchive?.gws[String(k)] ?? null;
    const dlMs = availSnap ? Date.parse(availSnap.deadlineIso) : NaN;

    for (let h = 2; h <= 6; h++) {
      const tgw = k + h - 1;
      if (tgw > maxGW) continue;
      for (const m of byEvent.get(tgw) ?? []) {
        const prior = (byPlayer.get(m.playerId) ?? []).filter((x) => x.event < k);
        if (prior.length === 0) continue;
        const isPlayable = prior.some((x) => x.event >= k - 4 && x.minutes > 0);
        const isReturning = !isPlayable && m.position !== 'GKP' && isReturningRegularPlayer(prior, k);
        if (!isPlayable && !isReturning) continue;

        const availRec = availSnap?.byCode[String(m.playerId)] ?? null;
        const baseAvail = availArchive ? deriveAvailabilityFactorFromRecord(availRec) : 1.0;
        const hAvail = availArchive
          ? deriveHorizonAvailabilityFactor(
              { status: availRec?.status ?? 'a', news: availRec?.news ?? '' },
              baseAvail,
              m.kickoffTime,
              h - 1,
              availSnap?.deadlineIso ?? null,
            )
          : 1.0;

        if (k >= 4) {
          const fv = extractPlayerFixtureFeatures({
            playerId: m.playerId, teamId: m.teamId, position: m.position, opponentId: m.opponentId,
            wasHome: m.wasHome, cutoffEvent: k, targetKickoffTime: m.kickoffTime,
            priorMatches: prior, teamStrengths: strengths, fixtures, window: 'season_ewma',
            multiSeasonPrior: priorsById.get(m.playerId) ?? null,
            defConDispersions: DEFAULT_DEFCON_DISPERSION, physicsScales: scales, minutesModel: mm, teamRestCache,
            horizon: h, teammatesAheadPosMins: teammatesAheadMap.get(m.playerId) ?? 0,
            liveAvailabilityFactor: hAvail,
            penaltiesOrder: availRec?.penOrder ?? null,
          });
          const lag = extractLagFeatures(fsIdx, {
            playerId: m.playerId, teamId: m.teamId, opponentId: m.opponentId,
            wasHome: m.wasHome, cutoffEvent: k, targetKickoffTime: m.kickoffTime,
          });
          const avFeats = extractAvailabilityFeatureMap(availRec, availSnap?.totalPlayers ?? 0, lag.laggedValue);
          const news = String(availRec?.news ?? '');
          const hasUnknownReturn = /unknown return date/i.test(news) ? 1 : 0;
          const koMs = m.kickoffTime ? Date.parse(m.kickoffTime) : NaN;
          const daysUntilMatch = Number.isFinite(koMs) && Number.isFinite(dlMs)
            ? Math.max(0, Math.min(120, (koMs - dlMs) / 86_400_000))
            : (h - 1) * 7;
          const dm = news.match(/(expected back|suspended until)\s+(\d{1,2})\s+([A-Za-z]{3,9})/i);
          let hasReturnDate = 0;
          let daysAfterReturn = 99;
          if (dm && Number.isFinite(koMs) && Number.isFinite(dlMs)) {
            const retMs = parseFplReturnDateMs(dm[2], dm[3], dlMs);
            if (retMs !== null) {
              hasReturnDate = 1;
              daysAfterReturn = Math.max(-180, Math.min(180, (koMs - retMs) / 86_400_000));
            }
          }
          const fm: Record<string, number> = {
            posCode: posCodeOf(m.position), wasHome: m.wasHome ? 1 : 0, horizonOffset: h - 1,
            logPStart: fv.pStart, logP60: fv.p60Plus, logPPlay: fv.pPlay, expectedMinutes: fv.expectedMinutes,
            daysUntilMatch, horizonAvailFactor: hAvail,
            availChance: avFeats.availChance, statusA: avFeats.statusA, statusD: avFeats.statusD,
            statusI: avFeats.statusI, statusS: avFeats.statusS, hasNews: avFeats.hasNews,
            hasUnknownReturn, hasReturnDate, daysAfterReturn,
            isReturningRegular: isReturning ? 1 : 0,
            consecutiveGwsMissed: lag.consecutiveGwsMissed, minutesSinceReturn: lag.minutesSinceReturn,
            matchesPlayedPrior: lag.matchesPlayedPrior, teamManagerRotationIndex: lag.teamManagerRotationIndex,
            minsRoll1: lag.minsRoll1, minsRoll3: lag.minsRoll3, minsRoll5: lag.minsRoll5,
            minsRoll10: lag.minsRoll10, minsRoll38: lag.minsRoll38,
            startsRoll3: lag.startsRoll3, startsRoll5: lag.startsRoll5, startsRoll10: lag.startsRoll10,
            played60Roll5: lag.played60Roll5, played60Roll10: lag.played60Roll10,
            laggedValue: lag.laggedValue,
          };
          rows.push({
            bucket: bucketName(h), gw: k, targetGw: tgw, h, isPlayable: isPlayable ? 1 : 0,
            started: m.starts > 0 ? 1 : 0, played60: m.minutes >= 60 ? 1 : 0, played: m.minutes > 0 ? 1 : 0,
            logPStart: Number(fv.pStart.toFixed(4)), logP60: Number(fv.p60Plus.toFixed(4)), logPPlay: Number(fv.pPlay.toFixed(4)),
            x: HORIZON_MINUTES_FEATURES.map((f) => Number((fm[f] ?? 0).toFixed(4))),
          });
        }

        if (isPlayable) {
          const priorDesc = [...prior].sort((a, b) => b.event - a.event);
          const xLog = extractMinutesLogisticFeatures({
            historyDesc: priorDesc, cutoffEvent: k, position: m.position, wasHome: m.wasHome,
            restDays: 7, multiSeasonPrior: priorsById.get(m.playerId) ?? null,
            teamPlayedPrevGW: prevGwCompleted.length > 0 ? teamsPlayedPrev.has(m.teamId) : true,
            teammatesAheadPosMins: teammatesAheadMap.get(m.playerId) ?? 0,
          });
          minRowsByB[horizonBucketOf(h)].push({
            targetGw: tgw, x: xLog,
            started: m.starts > 0 ? 1 : 0, played60: m.minutes >= 60 ? 1 : 0, played: m.minutes > 0 ? 1 : 0,
          });
        }
      }
    }
    for (const m of byEvent.get(k) ?? []) priorAll.push(m);
  }
  fs.writeFileSync(path.join(CACHE, outName), JSON.stringify({ season, features: HORIZON_MINUTES_FEATURES, rows }));
  console.log(`Exported horizon dataset ${season}: ${rows.length} rows -> .cache/${outName}`);
}

async function main() {
  const ds2324 = loadCsvSeason('vaastav-2324-gw.csv', 'vaastav-2324-players.csv', 'vaastav-2324-fixtures.csv');
  if (ds2324) {
    exportSeason({ season: '2023/24', seasonSlug: '2324', outName: 'ml-horizon-2324.json', ...ds2324, priorsById: new Map(), priorStrengths: new Map() });
  }
  const ds2425 = loadCsvSeason('vaastav-2425-gw.csv', 'vaastav-2425-players.csv', 'vaastav-2425-fixtures.csv');
  if (ds2425) {
    const a2425 = buildMultiSeasonBundleFromTexts([{
      season: '2023/24', seasonWeight: 1.0, gwText: readCache('vaastav-2324-gw.csv'),
      playersText: readCache('vaastav-2324-players.csv'), fixturesText: readCache('vaastav-2324-fixtures.csv'),
      teamsText: readCache('vaastav-2324-teams.csv'), computeTeamStrengths: true,
    }]);
    const pStr = new Map<number, TeamStrengths>();
    const tText = readCache('vaastav-2425-teams.csv');
    if (tText && a2425.priorSeasonTeamStrengthsByCode) {
      const lines = tText.split(/\r?\n/); const h = lines[0].split(',');
      for (const l of lines.slice(1)) { if (!l) continue; const c = l.split(','); const s = a2425.priorSeasonTeamStrengthsByCode.get(Number(c[h.indexOf('code')])); if (s) pStr.set(Number(c[h.indexOf('id')]), s); }
    }
    exportSeason({ season: '2024/25', seasonSlug: '2425', outName: 'ml-horizon-2425.json', ...ds2425, priorsById: new Map(a2425.priorsByCode.entries()), priorStrengths: pStr });
  }
  const ds2526 = await getSeason202526WalkForwardDataset();
  if (ds2526) {
    const a2526 = buildMultiSeasonBundleFromTexts([
      { season: '2024/25', seasonWeight: 1.0, gwText: readCache('vaastav-2425-gw.csv'), playersText: readCache('vaastav-2425-players.csv'), fixturesText: readCache('vaastav-2425-fixtures.csv'), teamsText: readCache('vaastav-2425-teams.csv'), computeTeamStrengths: true },
      { season: '2023/24', seasonWeight: 0.55, gwText: readCache('vaastav-2324-gw.csv'), playersText: readCache('vaastav-2324-players.csv') },
    ]);
    const pStr = new Map<number, TeamStrengths>();
    const tText = readCache('vaastav-2526-teams.csv');
    if (tText && a2526.priorSeasonTeamStrengthsByCode) {
      const lines = tText.split(/\r?\n/); const h = lines[0].split(',');
      for (const l of lines.slice(1)) { if (!l) continue; const c = l.split(','); const s = a2526.priorSeasonTeamStrengthsByCode.get(Number(c[h.indexOf('code')])); if (s) pStr.set(Number(c[h.indexOf('id')]), s); }
    }
    exportSeason({ ...ds2526, season: '2025/26', seasonSlug: '2526', outName: 'ml-horizon-2526.json', priorsById: new Map(a2526.priorsByCode.entries()), priorStrengths: pStr });
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
