/**
 * Exports strictly pre-deadline (event < k) walk-forward ML feature datasets
 * for 2023/24, 2024/25, and 2025/26 into .cache/ml-dataset-*.json (gitignored).
 * Zero leakage: uses ONLY matches/fixtures with event < k and lagged t-1 price.
 */
import fs from 'fs';
import path from 'path';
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
  normalizeClubStartProbs,
  predictFromModel,
  recomputeFromMinutes,
  type FeatureVector,
  type FixtureRecord,
  type HistoricalPlayerMatch,
  type PositionRidgeModel,
  type TeamStrengths,
} from '../server/predictionEngine';
import { buildFeatureStoreIndex, extractLagFeatures } from '../server/featureStore';
import {
  deriveAvailabilityFactorFromRecord,
  extractAvailabilityFeatureMap,
  loadAvailabilityArchive,
} from '../server/availabilityArchive';
import {
  applyGbdtMinutesBlend,
  buildMinutesFeatureArray,
  MINUTES_SET_B_FEATURES,
  loadGbdtMinutesModel,
} from '../server/models/index';
import { FPL_2026_27_RULES } from '../server/scoringConfig';
import type { Position } from '../src/types/fpl';

const args = process.argv.slice(2);
const useAvail48h = args.includes('--avail-48h');
const minutesModelArgIdx = args.indexOf('--minutes-model');
const minutesModelPattern =
  minutesModelArgIdx >= 0 && args[minutesModelArgIdx + 1] ? args[minutesModelArgIdx + 1] : '';
const outSuffixArgIdx = args.indexOf('--out-suffix');
const outSuffix = outSuffixArgIdx >= 0 && args[outSuffixArgIdx + 1] ? args[outSuffixArgIdx + 1] : '';

const CACHE = path.resolve(process.cwd(), '.cache');
const POS: Position[] = ['GKP', 'DEF', 'MID', 'FWD'];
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

function loadCsvSeason(gwFile: string, playersFile: string, fixturesFile: string) {
  const pText = readCache(playersFile);
  const fText = readCache(fixturesFile);
  const gText = readCache(gwFile);
  if (!pText || !fText || !gText) return null;

  const pLines = pText.split(/\r?\n/);
  const ph = parseCsvLine(pLines[0]).map((s) => s.trim());
  const codeByEl = new Map<number, number>();
  for (let i = 1; i < pLines.length; i++) {
    if (!pLines[i]) continue;
    const c = parseCsvLine(pLines[i]);
    const id = Number(c[ph.indexOf('id')]);
    const code = Number(c[ph.indexOf('code')]);
    if (Number.isFinite(id) && Number.isFinite(code)) codeByEl.set(id, code);
  }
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
      id, event: c[fh.indexOf('event')] ? Number(c[fh.indexOf('event')]) : null,
      teamH, teamA,
      teamHScore: c[fh.indexOf('team_h_score')] !== '' ? Number(c[fh.indexOf('team_h_score')]) : null,
      teamAScore: c[fh.indexOf('team_a_score')] !== '' ? Number(c[fh.indexOf('team_a_score')]) : null,
      teamHDifficulty: Number(c[fh.indexOf('team_h_difficulty')] || 3),
      teamADifficulty: Number(c[fh.indexOf('team_a_difficulty')] || 3),
      finished: c[fh.indexOf('finished')].toLowerCase() === 'true',
      started: c[fh.indexOf('started')].toLowerCase() === 'true',
      kickoffTime: c[fh.indexOf('kickoff_time')] || null,
    };
    fixtures.push(fx); fxById.set(id, fx);
  }
  const gLines = gText.split(/\r?\n/);
  const gh = parseCsvLine(gLines[0]).map((s) => s.trim());
  const col = (n: string) => gh.indexOf(n);
  const allMatches: HistoricalPlayerMatch[] = [];
  const seen = new Set<string>();
  let maxGW = 0;
  for (let i = 1; i < gLines.length; i++) {
    if (!gLines[i]) continue;
    const c = parseCsvLine(gLines[i]);
    const rawPos = (c[col('position')] || '').toUpperCase();
    const pos: Position | null = rawPos === 'GK' || rawPos === 'GKP' ? 'GKP' : rawPos === 'DEF' || rawPos === 'MID' || rawPos === 'FWD' ? rawPos : null;
    if (!pos) continue;
    const elId = Number(c[col('element')]);
    const fxId = Number(c[col('fixture')]);
    const dk = `${elId}:${fxId}`;
    if (seen.has(dk)) continue;
    seen.add(dk);
    const code = codeByEl.get(elId);
    const fx = fxById.get(fxId);
    if (!code || !fx) continue;
    const gw = Number(c[col('GW')]);
    if (gw > maxGW) maxGW = gw;
    const wasHome = c[col('was_home')].toLowerCase() === 'true';
    allMatches.push({
      playerId: code, teamId: wasHome ? fx.teamH : fx.teamA, opponentId: wasHome ? fx.teamA : fx.teamH,
      position: pos, event: gw, wasHome,
      minutes: Number(c[col('minutes')] || 0), starts: Number(c[col('starts')] || 0) > 0 ? 1 : 0,
      totalPoints: Number(c[col('total_points')] || 0), goalsScored: Number(c[col('goals_scored')] || 0),
      assists: Number(c[col('assists')] || 0), cleanSheets: Number(c[col('clean_sheets')] || 0) > 0 ? 1 : 0,
      goalsConceded: Number(c[col('goals_conceded')] || 0), saves: Number(c[col('saves')] || 0),
      yellowCards: Number(c[col('yellow_cards')] || 0), redCards: Number(c[col('red_cards')] || 0),
      bonus: Number(c[col('bonus')] || 0), bps: Number(c[col('bps')] || 0),
      creativity: Number(c[col('creativity')] || 0), threat: Number(c[col('threat')] || 0),
      influence: Number(c[col('influence')] || 0), defCon: 0,
      xG: Number(c[col('expected_goals')] || 0), xA: Number(c[col('expected_assists')] || 0),
      xGC: Number(c[col('expected_goals_conceded')] || 0),
      ownGoals: Number(c[col('own_goals')] || 0), penaltiesSaved: Number(c[col('penalties_saved')] || 0),
      penaltiesMissed: Number(c[col('penalties_missed')] || 0),
      value: col('value') >= 0 && c[col('value')] !== '' ? Number(c[col('value')]) / 10 : undefined,
      kickoffTime: fx.kickoffTime,
    });
  }
  return { teamIds: [...teamSet].sort((a, b) => a - b), fixtures, allMatches, maxGW };
}

export const ML_MINUTES_FEATURES = MINUTES_SET_B_FEATURES;

export const ML_RESIDUAL_FEATURES = [
  'wasHome', 'nFx', 'yPhysics', 'logPStart', 'logP60', 'logPPlay', 'expectedMinutes',
  'xGExpected', 'xAExpected', 'xCSExpected', 'defConExpected', 'bonusExpected',
  'attackMatchupMult', 'expectedTeamGA', 'restDays', 'daysUntilNextMatch',
  'laggedValue', 'matchesPlayedPrior', 'consecutiveGwsMissed', 'teamManagerRotationIndex',
  'ptsRoll1', 'ptsRoll3', 'ptsRoll5', 'ptsRoll10', 'ptsRoll38',
  'minsRoll3', 'minsRoll5', 'minsRoll10',
  'xGRoll3', 'xGRoll5', 'xGRoll10', 'xGRoll38',
  'xARoll3', 'xARoll5', 'xARoll10', 'xARoll38',
  'xGCRoll5', 'xGCRoll10', 'bpsRoll5', 'bpsRoll10', 'bpsRoll38',
  'defConRoll5', 'defConRoll10', 'threatRoll5', 'creativityRoll5', 'influenceRoll5',
  'goalsMinusXGRoll10', 'assistsMinusXARoll10',
  'venuePtsAvg', 'venueXGRate', 'venueXARate',
  'teamXGRoll5', 'teamXGARoll5', 'oppXGRoll5', 'oppXGARoll5',
] as const;

const posCodeOf = (p: Position) => (p === 'GKP' ? 0 : p === 'DEF' ? 1 : p === 'MID' ? 2 : 3);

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
  const rules = FPL_2026_27_RULES;
  const availArchive = loadAvailabilityArchive(seasonSlug, useAvail48h ? '48h' : 'near');
  const minModelForRes = minutesModelPattern
    ? loadGbdtMinutesModel(
        minutesModelPattern
          .replace('{slug}', seasonSlug)
          .replace('{tag}', seasonSlug === '2526' ? 'eval2526' : 'eval2425'),
      )
    : null;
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
  const minLogRows: Array<{ targetGw: number; x: number[]; started: 0 | 1; played60: 0 | 1; played: 0 | 1 }> = [];
  const priorAll: HistoricalPlayerMatch[] = [...(byEvent.get(1) ?? [])];
  const rows: any[] = [];

  for (let k = 2; k <= maxGW; k++) {
    const scales = estimatePreDeadlineScales(priorAll, bonusAcc);
    const minutesModel =
      k >= 4 && minLogRows.length >= 150
        ? fitMinutesLogisticModel(
            minLogRows.map((r) => ({
              x: r.x, started: r.started, played60: r.played60, played: r.played,
              weight: Math.pow(0.95, Math.max(0, k - 1 - r.targetGw)),
            })),
            14,
          )
        : null;
    const teammatesAheadMap = computeTeammatesAheadPosMap(priorAll, k);
    const strengths = computeTeamStrengthsPreDeadline(fixtures, k, teamIds, 0.95, priorStrengths, matchXGIndex, 0.65, true, true);
    const models = {} as Record<Position, PositionRidgeModel>;
    for (const pos of POS) {
      models[pos] = {
        position: pos, weights: [], intercept: 0, lambda: 0, decay: 0.95,
        trainRows: 0, effectiveSampleSize: 0, mode: 'v5_physics',
        defConDispersion: DEFAULT_DEFCON_DISPERSION[pos],
        goalConversion: scales.goalConversion[pos],
        assistConversion: scales.assistConversion[pos],
        bonusScale: scales.bonusScale[pos],
      };
    }

    const prevGwCompleted = (fixturesByEvent.get(k - 1) ?? []).filter((f) => isFixtureOfficial(f));
    const teamsPlayedPrev = new Set<number>();
    for (const f of prevGwCompleted) { teamsPlayedPrev.add(f.teamH); teamsPlayedPrev.add(f.teamA); }

    const kMatches = byEvent.get(k) ?? [];
    const fxCountByPlayer = new Map<number, number>();
    for (const m of kMatches) fxCountByPlayer.set(m.playerId, (fxCountByPlayer.get(m.playerId) ?? 0) + 1);

    const normGroups = new Map<string, Array<{ position: Position; fv: FeatureVector }>>();
    const built: Array<{
      m: HistoricalPlayerMatch;
      fv: FeatureVector;
      priorDesc: HistoricalPlayerMatch[];
      tAhead: number;
      isPlayable: boolean;
      isReturningRegular: boolean;
      availFactor: number;
      availRec: any;
      preBlendProbs: { pStart: number; p60Plus: number; pPlay: number };
      preBlendExpMins: number;
    }> = [];
    const availSnap = availArchive?.gws[String(k)] ?? null;

    for (const m of kMatches) {
      const prior = (byPlayer.get(m.playerId) ?? []).filter((x) => x.event < k);
      if (prior.length === 0) continue;
      const isPlayable = prior.some((x) => x.event >= k - 4 && x.minutes > 0);
      const isReturning = !isPlayable && m.position !== 'GKP' && isReturningRegularPlayer(prior, k);
      if (!isPlayable && !isReturning) continue;
      const availRec = availSnap?.byCode[String(m.playerId)] ?? null;
      const availFactor = availArchive ? deriveAvailabilityFactorFromRecord(availRec) : 1.0;
      const tAhead = teammatesAheadMap.get(m.playerId) ?? 0;
      const fv = extractPlayerFixtureFeatures({
        playerId: m.playerId, teamId: m.teamId, position: m.position, opponentId: m.opponentId,
        wasHome: m.wasHome, cutoffEvent: k, targetKickoffTime: m.kickoffTime,
        priorMatches: prior, teamStrengths: strengths, fixtures, window: 'season_ewma',
        multiSeasonPrior: priorsById.get(m.playerId) ?? null,
        defConDispersions: DEFAULT_DEFCON_DISPERSION, physicsScales: scales, minutesModel, teamRestCache,
        horizon: 1, teammatesAheadPosMins: tAhead,
        liveAvailabilityFactor: availFactor,
        penaltiesOrder: availRec?.penOrder ?? null,
      });
      const preBlendProbs = { pStart: fv.pStart, p60Plus: fv.p60Plus, pPlay: fv.pPlay };
      const preBlendExpMins = fv.expectedMinutes;
      const nk = `${m.teamId}:${m.opponentId}:${m.wasHome ? 1 : 0}`;
      const grp = normGroups.get(nk) ?? []; grp.push({ position: m.position, fv }); normGroups.set(nk, grp);
      built.push({
        m, fv, priorDesc: [...prior].sort((a, b) => b.event - a.event), tAhead,
        isPlayable, isReturningRegular: isReturning, availFactor, availRec, preBlendProbs, preBlendExpMins,
      });
    }

    // Optional: if exporting residual dataset on top of a newly trained minutes model, apply it BEFORE normalization
    if (minModelForRes && k >= 4) {
      for (const item of built) {
        const lag = extractLagFeatures(fsIdx, {
          playerId: item.m.playerId, teamId: item.m.teamId, opponentId: item.m.opponentId,
          wasHome: item.m.wasHome, cutoffEvent: k, targetKickoffTime: item.m.kickoffTime,
        });
        const avFeats = extractAvailabilityFeatureMap(item.availRec, availSnap?.totalPlayers ?? 0, lag.laggedValue);
        const mf = buildMinutesFeatureArray({
          position: item.m.position, wasHome: item.m.wasHome,
          logPStart: item.fv.pStart, logP60: item.fv.p60Plus, logPPlay: item.fv.pPlay,
          expectedMinutes: item.fv.expectedMinutes, restDays: item.fv.restDays,
          teammatesAheadPosMins: item.tAhead, lag,
          availability: avFeats,
          isReturningRegular: item.isReturningRegular ? 1 : 0,
          featureNames: minModelForRes.started?.model.featureNames,
        });
        const blended = applyGbdtMinutesBlend(
          minModelForRes, mf,
          { pStart: item.fv.pStart, p60Plus: item.fv.p60Plus, pPlay: item.fv.pPlay },
          item.m.position === 'GKP' ? 0.95 : 0.93,
          item.availFactor,
        );
        recomputeFromMinutes(item.fv, blended, rules);
      }
    }

    for (const grp of normGroups.values()) normalizeClubStartProbs(grp, rules, 1);

    for (const { m, fv, priorDesc, tAhead, isPlayable, isReturningRegular, availFactor, availRec, preBlendProbs, preBlendExpMins } of built) {
      const yPhysics = predictFromModel(models[m.position], fv).expectedPoints;
      if (k >= 4) {
        const lag = extractLagFeatures(fsIdx, {
          playerId: m.playerId, teamId: m.teamId, opponentId: m.opponentId,
          wasHome: m.wasHome, cutoffEvent: k, targetKickoffTime: m.kickoffTime,
        });
        const avFeats = extractAvailabilityFeatureMap(availRec, availSnap?.totalPlayers ?? 0, lag.laggedValue);
        const featMap: Record<string, number> = {
          posCode: posCodeOf(m.position),
          wasHome: m.wasHome ? 1 : 0,
          nFx: fxCountByPlayer.get(m.playerId) ?? 1,
          yPhysics,
          // Pre-blend probabilities & expected minutes so minutes GBDT trains on exact pre-normalization input distribution
          logPStart: minModelForRes ? fv.pStart : preBlendProbs.pStart,
          logP60: minModelForRes ? fv.p60Plus : preBlendProbs.p60Plus,
          logPPlay: minModelForRes ? fv.pPlay : preBlendProbs.pPlay,
          expectedMinutes: minModelForRes ? fv.expectedMinutes : preBlendExpMins,
          xGExpected: fv.xGExpected,
          xAExpected: fv.xAExpected,
          xCSExpected: fv.xCSExpected,
          defConExpected: fv.defConExpected,
          bonusExpected: fv.bonusExpected,
          attackMatchupMult: fv.attackMatchupMult,
          expectedTeamGA: fv.expectedTeamGA,
          restDays: fv.restDays,
          teammatesAheadPosMins: tAhead,
          ...lag,
          ...avFeats,
          isReturningRegular: isReturningRegular ? 1 : 0,
        };
        rows.push({
          season,
          gw: k,
          playerId: m.playerId,
          position: m.position,
          isPlayable: isPlayable ? 1 : 0,
          isReturningRegular: isReturningRegular ? 1 : 0,
          availFactor: Number(availFactor.toFixed(4)),
          actualPoints: m.totalPoints,
          actualMinutes: m.minutes,
          started: m.starts > 0 ? 1 : 0,
          played60: m.minutes >= 60 ? 1 : 0,
          played: m.minutes > 0 ? 1 : 0,
          yPhysics: Number(yPhysics.toFixed(4)),
          logPStart: Number((minModelForRes ? fv.pStart : preBlendProbs.pStart).toFixed(4)),
          logP60: Number((minModelForRes ? fv.p60Plus : preBlendProbs.p60Plus).toFixed(4)),
          logPPlay: Number((minModelForRes ? fv.pPlay : preBlendProbs.pPlay).toFixed(4)),
          nFx: fxCountByPlayer.get(m.playerId) ?? 1,
          minutesX: ML_MINUTES_FEATURES.map((f) => Number((featMap[f] ?? 0).toFixed(4))),
          residualX: ML_RESIDUAL_FEATURES.map((f) => Number((featMap[f] ?? 0).toFixed(4))),
        });
      }

      if (isPlayable) {
        bonusAcc[m.position].predSum += fv.rawBonusExpected;
        bonusAcc[m.position].actSum += Math.min(3, Math.max(0, m.bonus));
        const xLog = extractMinutesLogisticFeatures({
          historyDesc: priorDesc, cutoffEvent: k, position: m.position, wasHome: m.wasHome,
          restDays: fv.restDays, multiSeasonPrior: priorsById.get(m.playerId) ?? null,
          teamPlayedPrevGW: prevGwCompleted.length > 0 ? teamsPlayedPrev.has(m.teamId) : true,
          teammatesAheadPosMins: tAhead,
        });
        minLogRows.push({
          targetGw: k, x: xLog,
          started: m.starts > 0 ? 1 : 0, played60: m.minutes >= 60 ? 1 : 0, played: m.minutes > 0 ? 1 : 0,
        });
      }
    }
    for (const m of kMatches) priorAll.push(m);
    void horizonBucketOf;
  }

  fs.writeFileSync(
    path.join(CACHE, outName),
    JSON.stringify({ season, minutesFeatures: ML_MINUTES_FEATURES, residualFeatures: ML_RESIDUAL_FEATURES, rows }),
  );
  console.log(`Exported ${season}: ${rows.length} rows -> .cache/${outName}`);
}

async function main() {
  const ds2324 = loadCsvSeason('vaastav-2324-gw.csv', 'vaastav-2324-players.csv', 'vaastav-2324-fixtures.csv');
  if (ds2324) {
    exportSeason({
      season: '2023/24', seasonSlug: '2324', outName: `ml-dataset-2324${outSuffix}.json`,
      allMatches: ds2324.allMatches, fixtures: ds2324.fixtures, teamIds: ds2324.teamIds, maxGW: ds2324.maxGW,
      priorsById: new Map(), priorStrengths: new Map(),
    });
  }

  const ds2425 = loadCsvSeason('vaastav-2425-gw.csv', 'vaastav-2425-players.csv', 'vaastav-2425-fixtures.csv');
  if (ds2425) {
    const a2425 = buildMultiSeasonBundleFromTexts([{
      season: '2023/24', seasonWeight: 1.0,
      gwText: readCache('vaastav-2324-gw.csv'), playersText: readCache('vaastav-2324-players.csv'),
      fixturesText: readCache('vaastav-2324-fixtures.csv'), teamsText: readCache('vaastav-2324-teams.csv'),
      computeTeamStrengths: true,
    }]);
    const pStr = new Map<number, TeamStrengths>();
    const tText = readCache('vaastav-2425-teams.csv');
    if (tText && a2425.priorSeasonTeamStrengthsByCode) {
      const lines = tText.split(/\r?\n/); const h = lines[0].split(',');
      for (const l of lines.slice(1)) { if (!l) continue; const c = l.split(','); const s = a2425.priorSeasonTeamStrengthsByCode.get(Number(c[h.indexOf('code')])); if (s) pStr.set(Number(c[h.indexOf('id')]), s); }
    }
    exportSeason({
      season: '2024/25', seasonSlug: '2425', outName: `ml-dataset-2425${outSuffix}.json`,
      allMatches: ds2425.allMatches, fixtures: ds2425.fixtures, teamIds: ds2425.teamIds, maxGW: ds2425.maxGW,
      priorsById: new Map(Array.from(a2425.priorsByCode.entries())), priorStrengths: pStr,
    });
  }

  const ds2526 = await getSeason202526WalkForwardDataset();
  if (ds2526) {
    const a2526 = buildMultiSeasonBundleFromTexts([
      {
        season: '2024/25', seasonWeight: 1.0,
        gwText: readCache('vaastav-2425-gw.csv'), playersText: readCache('vaastav-2425-players.csv'),
        fixturesText: readCache('vaastav-2425-fixtures.csv'), teamsText: readCache('vaastav-2425-teams.csv'),
        computeTeamStrengths: true,
      },
      { season: '2023/24', seasonWeight: 0.55, gwText: readCache('vaastav-2324-gw.csv'), playersText: readCache('vaastav-2324-players.csv') },
    ]);
    const pStr = new Map<number, TeamStrengths>();
    const tText = readCache('vaastav-2526-teams.csv');
    if (tText && a2526.priorSeasonTeamStrengthsByCode) {
      const lines = tText.split(/\r?\n/); const h = lines[0].split(',');
      for (const l of lines.slice(1)) { if (!l) continue; const c = l.split(','); const s = a2526.priorSeasonTeamStrengthsByCode.get(Number(c[h.indexOf('code')])); if (s) pStr.set(Number(c[h.indexOf('id')]), s); }
    }
    exportSeason({
      season: '2025/26', seasonSlug: '2526', outName: `ml-dataset-2526${outSuffix}.json`,
      allMatches: ds2526.allMatches, fixtures: ds2526.fixtures, teamIds: ds2526.teamIds, maxGW: ds2526.maxGW,
      priorsById: new Map(Array.from(a2526.priorsByCode.entries())), priorStrengths: pStr,
    });
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
