/**
 * Leak-free OFFLINE multi-season walk-forward evaluation (2025/26 GW4–38 & 2024/25 GW4–38).
 *
 * Usage:  npx tsx scripts/eval-offline-2526.ts [--window season_ewma] [--out path.json] [--label name]
 */
import fs from 'fs';
import path from 'path';
import { buildMultiSeasonBundleFromTexts, getSeason202526WalkForwardDataset } from '../server/historyArchive';
import {
  computeFixtureGoalLambdas,
  computeTeamStrengthsPreDeadline,
  extractPlayerFixtureFeatures,
  normalizeClubStartProbs,
  runWalkForwardBacktest,
  scoreFixturePrediction,
  simulateMatchFixture10k,
  spearmanCorrelation,
  type FixtureRecord,
  type HistoricalPlayerMatch,
  type MatchSimPlayerInput,
  type TeamStrengths,
  type WalkForwardEvalRow,
} from '../server/predictionEngine';
import type { Position, TimeWindow } from '../src/types/fpl';

const args = process.argv.slice(2);
const argVal = (k: string, d: string) => {
  const i = args.indexOf(k);
  return i >= 0 && args[i + 1] ? args[i + 1] : d;
};
const window = argVal('--window', 'season_ewma') as TimeWindow;
const outPath = argVal('--out', '');
const label = argVal('--label', 'current');

const CACHE = path.resolve(process.cwd(), '.cache');
const read = (f: string) => {
  const p = path.join(CACHE, f);
  return fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : null;
};

const POS: Position[] = ['GKP', 'DEF', 'MID', 'FWD'];
const TOPK: Record<Position, number> = { GKP: 3, DEF: 8, MID: 8, FWD: 4 };
const r3 = (v: number) => Number(v.toFixed(3));
const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
const rmse = (p: number[], y: number[]) => Math.sqrt(mean(p.map((v, i) => (v - y[i]) ** 2)));
const mae = (p: number[], y: number[]) => mean(p.map((v, i) => Math.abs(v - y[i])));

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function bootCI(perGw: number[], iters = 2000): [number, number] {
  if (perGw.length < 3) return [0, 0];
  const rand = mulberry32(7);
  const out: number[] = [];
  for (let b = 0; b < iters; b++) {
    let s = 0;
    for (let k = 0; k < perGw.length; k++) s += perGw[Math.floor(rand() * perGw.length)];
    out.push(s / perGw.length);
  }
  out.sort((a, b) => a - b);
  return [r3(out[Math.floor(iters * 0.025)]), r3(out[Math.floor(iters * 0.975)])];
}

function parseCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQ = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') inQ = !inQ;
    else if (ch === ',' && !inQ) {
      out.push(cur);
      cur = '';
    } else cur += ch;
  }
  out.push(cur);
  return out;
}

function loadCsvSeason(gwFile: string, playersFile: string, fixturesFile: string) {
  const pText = read(playersFile);
  const fText = read(fixturesFile);
  const gText = read(gwFile);
  if (!pText || !fText || !gText) return null;

  const pLines = pText.split(/\r?\n/);
  const ph = parseCsvLine(pLines[0]).map((s) => s.trim());
  const codeByEl = new Map<number, { code: number; name: string }>();
  for (let i = 1; i < pLines.length; i++) {
    if (!pLines[i]) continue;
    const c = parseCsvLine(pLines[i]);
    const id = Number(c[ph.indexOf('id')]);
    const code = Number(c[ph.indexOf('code')]);
    if (Number.isFinite(id) && Number.isFinite(code)) {
      codeByEl.set(id, { code, name: `${c[ph.indexOf('first_name')] ?? ''} ${c[ph.indexOf('second_name')] ?? ''}`.trim() });
    }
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
    teamSet.add(teamH);
    teamSet.add(teamA);
    const fx: FixtureRecord = {
      id,
      event: c[fh.indexOf('event')] ? Number(c[fh.indexOf('event')]) : null,
      teamH,
      teamA,
      teamHScore: c[fh.indexOf('team_h_score')] !== '' ? Number(c[fh.indexOf('team_h_score')]) : null,
      teamAScore: c[fh.indexOf('team_a_score')] !== '' ? Number(c[fh.indexOf('team_a_score')]) : null,
      teamHDifficulty: Number(c[fh.indexOf('team_h_difficulty')] || 3),
      teamADifficulty: Number(c[fh.indexOf('team_a_difficulty')] || 3),
      finished: c[fh.indexOf('finished')].toLowerCase() === 'true',
      started: c[fh.indexOf('started')].toLowerCase() === 'true',
      kickoffTime: c[fh.indexOf('kickoff_time')] || null,
    };
    fixtures.push(fx);
    fxById.set(id, fx);
  }
  const gLines = gText.split(/\r?\n/);
  const gh = parseCsvLine(gLines[0]).map((s) => s.trim());
  const col = (n: string) => gh.indexOf(n);
  const allMatches: HistoricalPlayerMatch[] = [];
  const playerNamesByCode = new Map<number, string>();
  let maxGW = 0;
  for (let i = 1; i < gLines.length; i++) {
    if (!gLines[i]) continue;
    const c = parseCsvLine(gLines[i]);
    const rawPos = (c[col('position')] || '').toUpperCase();
    const pos: Position | null =
      rawPos === 'GK' || rawPos === 'GKP' ? 'GKP' : rawPos === 'DEF' || rawPos === 'MID' || rawPos === 'FWD' ? rawPos : null;
    if (!pos) continue;
    const info = codeByEl.get(Number(c[col('element')]));
    const fx = fxById.get(Number(c[col('fixture')]));
    if (!info || !fx) continue;
    const gw = Number(c[col('GW')]);
    if (gw > maxGW) maxGW = gw;
    const wasHome = c[col('was_home')].toLowerCase() === 'true';
    playerNamesByCode.set(info.code, c[col('name')] || info.name);
    allMatches.push({
      playerId: info.code,
      teamId: wasHome ? fx.teamH : fx.teamA,
      opponentId: wasHome ? fx.teamA : fx.teamH,
      position: pos,
      event: gw,
      wasHome,
      minutes: Number(c[col('minutes')] || 0),
      starts: Number(c[col('starts')] || 0) > 0 ? 1 : 0,
      totalPoints: Number(c[col('total_points')] || 0),
      goalsScored: Number(c[col('goals_scored')] || 0),
      assists: Number(c[col('assists')] || 0),
      cleanSheets: Number(c[col('clean_sheets')] || 0) > 0 ? 1 : 0,
      goalsConceded: Number(c[col('goals_conceded')] || 0),
      saves: Number(c[col('saves')] || 0),
      yellowCards: Number(c[col('yellow_cards')] || 0),
      redCards: Number(c[col('red_cards')] || 0),
      bonus: Number(c[col('bonus')] || 0),
      bps: Number(c[col('bps')] || 0),
      creativity: Number(c[col('creativity')] || 0),
      threat: Number(c[col('threat')] || 0),
      influence: Number(c[col('influence')] || 0),
      defCon: 0,
      xG: Number(c[col('expected_goals')] || 0),
      xA: Number(c[col('expected_assists')] || 0),
      xGC: Number(c[col('expected_goals_conceded')] || 0),
      ownGoals: Number(c[col('own_goals')] || 0),
      penaltiesSaved: Number(c[col('penalties_saved')] || 0),
      penaltiesMissed: Number(c[col('penalties_missed')] || 0),
      kickoffTime: fx.kickoffTime,
    });
  }
  return { teamIds: [...teamSet].sort((a, b) => a - b), fixtures, allMatches, playerNamesByCode, maxGW };
}

function summarizeSeason(params: {
  allMatches: HistoricalPlayerMatch[];
  fixtures: FixtureRecord[];
  playerNames: Map<number, string>;
  teamIds: number[];
  maxGW: number;
  priorsById: Map<number, any>;
  defConDispersions?: Record<Position, number>;
  priorStrengths?: Map<number, TeamStrengths>;
  hasDefCon: boolean;
  runSimParity?: boolean;
}) {
  const { allMatches, fixtures, playerNames, teamIds, maxGW, priorsById, defConDispersions, priorStrengths, hasDefCon, runSimParity } = params;
  const t0 = Date.now();
  const wf = runWalkForwardBacktest({
    allMatches,
    fixtures,
    playerNames,
    teamIds,
    latestGW: maxGW,
    isLiveGWInProgress: false,
    window,
    multiSeasonPriorsByPlayerId: priorsById,
    defConDispersions,
    priorSeasonTeamStrengths: priorStrengths,
    collectEvalRows: true,
  });
  const secs = (Date.now() - t0) / 1000;
  const rows = wf.evalRows ?? [];

  const byPlayer = new Map<number, HistoricalPlayerMatch[]>();
  for (const m of allMatches) {
    const a = byPlayer.get(m.playerId);
    if (a) a.push(m);
    else byPlayer.set(m.playerId, [m]);
  }
  const posPPA: Record<Position, number> = { GKP: 3.6, DEF: 3.2, MID: 3.3, FWD: 3.6 };
  const ppg = rows.map((r) => {
    const prior = (byPlayer.get(r.playerId) ?? []).filter((m) => m.event < r.event).sort((a, b) => b.event - a.event);
    const apps = prior.filter((m) => m.minutes > 0);
    const ppa = (apps.reduce((s, m) => s + m.totalPoints, 0) + 3 * posPPA[r.position]) / (apps.length + 3);
    const last5 = prior.slice(0, 5);
    const play = last5.length ? last5.filter((m) => m.minutes > 0).length / last5.length : 0.3;
    return ppa * play;
  });

  const accuracy: Record<string, unknown> = {};
  const groups: Array<[string, (r: WalkForwardEvalRow) => boolean]> = [
    ['ALL', () => true],
    ...POS.map((p) => [p, (r: WalkForwardEvalRow) => r.position === p] as [string, (r: WalkForwardEvalRow) => boolean]),
    ...POS.map((p) => [`${p}_likelyStarters`, (r: WalkForwardEvalRow) => r.position === p && r.fv.pStart >= 0.7] as [string, (r: WalkForwardEvalRow) => boolean]),
  ];
  for (const [g, f] of groups) {
    const idx = rows.map((r, i) => (f(r) ? i : -1)).filter((i) => i >= 0);
    const p = idx.map((i) => rows[i].pred);
    const y = idx.map((i) => rows[i].y);
    const b5 = idx.map((i) => rows[i].baselineLast5);
    const bp = idx.map((i) => ppg[i]);
    accuracy[g] = {
      n: idx.length,
      rmse: r3(rmse(p, y)),
      rmseLast5: r3(rmse(b5, y)),
      rmsePPG: r3(rmse(bp, y)),
      mae: r3(mae(p, y)),
      bias: r3(mean(p) - mean(y)),
      spearman: spearmanCorrelation(p, y),
      spearmanPPG: spearmanCorrelation(bp, y),
    };
  }

  const decision: Record<string, unknown> = {};
  const gws = Array.from(new Set(rows.map((r) => r.event))).sort((a, b) => a - b);
  for (const pos of POS) {
    const k = TOPK[pos];
    const per = { model: [] as number[], last5: [] as number[], ppg: [] as number[], oracle: [] as number[], diffVsPPG: [] as number[] };
    for (const gw of gws) {
      const idx = rows.map((r, i) => (r.event === gw && r.position === pos ? i : -1)).filter((i) => i >= 0);
      if (idx.length < k * 2) continue;
      const topBy = (score: (i: number) => number) =>
        mean([...idx].sort((a, b) => score(b) - score(a)).slice(0, k).map((i) => rows[i].y));
      const m = topBy((i) => rows[i].pred);
      const b = topBy((i) => ppg[i]);
      per.model.push(m);
      per.ppg.push(b);
      per.last5.push(topBy((i) => rows[i].baselineLast5));
      per.oracle.push(topBy((i) => rows[i].y));
      per.diffVsPPG.push(m - b);
    }
    decision[pos] = {
      k,
      gws: per.model.length,
      modelTopK: r3(mean(per.model)),
      ppgTopK: r3(mean(per.ppg)),
      last5TopK: r3(mean(per.last5)),
      oracleTopK: r3(mean(per.oracle)),
      modelMinusPPG_CI95: bootCI(per.diffVsPPG),
    };
  }

  const comp: Record<string, Record<string, { pred: number; act: number }>> = {};
  for (const pos of POS) {
    const sub = rows.filter((r) => r.position === pos);
    const n = Math.max(1, sub.length);
    const sum = (f: (r: WalkForwardEvalRow) => number) => sub.reduce((s, r) => s + f(r), 0) / n;
    const gcStep = pos === 'GKP' || pos === 'DEF' ? 2 : 0;
    const csPts = pos === 'GKP' || pos === 'DEF' ? 4 : pos === 'MID' ? 1 : 0;
    const dcThr = pos === 'DEF' ? 10 : 12;
    comp[pos] = {
      appearance: { pred: sum((r) => r.fv.appExpected), act: sum((r) => (r.match.minutes >= 60 ? 2 : r.match.minutes > 0 ? 1 : 0)) },
      goals: { pred: sum((r) => r.fv.xGExpected), act: sum((r) => r.match.goalsScored * (pos === 'GKP' ? 10 : pos === 'DEF' ? 6 : pos === 'MID' ? 5 : 4)) },
      assists: { pred: sum((r) => r.fv.xAExpected), act: sum((r) => r.match.assists * 3) },
      cleanSheet: { pred: sum((r) => r.fv.cleanSheetProb * csPts), act: sum((r) => (r.match.minutes >= 60 && r.match.cleanSheets > 0 ? csPts : 0)) },
      goalsConceded: { pred: sum((r) => r.fv.expectedGCPenalty), act: sum((r) => (gcStep ? -Math.floor(r.match.goalsConceded / gcStep) : 0)) },
      savesOnly: { pred: sum((r) => r.fv.savesOnlyExpected ?? r.fv.savesExpected), act: sum((r) => (pos === 'GKP' ? Math.floor(r.match.saves / 3) : 0)) },
      penSaveEv: { pred: sum((r) => r.fv.gkpPenSaveEv ?? 0), act: sum((r) => (r.match.penaltiesSaved ?? 0) * 5 - (r.match.ownGoals ?? 0) * 2) },
      defCon: { pred: sum((r) => r.fv.defConExpected), act: sum((r) => (hasDefCon && pos !== 'GKP' && r.match.defCon >= dcThr ? 2 : 0)) },
      bonus: { pred: sum((r) => r.fv.bonusExpected), act: sum((r) => Math.min(3, Math.max(0, r.match.bonus))) },
      cards: { pred: sum((r) => r.fv.cardsExpected), act: sum((r) => -r.match.yellowCards - 3 * r.match.redCards) },
      total: { pred: sum((r) => r.pred), act: sum((r) => r.y) },
    };
    for (const k of Object.keys(comp[pos])) {
      comp[pos][k] = { pred: r3(comp[pos][k].pred), act: r3(comp[pos][k].act) };
    }
  }

  const reliability = (sel: WalkForwardEvalRow[], prob: (r: WalkForwardEvalRow) => number, hit: (r: WalkForwardEvalRow) => boolean, edges: number[]) => {
    const out: Array<{ bin: string; n: number; pred: number; act: number }> = [];
    for (let i = 0; i < edges.length - 1; i++) {
      const s = sel.filter((r) => prob(r) >= edges[i] && prob(r) < edges[i + 1]);
      if (s.length < 30) continue;
      out.push({ bin: `${edges[i]}-${edges[i + 1]}`, n: s.length, pred: r3(mean(s.map(prob))), act: r3(s.filter(hit).length / s.length) });
    }
    const brier = mean(sel.map((r) => (prob(r) - (hit(r) ? 1 : 0)) ** 2));
    const base = sel.filter(hit).length / Math.max(1, sel.length);
    return { n: sel.length, brier: r3(brier), skill: r3(1 - brier / Math.max(1e-9, base * (1 - base))), bins: out };
  };

  // Team-level GA calibration
  const teamFx = new Map<string, number>();
  for (const r of rows) {
    const key = `${r.event}:${r.match.teamId}:${r.match.opponentId}`;
    if (!teamFx.has(key)) teamFx.set(key, r.fv.expectedTeamGA);
  }
  const fxIdx = new Map<string, number>();
  for (const f of fixtures) {
    if (f.event === null || f.teamHScore === null || f.teamAScore === null) continue;
    fxIdx.set(`${f.event}:${f.teamH}:${f.teamA}`, f.teamAScore);
    fxIdx.set(`${f.event}:${f.teamA}:${f.teamH}`, f.teamHScore);
  }
  const teamRows: Array<{ lam: number; ga: number }> = [];
  for (const [k, lam] of teamFx.entries()) {
    const ga = fxIdx.get(k);
    if (ga !== undefined) teamRows.push({ lam, ga });
  }
  const lm = mean(teamRows.map((t) => t.lam));
  const gm = mean(teamRows.map((t) => t.ga));
  let num = 0, den = 0;
  for (const t of teamRows) { num += (t.lam - lm) * (t.ga - gm); den += (t.lam - lm) ** 2; }
  const csBrierTeam = mean(teamRows.map((t) => (Math.exp(-t.lam) - (t.ga === 0 ? 1 : 0)) ** 2));

  // Conditional 60+ DEF Def-Con & GKP Saves & GKP/DEF Bonus
  const gk60 = rows.filter((r) => r.position === 'GKP' && r.match.minutes >= 60);
  const def60 = rows.filter((r) => r.position === 'DEF' && r.match.minutes >= 60);
  const gkAll = rows.filter((r) => r.position === 'GKP');
  const defAll = rows.filter((r) => r.position === 'DEF');

  const condSavePtsPred = gk60.map((r) => (r.fv.savesOnlyExpected ?? r.fv.savesExpected) / Math.max(0.01, r.fv.p60Plus));
  const condSavePtsAct = gk60.map((r) => Math.floor(r.match.saves / 3));

  const gkBonusPred = gkAll.map((r) => r.fv.bonusExpected);
  const gkBonusAct = gkAll.map((r) => Math.min(3, Math.max(0, r.match.bonus)));
  const defBonusPred = defAll.map((r) => r.fv.bonusExpected);
  const defBonusAct = defAll.map((r) => Math.min(3, Math.max(0, r.match.bonus)));

  let defConCond60: unknown = null;
  if (hasDefCon) {
    const dcCondPred = def60.map((r) => r.fv.defConProb / Math.max(0.01, r.fv.p60Plus));
    const dcCondAct = def60.map((r) => (r.match.defCon >= 10 ? 1 : 0));
    defConCond60 = {
      n: def60.length,
      brier: Number(mean(dcCondPred.map((p, i) => (p - dcCondAct[i]) ** 2)).toFixed(5)),
      meanPred: r3(mean(dcCondPred)),
      meanAct: r3(mean(dcCondAct)),
      spearman: spearmanCorrelation(dcCondPred, dcCondAct),
    };
  }

  // Optional 50-fixture simulation vs analytical parity check (includes unplayed backup GKPs!)
  let simParity: Record<string, { n: number; meanAna: number; meanSim: number; diff: number }> | null = null;
  if (runSimParity) {
    const diffs: Record<Position, { ana: number[]; sim: number[] }> = {
      GKP: { ana: [], sim: [] },
      DEF: { ana: [], sim: [] },
      MID: { ana: [], sim: [] },
      FWD: { ana: [], sim: [] },
    };
    const allPlayerIds = Array.from(byPlayer.keys());
    const simFixtures = fixtures.filter((f) => f.event !== null && f.event >= 15 && f.event <= 20 && f.finished).slice(0, 50);
    const strByGw = new Map<number, Map<number, TeamStrengths>>();
    const activeByTeam = new Map<number, number[]>();
    for (const pid of allPlayerIds) {
      const last = (byPlayer.get(pid) ?? [])[byPlayer.get(pid)!.length - 1];
      if (!last) continue;
      const arr = activeByTeam.get(last.teamId) ?? [];
      arr.push(pid);
      activeByTeam.set(last.teamId, arr);
    }

    for (const fx of simFixtures) {
      const gw = fx.event!;
      let str = strByGw.get(gw);
      if (!str) {
        str = computeTeamStrengthsPreDeadline(fixtures, gw, teamIds, 0.95, priorStrengths, allMatches.filter((m) => m.event < gw), 0.65);
        strByGw.set(gw, str);
      }
      const { lambdaHome, lambdaAway } = computeFixtureGoalLambdas(str.get(fx.teamH), str.get(fx.teamA));
      const buildTeamInputs = (tid: number, oid: number, isHome: boolean): MatchSimPlayerInput[] => {
        const out: MatchSimPlayerInput[] = [];
        const normGrp: Array<{ position: Position; fv: any }> = [];
        for (const pid of activeByTeam.get(tid) ?? []) {
          const hist = (byPlayer.get(pid) ?? []).filter((m) => m.event < gw);
          if (hist.length === 0) continue;
          const pos = hist[hist.length - 1].position;
          const fv = extractPlayerFixtureFeatures({
            playerId: pid, teamId: tid, position: pos, opponentId: oid, wasHome: isHome,
            cutoffEvent: gw, targetKickoffTime: fx.kickoffTime, priorMatches: hist,
            teamStrengths: str!, fixtures, window, multiSeasonPrior: priorsById.get(pid) ?? null,
            defConDispersions, physicsScales: wf.physicsScales, minutesModel: wf.minutesModel,
          });
          if (hist.some((m) => m.event >= gw - 4 && m.minutes > 0)) {
            normGrp.push({ position: pos, fv });
          }
          out.push({ playerId: pid, teamId: tid, position: pos, fv });
        }
        normalizeClubStartProbs(normGrp);
        for (const inp of out) inp.analyticalExpectedPoints = scoreFixturePrediction(wf.models[inp.position], inp.fv).expectedPoints;
        return out;
      };
      const homeInputs = buildTeamInputs(fx.teamH, fx.teamA, true);
      const awayInputs = buildTeamInputs(fx.teamA, fx.teamH, false);
      const sim = simulateMatchFixture10k({
        fixtureId: fx.id, homeTeamId: fx.teamH, awayTeamId: fx.teamA,
        homePlayers: homeInputs, awayPlayers: awayInputs,
        lambdaHome, lambdaAway, dixonColesRho: wf.dixonColesRho, draws: 1500, seed: 2026 + fx.id * 31,
      });
      for (const inp of [...homeInputs, ...awayInputs]) {
        if (inp.fv.pStart < 0.7) continue;
        const dist = sim.players.get(inp.playerId);
        if (!dist) continue;
        diffs[inp.position].ana.push(inp.analyticalExpectedPoints ?? 0);
        diffs[inp.position].sim.push(dist.summary.mean);
      }
    }
    simParity = {};
    for (const pos of POS) {
      const ma = mean(diffs[pos].ana);
      const ms = mean(diffs[pos].sim);
      simParity[pos] = { n: diffs[pos].ana.length, meanAna: r3(ma), meanSim: r3(ms), diff: r3(ms - ma) };
    }
  }

  return {
    runtimeSec: r3(secs),
    evalRows: rows.length,
    physicsScales: wf.physicsScales,
    summary: {
      rmse: wf.summary.rmse,
      baselineRmse: wf.summary.baselineRmse,
      within2Pct: wf.summary.within2Pct,
      spearman: wf.summary.spearman,
      calibrationSlope: wf.summary.calibrationSlope,
      brierDetails: wf.summary.brierDetails,
    },
    accuracy,
    decision,
    componentsPerPosition: comp,
    cleanSheetReliability: reliability(rows.filter((r) => r.position === 'DEF' || r.position === 'GKP'), (r) => r.fv.cleanSheetProb, (r) => r.match.minutes >= 60 && r.match.cleanSheets > 0, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.01]),
    defConReliabilityDEF: hasDefCon ? reliability(defAll, (r) => r.fv.defConProb, (r) => r.match.defCon >= 10, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.01]) : null,
    defConCond60DEF: defConCond60,
    teamGoalsAgainst: {
      n: teamRows.length,
      meanLambda: r3(lm),
      meanGA: r3(gm),
      gaRMSE: Number(rmse(teamRows.map((t) => t.lam), teamRows.map((t) => t.ga)).toFixed(4)),
      csBrier: Number(csBrierTeam.toFixed(5)),
      slopeGAonLambda: r3(num / Math.max(1e-9, den)),
    },
    gkpSavePtsCond60: {
      n: gk60.length,
      rmse: Number(rmse(condSavePtsPred, condSavePtsAct).toFixed(4)),
      meanPred: r3(mean(condSavePtsPred)),
      meanAct: r3(mean(condSavePtsAct)),
      spearman: spearmanCorrelation(condSavePtsPred, condSavePtsAct),
    },
    bonusMetrics: {
      GKP: { rmse: Number(rmse(gkBonusPred, gkBonusAct).toFixed(4)), meanPred: r3(mean(gkBonusPred)), meanAct: r3(mean(gkBonusAct)), spearman: spearmanCorrelation(gkBonusPred, gkBonusAct) },
      DEF: { rmse: Number(rmse(defBonusPred, defBonusAct).toFixed(4)), meanPred: r3(mean(defBonusPred)), meanAct: r3(mean(defBonusAct)), spearman: spearmanCorrelation(defBonusPred, defBonusAct) },
    },
    simParityLikelyStarters: simParity,
  };
}

async function main() {
  const ds2526 = await getSeason202526WalkForwardDataset();
  if (!ds2526) throw new Error('2025/26 walk-forward dataset missing');

  const archive2526 = buildMultiSeasonBundleFromTexts([
    {
      season: '2024/25', seasonWeight: 1.0,
      gwText: read('vaastav-2425-gw.csv'), playersText: read('vaastav-2425-players.csv'),
      fixturesText: read('vaastav-2425-fixtures.csv'), teamsText: read('vaastav-2425-teams.csv'),
      computeTeamStrengths: true,
    },
    { season: '2023/24', seasonWeight: 0.55, gwText: read('vaastav-2324-gw.csv'), playersText: read('vaastav-2324-players.csv') },
  ]);
  const priorStrengths2526 = new Map<number, TeamStrengths>();
  const teams2526 = read('vaastav-2526-teams.csv');
  if (teams2526 && archive2526.priorSeasonTeamStrengthsByCode) {
    const lines = teams2526.split(/\r?\n/);
    const h = lines[0].split(',');
    const iId = h.indexOf('id');
    const iCode = h.indexOf('code');
    for (const line of lines.slice(1)) {
      if (!line) continue;
      const c = line.split(',');
      const s = archive2526.priorSeasonTeamStrengthsByCode.get(Number(c[iCode]));
      if (s) priorStrengths2526.set(Number(c[iId]), s);
    }
  }

  const s2526Report = summarizeSeason({
    allMatches: ds2526.allMatches,
    fixtures: ds2526.fixtures,
    playerNames: ds2526.playerNamesByCode,
    teamIds: ds2526.teamIds,
    maxGW: ds2526.maxGW,
    priorsById: new Map(Array.from(archive2526.priorsByCode.entries())),
    defConDispersions: archive2526.defConDispersions,
    priorStrengths: priorStrengths2526,
    hasDefCon: true,
    runSimParity: true,
  });

  // Also run leak-free 2024/25 evaluation (priors from 2023/24 only) to guard against single-season overfitting
  const ds2425 = loadCsvSeason('vaastav-2425-gw.csv', 'vaastav-2425-players.csv', 'vaastav-2425-fixtures.csv');
  let s2425Report: unknown = null;
  if (ds2425) {
    const archive2425 = buildMultiSeasonBundleFromTexts([
      {
        season: '2023/24', seasonWeight: 1.0,
        gwText: read('vaastav-2324-gw.csv'), playersText: read('vaastav-2324-players.csv'),
        fixturesText: read('vaastav-2324-fixtures.csv'), teamsText: read('vaastav-2324-teams.csv'),
        computeTeamStrengths: true,
      },
    ]);
    const priorStrengths2425 = new Map<number, TeamStrengths>();
    const teams2425 = read('vaastav-2425-teams.csv');
    if (teams2425 && archive2425.priorSeasonTeamStrengthsByCode) {
      const lines = teams2425.split(/\r?\n/);
      const h = lines[0].split(',');
      const iId = h.indexOf('id');
      const iCode = h.indexOf('code');
      for (const line of lines.slice(1)) {
        if (!line) continue;
        const c = line.split(',');
        const s = archive2425.priorSeasonTeamStrengthsByCode.get(Number(c[iCode]));
        if (s) priorStrengths2425.set(Number(c[iId]), s);
      }
    }
    s2425Report = summarizeSeason({
      allMatches: ds2425.allMatches,
      fixtures: ds2425.fixtures,
      playerNames: ds2425.playerNamesByCode,
      teamIds: ds2425.teamIds,
      maxGW: ds2425.maxGW,
      priorsById: new Map(Array.from(archive2425.priorsByCode.entries())),
      defConDispersions: archive2425.defConDispersions,
      priorStrengths: priorStrengths2425,
      hasDefCon: false,
      runSimParity: false,
    });
  }

  const report = { label, window, season202526: s2526Report, season202425: s2425Report };
  if (outPath) fs.writeFileSync(outPath, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
