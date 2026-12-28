import { getDashboardPayload } from '../server/fplService';
import { getMultiSeasonPriors } from '../server/historyArchive';
import {
  buildTeamMatchXGIndex,
  computeFixtureGoalLambdas,
  computeTeamStrengthsPreDeadline,
  DEFAULT_DEFCON_DISPERSION,
  extractPlayerFixtureFeatures,
  round2,
  round3,
  runWalkForwardBacktest,
  scoreFixturePrediction,
  simulateMatchFixture10k,
  aggregatePlayerDraws,
  type FixtureRecord,
  type HistoricalPlayerMatch,
  type MatchSimPlayerInput,
  type PlayerDrawDistribution,
  type Position,
  type PositionRidgeModel,
} from '../server/predictionEngine';
import { elementTypeToPosition } from '../server/scoringConfig';

const REOPEN_TRIGGERS = {
  maxBiasAbs: 0.35,
  minCoveragePct: 72,
  maxCoveragePct: 92,
  minBlankBss: 0.0,
  minHaulBss: 0.0,
  maxRmseDegradationVsLast5: 0.0,
};

async function fetch202627Matches() {
  const UA = { 'User-Agent': 'PitchMetric-FPL/1.0 (+monitor-6gw)' };
  const getJson = async <T>(p: string): Promise<T> => {
    const res = await fetch(`https://fantasy.premierleague.com/api${p}`, { headers: UA });
    if (!res.ok) throw new Error(`FPL ${res.status} on ${p}`);
    return (await res.json()) as T;
  };
  const [bootstrap, rawFixtures] = await Promise.all([getJson<any>('/bootstrap-static/'), getJson<any[]>('/fixtures/')]);
  const events: any[] = bootstrap.events ?? [];
  const finishedEvents = events.filter((e) => e.finished);
  const completedGW = finishedEvents.length > 0 ? Math.max(...finishedEvents.map((e) => Number(e.id))) : 0;

  const elMeta = new Map<number, { teamId: number; position: Position; code: number; name: string }>();
  for (const el of bootstrap.elements ?? []) {
    elMeta.set(Number(el.id), {
      teamId: Number(el.team),
      position: elementTypeToPosition(Number(el.element_type)),
      code: Number(el.code ?? 0),
      name: String(el.web_name),
    });
  }
  const teamIds: number[] = (bootstrap.teams ?? []).map((t: any) => Number(t.id));
  const fixtures: FixtureRecord[] = rawFixtures.map((f) => ({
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
  const fxById = new Map(fixtures.map((f) => [f.id, f]));

  const gwResps = await Promise.all(
    Array.from({ length: completedGW }, (_, i) => i + 1).map((gw) =>
      getJson<any>(`/event/${gw}/live/`).then((data) => ({ gw, data })),
    ),
  );
  const allMatches: HistoricalPlayerMatch[] = [];
  for (const { gw, data } of gwResps) {
    for (const entry of data?.elements ?? []) {
      const id = Number(entry.id);
      const meta = elMeta.get(id);
      if (!meta) continue;
      const st = entry.stats ?? {};
      const ex: any[] = Array.isArray(entry.explain) ? entry.explain : [];
      if (ex.length === 0) continue;
      const scale = ex.length > 1 ? 1 / ex.length : 1;
      for (const exp of ex) {
        const fx = fxById.get(Number(exp.fixture));
        if (!fx) continue;
        if (!fx.started && !fx.finished && Number(st.minutes ?? 0) === 0) continue;
        const wasHome = fx.teamH === meta.teamId;
        const opponentId = wasHome ? fx.teamA : fx.teamH;
        allMatches.push({
          playerId: id,
          teamId: meta.teamId,
          opponentId,
          position: meta.position,
          event: gw,
          wasHome,
          minutes: Math.round(Number(st.minutes ?? 0) * scale),
          starts: Number(st.starts ?? 0) > 0 ? 1 : 0,
          totalPoints: Number(st.total_points ?? 0) * scale,
          goalsScored: Number(st.goals_scored ?? 0) * scale,
          assists: Number(st.assists ?? 0) * scale,
          cleanSheets: Number(st.clean_sheets ?? 0) > 0 ? 1 : 0,
          goalsConceded: Number(st.goals_conceded ?? 0) * scale,
          saves: Number(st.saves ?? 0) * scale,
          yellowCards: Number(st.yellow_cards ?? 0) * scale,
          redCards: Number(st.red_cards ?? 0) * scale,
          bonus: Number(st.bonus ?? 0) * scale,
          bps: Number(st.bps ?? 0) * scale,
          creativity: Number(st.creativity ?? 0) * scale,
          threat: Number(st.threat ?? 0) * scale,
          influence: Number(st.influence ?? 0) * scale,
          defCon: Number(st.defensive_contribution ?? 0) * scale,
          xG: Number(st.expected_goals ?? 0) * scale,
          xA: Number(st.expected_assists ?? 0) * scale,
          xGC: Number(st.expected_goals_conceded ?? 0) * scale,
          kickoffTime: fx.kickoffTime,
        });
      }
    }
  }
  return { allMatches, fixtures, teamIds, elMeta, completedGW };
}

async function main() {
  const [dash, data, archive] = await Promise.all([
    getDashboardPayload('recent_5', false),
    fetch202627Matches(),
    getMultiSeasonPriors(false),
  ]);

  const endGW = data.completedGW;
  const startGW = Math.max(4, endGW - 5);
  console.log(`=== 6-GW ROLLING MONITORING REPORT (GW${startGW}–GW${endGW}, v5-physics-logistic-dc) ===\n`);

  const priorsByPlayerId = new Map<number, any>();
  for (const [id, meta] of data.elMeta.entries()) {
    const p = archive.priorsByCode.get(meta.code);
    if (p) priorsByPlayerId.set(id, p);
  }
  const names = new Map(Array.from(data.elMeta.entries()).map(([id, m]) => [id, m.name]));
  const wf = runWalkForwardBacktest({
    allMatches: data.allMatches,
    fixtures: data.fixtures,
    playerNames: names,
    teamIds: data.teamIds,
    latestGW: endGW,
    isLiveGWInProgress: false,
    window: 'recent_5',
    multiSeasonPriorsByPlayerId: priorsByPlayerId,
    defConDispersions: archive.defConDispersions ?? DEFAULT_DEFCON_DISPERSION,
  });

  // Compute match-level simulation & accuracy strictly on the rolling 6-GW window [startGW, endGW]
  const recentAudit = wf.auditRows.filter((r) => r.gw >= startGW && r.gw <= endGW);
  const actualByGwPlayer = new Map<string, { pts: number; pos: Position }>();
  for (const m of data.allMatches) {
    if (m.event < startGW || m.event > endGW) continue;
    const k = `${m.event}:${m.playerId}`;
    const prev = actualByGwPlayer.get(k);
    if (prev) prev.pts += m.totalPoints;
    else actualByGwPlayer.set(k, { pts: m.totalPoints, pos: m.position });
  }

  let simCovHits = 0, simCovN = 0;
  let blankPredSum = 0, blankActSum = 0, blankBsModel = 0, blankBsClim = 0;
  let haulPredSum = 0, haulActSum = 0, haulBsModel = 0, haulBsClim = 0;
  const simRows: Array<{ actual: number; p10: number; p90: number; pBlank: number; pHaul: number; pred: number; pos: Position }> = [];

  const matchXGIndex = buildTeamMatchXGIndex(data.fixtures, data.allMatches);
  for (let gw = startGW; gw <= endGW; gw++) {
    const gwFx = data.fixtures.filter((f) => f.event === gw);
    const strengths = computeTeamStrengthsPreDeadline(data.fixtures, gw, data.teamIds, 0.92, undefined, matchXGIndex, 0.65);
    const active = Array.from(
      new Set(data.allMatches.filter((m) => m.event >= gw - 4 && m.event < gw && m.minutes > 0).map((m) => m.playerId)),
    );
    const fxInputs = new Map<number, { fx: FixtureRecord; h: MatchSimPlayerInput[]; a: MatchSimPlayerInput[] }>();
    for (const fx of gwFx) fxInputs.set(fx.id, { fx, h: [], a: [] });

    const predMap = new Map<number, { pred: number; pos: Position }>();
    for (const pid of active) {
      const prior = data.allMatches.filter((m) => m.playerId === pid && m.event < gw).sort((a, b) => a.event - b.event);
      if (prior.length === 0) continue;
      const latest = prior[prior.length - 1];
      const fxs = gwFx.filter((f) => f.teamH === latest.teamId || f.teamA === latest.teamId);
      let xSum = 0;
      for (const fx of fxs) {
        const wasHome = fx.teamH === latest.teamId;
        const fv = extractPlayerFixtureFeatures({
          playerId: pid, teamId: latest.teamId, position: latest.position,
          opponentId: wasHome ? fx.teamA : fx.teamH, wasHome, cutoffEvent: gw, targetKickoffTime: fx.kickoffTime,
          priorMatches: prior, teamStrengths: strengths, fixtures: data.fixtures, window: 'recent_5',
          multiSeasonPrior: priorsByPlayerId.get(pid) ?? null,
          defConDispersions: archive.defConDispersions, physicsScales: wf.physicsScales,
          minutesModel: wf.minutesModel,
        });
        const mdl: PositionRidgeModel = {
          position: latest.position, weights: [], intercept: 0, lambda: 0, decay: 0.92,
          trainRows: 0, effectiveSampleSize: 0, mode: 'v5_physics',
          defConDispersion: archive.defConDispersions[latest.position],
          goalConversion: wf.physicsScales.goalConversion[latest.position],
          assistConversion: wf.physicsScales.assistConversion[latest.position],
          bonusScale: wf.physicsScales.bonusScale[latest.position],
        };
        xSum += scoreFixturePrediction(mdl, fv).expectedPoints;
        const slot = fxInputs.get(fx.id)!;
        if (wasHome) slot.h.push({ playerId: pid, teamId: latest.teamId, position: latest.position, fv });
        else slot.a.push({ playerId: pid, teamId: latest.teamId, position: latest.position, fv });
      }
      if (fxs.length > 0) predMap.set(pid, { pred: xSum, pos: latest.position });
    }

    const drawsByPid = new Map<number, PlayerDrawDistribution[]>();
    for (const { fx, h, a } of fxInputs.values()) {
      if (h.length === 0 || a.length === 0) continue;
      const { lambdaHome, lambdaAway } = computeFixtureGoalLambdas(strengths.get(fx.teamH), strengths.get(fx.teamA));
      const sim = simulateMatchFixture10k({
        fixtureId: fx.id, homeTeamId: fx.teamH, awayTeamId: fx.teamA, homePlayers: h, awayPlayers: a,
        lambdaHome,
        lambdaAway,
        dixonColesRho: wf.dixonColesRho,
        draws: 3000, seed: 20261227 + gw * 1000 + fx.id,
      });
      for (const [pid, d] of sim.players.entries()) {
        drawsByPid.set(pid, [...(drawsByPid.get(pid) ?? []), d]);
      }
    }

    for (const [pid, info] of predMap.entries()) {
      const act = actualByGwPlayer.get(`${gw}:${pid}`);
      if (!act) continue;
      const dl = drawsByPid.get(pid) ?? [];
      const agg = dl.length > 0 ? aggregatePlayerDraws(dl) : { p10: 0, p90: 0, pBlank2OrLess: 1, pHaul10Plus: 0 };
      simRows.push({ actual: act.pts, p10: agg.p10, p90: agg.p90, pBlank: agg.pBlank2OrLess, pHaul: agg.pHaul10Plus, pred: info.pred, pos: info.pos });
      simCovN++;
      if (act.pts >= agg.p10 && act.pts <= agg.p90) simCovHits++;
    }
  }

  const rmse6 = simRows.length > 0 ? Math.sqrt(simRows.reduce((s, r) => s + (r.pred - r.actual) ** 2, 0) / simRows.length) : 0;
  const bias6 = simRows.length > 0 ? simRows.reduce((s, r) => s + (r.pred - r.actual), 0) / simRows.length : 0;
  const covPct = simCovN > 0 ? (simCovHits / simCovN) * 100 : 0;
  const blankRate = simRows.reduce((s, r) => s + (r.actual <= 2 ? 1 : 0), 0) / Math.max(1, simRows.length);
  const haulRate = simRows.reduce((s, r) => s + (r.actual >= 10 ? 1 : 0), 0) / Math.max(1, simRows.length);
  for (const r of simRows) {
    const ob = r.actual <= 2 ? 1 : 0;
    const oh = r.actual >= 10 ? 1 : 0;
    blankPredSum += r.pBlank; blankActSum += ob;
    blankBsModel += (r.pBlank - ob) ** 2; blankBsClim += (blankRate - ob) ** 2;
    haulPredSum += r.pHaul; haulActSum += oh;
    haulBsModel += (r.pHaul - oh) ** 2; haulBsClim += (haulRate - oh) ** 2;
  }
  const blankBss = 1 - blankBsModel / Math.max(1e-9, blankBsClim);
  const haulBss = 1 - haulBsModel / Math.max(1e-9, haulBsClim);

  const avgCapModel = recentAudit.length > 0 ? recentAudit.reduce((s, r) => s + r.topPickActual * 2, 0) / recentAudit.length : 0;

  console.log(`Rows in 6-GW rolling window (GW${startGW}–GW${endGW}): ${simRows.length}`);
  console.log(`  Accuracy:    6-GW RMSE = ${round3(rmse6)} | Season (GW4–${endGW}) v5 RMSE = ${wf.summary.rmse} vs last-5 = ${wf.summary.baselineRmse}`);
  console.log(`  Calibration: 6-GW Overall Bias = ${bias6 >= 0 ? '+' : ''}${round3(bias6)}`);
  for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as Position[]) {
    const sub = simRows.filter((r) => r.pos === pos);
    const pb = sub.length > 0 ? sub.reduce((s, r) => s + (r.pred - r.actual), 0) / sub.length : 0;
    console.log(`    ${pos} (n=${sub.length}): bias = ${pb >= 0 ? '+' : ''}${round3(pb)}`);
  }
  console.log(`  Intervals:   80% [p10, p90] coverage = ${round2(covPct)}%`);
  console.log(`  Events:      Blank pred=${round3(blankPredSum / simRows.length)} vs obs=${round3(blankActSum / simRows.length)} (BSS=${round3(blankBss)})`);
  console.log(`               Haul  pred=${round3(haulPredSum / simRows.length)} vs obs=${round3(haulActSum / simRows.length)} (BSS=${round3(haulBss)})`);
  console.log(`  Captaincy:   Mean 2x Captain Pts (GW${startGW}–GW${endGW}) = ${round2(avgCapModel)} pts/GW`);

  const triggers: string[] = [];
  if (Math.abs(bias6) > REOPEN_TRIGGERS.maxBiasAbs) triggers.push(`|bias|=${round3(Math.abs(bias6))} > ${REOPEN_TRIGGERS.maxBiasAbs}`);
  if (covPct < REOPEN_TRIGGERS.minCoveragePct || covPct > REOPEN_TRIGGERS.maxCoveragePct) triggers.push(`80% coverage=${round2(covPct)}% outside [${REOPEN_TRIGGERS.minCoveragePct}, ${REOPEN_TRIGGERS.maxCoveragePct}]`);
  if (blankBss <= REOPEN_TRIGGERS.minBlankBss) triggers.push(`Blank BSS=${round3(blankBss)} <= 0`);
  if (haulBss <= REOPEN_TRIGGERS.minHaulBss) triggers.push(`Haul BSS=${round3(haulBss)} <= 0`);
  if (wf.summary.rmse > wf.summary.baselineRmse + REOPEN_TRIGGERS.maxRmseDegradationVsLast5) triggers.push('RMSE worse than last-5');

  console.log('\nReopen Trigger Verdict:', triggers.length === 0 ? 'ALL CLEAR — HOLD FROZEN DESIGN' : `TRIGGER REOPEN: ${triggers.join('; ')}`);
  void dash;
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
