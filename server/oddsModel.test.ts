import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import {
  anytimeScorerImpliedXG,
  blendTeamGoalLambdas,
  devigOddsMultiplicative,
  devigOddsPower,
  parseFootballDataOddsCsv,
  solveMarketGoalLambdas,
} from './oddsModel';
import { dixonColesTau, extractPlayerFixtureFeatures, type HistoricalPlayerMatch, type TeamStrengths } from './predictionEngine';
import { matchOddsFixtureToFpl, normalizeOddsTeamName } from './oddsTeamMap';
import {
  computeSharpWeightedMarketLambdas,
  parseCreditsRemainingHeader,
  resolveConfiguredOddsBlendWeight,
  shouldReuseCachedOdds,
} from './oddsService';
import { scoreHoldoutSnapshots, verifySnapshotManifest } from '../scripts/score-holdout';
import { shouldCapturePreDeadlineSnapshot } from '../scripts/snapshot-gw';

function synthProbs(lh: number, la: number, rho = -0.065) {
  let pH = 0, pD = 0, pA = 0, pOver = 0, norm = 0;
  for (let x = 0; x <= 10; x++) {
    for (let y = 0; y <= 10; y++) {
      let px = Math.exp(-lh);
      for (let i = 1; i <= x; i++) px = (px * lh) / i;
      let py = Math.exp(-la);
      for (let j = 1; j <= y; j++) py = (py * la) / j;
      const tau = x <= 1 && y <= 1 ? dixonColesTau(x, y, lh, la, rho) : 1;
      const p = px * py * tau;
      norm += p;
      if (x > y) pH += p;
      else if (x === y) pD += p;
      else pA += p;
      if (x + y >= 3) pOver += p;
    }
  }
  return { pH: pH / norm, pD: pD / norm, pA: pA / norm, pOver: pOver / norm };
}

test('Phase 1.2: multiplicative and power de-vigged probabilities sum to 1.0', () => {
  const m = devigOddsMultiplicative([1.95, 3.6, 3.9]);
  const p = devigOddsPower([1.95, 3.6, 3.9]);
  assert.ok(m.overround > 1.03);
  assert.ok(Math.abs(m.probs.reduce((s, v) => s + v, 0) - 1) < 1e-9);
  assert.ok(Math.abs(p.probs.reduce((s, v) => s + v, 0) - 1) < 1e-9);
  // Power method penalizes longshot slightly more than favorite vs multiplicative
  assert.ok(p.probs[0] > m.probs[0]);
  assert.ok(p.probs[2] < m.probs[2]);
});

test('Phase 1.2: solveMarketGoalLambdas recovers synthetic Dixon-Coles lambdas accurately', () => {
  const truthH = 1.8;
  const truthA = 1.1;
  const sp = synthProbs(truthH, truthA, -0.065);
  const solved = solveMarketGoalLambdas(sp.pH, sp.pD, sp.pA, sp.pOver, -0.065);
  assert.ok(Math.abs(solved.lambdaHome - truthH) < 0.03, `Expected ~${truthH}, got ${solved.lambdaHome}`);
  assert.ok(Math.abs(solved.lambdaAway - truthA) < 0.03, `Expected ~${truthA}, got ${solved.lambdaAway}`);
  assert.ok(solved.pCleanSheetHome > 0.25 && solved.pCleanSheetHome < 0.45);
});

test('Phase 1.2: parseFootballDataOddsCsv blocks closing columns and skips Friday kickoffs', () => {
  const csv = [
    'Div,Date,HomeTeam,AwayTeam,PSH,PSD,PSA,P>2.5,P<2.5',
    'E0,16/08/2024,Man United,Fulham,1.60,4.20,5.25,1.65,2.25', // Friday 16 Aug 2024 -> skipped
    'E0,17/08/2024,Arsenal,Wolves,1.22,6.80,14.00,1.58,2.40',   // Saturday 17 Aug 2024 -> kept
  ].join('\n');
  assert.throws(
    () => parseFootballDataOddsCsv(csv, { allowColumns: ['PSCH', 'PSCD'] }),
    /Forbidden closing odds column/i,
  );
  const parsed = parseFootballDataOddsCsv(csv);
  assert.equal(parsed.skippedFriday, 1);
  assert.equal(parsed.matches.length, 1);
  assert.equal(parsed.matches[0].homeTeam, 'Arsenal');
  assert.equal(parsed.matches[0].sourceBook, 'Pinnacle');
  assert.ok(parsed.matches[0].lambdas.lambdaHome > parsed.matches[0].lambdas.lambdaAway);
});

test('Phase 1.2: blendTeamGoalLambdas monotonicity and anytimeScorerImpliedXG', () => {
  const dc = { lambdaHome: 1.2, lambdaAway: 1.4 };
  const mkt = { lambdaHome: 1.8, lambdaAway: 1.0 };
  assert.deepEqual(blendTeamGoalLambdas(dc, mkt, 0), dc);
  assert.deepEqual(blendTeamGoalLambdas(dc, mkt, 1), mkt);
  const b = blendTeamGoalLambdas(dc, mkt, 0.5);
  assert.equal(b.lambdaHome, 1.5);
  assert.equal(b.lambdaAway, 1.2);
  const xg = anytimeScorerImpliedXG(2.0, 1.0);
  assert.ok(Math.abs(xg - Math.log(2)) < 0.01);
});

test('v6.1: canonical team alias map matches EPL clubs and disambiguates kickoff window', () => {
  assert.equal(normalizeOddsTeamName('Nottingham Forest'), normalizeOddsTeamName("Nott'm Forest"));
  assert.equal(normalizeOddsTeamName('Wolverhampton Wanderers'), normalizeOddsTeamName('Wolves'));
  assert.equal(normalizeOddsTeamName('Brighton and Hove Albion'), normalizeOddsTeamName('Brighton'));
  assert.equal(normalizeOddsTeamName('Tottenham Hotspur'), normalizeOddsTeamName('Spurs'));
  assert.equal(normalizeOddsTeamName('Manchester City'), normalizeOddsTeamName('Man City'));
  assert.equal(normalizeOddsTeamName('Manchester United'), normalizeOddsTeamName('Man Utd'));
  assert.equal(normalizeOddsTeamName('Newcastle United'), normalizeOddsTeamName('Newcastle'));
  assert.equal(normalizeOddsTeamName('West Ham United'), normalizeOddsTeamName('West Ham'));

  const fplTeams = [
    { id: 1, name: 'Arsenal', shortName: 'ARS' },
    { id: 20, name: 'Wolves', shortName: 'WOL' },
    { id: 16, name: "Nott'm Forest", shortName: 'NFO' },
    { id: 17, name: 'Spurs', shortName: 'TOT' },
  ];
  const fplFixtures = [
    { id: 101, event: 20, teamH: 1, teamA: 20, kickoffTime: '2027-01-10T15:00:00Z' },
    { id: 102, event: 20, teamH: 16, teamA: 17, kickoffTime: '2027-01-11T14:00:00Z' },
    { id: 201, event: 30, teamH: 1, teamA: 20, kickoffTime: '2027-04-10T15:00:00Z' },
  ];
  const res = matchOddsFixtureToFpl(
    [
      { homeTeam: 'Arsenal', awayTeam: 'Wolverhampton Wanderers', commenceTime: '2027-01-10T15:00:00Z' },
      { homeTeam: 'Nottingham Forest', awayTeam: 'Tottenham Hotspur', commenceTime: '2027-01-11T14:00:00Z' },
      { homeTeam: 'Mystery FC', awayTeam: 'Arsenal', commenceTime: '2027-01-10T15:00:00Z' },
    ],
    fplTeams,
    fplFixtures,
  );
  assert.equal(res.byFixtureId.size, 2);
  assert.ok(res.byFixtureId.has(101));
  assert.ok(res.byFixtureId.has(102));
  assert.ok(!res.byFixtureId.has(201)); // outside ±48h window
  assert.deepEqual(res.unmatchedTeams, ['Mystery FC']);
});

test('v6.1: per-bookmaker sharp-weighted de-vig favors Pinnacle and handles blend weight config', () => {
  const books = [
    {
      key: 'pinnacle',
      markets: [
        {
          key: 'h2h',
          outcomes: [
            { name: 'Home', price: 1.55 },
            { name: 'Draw', price: 4.5 },
            { name: 'Away', price: 6.2 },
          ],
        },
        {
          key: 'totals',
          outcomes: [
            { name: 'Over', point: 2.5, price: 1.75 },
            { name: 'Under', point: 2.5, price: 2.15 },
          ],
        },
      ],
    },
    {
      key: 'softbook',
      markets: [
        {
          key: 'h2h',
          outcomes: [
            { name: 'Home', price: 1.9 },
            { name: 'Draw', price: 3.4 },
            { name: 'Away', price: 3.6 },
          ],
        },
      ],
    },
  ];
  const solved = computeSharpWeightedMarketLambdas(books, 'Home', 'Away');
  assert.ok(solved);
  assert.equal(solved.bookmakerCount, 2);
  assert.ok(solved.lambdas.lambdaHome > solved.lambdas.lambdaAway + 0.5);

  assert.equal(resolveConfiguredOddsBlendWeight(false, 0.5), 0);
  assert.equal(resolveConfiguredOddsBlendWeight(true, 0.35), 0.35);
  assert.equal(resolveConfiguredOddsBlendWeight(true, 1.5), 1);
  assert.equal(resolveConfiguredOddsBlendWeight(true, -0.2), 0);
});

test('v6.1: market lambdas propagate to attackers, CS and saves at h=1 only', () => {
  const mkMatch = (ev: number, pos: 'GKP' | 'DEF' | 'MID' | 'FWD', goals: number, assists: number, saves = 0): HistoricalPlayerMatch => ({
    playerId: pos === 'MID' ? 1 : pos === 'DEF' ? 2 : 3,
    teamId: pos === 'MID' ? 1 : 2,
    opponentId: pos === 'MID' ? 2 : 1,
    position: pos,
    event: ev,
    wasHome: pos === 'MID',
    minutes: 90,
    starts: 1,
    totalPoints: 4,
    goalsScored: goals,
    assists,
    cleanSheets: 0,
    goalsConceded: 1,
    saves,
    yellowCards: 0,
    redCards: 0,
    bonus: 0,
    bps: 20,
    creativity: 30,
    threat: 30,
    influence: 30,
    defCon: 8,
    xG: pos === 'MID' ? 0.45 : 0.05,
    xA: pos === 'MID' ? 0.3 : 0.05,
    xGC: 1.2,
    kickoffTime: `2026-09-0${ev}T15:00:00Z`,
  });
  const strengths = new Map<number, TeamStrengths>([
    [1, { attackHome: 1.1, attackAway: 1.0, defenceHome: 0.9, defenceAway: 1.0, leagueAvgGoals: 1.38 }],
    [2, { attackHome: 1.0, attackAway: 0.95, defenceHome: 1.0, defenceAway: 1.05, leagueAvgGoals: 1.38 }],
  ]);
  const midHist = [1, 2, 3, 4, 5].map((e) => mkMatch(e, 'MID', 0, 0));
  const defHist = [1, 2, 3, 4, 5].map((e) => mkMatch(e, 'DEF', 0, 0));
  const gkpHist = [1, 2, 3, 4, 5].map((e) => mkMatch(e, 'GKP', 0, 0, 3));
  const highHomeMkt = { lambdaHome: 2.8, lambdaAway: 0.7 };

  const midBase = extractPlayerFixtureFeatures({
    playerId: 1, teamId: 1, position: 'MID', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: '2026-10-01T15:00:00Z', priorMatches: midHist, teamStrengths: strengths,
    fixtures: [], window: 'season_ewma', horizon: 1, marketFixtureLambdas: highHomeMkt, marketBlendWeight: 0,
  });
  const midMkt = extractPlayerFixtureFeatures({
    playerId: 1, teamId: 1, position: 'MID', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: '2026-10-01T15:00:00Z', priorMatches: midHist, teamStrengths: strengths,
    fixtures: [], window: 'season_ewma', horizon: 1, marketFixtureLambdas: highHomeMkt, marketBlendWeight: 0.6,
  });
  assert.ok(midMkt.xGExpected > midBase.xGExpected, 'Home attacker xG must rise with higher market lambdaHome');
  assert.ok(midMkt.xAExpected > midBase.xAExpected, 'Home attacker xA must rise with higher market lambdaHome');

  const midH2Base = extractPlayerFixtureFeatures({
    playerId: 1, teamId: 1, position: 'MID', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: '2026-10-08T15:00:00Z', priorMatches: midHist, teamStrengths: strengths,
    fixtures: [], window: 'season_ewma', horizon: 2,
  });
  const midH2Mkt = extractPlayerFixtureFeatures({
    playerId: 1, teamId: 1, position: 'MID', opponentId: 2, wasHome: true, cutoffEvent: 6,
    targetKickoffTime: '2026-10-08T15:00:00Z', priorMatches: midHist, teamStrengths: strengths,
    fixtures: [], window: 'season_ewma', horizon: 2, marketFixtureLambdas: highHomeMkt, marketBlendWeight: 0.8,
  });
  assert.equal(midH2Mkt.xGExpected, midH2Base.xGExpected, 'Horizon >= 2 must ignore h=1 market odds');

  const defBase = extractPlayerFixtureFeatures({
    playerId: 2, teamId: 2, position: 'DEF', opponentId: 1, wasHome: false, cutoffEvent: 6,
    targetKickoffTime: '2026-10-01T15:00:00Z', priorMatches: defHist, teamStrengths: strengths,
    fixtures: [], window: 'season_ewma', horizon: 1,
  });
  const defMkt = extractPlayerFixtureFeatures({
    playerId: 2, teamId: 2, position: 'DEF', opponentId: 1, wasHome: false, cutoffEvent: 6,
    targetKickoffTime: '2026-10-01T15:00:00Z', priorMatches: defHist, teamStrengths: strengths,
    fixtures: [], window: 'season_ewma', horizon: 1, marketFixtureLambdas: highHomeMkt, marketBlendWeight: 0.6,
  });
  assert.ok(defMkt.cleanSheetProb < defBase.cleanSheetProb, 'Away defender CS must drop when home lambda rises');

  const gkpBase = extractPlayerFixtureFeatures({
    playerId: 3, teamId: 2, position: 'GKP', opponentId: 1, wasHome: false, cutoffEvent: 6,
    targetKickoffTime: '2026-10-01T15:00:00Z', priorMatches: gkpHist, teamStrengths: strengths,
    fixtures: [], window: 'season_ewma', horizon: 1,
  });
  const gkpMkt = extractPlayerFixtureFeatures({
    playerId: 3, teamId: 2, position: 'GKP', opponentId: 1, wasHome: false, cutoffEvent: 6,
    targetKickoffTime: '2026-10-01T15:00:00Z', priorMatches: gkpHist, teamStrengths: strengths,
    fixtures: [], window: 'season_ewma', horizon: 1, marketFixtureLambdas: highHomeMkt, marketBlendWeight: 0.6,
  });
  assert.ok(gkpMkt.savesExpected > gkpBase.savesExpected, 'Away GKP savesExpected must rise when home lambda rises');
});

test('v6.1: scoreHoldoutSnapshots rejects post-deadline snapshots and scores paired odds deltas', () => {
  const mkSnap = (gw: number, pre: boolean, predNo: number, predWith: number) => ({
    file: `gw${gw}.json`,
    snapshot: {
      targetGW: gw,
      isPreDeadline: pre,
      capturedAt: pre ? `2027-01-0${gw}T10:00:00Z` : `2027-01-0${gw}T13:00:00Z`,
      deadline: `2027-01-0${gw}T11:30:00Z`,
      minutesBeforeDeadline: pre ? 90 : -90,
      players: [
        {
          id: 1, code: 101, webName: 'A', position: 'MID' as const,
          chanceOfPlaying: 100, pPlay: 0.9, pStart: 0.85, p60Plus: 0.8, cleanSheetProb: 0.3,
          nextGwXPts: predWith, nextGwXPtsNoOdds: predNo, nextGwXPtsWithOdds: predWith,
        },
      ],
    },
  });
  const actuals = {
    '1': { '1': { minutes: 90, starts: 1, totalPoints: 6, cleanSheets: 0 } },
    '2': { '1': { minutes: 90, starts: 1, totalPoints: 6, cleanSheets: 0 } },
    '3': { '1': { minutes: 90, starts: 1, totalPoints: 6, cleanSheets: 0 } },
    '4': { '1': { minutes: 90, starts: 1, totalPoints: 6, cleanSheets: 0 } },
  };
  const summary = scoreHoldoutSnapshots(
    [mkSnap(1, true, 4.0, 5.0), mkSnap(2, true, 4.0, 5.0), mkSnap(3, true, 4.0, 5.0), mkSnap(4, false, 6.0, 6.0)],
    actuals,
  );
  assert.deepEqual(summary.gwsScored, [1, 2, 3]);
  assert.equal(summary.rejectedSnapshots.length, 1);
  assert.ok(summary.oddsComparison);
  assert.equal(summary.oddsComparison.rmseNoOdds, 2);
  assert.equal(summary.oddsComparison.rmseWithOdds, 1);
  assert.equal(summary.oddsComparison.delta, -1);
  assert.ok(summary.oddsComparison.ci95 && summary.oddsComparison.ci95[1] < 0);
});

test('v6.1 audit: shouldCapturePreDeadlineSnapshot skips outside window and existing GW before odds fetch', () => {
  const dl = '2027-01-10T11:30:00Z';
  const dlMs = Date.parse(dl);
  // 3h before deadline with 1.5h window -> skip (0 Odds API credits)
  const tooEarly = shouldCapturePreDeadlineSnapshot({
    nextGW: 21, deadlineIso: dl, nowMs: dlMs - 180 * 60_000, maxHoursBefore: 1.5, allowPost: false, existingFiles: [],
  });
  assert.equal(tooEarly.action, 'skip');
  // Inside 90m window, no existing file -> capture
  const inWindow = shouldCapturePreDeadlineSnapshot({
    nextGW: 21, deadlineIso: dl, nowMs: dlMs - 60 * 60_000, maxHoursBefore: 1.5, allowPost: false, existingFiles: [],
  });
  assert.equal(inWindow.action, 'capture');
  assert.equal(inWindow.isPreDeadline, true);
  // Inside 90m window, already captured -> skip
  const dup = shouldCapturePreDeadlineSnapshot({
    nextGW: 21, deadlineIso: dl, nowMs: dlMs - 30 * 60_000, maxHoursBefore: 1.5, allowPost: false,
    existingFiles: ['gw21-predictions-predeadline-2027-01-10T10-15-00-000Z.json'],
  });
  assert.equal(dup.action, 'skip');
  // Post-deadline without allowPost -> error
  const post = shouldCapturePreDeadlineSnapshot({
    nextGW: 21, deadlineIso: dl, nowMs: dlMs + 5 * 60_000, maxHoursBefore: 1.5, allowPost: false, existingFiles: [],
  });
  assert.equal(post.action, 'error');
});

test('v6.1 audit: odds cache cooldown, empty credits header, manifest SHA-256, and promoted clubs', () => {
  const t0 = 1_700_000_000_000;
  assert.equal(shouldReuseCachedOdds(t0, t0 + 3 * 3_600_000, false), true);
  assert.equal(shouldReuseCachedOdds(t0, t0 + 5 * 3_600_000, false), false);
  assert.equal(shouldReuseCachedOdds(t0, t0 + 5 * 60_000, true), true);   // 15m force-refresh cooldown
  assert.equal(shouldReuseCachedOdds(t0, t0 + 20 * 60_000, true), false);

  assert.equal(parseCreditsRemainingHeader(null), null);
  assert.equal(parseCreditsRemainingHeader(''), null);
  assert.equal(parseCreditsRemainingHeader('   '), null);
  assert.equal(parseCreditsRemainingHeader('482'), 482);

  const buf = Buffer.from('{"ok":true}');
  const goodSha = crypto.createHash('sha256').update(buf).digest('hex');
  assert.equal(verifySnapshotManifest('gw21.json', buf, { 'gw21.json': { sha256: goodSha } }), null);
  assert.match(
    verifySnapshotManifest('gw21.json', Buffer.from('{"ok":false}'), { 'gw21.json': { sha256: goodSha } }) ?? '',
    /SHA-256 mismatch/,
  );

  // Promoted clubs resolve cleanly and Manchester City / United never collide via suffix stripping
  const teams = [
    { id: 1, name: 'Coventry', shortName: 'COV' },
    { id: 2, name: 'West Brom', shortName: 'WBA' },
    { id: 3, name: 'Man City', shortName: 'MCI' },
    { id: 4, name: 'Man Utd', shortName: 'MUN' },
    { id: 5, name: 'Real Club', shortName: 'RCL' },
  ];
  const fxs = [
    { id: 1, event: 1, teamH: 1, teamA: 2, kickoffTime: '2027-08-15T15:00:00Z' },
    { id: 2, event: 1, teamH: 3, teamA: 4, kickoffTime: '2027-08-15T17:30:00Z' },
  ];
  const matched = matchOddsFixtureToFpl(
    [
      { homeTeam: 'Coventry City', awayTeam: 'West Bromwich Albion', commenceTime: '2027-08-15T15:00:00Z' },
      { homeTeam: 'Manchester City', awayTeam: 'Manchester United', commenceTime: '2027-08-15T17:30:00Z' },
      { homeTeam: 'Manchester FC', awayTeam: 'Real Club', commenceTime: '2027-08-15T15:00:00Z' },
    ],
    teams,
    fxs,
  );
  assert.equal(matched.byFixtureId.size, 2);
  assert.ok(matched.byFixtureId.has(1));
  assert.ok(matched.byFixtureId.has(2));
  assert.deepEqual(matched.unmatchedTeams, ['Manchester FC']); // ambiguous stripped key rejected
});
