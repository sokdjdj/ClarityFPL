import test from 'node:test';
import assert from 'node:assert/strict';
import {
  anytimeScorerImpliedXG,
  blendTeamGoalLambdas,
  devigOddsMultiplicative,
  devigOddsPower,
  parseFootballDataOddsCsv,
  solveMarketGoalLambdas,
} from './oddsModel';
import { dixonColesTau } from './predictionEngine';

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
