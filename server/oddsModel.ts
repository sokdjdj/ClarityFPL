/**
 * De-vigged Bookmaker Odds Pipeline (Phase 1.2).
 *
 * Strictly pre-closing / pre-deadline odds only:
 *   - Power & multiplicative overround removal for 1X2 and Over/Under 2.5 markets
 *   - Bivariate Dixon-Coles (lambdaHome, lambdaAway) inversion matching 1X2 + O/U 2.5
 *   - Anytime goalscorer implied xG = -ln(1 - p_score)
 *   - Anti-leakage football-data.co.uk CSV parser (rejects closing *C* columns & Friday kickoffs)
 */
import { dixonColesTau } from './predictionEngine';
import { clamp, round3 } from './predictionEngine';

export interface DevigResult {
  probs: number[];
  overround: number;
  method: 'power' | 'multiplicative';
}

/** Multiplicative (proportional) margin removal. */
export function devigOddsMultiplicative(odds: number[]): DevigResult {
  const implied = odds.map((o) => (Number.isFinite(o) && o > 1.001 ? 1 / o : 0));
  const sum = implied.reduce((s, v) => s + v, 0);
  if (sum <= 0) return { probs: odds.map(() => 1 / odds.length), overround: 0, method: 'multiplicative' };
  return {
    probs: implied.map((p) => p / sum),
    overround: sum,
    method: 'multiplicative',
  };
}

/** Power method de-vigging: solves sum_i (1 / o_i)^k = 1 via bisection (handles favorite-longshot bias better). */
export function devigOddsPower(odds: number[]): DevigResult {
  const implied = odds.map((o) => (Number.isFinite(o) && o > 1.001 ? 1 / o : 0));
  const sum = implied.reduce((s, v) => s + v, 0);
  if (sum <= 0 || implied.some((p) => p <= 0)) return devigOddsMultiplicative(odds);
  if (Math.abs(sum - 1) < 1e-6) return { probs: implied, overround: sum, method: 'power' };

  let lo = 0.5;
  let hi = 3.0;
  for (let i = 0; i < 40; i++) {
    const mid = (lo + hi) * 0.5;
    let s = 0;
    for (const p of implied) s += Math.pow(p, mid);
    if (s > 1) lo = mid;
    else hi = mid;
  }
  const k = (lo + hi) * 0.5;
  const probs = implied.map((p) => Math.pow(p, k));
  const pSum = probs.reduce((s, v) => s + v, 0);
  return {
    probs: probs.map((p) => p / pSum),
    overround: sum,
    method: 'power',
  };
}

export interface MarketGoalLambdas {
  lambdaHome: number;
  lambdaAway: number;
  pHome: number;
  pDraw: number;
  pAway: number;
  pOver25: number;
  pCleanSheetHome: number;
  pCleanSheetAway: number;
  fitError: number;
}

function dcOutcomeProbs(lambdaH: number, lambdaA: number, rho: number, maxG = 10) {
  let pH = 0;
  let pD = 0;
  let pA = 0;
  let pOver25 = 0;
  let pCsH = 0;
  let pCsA = 0;
  let norm = 0;
  const eh = Math.exp(-lambdaH);
  const ea = Math.exp(-lambdaA);
  const phArr = new Float64Array(maxG + 1);
  const paArr = new Float64Array(maxG + 1);
  phArr[0] = eh;
  paArr[0] = ea;
  for (let k = 1; k <= maxG; k++) {
    phArr[k] = (phArr[k - 1] * lambdaH) / k;
    paArr[k] = (paArr[k - 1] * lambdaA) / k;
  }
  for (let x = 0; x <= maxG; x++) {
    for (let y = 0; y <= maxG; y++) {
      const tau = x <= 1 && y <= 1 ? Math.max(0.01, dixonColesTau(x, y, lambdaH, lambdaA, rho)) : 1;
      const p = phArr[x] * paArr[y] * tau;
      norm += p;
      if (x > y) pH += p;
      else if (x === y) pD += p;
      else pA += p;
      if (x + y >= 3) pOver25 += p;
      if (y === 0) pCsH += p;
      if (x === 0) pCsA += p;
    }
  }
  const inv = norm > 0 ? 1 / norm : 1;
  return { pH: pH * inv, pD: pD * inv, pA: pA * inv, pOver25: pOver25 * inv, pCsH: pCsH * inv, pCsA: pCsA * inv };
}

/**
 * Solves for bivariate Dixon-Coles (lambdaHome, lambdaAway) matching de-vigged
 * 1X2 and Over/Under 2.5 probabilities via damped coordinate/Gauss-Newton search.
 */
export function solveMarketGoalLambdas(
  pHome: number,
  pDraw: number,
  pAway: number,
  pOver25?: number | null,
  rho = -0.065,
): MarketGoalLambdas {
  const targetH = clamp(pHome, 0.02, 0.94);
  const targetA = clamp(pAway, 0.02, 0.94);
  const targetD = clamp(pDraw, 0.03, 0.55);
  const hasOU = pOver25 !== null && pOver25 !== undefined && Number.isFinite(pOver25) && pOver25 > 0.05 && pOver25 < 0.95;
  const targetOver = hasOU ? clamp(pOver25!, 0.08, 0.92) : 0.52;

  const loss = (lh: number, la: number) => {
    const pr = dcOutcomeProbs(lh, la, rho, 9);
    const e1 = pr.pH - targetH;
    const e2 = pr.pD - targetD;
    const e3 = pr.pA - targetA;
    const eO = hasOU ? (pr.pOver25 - targetOver) * 1.15 : (lh + la - 2.7) * 0.12;
    return e1 * e1 + e2 * e2 + e3 * e3 + eO * eO;
  };

  let lh = clamp(1.35 + (targetH - targetA) * 1.15, 0.35, 3.6);
  let la = clamp(1.35 - (targetH - targetA) * 1.15, 0.35, 3.6);
  let bestLoss = loss(lh, la);

  // Coarse-to-fine deterministic coordinate descent (converges cleanly in < 0.2ms)
  for (const step of [0.35, 0.15, 0.06, 0.025, 0.01, 0.004]) {
    let improved = true;
    for (let it = 0; it < 12 && improved; it++) {
      improved = false;
      for (const [dh, da] of [[step, 0], [-step, 0], [0, step], [0, -step], [step, step], [-step, -step], [step, -step], [-step, step]]) {
        const nh = clamp(lh + dh, 0.25, 3.8);
        const na = clamp(la + da, 0.25, 3.8);
        const l = loss(nh, na);
        if (l + 1e-10 < bestLoss) {
          lh = nh;
          la = na;
          bestLoss = l;
          improved = true;
        }
      }
    }
  }

  const finalP = dcOutcomeProbs(lh, la, rho, 10);
  return {
    lambdaHome: round3(lh),
    lambdaAway: round3(la),
    pHome: round3(finalP.pH),
    pDraw: round3(finalP.pD),
    pAway: round3(finalP.pA),
    pOver25: round3(finalP.pOver25),
    pCleanSheetHome: round3(finalP.pCsH),
    pCleanSheetAway: round3(finalP.pCsA),
    fitError: round3(Math.sqrt(bestLoss)),
  };
}

/** Blends Dixon-Coles team lambdas with market-implied lambdas. weight=0 -> pure DC, weight=1 -> pure market. */
export function blendTeamGoalLambdas(
  dc: { lambdaHome: number; lambdaAway: number },
  market: { lambdaHome: number; lambdaAway: number },
  weight: number,
): { lambdaHome: number; lambdaAway: number } {
  const w = clamp(weight, 0, 1);
  return {
    lambdaHome: round3((1 - w) * dc.lambdaHome + w * market.lambdaHome),
    lambdaAway: round3((1 - w) * dc.lambdaAway + w * market.lambdaAway),
  };
}

/** Anytime goalscorer decimal odds -> Poisson-implied player expected goals. */
export function anytimeScorerImpliedXG(decimalOdds: number, overround = 1.08): number {
  if (!Number.isFinite(decimalOdds) || decimalOdds <= 1.01) return 0;
  const pScore = clamp((1 / decimalOdds) / Math.max(1.0, overround), 0.005, 0.92);
  return round3(-Math.log(1 - pScore));
}

export interface ParsedPreClosingMatchOdds {
  dateIso: string; // YYYY-MM-DD
  dayOfWeekUtc: number; // 0=Sun..5=Fri..6=Sat
  homeTeam: string;
  awayTeam: string;
  oddsH: number;
  oddsD: number;
  oddsA: number;
  oddsOver25: number | null;
  oddsUnder25: number | null;
  sourceBook: string;
  lambdas: MarketGoalLambdas;
}

const CLOSING_ODDS_COL_RE = /^(PSCH|PSCD|PSCA|B365CH|B365CD|B365CA|AvgCH|AvgCD|AvgCA|MaxCH|MaxCD|MaxCA|PC>2\.5|PC<2\.5|B365C>2\.5|B365C<2\.5|AvgC>2\.5|AvgC<2\.5)$/i;

/**
 * Parses football-data.co.uk E0.csv using STRICTLY pre-closing columns only.
 * Explicitly skips Friday kickoffs (dayOfWeek === 5) to prevent Friday collection vs deadline leakage.
 */
export function parseFootballDataOddsCsv(
  csvText: string,
  opts?: { allowColumns?: string[]; skipFridayKickoffs?: boolean; rho?: number },
): { matches: ParsedPreClosingMatchOdds[]; skippedFriday: number; skippedInvalid: number } {
  const skipFriday = opts?.skipFridayKickoffs ?? true;
  if (opts?.allowColumns) {
    for (const col of opts.allowColumns) {
      if (CLOSING_ODDS_COL_RE.test(col.trim())) {
        throw new Error(`Forbidden closing odds column "${col}" rejected by anti-leakage guard.`);
      }
    }
  }

  const lines = csvText.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) return { matches: [], skippedFriday: 0, skippedInvalid: 0 };

  const header = lines[0].split(',').map((s) => s.trim());
  const idx = (name: string) => header.indexOf(name);
  const colDate = idx('Date');
  const colHome = idx('HomeTeam');
  const colAway = idx('AwayTeam');

  // Pre-closing bookmaker preference order: Pinnacle (sharpest) -> Avg -> Bet365
  const pick1X2 = (cols: string[]): { h: number; d: number; a: number; book: string } | null => {
    for (const [hN, dN, aN, book] of [
      ['PSH', 'PSD', 'PSA', 'Pinnacle'],
      ['AvgH', 'AvgD', 'AvgA', 'MarketAvg'],
      ['B365H', 'B365D', 'B365A', 'Bet365'],
    ]) {
      const ih = idx(hN), id = idx(dN), ia = idx(aN);
      if (ih < 0 || id < 0 || ia < 0) continue;
      const h = Number(cols[ih]), d = Number(cols[id]), a = Number(cols[ia]);
      if (h > 1.01 && d > 1.01 && a > 1.01) return { h, d, a, book };
    }
    return null;
  };
  const pickOU = (cols: string[]): { over: number; under: number } | null => {
    for (const [oN, uN] of [
      ['P>2.5', 'P<2.5'],
      ['Avg>2.5', 'Avg<2.5'],
      ['B365>2.5', 'B365<2.5'],
    ]) {
      const io = idx(oN), iu = idx(uN);
      if (io < 0 || iu < 0) continue;
      const over = Number(cols[io]), under = Number(cols[iu]);
      if (over > 1.01 && under > 1.01) return { over, under };
    }
    return null;
  };

  const matches: ParsedPreClosingMatchOdds[] = [];
  let skippedFriday = 0;
  let skippedInvalid = 0;

  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',');
    const rawDate = (cols[colDate] ?? '').trim();
    const homeTeam = (cols[colHome] ?? '').trim();
    const awayTeam = (cols[colAway] ?? '').trim();
    if (!rawDate || !homeTeam || !awayTeam) { skippedInvalid++; continue; }

    // Parse DD/MM/YYYY or DD/MM/YY
    const parts = rawDate.split('/');
    if (parts.length !== 3) { skippedInvalid++; continue; }
    const day = Number(parts[0]);
    const mon = Number(parts[1]);
    const yr = parts[2].length === 2 ? 2000 + Number(parts[2]) : Number(parts[2]);
    const dt = new Date(Date.UTC(yr, mon - 1, day, 12, 0, 0));
    if (!Number.isFinite(dt.getTime())) { skippedInvalid++; continue; }
    const dow = dt.getUTCDay();
    if (skipFriday && dow === 5) { skippedFriday++; continue; }

    const ox = pick1X2(cols);
    if (!ox) { skippedInvalid++; continue; }
    const ou = pickOU(cols);
    const p1x2 = devigOddsPower([ox.h, ox.d, ox.a]).probs;
    const pOver = ou ? devigOddsPower([ou.over, ou.under]).probs[0] : null;
    const lambdas = solveMarketGoalLambdas(p1x2[0], p1x2[1], p1x2[2], pOver, opts?.rho ?? -0.065);
    const dateIso = `${yr}-${String(mon).padStart(2, '0')}-${String(day).padStart(2, '0')}`;

    matches.push({
      dateIso,
      dayOfWeekUtc: dow,
      homeTeam,
      awayTeam,
      oddsH: ox.h,
      oddsD: ox.d,
      oddsA: ox.a,
      oddsOver25: ou?.over ?? null,
      oddsUnder25: ou?.under ?? null,
      sourceBook: ox.book,
      lambdas,
    });
  }

  return { matches, skippedFriday, skippedInvalid };
}
