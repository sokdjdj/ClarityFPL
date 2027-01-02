/**
 * Phase 3 Experiment 3.3 — First-Stage Bench/VC Approximation Error Measurement.
 *
 * Across 40 sampled (season, squad, GW) states (20 from 2024/25, 20 from 2025/26):
 *   1. Runs the canonical normal MILP (flat 0.08 bench weight, no VC, up to 10 alts).
 *   2. Re-scores EVERY returned alternative with exact `scoreSquadForWeek` (auto-subs + C/VC pair).
 *   3. Measures how often `iter=0` (MILP #1) misses the exact best plan among top-10 alts (and regret).
 *   4. Measures how often top-10 alts miss a better exact-scored 1-FT move from the Pareto neighborhood (and regret).
 */
import fs from 'node:fs';
import path from 'node:path';
import { getHighsInstance, solveFplMilpWithInstance } from '../server/optimizer/milpSolver';
import { buildDecisionLayer } from '../server/optimizer/decisionLayer';
import { fromTenths, toTenths } from '../server/optimizer/money';
import { CANONICAL_PLANNER_DEFAULTS } from '../server/optimizer/planner';
import { computeFtOptionValue, paretoPruneCandidates, scoreSquadForWeek, validateSquadLegality } from '../server/transferSolver';
import { buildDiverseStartingSquads } from './replay-manager';
import type { PlayerPrediction } from '../src/types/fpl';

function findLatestFrames(seasonSlug: '2024-25' | '2025-26'): string {
  const cacheDir = path.resolve(process.cwd(), '.cache');
  const files = fs
    .readdirSync(cacheDir)
    .filter((f) => f.startsWith(`replay-frames-${seasonSlug}-`) && f.endsWith('.json'))
    .map((f) => ({ f, t: fs.statSync(path.join(cacheDir, f)).mtimeMs }))
    .sort((a, b) => b.t - a.t);
  if (!files[0]) throw new Error(`Missing cached replay frames for ${seasonSlug} in ${cacheDir}`);
  return path.join(cacheDir, files[0].f);
}

function r2(v: number): number {
  return Math.round(v * 100) / 100;
}
function percentile(vals: number[], p: number): number {
  if (vals.length === 0) return 0;
  const s = [...vals].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.ceil((p / 100) * s.length) - 1))];
}

function bestExactOneMoveNet(params: {
  squad: PlayerPrediction[];
  pool: PlayerPrediction[];
  bankTenths: number;
  fts: number;
  H: number;
  delta: number;
  beta: number;
}): { net: number; outId: number; inId: number } {
  const { squad, pool, bankTenths, fts, H, delta, beta } = params;
  const holdWeekly = Array.from({ length: H }, (_, w) => scoreSquadForWeek(squad, w, H, null));
  const sumFt = (f: number) => {
    let s = 0;
    for (let k = 0; k < f; k++) s += computeFtOptionValue(k);
    return s;
  };
  let rollFtEnd = fts;
  for (let w = 0; w < H; w++) rollFtEnd = Math.min(5, rollFtEnd + 1);
  const moveFtEnd = Math.min(5, Math.max(0, fts - 1) + 1);
  let moveFtSim = moveFtEnd;
  for (let w = 1; w < H; w++) moveFtSim = Math.min(5, moveFtSim + 1);
  const ftDelta = Math.pow(delta, H) * (sumFt(moveFtSim) - sumFt(rollFtEnd));
  const hitCost = fts >= 1 ? 0 : 4;

  const pareto = paretoPruneCandidates(pool, new Set(squad.map((p) => p.id)), H, 0);
  let bestNet = -Infinity;
  let bestOut = -1;
  let bestIn = -1;
  for (const outP of squad) {
    const spT = toTenths(outP.price);
    for (const inP of (pareto.get(outP.position) ?? []).slice(0, 25)) {
      const nextBankT = bankTenths + spT - toTenths(inP.price);
      if (nextBankT < 0) continue;
      const nextSq = squad.map((p) => (p.id === outP.id ? inP : p));
      if (!validateSquadLegality(nextSq, fromTenths(nextBankT)).isLegal) continue;
      let net = ftDelta + (beta / 10) * (nextBankT - bankTenths) - hitCost;
      for (let w = 0; w < H; w++) {
        net += Math.pow(delta, w) * (scoreSquadForWeek(nextSq, w, H, null) - holdWeekly[w]);
      }
      if (net > bestNet) {
        bestNet = net;
        bestOut = outP.id;
        bestIn = inP.id;
      }
    }
  }
  return { net: r2(bestNet), outId: bestOut, inId: bestIn };
}

async function main() {
  const highs = await getHighsInstance();
  const H = CANONICAL_PLANNER_DEFAULTS.horizonGWs;
  const delta = CANONICAL_PLANNER_DEFAULTS.discount;
  const beta = CANONICAL_PLANNER_DEFAULTS.bankValuePerMillion;
  const maxPool = CANONICAL_PLANNER_DEFAULTS.maxPoolSize;

  const seasons: Array<'2024-25' | '2025-26'> = ['2024-25', '2025-26'];
  const sampleGws = [5, 10, 15, 20, 28];
  const sampleSquadIdx = [0, 3, 6, 9];

  let total = 0;
  let iter0Misses = 0;
  let oneMoveBeatsTop10 = 0;
  const iter0Regrets: number[] = [];
  const oneMoveRegrets: number[] = [];

  for (const season of seasons) {
    const raw = JSON.parse(fs.readFileSync(findLatestFrames(season), 'utf8'));
    const initSquads = buildDiverseStartingSquads(raw[0].poolModel, 12);
    for (const gw of sampleGws) {
      const fr = raw.find((f: any) => f.gw === gw);
      if (!fr) continue;
      const pool: PlayerPrediction[] = fr.poolModel;
      const poolById = new Map(pool.map((p) => [p.id, p]));
      for (const sIdx of sampleSquadIdx) {
        const init = initSquads[sIdx];
        const sq = init.squad.map((p) => poolById.get(p.id) ?? p);
        const bankTenths = toTenths(init.bank);
        const fts = (gw + sIdx) % 3 === 0 ? 2 : 1;
        const sell = new Map(sq.map((p) => [p.id, toTenths(p.price)]));

        const milpRes = solveFplMilpWithInstance(highs, {
          squadPlayers: sq,
          allPlayers: pool,
          bankTenths,
          freeTransfers: fts,
          sellingPricesTenths: sell,
          horizonGWs: H,
          discount: delta,
          bankValuePerMillion: beta,
          maxAlternatives: CANONICAL_PLANNER_DEFAULTS.maxAlternatives,
          timeLimitSec: CANONICAL_PLANNER_DEFAULTS.timeLimitSec,
          maxPoolSize: maxPool,
          mode: 'normal',
        });
        if (milpRes.candidates.length === 0) continue;

        const dec = buildDecisionLayer({
          squadPlayers: sq,
          allPlayers: pool,
          bankTenths,
          freeTransfers: fts,
          nextGwNumber: gw,
          sellingPricesTenths: sell,
          milpResult: milpRes,
          discount: delta,
          bankValuePerMillion: beta,
          hitMargin: CANONICAL_PLANNER_DEFAULTS.hitMargin,
          monteCarloDraws: 200,
          seed: 3300 + gw * 13 + sIdx,
        });

        const iter0Key = milpRes.candidates[0].week0Key;
        const pkgKey = (p: any) =>
          `B:${p.buys.map((b: any) => b.playerId).sort((a: number, b: number) => a - b).join(',')}|S:${p.sells.map((s: any) => s.playerId).sort((a: number, b: number) => a - b).join(',')}`;
        const bestExact = Math.max(...dec.packages.map((p) => p.gainVsRoll));
        const iter0Pkg = dec.packages.find((p) => pkgKey(p) === iter0Key);
        const iter0Gain = iter0Pkg?.gainVsRoll ?? bestExact;
        const r0 = Math.max(0, r2(bestExact - iter0Gain));
        if (r0 > 0.05) iter0Misses++;
        iter0Regrets.push(r0);

        const best1 = bestExactOneMoveNet({ squad: sq, pool, bankTenths, fts, H, delta, beta });
        const r1 = Math.max(0, r2(best1.net - bestExact));
        if (r1 > 0.05) oneMoveBeatsTop10++;
        oneMoveRegrets.push(r1);
        total++;
      }
    }
  }

  const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
  const report = {
    samples: total,
    iter0MissCount: iter0Misses,
    iter0MissRatePct: r2((iter0Misses / Math.max(1, total)) * 100),
    iter0MeanRegret: r2(mean(iter0Regrets)),
    iter0P95Regret: r2(percentile(iter0Regrets, 95)),
    oneMoveBeatsTop10Count: oneMoveBeatsTop10,
    oneMoveBeatsTop10Pct: r2((oneMoveBeatsTop10 / Math.max(1, total)) * 100),
    oneMoveMeanRegret: r2(mean(oneMoveRegrets)),
    oneMoveP95Regret: r2(percentile(oneMoveRegrets, 95)),
  };
  console.log('\n## Experiment 3.3 — First-Stage Bench/VC Approximation Error');
  console.log(JSON.stringify(report, null, 2));
  const outPath = path.resolve(process.cwd(), '.cache/planner-p3-approx-error.json');
  fs.writeFileSync(outPath, JSON.stringify(report, null, 2));
  console.log(`Saved to ${outPath}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
