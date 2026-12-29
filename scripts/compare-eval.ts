/**
 * Paired GW-clustered 95% bootstrap comparison between two eval-harness JSON snapshots.
 * Usage: npx tsx scripts/compare-eval.ts <baseline.json> <candidate.json>
 */
import fs from 'fs';

const [basePath, candPath] = process.argv.slice(2);
if (!basePath || !candPath) {
  console.error('Usage: npx tsx scripts/compare-eval.ts <baseline.json> <candidate.json>');
  process.exit(1);
}

const base = JSON.parse(fs.readFileSync(basePath, 'utf8'));
const cand = JSON.parse(fs.readFileSync(candPath, 'utf8'));

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pairedBootCI(
  baseGws: Array<{ gw: number; n: number; sumSq: number }>,
  candGws: Array<{ gw: number; n: number; sumSq: number }>,
  iters = 1000,
): { diff: number; lo: number; hi: number } {
  const bMap = new Map(baseGws.map((g) => [g.gw, g]));
  const pairs: Array<{ n: number; sB: number; sC: number }> = [];
  for (const c of candGws) {
    const b = bMap.get(c.gw);
    if (b && b.n === c.n) pairs.push({ n: c.n, sB: b.sumSq, sC: c.sumSq });
  }
  const totN = pairs.reduce((s, p) => s + p.n, 0);
  const fullDiff =
    Math.sqrt(pairs.reduce((s, p) => s + p.sC, 0) / totN) -
    Math.sqrt(pairs.reduce((s, p) => s + p.sB, 0) / totN);
  const rand = mulberry32(20261229);
  const diffs: number[] = [];
  const G = pairs.length;
  for (let i = 0; i < iters; i++) {
    let n = 0, sB = 0, sC = 0;
    for (let k = 0; k < G; k++) {
      const p = pairs[Math.floor(rand() * G)];
      n += p.n;
      sB += p.sB;
      sC += p.sC;
    }
    diffs.push(Math.sqrt(sC / n) - Math.sqrt(sB / n));
  }
  diffs.sort((a, b) => a - b);
  return {
    diff: Number(fullDiff.toFixed(4)),
    lo: Number(diffs[Math.floor(diffs.length * 0.025)].toFixed(4)),
    hi: Number(diffs[Math.floor(diffs.length * 0.975)].toFixed(4)),
  };
}

console.log(`\nComparing ${cand.label} vs ${base.label} (negative diff = improvement):`);
for (const key of ['season202526', 'season202425'] as const) {
  const sb = base[key];
  const sc = cand[key];
  if (!sb || !sc) continue;
  console.log(`\n=== ${sb.season} (Playable) ===`);
  for (const h of ['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'cum1_5']) {
    const hb = sb.horizons.Playable[h];
    const hc = sc.horizons.Playable[h];
    const ci = pairedBootCI(hb.gwStats, hc.gwStats);
    const sig = ci.hi < 0 ? 'SIG IMPROVE' : ci.lo > 0 ? 'SIG REGRESS' : 'ns';
    console.log(
      `  ${h.padEnd(6)} ${hb.rmse.toFixed(4)} -> ${hc.rmse.toFixed(4)} (${ci.diff >= 0 ? '+' : ''}${ci.diff.toFixed(4)}) 95% CI [${ci.lo.toFixed(4)}, ${ci.hi.toFixed(4)}] ${sig} | bias ${hb.bias}->${hc.bias} slope ${hb.slope}->${hc.slope}`,
    );
  }
  const all1 = pairedBootCI(sb.horizons.All.h1.gwStats, sc.horizons.All.h1.gwStats);
  const allC = pairedBootCI(sb.horizons.All.cum1_5.gwStats, sc.horizons.All.cum1_5.gwStats);
  console.log(`  All h1 ${sb.horizons.All.h1.rmse.toFixed(4)} -> ${sc.horizons.All.h1.rmse.toFixed(4)} CI [${all1.lo.toFixed(4)}, ${all1.hi.toFixed(4)}] | All cum1_5 ${sb.horizons.All.cum1_5.rmse.toFixed(4)} -> ${sc.horizons.All.cum1_5.rmse.toFixed(4)} CI [${allC.lo.toFixed(4)}, ${allC.hi.toFixed(4)}]`);
  const pb = sb.probabilityMetrics;
  const pc = sc.probabilityMetrics;
  console.log(`  Brier: pStart ${pb.pStart.brier}->${pc.pStart.brier} | p60+ ${pb.p60Plus.brier}->${pc.p60Plus.brier} | pPlay ${pb.pPlay.brier}->${pc.pPlay.brier} | CS ${pb.cleanSheetDefGkp.brier}->${pc.cleanSheetDefGkp.brier} | CRPS ${sb.h1Distributional.Playable_ALL.meanCrps}->${sc.h1Distributional.Playable_ALL.meanCrps}`);
}
