/**
 * Strict Untouched 2026/27 Holdout Scorer.
 *
 * Evaluates immutable pre-deadline snapshots (from `snapshots/` or checked-out `origin/snapshots`)
 * against finalized FPL results (`finished === true` ONLY).
 *   - Hard-rejects any snapshot where isPreDeadline !== true or capturedAt >= deadline.
 *   - Reports Playable & AllAvailable h1 RMSE, Brier (pPlay/pStart/p60+/CS), Top-30/pos Spearman,
 *     Captain & Top-11 pts/GW, and paired GW-clustered 95% bootstrap CI comparing
 *     `nextGwXPtsWithOdds` vs `nextGwXPtsNoOdds` when paired shadow predictions exist.
 *
 * Usage:
 *   npm run score:holdout -- [--dir snapshots] [--out docs/HOLDOUT_2026_27_REPORT.md] [--actuals-file path.json]
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { pairedGwBootstrapRmseDiff, spearmanCorrelation } from '../server/predictionEngine';

export function verifySnapshotManifest(
  fileName: string,
  rawBytes: Buffer,
  manifest: Record<string, { sha256?: string }> | null,
): string | null {
  if (!manifest) return null;
  const expected = manifest[fileName]?.sha256;
  if (!expected) return null;
  const actual = crypto.createHash('sha256').update(rawBytes).digest('hex');
  if (actual !== expected) {
    return `SHA-256 mismatch against manifest.json (expected ${expected.slice(0, 12)}..., got ${actual.slice(0, 12)}...)`;
  }
  return null;
}

export interface HoldoutSnapshotPlayer {
  id: number;
  code?: number;
  webName: string;
  position: 'GKP' | 'DEF' | 'MID' | 'FWD';
  isBlankNext?: boolean;
  chanceOfPlaying?: number | null;
  pPlay: number;
  pStart: number;
  p60Plus: number;
  cleanSheetProb?: number;
  nextGwXPts: number;
  nextGwXPtsNoOdds?: number | null;
  nextGwXPtsWithOdds?: number | null;
}

export interface HoldoutSnapshot {
  tag?: string;
  targetGW: number;
  isPreDeadline: boolean;
  capturedAt: string;
  deadline: string;
  minutesBeforeDeadline?: number;
  shadowOddsWeight?: number | null;
  oddsStatus?: { active?: boolean; weight?: number; matchedFixtures?: number } | null;
  players: HoldoutSnapshotPlayer[];
}

export interface HoldoutPlayerActual {
  minutes: number;
  starts: number;
  totalPoints: number;
  cleanSheets: number;
}

export type HoldoutActualsByGw = Record<string, Record<string, HoldoutPlayerActual>>;

export interface HoldoutSummary {
  gwsScored: number[];
  rejectedSnapshots: Array<{ file: string; reason: string }>;
  playableN: number;
  playableRmse: number;
  allAvailN: number;
  allAvailRmse: number;
  brierPPlay: number;
  brierPStart: number;
  brierP60: number;
  brierCs: number;
  captainPtsPerGw: number;
  top11PtsPerGw: number;
  top30Rmse: number;
  top30Spearman: number;
  oddsComparison: {
    gwsPaired: number;
    nPaired: number;
    rmseNoOdds: number;
    rmseWithOdds: number;
    delta: number;
    ci95: [number, number] | null;
  } | null;
}

const mean = (a: number[]) => (a.length > 0 ? a.reduce((s, v) => s + v, 0) / a.length : 0);
const rmse = (p: number[], y: number[]) => (p.length > 0 ? Math.sqrt(mean(p.map((v, i) => (v - y[i]) ** 2))) : 0);
const r4 = (v: number) => Number(v.toFixed(4));
const r3 = (v: number) => Number(v.toFixed(3));

export function validateHoldoutSnapshot(snap: HoldoutSnapshot): string | null {
  if (!snap || typeof snap !== 'object') return 'Malformed snapshot JSON';
  if (snap.isPreDeadline !== true) return 'isPreDeadline is not true';
  const capMs = Date.parse(snap.capturedAt);
  const dlMs = Date.parse(snap.deadline);
  if (!Number.isFinite(capMs) || !Number.isFinite(dlMs)) return 'Invalid capturedAt or deadline timestamp';
  if (capMs >= dlMs) return `capturedAt (${snap.capturedAt}) >= deadline (${snap.deadline})`;
  if (snap.minutesBeforeDeadline !== undefined && snap.minutesBeforeDeadline <= 0) {
    return `minutesBeforeDeadline (${snap.minutesBeforeDeadline}) <= 0`;
  }
  return null;
}

export function scoreHoldoutSnapshots(
  entries: Array<{ file: string; snapshot: HoldoutSnapshot }>,
  actualsByGw: HoldoutActualsByGw,
): HoldoutSummary {
  const rejectedSnapshots: Array<{ file: string; reason: string }> = [];
  const validByGw = new Map<number, { file: string; snapshot: HoldoutSnapshot }>();

  for (const e of entries) {
    const err = validateHoldoutSnapshot(e.snapshot);
    if (err) {
      rejectedSnapshots.push({ file: e.file, reason: err });
      continue;
    }
    const gw = e.snapshot.targetGW;
    if (!actualsByGw[String(gw)]) continue; // GW not yet finalized
    // Keep the earliest/latest? Keep latest strictly pre-deadline snapshot per GW
    const prev = validByGw.get(gw);
    if (!prev || Date.parse(e.snapshot.capturedAt) > Date.parse(prev.snapshot.capturedAt)) {
      validByGw.set(gw, e);
    }
  }

  const gwsScored = Array.from(validByGw.keys()).sort((a, b) => a - b);
  const pPred: number[] = [];
  const pAct: number[] = [];
  const aaPred: number[] = [];
  const aaAct: number[] = [];
  const bPlay: number[] = [];
  const bStart: number[] = [];
  const b60: number[] = [];
  const bCs: number[] = [];
  const top30P: number[] = [];
  const top30Y: number[] = [];
  const capPts: number[] = [];
  const top11Pts: number[] = [];

  const oddsGroups: Array<{ sqErrA: number[]; sqErrB: number[] }> = [];
  const oddsWith: number[] = [];
  const oddsNo: number[] = [];
  const oddsAct: number[] = [];

  for (const gw of gwsScored) {
    const snap = validByGw.get(gw)!.snapshot;
    const actMap = actualsByGw[String(gw)];
    const lookup = (p: HoldoutSnapshotPlayer): HoldoutPlayerActual | undefined =>
      (p.code ? actMap[`code:${p.code}`] : undefined) ?? actMap[String(p.id)];

    const gwWithErr: number[] = [];
    const gwNoErr: number[] = [];
    const scoredAll: Array<{ p: HoldoutSnapshotPlayer; a: HoldoutPlayerActual }> = [];

    for (const p of snap.players) {
      if (p.isBlankNext) continue;
      const a = lookup(p);
      if (!a) continue;
      scoredAll.push({ p, a });

      const isAllAvail = (p.chanceOfPlaying ?? 100) > 0;
      const isPlayable = p.pPlay > 0.05;
      if (isAllAvail) {
        aaPred.push(p.nextGwXPts);
        aaAct.push(a.totalPoints);
      }
      if (isPlayable) {
        pPred.push(p.nextGwXPts);
        pAct.push(a.totalPoints);
        bPlay.push((p.pPlay - (a.minutes > 0 ? 1 : 0)) ** 2);
        bStart.push((p.pStart - (a.starts > 0 ? 1 : 0)) ** 2);
        b60.push((p.p60Plus - (a.minutes >= 60 ? 1 : 0)) ** 2);
        if ((p.position === 'GKP' || p.position === 'DEF') && p.cleanSheetProb !== undefined) {
          bCs.push((p.cleanSheetProb - (a.cleanSheets > 0 && a.minutes >= 60 ? 1 : 0)) ** 2);
        }
        if (
          typeof p.nextGwXPtsNoOdds === 'number' &&
          typeof p.nextGwXPtsWithOdds === 'number'
        ) {
          gwWithErr.push((p.nextGwXPtsWithOdds - a.totalPoints) ** 2);
          gwNoErr.push((p.nextGwXPtsNoOdds - a.totalPoints) ** 2);
          oddsWith.push(p.nextGwXPtsWithOdds);
          oddsNo.push(p.nextGwXPtsNoOdds);
          oddsAct.push(a.totalPoints);
        }
      }
    }

    if (gwWithErr.length > 0) oddsGroups.push({ sqErrA: gwWithErr, sqErrB: gwNoErr });

    for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as const) {
      const top = scoredAll
        .filter((x) => x.p.position === pos)
        .sort((x, y) => y.p.nextGwXPts - x.p.nextGwXPts)
        .slice(0, 30);
      for (const x of top) {
        top30P.push(x.p.nextGwXPts);
        top30Y.push(x.a.totalPoints);
      }
    }
    const sorted = [...scoredAll].sort((x, y) => y.p.nextGwXPts - x.p.nextGwXPts);
    if (sorted[0]) capPts.push(sorted[0].a.totalPoints);
    top11Pts.push(sorted.slice(0, 11).reduce((s, x) => s + x.a.totalPoints, 0));
  }

  const oddsComparison =
    oddsWith.length > 0
      ? {
          gwsPaired: oddsGroups.length,
          nPaired: oddsWith.length,
          rmseNoOdds: r4(rmse(oddsNo, oddsAct)),
          rmseWithOdds: r4(rmse(oddsWith, oddsAct)),
          delta: r4(rmse(oddsWith, oddsAct) - rmse(oddsNo, oddsAct)),
          ci95: oddsGroups.length >= 3 ? pairedGwBootstrapRmseDiff(oddsGroups) : null,
        }
      : null;

  return {
    gwsScored,
    rejectedSnapshots,
    playableN: pPred.length,
    playableRmse: r4(rmse(pPred, pAct)),
    allAvailN: aaPred.length,
    allAvailRmse: r4(rmse(aaPred, aaAct)),
    brierPPlay: r4(mean(bPlay)),
    brierPStart: r4(mean(bStart)),
    brierP60: r4(mean(b60)),
    brierCs: r4(mean(bCs)),
    captainPtsPerGw: r3(mean(capPts)),
    top11PtsPerGw: r3(mean(top11Pts)),
    top30Rmse: r4(rmse(top30P, top30Y)),
    top30Spearman: r3(spearmanCorrelation(top30P, top30Y)),
    oddsComparison,
  };
}

async function fetchFinalizedActualsForGws(gws: number[]): Promise<HoldoutActualsByGw> {
  const out: HoldoutActualsByGw = {};
  const headers = { 'User-Agent': 'PitchMetric-FPL/1.0 (+holdout-scorer)', Accept: 'application/json' };
  const bsRes = await fetch('https://fantasy.premierleague.com/api/bootstrap-static/', { headers });
  const codeById = new Map<number, number>();
  if (bsRes.ok) {
    const bs: any = await bsRes.json();
    for (const el of bs?.elements ?? []) codeById.set(Number(el.id), Number(el.code));
  }
  for (const gw of gws) {
    const fxRes = await fetch(`https://fantasy.premierleague.com/api/fixtures/?event=${gw}`, { headers });
    if (!fxRes.ok) continue;
    const fxList = (await fxRes.json()) as any[];
    if (!Array.isArray(fxList) || fxList.length === 0 || !fxList.every((f) => Boolean(f.finished))) {
      console.log(`Skipping GW${gw}: not all fixtures finished yet.`);
      continue;
    }
    const lvRes = await fetch(`https://fantasy.premierleague.com/api/event/${gw}/live/`, { headers });
    if (!lvRes.ok) continue;
    const lv = (await lvRes.json()) as any;
    const map: Record<string, HoldoutPlayerActual> = {};
    for (const el of lv?.elements ?? []) {
      const id = Number(el.id);
      const st = el.stats ?? {};
      const rec: HoldoutPlayerActual = {
        minutes: Number(st.minutes ?? 0),
        starts: Number(st.starts ?? 0),
        totalPoints: Number(st.total_points ?? 0),
        cleanSheets: Number(st.clean_sheets ?? 0),
      };
      map[String(id)] = rec;
      const code = codeById.get(id);
      if (code) map[`code:${code}`] = rec;
    }
    out[String(gw)] = map;
  }
  return out;
}

function formatMarkdown(s: HoldoutSummary): string {
  const lines = [
    '# ClarityFPL 2026/27 Untouched Holdout Report',
    '',
    `- **GWs Scored:** ${s.gwsScored.length > 0 ? s.gwsScored.map((g) => `GW${g}`).join(', ') : 'None yet (awaiting finalized pre-deadline snapshots)'}`,
    `- **Rejected Snapshots (leakage/integrity guard):** ${s.rejectedSnapshots.length}`,
  ];
  for (const r of s.rejectedSnapshots) lines.push(`  - \`${r.file}\`: ${r.reason}`);
  if (s.gwsScored.length > 0) {
    lines.push(
      '',
      '| Metric | Value |',
      '| :--- | ---: |',
      `| Playable h1 RMSE (n=${s.playableN}) | \`${s.playableRmse}\` |`,
      `| AllAvailable h1 RMSE (n=${s.allAvailN}) | \`${s.allAvailRmse}\` |`,
      `| Top-30/pos h1 RMSE (Spearman) | \`${s.top30Rmse}\` (\`${s.top30Spearman}\`) |`,
      `| pPlay / pStart / p60+ / CS Brier | \`${s.brierPPlay}\` / \`${s.brierPStart}\` / \`${s.brierP60}\` / \`${s.brierCs}\` |`,
      `| Captain pts/GW | \`${s.captainPtsPerGw}\` |`,
      `| Top-11 pts/GW | \`${s.top11PtsPerGw}\` |`,
    );
    if (s.oddsComparison) {
      const oc = s.oddsComparison;
      lines.push(
        '',
        '## Paired Live Odds vs. No-Odds (Pre-Registered Holdout)',
        `- Paired GWs: \`${oc.gwsPaired}\` (n=\`${oc.nPaired}\`)`,
        `- No-Odds RMSE: \`${oc.rmseNoOdds}\` | With-Odds RMSE: \`${oc.rmseWithOdds}\` | Δ: \`${oc.delta}\` ${oc.ci95 ? `(95% GW-CI \`[${oc.ci95[0]}, ${oc.ci95[1]}]\`)` : '(need >=3 GWs for bootstrap CI)'}`,
      );
    }
  }
  return lines.join('\n') + '\n';
}

async function main() {
  const args = process.argv.slice(2);
  const argVal = (k: string, d: string) => {
    const i = args.indexOf(k);
    return i >= 0 && args[i + 1] ? args[i + 1] : d;
  };
  const snapDir = path.resolve(process.cwd(), argVal('--dir', 'snapshots'));
  const outPath = argVal('--out', '');
  const actualsFile = argVal('--actuals-file', '');

  if (!fs.existsSync(snapDir)) {
    console.log(`Snapshot directory not found: ${snapDir}`);
    return;
  }
  const files = fs
    .readdirSync(snapDir)
    .filter((f) => f.startsWith('gw') && f.includes('-predeadline-') && f.endsWith('.json'))
    .sort();
  const manifestPath = path.join(snapDir, 'manifest.json');
  const manifest: Record<string, { sha256?: string }> | null = fs.existsSync(manifestPath)
    ? JSON.parse(fs.readFileSync(manifestPath, 'utf8'))
    : null;
  const tamperedRejected: Array<{ file: string; reason: string }> = [];
  const entries: Array<{ file: string; snapshot: HoldoutSnapshot }> = [];
  for (const file of files) {
    const rawBytes = fs.readFileSync(path.join(snapDir, file));
    const tamperErr = verifySnapshotManifest(file, rawBytes, manifest);
    if (tamperErr) {
      tamperedRejected.push({ file, reason: tamperErr });
      continue;
    }
    entries.push({
      file,
      snapshot: JSON.parse(rawBytes.toString('utf8')) as HoldoutSnapshot,
    });
  }

  const uniqueGws = Array.from(new Set(entries.map((e) => e.snapshot.targetGW).filter((g) => Number.isFinite(g))));
  const actualsByGw: HoldoutActualsByGw = actualsFile
    ? JSON.parse(fs.readFileSync(path.resolve(process.cwd(), actualsFile), 'utf8'))
    : await fetchFinalizedActualsForGws(uniqueGws);

  const summary = scoreHoldoutSnapshots(entries, actualsByGw);
  if (tamperedRejected.length > 0) {
    summary.rejectedSnapshots.unshift(...tamperedRejected);
  }
  const md = formatMarkdown(summary);
  console.log(md);
  if (outPath) {
    const absOut = path.resolve(process.cwd(), outPath);
    fs.mkdirSync(path.dirname(absOut), { recursive: true });
    fs.writeFileSync(absOut, md, 'utf8');
  }
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
