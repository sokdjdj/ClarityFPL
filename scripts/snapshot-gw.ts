import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { getDashboardPayload } from '../server/fplService';
import { buildCaptainRecommendations } from '../server/predictionEngine';

export const SNAPSHOT_WINDOW = 'season_ewma' as const;
const SHADOW_ODDS_WEIGHT = 0.5;

function resolveGitCommitSha(): string | null {
  const envSha = process.env.GITHUB_SHA?.trim();
  if (envSha) return envSha;
  try {
    return execSync('git rev-parse HEAD', { stdio: ['ignore', 'pipe', 'ignore'] }).toString('utf8').trim() || null;
  } catch {
    return null;
  }
}

async function main() {
  const dash = await getDashboardPayload(SNAPSHOT_WINDOW, true);
  const deadlineIso = dash.nextGWDeadline;
  const nowMs = Date.now();
  const allowPost = process.argv.includes('--allow-post-deadline');
  const winArgIdx = process.argv.indexOf('--only-within-hours');
  const maxHoursBefore =
    winArgIdx >= 0 && process.argv[winArgIdx + 1] ? Number(process.argv[winArgIdx + 1]) : null;

  if (!deadlineIso) {
    throw new Error(`No deadline timestamp found for upcoming GW${dash.nextGW}; aborting snapshot.`);
  }
  const deadlineMs = new Date(deadlineIso).getTime();
  if (!Number.isFinite(deadlineMs)) {
    throw new Error(`Invalid deadline timestamp "${deadlineIso}" for GW${dash.nextGW}.`);
  }

  const isPreDeadline = nowMs < deadlineMs;
  if (!isPreDeadline && !allowPost) {
    throw new Error(
      `Refusing to save pre-deadline snapshot: GW${dash.nextGW} deadline (${deadlineIso}) has already passed at ${new Date(nowMs).toISOString()}.`,
    );
  }

  const minsBeforeDeadline = (deadlineMs - nowMs) / 60_000;
  if (isPreDeadline && maxHoursBefore !== null && Number.isFinite(maxHoursBefore) && minsBeforeDeadline > maxHoursBefore * 60) {
    console.log(
      `Skipping snapshot: GW${dash.nextGW} deadline is ${Math.round(minsBeforeDeadline)} mins away (> ${maxHoursBefore * 60} min window).`,
    );
    return;
  }

  const snapDir = path.resolve(process.cwd(), 'snapshots');
  fs.mkdirSync(snapDir, { recursive: true });
  if (isPreDeadline && maxHoursBefore !== null) {
    const existing = fs
      .readdirSync(snapDir)
      .find((f) => f.startsWith(`gw${dash.nextGW}-predictions-predeadline-`) && f.endsWith('.json'));
    if (existing) {
      console.log(`Skipping snapshot: immutable pre-deadline snapshot already exists for GW${dash.nextGW} (${existing}).`);
      return;
    }
  }
  const stamp = new Date(nowMs).toISOString().replace(/[:.]/g, '-');
  const fileName = isPreDeadline
    ? `gw${dash.nextGW}-predictions-predeadline-${stamp}.json`
    : `gw${dash.nextGW}-predictions-postdeadline-audit-${stamp}.json`;
  const outPath = path.join(snapDir, fileName);

  if (fs.existsSync(outPath)) {
    throw new Error(`Refusing to overwrite existing immutable snapshot: ${outPath}`);
  }

  // Compute paired shadow projections (w = 0 and pre-registered w = 0.50) using cached FPL + odds data (0 extra credits)
  const hasMatchedOdds = Boolean(dash.oddsStatus && dash.oddsStatus.matchedFixtures > 0);
  const noOddsMap = new Map<number, number>();
  const withOddsMap = new Map<number, number>();
  let shadowOddsWeightUsed: number | null = null;
  if (hasMatchedOdds && dash.oddsStatus) {
    const dashNoOdds =
      dash.oddsStatus.weight === 0
        ? dash
        : await getDashboardPayload(SNAPSHOT_WINDOW, false, { oddsWeightOverride: 0 });
    for (const p of dashNoOdds.players) noOddsMap.set(p.id, p.nextGwXPts);

    const targetWithWeight = dash.oddsStatus.weight > 0 ? dash.oddsStatus.weight : SHADOW_ODDS_WEIGHT;
    shadowOddsWeightUsed = targetWithWeight;
    const dashWithOdds =
      dash.oddsStatus.weight === targetWithWeight
        ? dash
        : await getDashboardPayload(SNAPSHOT_WINDOW, false, { oddsWeightOverride: targetWithWeight });
    for (const p of dashWithOdds.players) withOddsMap.set(p.id, p.nextGwXPts);
  } else {
    for (const p of dash.players) noOddsMap.set(p.id, p.nextGwXPts);
  }

  // Capture raw pre-deadline transfer counters & ownership from official bootstrap-static
  const rawCountersById = new Map<
    number,
    { transfers_in: number; transfers_out: number; transfers_in_event: number; transfers_out_event: number; selected: string | number }
  >();
  try {
    const bsRes = await fetch('https://fantasy.premierleague.com/api/bootstrap-static/', {
      headers: { 'User-Agent': 'PitchMetric-FPL/1.0 (+snapshot-client)', Accept: 'application/json' },
      cache: 'no-store',
    });
    if (bsRes.ok) {
      const bs: any = await bsRes.json();
      for (const el of bs?.elements ?? []) {
        rawCountersById.set(Number(el.id), {
          transfers_in: Number(el.transfers_in ?? 0),
          transfers_out: Number(el.transfers_out ?? 0),
          transfers_in_event: Number(el.transfers_in_event ?? 0),
          transfers_out_event: Number(el.transfers_out_event ?? 0),
          selected: el.selected_by_percent ?? '0',
        });
      }
    }
  } catch {
    // Recorded as null if bootstrap raw fetch fails
  }

  const captainBundle = buildCaptainRecommendations(dash.players, 'all', dash.lastSyncedAt);

  const snapshot = {
    tag: 'v6.1-immutable',
    gitCommitSha: resolveGitCommitSha(),
    modelName: dash.model.modelName,
    window: SNAPSHOT_WINDOW,
    isPreDeadline,
    capturedAt: new Date(nowMs).toISOString(),
    minutesBeforeDeadline: Math.round((deadlineMs - nowMs) / 60_000),
    season: dash.seasonLabel,
    scoringConfigVersion: dash.scoringConfigVersion,
    targetGW: dash.nextGW,
    deadline: deadlineIso,
    currentCompletedGW: dash.currentCompletedGW,
    isLiveGWInProgress: dash.isLiveGWInProgress,
    playerCount: dash.players.length,
    oddsStatus: dash.oddsStatus ?? null,
    shadowOddsWeight: shadowOddsWeightUsed,
    oddsFixtures: dash.oddsFixtures ?? [],
    captainRecommendation: {
      captainId: captainBundle.captain?.player.id ?? null,
      captainName: captainBundle.captain?.player.webName ?? null,
      viceCaptainId: captainBundle.viceCaptain?.player.id ?? null,
      viceCaptainName: captainBundle.viceCaptain?.player.webName ?? null,
      pairExpectedPts: captainBundle.pairExpectedPts,
    },
    players: dash.players.map((p) => {
      const raw = rawCountersById.get(p.id);
      return {
        id: p.id,
        code: p.code,
        webName: p.webName,
        teamId: p.teamId,
        teamShort: p.teamShort,
        position: p.position,
        price: p.price,
        ownershipPct: p.ownershipPct,
        transfers_in: raw?.transfers_in ?? null,
        transfers_out: raw?.transfers_out ?? null,
        transfers_in_event: raw?.transfers_in_event ?? p.transfersInEvent ?? 0,
        transfers_out_event: raw?.transfers_out_event ?? p.transfersOutEvent ?? 0,
        selected: raw?.selected ?? String(p.ownershipPct),
        status: p.status,
        chanceOfPlaying: p.chanceOfPlaying,
        news: p.news,
        nextOpponentLabel: p.nextOpponentLabel,
        isBlankNext: p.isBlankNext,
        isDgwNext: p.isDgwNext,
        hasMultiSeasonPrior: p.hasMultiSeasonPrior,
        pPlay: p.pPlay,
        pStart: p.pStart,
        p60Plus: p.p60Plus,
        cleanSheetProb: p.cleanSheetProb,
        expectedMinutes: p.expectedMinutes,
        nextGwXPts: p.nextGwXPts,
        nextGwXPtsNoOdds: noOddsMap.get(p.id) ?? p.nextGwXPts,
        nextGwXPtsWithOdds: withOddsMap.has(p.id) ? withOddsMap.get(p.id)! : null,
        fiveGwXPts: p.fiveGwXPts,
        horizonGwXPts: p.horizonGwXPts,
        simMeanXPts: p.simMeanXPts,
        intervalLow: p.intervalLow,
        intervalHigh: p.intervalHigh,
        pBlank2OrLess: p.pBlank2OrLess,
        pHaul10Plus: p.pHaul10Plus,
        breakdown: p.breakdown,
      };
    }),
  };

  const jsonStr = JSON.stringify(snapshot, null, 2);
  // Write-once flag 'wx' guarantees no existing snapshot can ever be clobbered
  fs.writeFileSync(outPath, jsonStr, { encoding: 'utf8', flag: 'wx' });

  // Append SHA-256 entry to snapshots/manifest.json for tamper detection in score-holdout.ts
  const sha256 = crypto.createHash('sha256').update(jsonStr).digest('hex');
  const manifestPath = path.join(snapDir, 'manifest.json');
  let manifest: Record<string, { targetGW: number; capturedAt: string; deadline: string; sha256: string }> = {};
  if (fs.existsSync(manifestPath)) {
    try {
      manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    } catch {
      manifest = {};
    }
  }
  manifest[fileName] = {
    targetGW: dash.nextGW,
    capturedAt: snapshot.capturedAt,
    deadline: deadlineIso,
    sha256,
  };
  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2), 'utf8');

  console.log(
    `Saved IMMUTABLE ${isPreDeadline ? 'PRE-DEADLINE' : 'POST-DEADLINE'} snapshot for GW${dash.nextGW} ` +
      `(${dash.players.length} players, odds=${dash.oddsStatus?.active ? `w=${dash.oddsStatus.weight} (${dash.oddsStatus.matchedFixtures} fx)` : 'off'}, ` +
      `${snapshot.minutesBeforeDeadline} mins before deadline ${deadlineIso}) -> ${outPath}`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
