import fs from 'node:fs';
import path from 'node:path';
import { getDashboardPayload } from '../server/fplService';
import { buildCaptainRecommendations } from '../server/predictionEngine';

async function main() {
  const dash = await getDashboardPayload('recent_5', true);
  const deadlineIso = dash.nextGWDeadline;
  const nowMs = Date.now();
  const allowPost = process.argv.includes('--allow-post-deadline');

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

  const snapDir = path.resolve(process.cwd(), 'snapshots');
  fs.mkdirSync(snapDir, { recursive: true });
  const fileName = isPreDeadline
    ? `gw${dash.nextGW}-predictions-predeadline.json`
    : `gw${dash.nextGW}-predictions-postdeadline-audit.json`;
  const outPath = path.join(snapDir, fileName);

  // Preserve previous v4.1 snapshot before overwriting so both v4.1 and v5.0 pre-deadline predictions stay on disk
  if (fs.existsSync(outPath)) {
    try {
      const existing = JSON.parse(fs.readFileSync(outPath, 'utf8'));
      if (typeof existing?.tag === 'string' && existing.tag.startsWith('v4.1')) {
        const backupPath = path.join(snapDir, `gw${dash.nextGW}-predictions-predeadline-v4.1.json`);
        if (!fs.existsSync(backupPath)) {
          fs.copyFileSync(outPath, backupPath);
        }
      }
    } catch {
      // ignore backup error
    }
  }

  const captainBundle = buildCaptainRecommendations(dash.players, 'all', dash.lastSyncedAt);

  const snapshot = {
    tag: 'v5.1-verified',
    modelName: dash.model.modelName,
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
    captainRecommendation: {
      captainId: captainBundle.captain?.player.id ?? null,
      captainName: captainBundle.captain?.player.webName ?? null,
      viceCaptainId: captainBundle.viceCaptain?.player.id ?? null,
      viceCaptainName: captainBundle.viceCaptain?.player.webName ?? null,
      pairExpectedPts: captainBundle.pairExpectedPts,
    },
    players: dash.players.map((p) => ({
      id: p.id,
      code: p.code,
      webName: p.webName,
      teamId: p.teamId,
      teamShort: p.teamShort,
      position: p.position,
      price: p.price,
      ownershipPct: p.ownershipPct,
      status: p.status,
      chanceOfPlaying: p.chanceOfPlaying,
      news: p.news,
      nextOpponentLabel: p.nextOpponentLabel,
      isBlankNext: p.isBlankNext,
      isDgwNext: p.isDgwNext,
      pPlay: p.pPlay,
      pStart: p.pStart,
      p60Plus: p.p60Plus,
      expectedMinutes: p.expectedMinutes,
      nextGwXPts: p.nextGwXPts,
      fiveGwXPts: p.fiveGwXPts,
      horizonGwXPts: p.horizonGwXPts,
      simMeanXPts: p.simMeanXPts,
      intervalLow: p.intervalLow,
      intervalHigh: p.intervalHigh,
      pBlank2OrLess: p.pBlank2OrLess,
      pHaul10Plus: p.pHaul10Plus,
      breakdown: p.breakdown,
    })),
  };

  fs.writeFileSync(outPath, JSON.stringify(snapshot, null, 2), 'utf8');
  console.log(
    `Saved ${isPreDeadline ? 'PRE-DEADLINE' : 'POST-DEADLINE'} snapshot for GW${dash.nextGW} (${dash.players.length} players, ${snapshot.minutesBeforeDeadline} mins before deadline ${deadlineIso}) -> ${outPath}`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
