import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { getDashboardPayload } from '../server/fplService';
import { buildCaptainRecommendations } from '../server/predictionEngine';
import { getHighsInstance } from '../server/optimizer/milpSolver';
import { planGameweekDecision } from '../server/optimizer/planner';
import type { PlayerPrediction } from '../src/types/fpl';
import { buildDiverseStartingSquads } from './replay-manager';

export interface HoldoutPlannerSquadRecord {
  squadName: string;
  squadIds: number[];
  bankBefore: number;
  freeTransfers: number;
  chip: string | null;
  chipSchedule: Array<{ gw: number; chip: string }>;
  moves: Array<{ outId: number; inId: number; outName: string; inName: string }>;
  hits: number;
  gainVsRoll: number;
  isCloseCall: boolean;
  closeCallMargin: number | null;
  robustnessPct: number | null;
  solverEngine: 'milp' | 'heuristic_fallback';
  fallbackReason: string | null;
  solverGap: number;
  solveMs: number;
}

/**
 * Generates canonical pre-deadline plans for 3 fixed diverse squads so the
 * transfer planner can be scored strictly out-of-sample on unseen 2026/27 GWs.
 */
export async function generateFixedSquadHoldoutPlans(
  players: PlayerPrediction[],
  nextGW: number,
  opts?: { count?: number; includeSensitivity?: boolean },
): Promise<HoldoutPlannerSquadRecord[]> {
  const count = opts?.count ?? 3;
  const fixedSquads = buildDiverseStartingSquads(players, count);
  const highs = await getHighsInstance();
  const out: HoldoutPlannerSquadRecord[] = [];
  for (let i = 0; i < fixedSquads.length; i++) {
    const fs = fixedSquads[i];
    const plan = await planGameweekDecision({
      squadPlayers: fs.squad,
      allPlayers: players,
      bank: fs.bank,
      freeTransfers: 1,
      nextGwNumber: nextGW,
      availableChips: ['wildcard', 'freehit', 'bboost', 'tcaptain'],
      useWorker: false,
      highsInstance: highs,
      includeSensitivity: opts?.includeSensitivity ?? true,
      seed: 202627 + i * 97 + nextGW * 13,
    });
    const topPkg = plan.decision?.recommendedPackage ?? null;
    out.push({
      squadName: fs.name,
      squadIds: fs.squad.map((p) => p.id),
      bankBefore: fs.bank,
      freeTransfers: 1,
      chip: plan.action.chip,
      chipSchedule: plan.action.chipSchedule,
      moves: plan.action.moves.map((m) => ({
        outId: m.outPlayer.id,
        inId: m.inPlayer.id,
        outName: m.outPlayer.webName,
        inName: m.inPlayer.webName,
      })),
      hits: plan.action.hits,
      gainVsRoll: plan.action.gainVsRoll,
      isCloseCall: topPkg?.isCloseCall ?? false,
      closeCallMargin: topPkg?.closeCallMargin ?? null,
      robustnessPct: topPkg?.robustnessPct ?? null,
      solverEngine: plan.action.solverEngine,
      fallbackReason: plan.action.fallbackReason ?? null,
      solverGap: plan.action.solverGap,
      solveMs: plan.timingsMs.totalMs,
    });
  }
  return out;
}

export const SNAPSHOT_WINDOW = 'season_ewma' as const;
const SHADOW_ODDS_WEIGHT = 0.5;

export interface CaptureGateResult {
  action: 'capture' | 'skip' | 'error';
  reason: string;
  isPreDeadline: boolean;
  minutesBeforeDeadline: number;
}

/**
 * Pure pre-flight gate evaluated BEFORE calling getDashboardPayload / live odds API,
 * preventing 30-min cron polls from burning free-tier Odds API credits outside the window
 * or when an immutable snapshot for the upcoming GW already exists.
 */
export function shouldCapturePreDeadlineSnapshot(params: {
  nextGW: number;
  deadlineIso: string | null;
  nowMs: number;
  maxHoursBefore: number | null;
  allowPost: boolean;
  existingFiles: string[];
}): CaptureGateResult {
  const { nextGW, deadlineIso, nowMs, maxHoursBefore, allowPost, existingFiles } = params;
  if (!deadlineIso) {
    return {
      action: 'error',
      reason: `No deadline timestamp found for upcoming GW${nextGW}; aborting snapshot.`,
      isPreDeadline: false,
      minutesBeforeDeadline: 0,
    };
  }
  const deadlineMs = new Date(deadlineIso).getTime();
  if (!Number.isFinite(deadlineMs)) {
    return {
      action: 'error',
      reason: `Invalid deadline timestamp "${deadlineIso}" for GW${nextGW}.`,
      isPreDeadline: false,
      minutesBeforeDeadline: 0,
    };
  }
  const isPreDeadline = nowMs < deadlineMs;
  const minutesBeforeDeadline = Math.round((deadlineMs - nowMs) / 60_000);
  if (!isPreDeadline && !allowPost) {
    return {
      action: 'error',
      reason: `Refusing to save pre-deadline snapshot: GW${nextGW} deadline (${deadlineIso}) has already passed at ${new Date(nowMs).toISOString()}.`,
      isPreDeadline,
      minutesBeforeDeadline,
    };
  }
  if (
    isPreDeadline &&
    maxHoursBefore !== null &&
    Number.isFinite(maxHoursBefore) &&
    (deadlineMs - nowMs) / 60_000 > maxHoursBefore * 60
  ) {
    return {
      action: 'skip',
      reason: `Skipping snapshot: GW${nextGW} deadline is ${minutesBeforeDeadline} mins away (> ${maxHoursBefore * 60} min window).`,
      isPreDeadline,
      minutesBeforeDeadline,
    };
  }
  if (isPreDeadline && maxHoursBefore !== null) {
    const existing = existingFiles.find(
      (f) => f.startsWith(`gw${nextGW}-predictions-predeadline-`) && f.endsWith('.json'),
    );
    if (existing) {
      return {
        action: 'skip',
        reason: `Skipping snapshot: immutable pre-deadline snapshot already exists for GW${nextGW} (${existing}).`,
        isPreDeadline,
        minutesBeforeDeadline,
      };
    }
  }
  return {
    action: 'capture',
    reason: 'Ready to capture immutable snapshot.',
    isPreDeadline,
    minutesBeforeDeadline,
  };
}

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
  const nowMs = Date.now();
  const allowPost = process.argv.includes('--allow-post-deadline');
  const winArgIdx = process.argv.indexOf('--only-within-hours');
  const maxHoursBefore =
    winArgIdx >= 0 && process.argv[winArgIdx + 1] ? Number(process.argv[winArgIdx + 1]) : null;

  // Step 1: Lightweight bootstrap-static fetch FIRST (0 Odds API credits) to check window & reuse raw counters
  const rawCountersById = new Map<
    number,
    { transfers_in: number; transfers_out: number; transfers_in_event: number; transfers_out_event: number; selected: string | number }
  >();
  let preNextGW = 0;
  let preDeadlineIso: string | null = null;
  const bsRes = await fetch('https://fantasy.premierleague.com/api/bootstrap-static/', {
    headers: { 'User-Agent': 'PitchMetric-FPL/1.0 (+snapshot-client)', Accept: 'application/json' },
    cache: 'no-store',
    signal: AbortSignal.timeout(15_000),
  });
  if (!bsRes.ok) {
    throw new Error(`Failed to fetch FPL bootstrap-static (HTTP ${bsRes.status}).`);
  }
  const bs: any = await bsRes.json();
  const events: any[] = Array.isArray(bs?.events) ? bs.events : [];
  const nextEvent = events.find((e) => Boolean(e?.is_next)) ?? events.find((e) => !e?.finished);
  if (nextEvent) {
    preNextGW = Number(nextEvent.id ?? 0);
    preDeadlineIso = nextEvent.deadline_time ? String(nextEvent.deadline_time) : null;
  }
  for (const el of bs?.elements ?? []) {
    rawCountersById.set(Number(el.id), {
      transfers_in: Number(el.transfers_in ?? 0),
      transfers_out: Number(el.transfers_out ?? 0),
      transfers_in_event: Number(el.transfers_in_event ?? 0),
      transfers_out_event: Number(el.transfers_out_event ?? 0),
      selected: el.selected_by_percent ?? '0',
    });
  }

  const snapDir = path.resolve(process.cwd(), 'snapshots');
  fs.mkdirSync(snapDir, { recursive: true });
  const existingFiles = fs.readdirSync(snapDir);

  const preGate = shouldCapturePreDeadlineSnapshot({
    nextGW: preNextGW,
    deadlineIso: preDeadlineIso,
    nowMs,
    maxHoursBefore,
    allowPost,
    existingFiles,
  });
  if (preGate.action === 'skip') {
    console.log(preGate.reason);
    return;
  }
  if (preGate.action === 'error') {
    throw new Error(preGate.reason);
  }

  // Step 2: Only inside the capture window (and once per GW), build live dashboard + fetch live odds
  const dash = await getDashboardPayload(SNAPSHOT_WINDOW, true);
  const deadlineIso = dash.nextGWDeadline ?? preDeadlineIso;
  const gate = shouldCapturePreDeadlineSnapshot({
    nextGW: dash.nextGW,
    deadlineIso,
    nowMs: Date.now(),
    maxHoursBefore,
    allowPost,
    existingFiles: fs.readdirSync(snapDir),
  });
  if (gate.action === 'skip') {
    console.log(gate.reason);
    return;
  }
  if (gate.action === 'error' || !deadlineIso) {
    throw new Error(gate.reason);
  }

  const stamp = new Date(nowMs).toISOString().replace(/[:.]/g, '-');
  const fileName = gate.isPreDeadline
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

  const captainBundle = buildCaptainRecommendations(dash.players, 'all', dash.lastSyncedAt);
  const plannerHoldoutPlans = gate.isPreDeadline
    ? await generateFixedSquadHoldoutPlans(dash.players, dash.nextGW, {
        count: 3,
        includeSensitivity: true,
      })
    : [];

  const snapshot = {
    tag: 'v6.1-immutable',
    gitCommitSha: resolveGitCommitSha(),
    modelName: dash.model.modelName,
    window: SNAPSHOT_WINDOW,
    isPreDeadline: gate.isPreDeadline,
    capturedAt: new Date(nowMs).toISOString(),
    minutesBeforeDeadline: gate.minutesBeforeDeadline,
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
    plannerHoldoutPlans,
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
    const parsed = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error(`Corrupt snapshots manifest JSON (expected object): ${manifestPath}`);
    }
    manifest = parsed;
  }
  manifest[fileName] = {
    targetGW: dash.nextGW,
    capturedAt: snapshot.capturedAt,
    deadline: deadlineIso,
    sha256,
  };
  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2), 'utf8');

  console.log(
    `Saved IMMUTABLE ${gate.isPreDeadline ? 'PRE-DEADLINE' : 'POST-DEADLINE'} snapshot for GW${dash.nextGW} ` +
      `(${dash.players.length} players, odds=${dash.oddsStatus?.active ? `w=${dash.oddsStatus.weight} (${dash.oddsStatus.matchedFixtures} fx)` : 'off'}, ` +
      `${gate.minutesBeforeDeadline} mins before deadline ${deadlineIso}) -> ${outPath}`,
  );
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
