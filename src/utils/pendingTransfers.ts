import type { ManagerProfileResponse, PendingTransfer, PlayerPrediction, Position, SquadRecommendation } from '../types/fpl';

const PENDING_TRANSFERS_KEY = 'pitchmetric_pending_transfers_v1';

const toTenths = (v: number): number => (Number.isFinite(v) ? Math.round(v * 10) : 0);
const fromTenths = (t: number): number => (Number.isFinite(t) ? Math.round(t) / 10 : 0);
function round1(v: number): number {
  return fromTenths(toTenths(v));
}

export function loadAllPendingTransfers(): PendingTransfer[] {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return [];
    const raw = window.localStorage.getItem(PENDING_TRANSFERS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item: any): item is PendingTransfer =>
        Boolean(item) &&
        typeof item.id === 'string' &&
        Number.isSafeInteger(Number(item.entryId)) &&
        Number.isSafeInteger(Number(item.targetGW)) &&
        Number.isSafeInteger(Number(item.outPlayerId)) &&
        Number.isSafeInteger(Number(item.inPlayerId)) &&
        Number.isFinite(Number(item.outPrice)) &&
        Number.isFinite(Number(item.inPrice)),
    );
  } catch {
    return [];
  }
}

export function saveAllPendingTransfers(transfers: PendingTransfer[]): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    if (transfers.length === 0) {
      window.localStorage.removeItem(PENDING_TRANSFERS_KEY);
    } else {
      window.localStorage.setItem(PENDING_TRANSFERS_KEY, JSON.stringify(transfers));
    }
  } catch {
    // ignore storage quota errors
  }
}

/**
 * Automatically drops pending transfers once FPL locks the target GW deadline
 * (manager.picksGW >= tr.targetGW) or once the exact transfer appears in FPL's
 * official recentTransfers list.
 */
export function pruneSettledPendingTransfers(
  transfers: PendingTransfer[],
  manager: Pick<ManagerProfileResponse, 'entryId' | 'picksGW' | 'recentTransfers'>,
): { kept: PendingTransfer[]; prunedCount: number } {
  let prunedCount = 0;
  const kept = transfers.filter((tr) => {
    if (tr.entryId !== manager.entryId) return true;
    if (tr.targetGW <= manager.picksGW) {
      prunedCount++;
      return false;
    }
    const alreadySynced = (manager.recentTransfers ?? []).some(
      (rt) =>
        rt.event >= tr.targetGW &&
        rt.elementOut === tr.outPlayerId &&
        rt.elementIn === tr.inPlayerId,
    );
    if (alreadySynced) {
      prunedCount++;
      return false;
    }
    return true;
  });
  return { kept, prunedCount };
}

export function validatePendingTransferCandidate(params: {
  currentSquadPlayers: PlayerPrediction[];
  outPlayer: PlayerPrediction;
  inPlayer: PlayerPrediction;
  currentBank: number;
  outSellPrice: number;
}): { valid: boolean; reason?: string; resultingBank: number } {
  const { currentSquadPlayers, outPlayer, inPlayer, currentBank, outSellPrice } = params;
  const resultingBankTenths = toTenths(currentBank) + toTenths(outSellPrice) - toTenths(inPlayer.price);
  const resultingBank = fromTenths(resultingBankTenths);

  if (outPlayer.id === inPlayer.id) {
    return { valid: false, reason: 'Select a different incoming player.', resultingBank };
  }
  if (inPlayer.position !== outPlayer.position) {
    return {
      valid: false,
      reason: `Incoming player must match position (${outPlayer.position}).`,
      resultingBank,
    };
  }
  if (currentSquadPlayers.some((p) => p.id === inPlayer.id)) {
    return { valid: false, reason: `${inPlayer.webName} is already in your squad.`, resultingBank };
  }
  const clubCount = currentSquadPlayers.filter(
    (p) => p.teamId === inPlayer.teamId && p.id !== outPlayer.id,
  ).length;
  if (clubCount >= 3) {
    return {
      valid: false,
      reason: `Cannot exceed 3 players from ${inPlayer.teamShort}.`,
      resultingBank,
    };
  }
  if (resultingBank < 0) {
    return {
      valid: false,
      reason: `Insufficient budget (short by £${Math.abs(resultingBank).toFixed(1)}m).`,
      resultingBank,
    };
  }

  return { valid: true, resultingBank };
}

export interface AppliedPendingSquadState {
  picks: ManagerProfileResponse['picks'];
  playerIds: number[];
  bank: number;
  freeTransfers: number;
  sellingPrices: Record<number, number>;
  appliedTransfers: PendingTransfer[];
  summaryLabels: string[];
}

export function applyPendingTransfersToManager(
  manager: ManagerProfileResponse,
  pendingTransfers: PendingTransfer[],
  allPlayers: PlayerPrediction[],
): AppliedPendingSquadState {
  const byId = new Map<number, PlayerPrediction>(allPlayers.map((p) => [p.id, p]));
  const picks = manager.picks.map((pk) => ({ ...pk }));
  let bankTenths = toTenths(manager.bank);
  let freeTransfers = manager.freeTransfers;

  const sellingPrices: Record<number, number> = {};
  for (const pk of picks) {
    const p = byId.get(pk.element);
    sellingPrices[pk.element] = pk.sellingPrice > 0 ? pk.sellingPrice : (p?.price ?? 0);
  }

  const applicable = pendingTransfers.filter(
    (tr) => tr.entryId === manager.entryId && tr.targetGW > manager.picksGW,
  );
  const appliedTransfers: PendingTransfer[] = [];
  const summaryLabels: string[] = [];

  // Group by targetGW so each gameweek batch runs atomically with unclamped running bankTenths
  const byGw = new Map<number, PendingTransfer[]>();
  for (const tr of applicable) {
    const arr = byGw.get(tr.targetGW);
    if (arr) arr.push(tr);
    else byGw.set(tr.targetGW, [tr]);
  }
  const sortedGws = Array.from(byGw.keys()).sort((a, b) => a - b);

  for (const gw of sortedGws) {
    const batch = byGw.get(gw) ?? [];
    const snapPicks = picks.map((pk) => ({ ...pk }));
    const snapSelling: Record<number, number> = { ...sellingPrices };
    let batchBankTenths = bankTenths;
    let batchFt = freeTransfers;
    const batchApplied: PendingTransfer[] = [];
    const batchLabels: string[] = [];

    for (const tr of batch) {
      const outIdx = picks.findIndex((pk) => pk.element === tr.outPlayerId);
      if (outIdx < 0) continue;
      if (picks.some((pk) => pk.element === tr.inPlayerId)) continue;
      const outPlayer = byId.get(tr.outPlayerId);
      const inPlayer = byId.get(tr.inPlayerId);
      if (!outPlayer || !inPlayer) continue;
      if (outPlayer.position !== inPlayer.position) continue;

      const outSellTenths =
        sellingPrices[tr.outPlayerId] > 0
          ? toTenths(sellingPrices[tr.outPlayerId])
          : tr.outPrice > 0
            ? toTenths(tr.outPrice)
            : toTenths(outPlayer.price);
      const inBuyTenths = toTenths(inPlayer.price);
      const outSell = fromTenths(outSellTenths);
      const inBuy = fromTenths(inBuyTenths);

      picks[outIdx] = {
        ...picks[outIdx],
        element: tr.inPlayerId,
        sellingPrice: inBuy,
        purchasePrice: inBuy,
        priceSource: 'manual',
      };
      delete sellingPrices[tr.outPlayerId];
      sellingPrices[tr.inPlayerId] = inBuy;
      // Track running integer tenths WITHOUT clamping mid-batch so upgrades followed by funders cancel accurately
      batchBankTenths += outSellTenths - inBuyTenths;
      batchFt = Math.max(0, batchFt - 1);

      batchApplied.push(tr);
      batchLabels.push(
        `${outPlayer.webName} (£${outSell.toFixed(1)}m) → ${inPlayer.webName} (£${inBuy.toFixed(1)}m)`,
      );
    }

    // Validate club cap (<= 3 per club) and non-negative final bank across the resulting squad for this GW
    const clubCounts = new Map<number, number>();
    let clubCapOk = true;
    for (const pk of picks) {
      const pl = byId.get(pk.element);
      if (!pl) continue;
      const nextCount = (clubCounts.get(pl.teamId) ?? 0) + 1;
      clubCounts.set(pl.teamId, nextCount);
      if (nextCount > 3) {
        clubCapOk = false;
        break;
      }
    }

    if (batchApplied.length > 0 && clubCapOk && batchBankTenths >= 0) {
      bankTenths = batchBankTenths;
      freeTransfers = batchFt;
      appliedTransfers.push(...batchApplied);
      summaryLabels.push(...batchLabels);
    } else if (batchApplied.length > 0) {
      // Roll back invalid GW batch cleanly rather than inflating bank or exceeding club cap
      picks.length = 0;
      picks.push(...snapPicks);
      for (const k of Object.keys(sellingPrices)) delete sellingPrices[Number(k)];
      Object.assign(sellingPrices, snapSelling);
    }
  }

  return {
    picks,
    playerIds: picks.map((pk) => pk.element),
    bank: fromTenths(Math.max(0, bankTenths)),
    freeTransfers,
    sellingPrices,
    appliedTransfers,
    summaryLabels,
  };
}

const INSTANT_LEGAL_FORMATIONS: Array<{ def: number; mid: number; fwd: number }> = [
  { def: 3, mid: 4, fwd: 3 },
  { def: 3, mid: 5, fwd: 2 },
  { def: 4, mid: 3, fwd: 3 },
  { def: 4, mid: 4, fwd: 2 },
  { def: 4, mid: 5, fwd: 1 },
  { def: 5, mid: 2, fwd: 3 },
  { def: 5, mid: 3, fwd: 2 },
  { def: 5, mid: 4, fwd: 1 },
];

/**
 * Pure instant client-side lineup recomputation for pending transfers so the Optimal Starting XI,
 * bench order, formation, and (C, VC) update immediately while `/api/fpl/squad-analyze` refreshes
 * full multi-GW transfer & chip plans in the background.
 */
export function buildInstantPendingLineup(
  baseRec: SquadRecommendation,
  squadPlayers: PlayerPrediction[],
  bank: number,
  freeTransfers: number,
): SquadRecommendation {
  if (squadPlayers.length < 11) return baseRec;
  const byPos = (pos: Position) =>
    squadPlayers.filter((p) => p.position === pos).sort((a, b) => b.nextGwXPts - a.nextGwXPts);
  const gkps = byPos('GKP');
  const defs = byPos('DEF');
  const mids = byPos('MID');
  const fwds = byPos('FWD');

  let bestXI: PlayerPrediction[] = [];
  let bestScore = -Infinity;
  let bestFormation = baseRec.formation;
  for (const f of INSTANT_LEGAL_FORMATIONS) {
    if (gkps.length < 1 || defs.length < f.def || mids.length < f.mid || fwds.length < f.fwd) continue;
    const xi = [...gkps.slice(0, 1), ...defs.slice(0, f.def), ...mids.slice(0, f.mid), ...fwds.slice(0, f.fwd)];
    const sc = xi.reduce((s, p) => s + p.nextGwXPts, 0);
    if (sc > bestScore) {
      bestScore = sc;
      bestXI = xi;
      bestFormation = `${f.def}-${f.mid}-${f.fwd}`;
    }
  }
  if (bestXI.length === 0) bestXI = [...squadPlayers].sort((a, b) => b.nextGwXPts - a.nextGwXPts).slice(0, 11);

  const xiIds = new Set(bestXI.map((p) => p.id));
  const benchRaw = squadPlayers.filter((p) => !xiIds.has(p.id));
  const benchGk = benchRaw.filter((p) => p.position === 'GKP').sort((a, b) => b.nextGwXPts - a.nextGwXPts);
  const benchOut = benchRaw.filter((p) => p.position !== 'GKP').sort((a, b) => b.nextGwXPts - a.nextGwXPts);
  const benchOrder = [...benchGk.slice(0, 1), ...benchOut];

  // Analytical (C, VC) pair selection matching server convention
  const topCap = [...bestXI].sort((a, b) => b.nextGwXPts - a.nextGwXPts).slice(0, 6);
  let captain = topCap[0];
  let vice = topCap[1] ?? topCap[0];
  let bestPair = -Infinity;
  for (const c of topCap) {
    const pZero = Math.max(0, Math.min(1, 1 - c.pPlay));
    for (const v of topCap) {
      if (v.id === c.id) continue;
      const ev = c.nextGwXPts + pZero * v.nextGwXPts;
      if (ev > bestPair) {
        bestPair = ev;
        captain = c;
        vice = v;
      }
    }
  }

  const xiSum = bestXI.reduce((s, p) => s + p.nextGwXPts, 0);
  const capBonus = bestPair > -Infinity ? bestPair : (captain?.nextGwXPts ?? 0);
  const round2 = (v: number) => Math.round(v * 100) / 100;

  // Approximate auto-sub EV for the recomputed XI and bench order
  let autoSubEv = 0;
  const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
  const xiGkp = bestXI.find((p) => p.position === 'GKP');
  if (xiGkp && benchGk[0]) {
    autoSubEv += (1 - clamp01(xiGkp.pPlay)) * clamp01(benchGk[0].pPlay) * benchGk[0].nextGwXPts;
  }
  const xiOut = bestXI.filter((p) => p.position !== 'GKP');
  const expectedMissingOut = xiOut.reduce((s, p) => s + (1 - clamp01(p.pPlay)), 0);
  if (expectedMissingOut > 1e-4 && benchOut.length > 0) {
    let remSlots = expectedMissingOut;
    for (const bp of benchOut) {
      if (remSlots <= 1e-4) break;
      const playProb = clamp01(bp.pPlay);
      const useProb = Math.min(1, remSlots);
      autoSubEv += useProb * playProb * bp.nextGwXPts;
      remSlots -= useProb * playProb;
    }
  }
  autoSubEv = round2(autoSubEv);

  const squadValue = round1(squadPlayers.reduce((s, p) => s + p.price, 0));
  const flaggedPlayers = squadPlayers.filter(
    (p) => p.status !== 'a' || p.chanceOfPlaying < 100 || (p.news && p.news.trim().length > 0),
  );

  return {
    ...baseRec,
    formation: bestFormation,
    startingXI: bestXI,
    benchOrder,
    captainId: captain?.id ?? baseRec.captainId,
    viceCaptainId: vice?.id ?? baseRec.viceCaptainId,
    autoSubExpectedPts: autoSubEv,
    totalNextGwXPts: round2(xiSum + capBonus + autoSubEv),
    totalFiveGwXPts: round2(bestXI.reduce((s, p) => s + p.fiveGwXPts, 0) + (captain?.fiveGwXPts ?? 0)),
    squadValue,
    bank: round1(bank),
    freeTransfers,
    flaggedPlayers,
  };
}

/**
 * Stages every move in a TransferPackage's week-0 instruction together as PendingTransfer items
 * using exact integer-tenths prices.
 */
export function buildPendingTransfersFromPackage(params: {
  entryId: number;
  targetGW: number;
  sells: Array<{ playerId: number; sellPrice: number }>;
  buys: Array<{ playerId: number; price: number }>;
  moveRoles?: Array<{ outPlayerId: number; inPlayerId: number }>;
}): PendingTransfer[] {
  const { entryId, targetGW, sells, buys, moveRoles } = params;
  const now = new Date().toISOString();
  const pairs: Array<{ outId: number; outPrice: number; inId: number; inPrice: number }> = [];

  if (moveRoles && moveRoles.length === sells.length && moveRoles.length === buys.length) {
    const sellById = new Map(sells.map((s) => [s.playerId, s.sellPrice]));
    const buyById = new Map(buys.map((b) => [b.playerId, b.price]));
    for (const mr of moveRoles) {
      const outPrice = sellById.get(mr.outPlayerId);
      const inPrice = buyById.get(mr.inPlayerId);
      if (outPrice !== undefined && inPrice !== undefined) {
        pairs.push({
          outId: mr.outPlayerId,
          outPrice: fromTenths(toTenths(outPrice)),
          inId: mr.inPlayerId,
          inPrice: fromTenths(toTenths(inPrice)),
        });
      }
    }
  } else {
    const n = Math.min(sells.length, buys.length);
    for (let i = 0; i < n; i++) {
      pairs.push({
        outId: sells[i].playerId,
        outPrice: fromTenths(toTenths(sells[i].sellPrice)),
        inId: buys[i].playerId,
        inPrice: fromTenths(toTenths(buys[i].price)),
      });
    }
  }

  // Sort staged moves so funders (cashFreed = outPrice - inPrice > 0) precede upgrades
  pairs.sort((a, b) => {
    const freedA = toTenths(a.outPrice) - toTenths(a.inPrice);
    const freedB = toTenths(b.outPrice) - toTenths(b.inPrice);
    return freedB - freedA;
  });

  return pairs.map((pr, idx) => ({
    id: `pkg-${entryId}-${targetGW}-${pr.outId}-${pr.inId}-${Date.now()}-${idx}`,
    entryId,
    targetGW,
    outPlayerId: pr.outId,
    inPlayerId: pr.inId,
    outPrice: pr.outPrice,
    inPrice: pr.inPrice,
    createdAt: now,
  }));
}
