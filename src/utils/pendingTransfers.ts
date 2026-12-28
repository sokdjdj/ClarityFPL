import type { ManagerProfileResponse, PendingTransfer, PlayerPrediction } from '../types/fpl';

const PENDING_TRANSFERS_KEY = 'pitchmetric_pending_transfers_v1';

function round1(v: number): number {
  return Math.round(v * 10) / 10;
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
  const resultingBank = round1(currentBank + outSellPrice - inPlayer.price);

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
  let bank = round1(manager.bank);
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

  for (const tr of applicable) {
    const outIdx = picks.findIndex((pk) => pk.element === tr.outPlayerId);
    if (outIdx < 0) continue;
    if (picks.some((pk) => pk.element === tr.inPlayerId)) continue;
    const outPlayer = byId.get(tr.outPlayerId);
    const inPlayer = byId.get(tr.inPlayerId);
    if (!outPlayer || !inPlayer) continue;
    if (outPlayer.position !== inPlayer.position) continue;

    const outSell =
      sellingPrices[tr.outPlayerId] > 0
        ? sellingPrices[tr.outPlayerId]
        : tr.outPrice > 0
          ? tr.outPrice
          : outPlayer.price;
    const inBuy = inPlayer.price;

    picks[outIdx] = {
      ...picks[outIdx],
      element: tr.inPlayerId,
      sellingPrice: inBuy,
    };
    delete sellingPrices[tr.outPlayerId];
    sellingPrices[tr.inPlayerId] = inBuy;
    bank = round1(Math.max(0, bank + outSell - inBuy));
    freeTransfers = Math.max(0, freeTransfers - 1);

    appliedTransfers.push(tr);
    summaryLabels.push(
      `${outPlayer.webName} (£${outSell.toFixed(1)}m) → ${inPlayer.webName} (£${inBuy.toFixed(1)}m)`,
    );
  }

  return {
    picks,
    playerIds: picks.map((pk) => pk.element),
    bank,
    freeTransfers,
    sellingPrices,
    appliedTransfers,
    summaryLabels,
  };
}
