/**
 * Pure FPL manager money, purchase-price, free-transfer, and Free-Hit / Wildcard
 * state reconstruction. All money values inside this module are integer tenths of £1m.
 */
import { FPL_2026_27_RULES } from '../scoringConfig';
import { fromTenths, sellingPriceTenths, toTenths, type ValueSource } from './money';

export interface RawTransferEntry {
  event?: number | string;
  element_in?: number | string;
  element_out?: number | string;
  element_in_cost?: number | string;
  element_out_cost?: number | string;
  time?: string;
}

export interface RawChipEntry {
  name?: string;
  event?: number | string;
}

export interface RawHistoryEventEntry {
  event?: number | string;
  event_transfers?: number | string;
  bank?: number | string;
  value?: number | string;
}

export interface RawPickEntry {
  element?: number | string;
  position?: number | string;
  multiplier?: number | string;
  is_captain?: boolean;
  is_vice_captain?: boolean;
  selling_price?: number | string;
  purchase_price?: number | string;
}

export interface RawPicksPayload {
  active_chip?: string | null;
  entry_history?: {
    event?: number | string;
    bank?: number | string;
    value?: number | string;
    points?: number | string;
  };
  picks?: RawPickEntry[];
}

export interface ReconstructedPlayerMoney {
  element: number;
  purchasePriceTenths: number;
  marketPriceTenths: number;
  sellPriceTenths: number;
  source: ValueSource;
}

export interface StateOverrides {
  bank?: number; // in £m
  freeTransfers?: number;
  sellingPrices?: Record<number, number>; // playerId -> £m
}

/**
 * Reconstructs exact FPL purchase prices (in integer tenths) from transfer history,
 * respecting Wildcard (retains purchase price of kept players) and Free Hit (excludes
 * all transfers made in a Free Hit GW).
 */
export function reconstructPurchasePriceTenthsMap(params: {
  transfersRaw: RawTransferEntry[];
  chipsUsed: RawChipEntry[];
}): Map<number, number> {
  const { transfersRaw, chipsUsed } = params;
  const freeHitEvents = new Set<number>(
    (Array.isArray(chipsUsed) ? chipsUsed : [])
      .filter((c) => String(c?.name ?? '').toLowerCase() === 'freehit')
      .map((c) => Number(c?.event ?? 0))
      .filter((ev) => Number.isFinite(ev) && ev > 0),
  );

  const sorted = (Array.isArray(transfersRaw) ? [...transfersRaw] : []).sort((a, b) => {
    const evDiff = Number(a?.event ?? 0) - Number(b?.event ?? 0);
    if (evDiff !== 0) return evDiff;
    const tA = Date.parse(String(a?.time ?? ''));
    const tB = Date.parse(String(b?.time ?? ''));
    if (Number.isFinite(tA) && Number.isFinite(tB) && tA !== tB) return tA - tB;
    return 0;
  });

  // Track latest non-Free-Hit acquisition cost for each player.
  // Crucially, transfers BEFORE a Wildcard are NOT discarded, so players kept through
  // a Wildcard preserve their original purchase price. Selling and rebuying during or
  // after a Wildcard naturally overwrites with the newer element_in_cost.
  const purchaseTenths = new Map<number, number>();
  for (const tr of sorted) {
    const trEv = Number(tr?.event ?? 0);
    if (freeHitEvents.has(trEv)) continue;
    const inId = Number(tr?.element_in);
    const inCost = Number(tr?.element_in_cost);
    if (Number.isFinite(inId) && inId > 0 && Number.isFinite(inCost) && inCost > 0) {
      purchaseTenths.set(inId, Math.round(inCost));
    }
  }
  return purchaseTenths;
}

/**
 * Computes selling & purchase price (in integer tenths) for every pick in the squad,
 * with explicit provenance ('official' | 'reconstructed' | 'manual').
 */
export function resolvePickPrices(params: {
  picks: RawPickEntry[];
  marketPriceTenthsById: Map<number, number>;
  gw1StartPriceTenthsById?: Map<number, number>;
  lateEntrantStartPriceTenthsById?: Map<number, number>;
  startedEvent: number;
  transfersRaw: RawTransferEntry[];
  chipsUsed: RawChipEntry[];
  manualSellingPrices?: Record<number, number>;
}): Map<number, ReconstructedPlayerMoney> {
  const {
    picks,
    marketPriceTenthsById,
    gw1StartPriceTenthsById,
    lateEntrantStartPriceTenthsById,
    startedEvent,
    transfersRaw,
    chipsUsed,
    manualSellingPrices,
  } = params;

  const latestPurchaseTenths = reconstructPurchasePriceTenthsMap({ transfersRaw, chipsUsed });
  const result = new Map<number, ReconstructedPlayerMoney>();

  for (const pk of picks) {
    const id = Number(pk?.element);
    if (!Number.isFinite(id) || id <= 0) continue;
    const marketTenths = marketPriceTenthsById.get(id) ?? 0;

    // Official API values (only available on authenticated picks)
    const officialSell = Number(pk?.selling_price ?? 0);
    const officialBuy = Number(pk?.purchase_price ?? 0);

    let purchaseTenths = marketTenths;
    let sellTenths = marketTenths;
    let source: ValueSource = 'reconstructed';

    if (officialSell > 0) {
      sellTenths = Math.round(officialSell);
      purchaseTenths = officialBuy > 0 ? Math.round(officialBuy) : sellTenths;
      source = 'official';
    } else if (latestPurchaseTenths.has(id)) {
      purchaseTenths = latestPurchaseTenths.get(id)!;
      sellTenths = sellingPriceTenths(marketTenths, purchaseTenths);
      source = 'reconstructed';
    } else if (startedEvent <= 1 && gw1StartPriceTenthsById?.has(id)) {
      purchaseTenths = gw1StartPriceTenthsById.get(id)!;
      sellTenths = sellingPriceTenths(marketTenths, purchaseTenths);
      source = 'reconstructed';
    } else if (startedEvent > 1 && lateEntrantStartPriceTenthsById?.has(id)) {
      purchaseTenths = lateEntrantStartPriceTenthsById.get(id)!;
      sellTenths = sellingPriceTenths(marketTenths, purchaseTenths);
      source = 'reconstructed';
    } else {
      // Fallback only if no start price history is available; still labeled reconstructed
      purchaseTenths = marketTenths;
      sellTenths = marketTenths;
      source = 'reconstructed';
    }

    const manualVal = manualSellingPrices?.[id];
    if (manualVal !== undefined && Number.isFinite(manualVal) && manualVal > 0) {
      sellTenths = toTenths(manualVal);
      source = 'manual';
    }

    result.set(id, {
      element: id,
      purchasePriceTenths: purchaseTenths,
      marketPriceTenths: marketTenths,
      sellPriceTenths: sellTenths,
      source,
    });
  }

  return result;
}

/**
 * Computes exact banked Free Transfers under FPL 2026/27 rules:
 * - 1 FT going into the first gameweek after entry (entry GW itself is skipped)
 * - Then min(5, max(0, ft - used) + 1)
 * - Wildcard and Free Hit weeks leave the FT count unchanged
 * - No December top-ups in 2026/27
 * - Subtract any confirmed transfers already made for the upcoming GW
 */
export function computeFreeTransfers(params: {
  histCurrent: RawHistoryEventEntry[];
  chipsUsed: RawChipEntry[];
  startedEvent: number;
  appliedFutureTransfersCount?: number;
  maxBanked?: number;
}): number {
  const {
    histCurrent,
    chipsUsed,
    startedEvent,
    appliedFutureTransfersCount = 0,
    maxBanked = FPL_2026_27_RULES.maxBankedFreeTransfers,
  } = params;

  const chipPreserveEvents = new Set<number>(
    (Array.isArray(chipsUsed) ? chipsUsed : [])
      .filter((c) => {
        const name = String(c?.name ?? '').toLowerCase();
        return name === 'wildcard' || name === 'freehit';
      })
      .map((c) => Number(c?.event ?? 0))
      .filter((ev) => Number.isFinite(ev) && ev > 0),
  );

  const sortedHist = (Array.isArray(histCurrent) ? [...histCurrent] : []).sort(
    (a, b) => Number(a?.event ?? 0) - Number(b?.event ?? 0),
  );

  const effectiveEntryGw = Math.max(1, Math.round(startedEvent || 1));
  let ft = 1;

  for (const row of sortedHist) {
    const ev = Number(row?.event ?? 0);
    if (!Number.isFinite(ev) || ev <= effectiveEntryGw) continue;
    if (chipPreserveEvents.has(ev)) {
      // Wildcard and Free Hit leave the FT count unchanged
      ft = Math.max(0, Math.min(maxBanked, ft));
      continue;
    }
    const used = Math.max(0, Math.round(Number(row?.event_transfers ?? 0)));
    ft = Math.min(maxBanked, Math.max(0, ft - used) + 1);
  }

  if (appliedFutureTransfersCount > 0) {
    ft = Math.max(0, ft - Math.round(appliedFutureTransfersCount));
  }

  return ft;
}

/**
 * If the latest GW picks are a Free Hit squad, restores the permanent squad and bank
 * from the previous gameweek while recording lastFreeHitGw so no back-to-back FH is suggested.
 */
export function resolveEffectiveBasePicks(params: {
  latestPicksRaw: RawPicksPayload | null | undefined;
  latestPicksGW: number;
  prevPicksRaw?: RawPicksPayload | null;
  prevPicksGW?: number | null;
}): {
  picksPayload: RawPicksPayload;
  picksGW: number;
  restoredFromFreeHit: boolean;
  lastFreeHitGw: number | null;
  activeChip: string | null;
} {
  const { latestPicksRaw, latestPicksGW, prevPicksRaw, prevPicksGW } = params;
  const activeChip = latestPicksRaw?.active_chip ? String(latestPicksRaw.active_chip).toLowerCase() : null;
  if (
    activeChip === 'freehit' &&
    prevPicksRaw &&
    Array.isArray(prevPicksRaw.picks) &&
    prevPicksRaw.picks.length > 0
  ) {
    return {
      picksPayload: prevPicksRaw,
      picksGW: prevPicksGW ?? Math.max(1, latestPicksGW - 1),
      restoredFromFreeHit: true,
      lastFreeHitGw: latestPicksGW,
      activeChip,
    };
  }
  return {
    picksPayload: latestPicksRaw ?? { picks: [] },
    picksGW: latestPicksGW,
    restoredFromFreeHit: false,
    lastFreeHitGw: activeChip === 'freehit' ? latestPicksGW : null,
    activeChip,
  };
}

/**
 * Helper to apply optional manual overrides to bank and FT count with source labeling.
 */
export function applyBankAndFtOverrides(params: {
  bankTenths: number;
  bankSource: ValueSource;
  freeTransfers: number;
  ftSource: ValueSource;
  overrides?: StateOverrides;
}): {
  bankTenths: number;
  bank: number;
  bankSource: ValueSource;
  freeTransfers: number;
  ftSource: ValueSource;
} {
  let { bankTenths, bankSource, freeTransfers, ftSource } = params;
  const ov = params.overrides;
  if (ov?.bank !== undefined && Number.isFinite(ov.bank) && ov.bank >= 0) {
    bankTenths = toTenths(ov.bank);
    bankSource = 'manual';
  }
  if (ov?.freeTransfers !== undefined && Number.isFinite(ov.freeTransfers) && ov.freeTransfers >= 0) {
    freeTransfers = Math.max(0, Math.min(FPL_2026_27_RULES.maxBankedFreeTransfers, Math.round(ov.freeTransfers)));
    ftSource = 'manual';
  }
  return {
    bankTenths,
    bank: fromTenths(bankTenths),
    bankSource,
    freeTransfers,
    ftSource,
  };
}
