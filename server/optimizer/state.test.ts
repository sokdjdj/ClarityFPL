import test from 'node:test';
import assert from 'node:assert/strict';
import { fromTenths, sellingPriceMillions, sellingPriceTenths, toTenths } from './money';
import {
  applyBankAndFtOverrides,
  computeFreeTransfers,
  reconstructPurchasePriceTenthsMap,
  resolveEffectiveBasePicks,
  resolvePickPrices,
} from './state';

test('Phase 1: integer-tenths money and selling price formula', () => {
  assert.equal(sellingPriceTenths(80, 70), 75);
  assert.equal(sellingPriceTenths(71, 70), 70);
  assert.equal(sellingPriceTenths(68, 70), 68);
  assert.equal(sellingPriceMillions(8.0, 7.0), 7.5);
  assert.equal(sellingPriceMillions(7.1, 7.0), 7.0);
  assert.equal(sellingPriceMillions(6.8, 7.0), 6.8);
  // No floating-point drift on 0.1 + 0.2
  assert.equal(fromTenths(toTenths(0.1) + toTenths(0.2)), 0.3);
});

test('Phase 1 (Defect 4): GW1 original player uses now_cost - cost_change_start when selling_price omitted', () => {
  const prices = resolvePickPrices({
    picks: [{ element: 10 }],
    marketPriceTenthsById: new Map([[10, 80]]), // £8.0m now
    gw1StartPriceTenthsById: new Map([[10, 70]]), // £7.0m at GW1 (change_start = +10)
    startedEvent: 1,
    transfersRaw: [],
    chipsUsed: [],
  });
  const pm = prices.get(10)!;
  assert.equal(pm.purchasePriceTenths, 70);
  assert.equal(pm.sellPriceTenths, 75); // NOT 80!
  assert.equal(pm.source, 'reconstructed');
});

test('Phase 1 (Defect 4): late entrant uses element-summary value at started_event', () => {
  const prices = resolvePickPrices({
    picks: [{ element: 20 }],
    marketPriceTenthsById: new Map([[20, 90]]), // £9.0m now
    gw1StartPriceTenthsById: new Map([[20, 70]]), // irrelevant for GW5 entrant
    lateEntrantStartPriceTenthsById: new Map([[20, 80]]), // £8.0m when they joined in GW5
    startedEvent: 5,
    transfersRaw: [],
    chipsUsed: [],
  });
  const pm = prices.get(20)!;
  assert.equal(pm.purchasePriceTenths, 80);
  assert.equal(pm.sellPriceTenths, 85);
  assert.equal(pm.source, 'reconstructed');
});

test('Phase 1 (Defect 5): Wildcard retains purchase price; sell+rebuy resets; Free Hit transfers excluded', () => {
  const map = reconstructPurchasePriceTenthsMap({
    transfersRaw: [
      // Bought player 1 in GW2 for £7.0m, kept through GW6 Wildcard
      { event: 2, element_in: 1, element_out: 99, element_in_cost: 70, time: '2026-08-20T10:00:00Z' },
      // Bought player 2 in GW2 for £6.0m, sold & rebought in GW8 for £6.6m
      { event: 2, element_in: 2, element_out: 98, element_in_cost: 60, time: '2026-08-20T10:05:00Z' },
      { event: 8, element_in: 2, element_out: 97, element_in_cost: 66, time: '2026-10-10T10:00:00Z' },
      // Free Hit transfer in GW7 for player 1 at £7.8m — MUST BE IGNORED
      { event: 7, element_in: 1, element_out: 96, element_in_cost: 78, time: '2026-10-03T10:00:00Z' },
    ],
    chipsUsed: [
      { name: 'wildcard', event: 6 },
      { name: 'freehit', event: 7 },
    ],
  });

  assert.equal(map.get(1), 70, 'Player kept through WC and briefly FH-swapped must keep GW2 £7.0m cost');
  assert.equal(map.get(2), 66, 'Player sold and rebought must reset to new £6.6m cost');
});

test('Phase 1 (Defect 6): Free Transfer loop skips entry GW and preserves FT count across WC/FH', () => {
  // GW1 entrant after GW1 -> 1 FT going into GW2 (NOT 2!)
  assert.equal(
    computeFreeTransfers({
      histCurrent: [{ event: 1, event_transfers: 0 }],
      chipsUsed: [],
      startedEvent: 1,
    }),
    1,
  );

  // GW1 entrant rolling GW2 -> 2 FTs going into GW3; rolling GW3 -> 3 FTs; WC in GW4 -> STILL 3 FTs; FH in GW5 -> STILL 3 FTs
  assert.equal(
    computeFreeTransfers({
      histCurrent: [
        { event: 1, event_transfers: 0 },
        { event: 2, event_transfers: 0 },
        { event: 3, event_transfers: 0 },
        { event: 4, event_transfers: 12 }, // WC
        { event: 5, event_transfers: 8 },  // FH
      ],
      chipsUsed: [
        { name: 'wildcard', event: 4 },
        { name: 'freehit', event: 5 },
      ],
      startedEvent: 1,
    }),
    3,
  );

  // Cap at 5, hits drop max(0, ft - used) + 1 = 1
  assert.equal(
    computeFreeTransfers({
      histCurrent: [
        { event: 1, event_transfers: 0 },
        { event: 2, event_transfers: 0 },
        { event: 3, event_transfers: 0 },
        { event: 4, event_transfers: 0 },
        { event: 5, event_transfers: 0 },
        { event: 6, event_transfers: 0 },
      ],
      chipsUsed: [],
      startedEvent: 1,
    }),
    5,
  );
  assert.equal(
    computeFreeTransfers({
      histCurrent: [
        { event: 1, event_transfers: 0 },
        { event: 2, event_transfers: 3 }, // -8 hit
      ],
      chipsUsed: [],
      startedEvent: 1,
    }),
    1,
  );
});

test('Phase 1 (Defect 7): Free Hit latest picks restore previous GW permanent squad & bank', () => {
  const res = resolveEffectiveBasePicks({
    latestPicksGW: 12,
    latestPicksRaw: {
      active_chip: 'freehit',
      entry_history: { event: 12, bank: 5 },
      picks: [{ element: 999 }],
    },
    prevPicksGW: 11,
    prevPicksRaw: {
      active_chip: null,
      entry_history: { event: 11, bank: 18 },
      picks: [{ element: 111 }],
    },
  });
  assert.equal(res.restoredFromFreeHit, true);
  assert.equal(res.lastFreeHitGw, 12);
  assert.equal(res.picksPayload.picks?.[0]?.element, 111);
  assert.equal(res.picksPayload.entry_history?.bank, 18);
});

test('Phase 1: manual overrides label official / reconstructed / manual correctly', () => {
  const prices = resolvePickPrices({
    picks: [
      { element: 1, selling_price: 75, purchase_price: 70 },
      { element: 2 },
      { element: 3 },
    ],
    marketPriceTenthsById: new Map([[1, 80], [2, 60], [3, 50]]),
    gw1StartPriceTenthsById: new Map([[2, 54], [3, 50]]),
    startedEvent: 1,
    transfersRaw: [],
    chipsUsed: [],
    manualSellingPrices: { 3: 4.7 },
  });
  assert.equal(prices.get(1)!.source, 'official');
  assert.equal(prices.get(2)!.source, 'reconstructed');
  assert.equal(prices.get(2)!.sellPriceTenths, 57);
  assert.equal(prices.get(3)!.source, 'manual');
  assert.equal(prices.get(3)!.sellPriceTenths, 47);

  const ov = applyBankAndFtOverrides({
    bankTenths: 12,
    bankSource: 'official',
    freeTransfers: 2,
    ftSource: 'reconstructed',
    overrides: { bank: 2.3, freeTransfers: 4 },
  });
  assert.equal(ov.bank, 2.3);
  assert.equal(ov.bankSource, 'manual');
  assert.equal(ov.freeTransfers, 4);
  assert.equal(ov.ftSource, 'manual');
});
