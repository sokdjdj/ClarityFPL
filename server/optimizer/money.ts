/**
 * Exact integer-tenths (£0.1m) money arithmetic for the FPL transfer optimizer.
 * Eliminates floating-point rounding drift in budgets, selling prices, and transfers.
 */

export type ValueSource = 'official' | 'reconstructed' | 'manual';

export function toTenths(millions: number): number {
  if (!Number.isFinite(millions)) return 0;
  return Math.round(millions * 10);
}

export function fromTenths(tenths: number): number {
  if (!Number.isFinite(tenths)) return 0;
  return Math.round(tenths) / 10;
}

/**
 * Official FPL selling price in integer tenths of £1m:
 * - if now <= purchase, sell = now
 * - else sell = purchase + floor((now - purchase) / 2)
 */
export function sellingPriceTenths(nowTenths: number, purchaseTenths: number): number {
  const n = Math.round(nowTenths);
  const b = Math.round(purchaseTenths);
  if (n <= b) return n;
  return b + Math.floor((n - b) / 2);
}

export function sellingPriceMillions(nowPrice: number, purchasePrice: number): number {
  return fromTenths(sellingPriceTenths(toTenths(nowPrice), toTenths(purchasePrice)));
}

export function formatTenths(tenths: number): string {
  return `£${fromTenths(tenths).toFixed(1)}m`;
}
