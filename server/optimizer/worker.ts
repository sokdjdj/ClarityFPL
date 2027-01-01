/**
 * Worker-thread runner & LRU cache for the HiGHS MILP optimizer.
 * Keeps the main Express event loop responsive while solving multi-GW plans.
 */
import crypto from 'node:crypto';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { fileURLToPath } from 'node:url';
import { solveFplMilp, type MilpParams, type MilpSolveResult } from './milpSolver';

const CACHE_MAX_ENTRIES = 64;
const CACHE_TTL_MS = 10 * 60 * 1000;

interface CacheEntry {
  result: MilpSolveResult;
  expiresAt: number;
}

const milpCache = new Map<string, CacheEntry>();

export function buildMilpCacheKey(params: {
  squadIds: number[];
  bankTenths: number;
  freeTransfers: number;
  sellingPricesTenths?: Map<number, number>;
  horizonGWs: number;
  discount: number;
  bankValuePerMillion: number;
  dataTimestamp?: string;
  mode?: string;
  chipWeek?: number;
  scenarioKey?: string;
  nextGwNumber?: number;
  availableChips?: string[];
  lastFreeHitGw?: number | null;
}): string {
  const sortedSquad = [...params.squadIds].sort((a, b) => a - b);
  const sellPairs = sortedSquad.map((id) => `${id}:${params.sellingPricesTenths?.get(id) ?? -1}`).join(',');
  const raw = JSON.stringify({
    s: sellPairs,
    b: Math.round(params.bankTenths),
    f: Math.round(params.freeTransfers),
    h: params.horizonGWs,
    d: params.discount,
    bv: params.bankValuePerMillion,
    ts: params.dataTimestamp ?? 'none',
    m: params.mode ?? 'normal',
    cw: params.chipWeek ?? 0,
    sc: params.scenarioKey ?? '',
    gw: params.nextGwNumber ?? 0,
    ch: params.availableChips ? [...params.availableChips].sort().join(',') : '',
    lfh: params.lastFreeHitGw ?? null,
  });
  return crypto.createHash('sha1').update(raw).digest('hex');
}

function getCached(key: string): MilpSolveResult | null {
  const entry = milpCache.get(key);
  if (!entry) return null;
  if (entry.expiresAt < Date.now()) {
    milpCache.delete(key);
    return null;
  }
  return entry.result;
}

function setCached(key: string, result: MilpSolveResult): void {
  if (milpCache.size >= CACHE_MAX_ENTRIES) {
    const firstKey = milpCache.keys().next().value;
    if (firstKey) milpCache.delete(firstKey);
  }
  milpCache.set(key, { result, expiresAt: Date.now() + CACHE_TTL_MS });
}

interface SerializedMilpParams extends Omit<MilpParams, 'sellingPricesTenths'> {
  sellingPricesEntries?: Array<[number, number]>;
}

// Worker thread entry point
if (!isMainThread && workerData && (workerData as any).__fplMilpWorker === true) {
  const payload = (workerData as any).params as SerializedMilpParams;
  const restored: MilpParams = {
    ...payload,
    sellingPricesTenths: payload.sellingPricesEntries ? new Map(payload.sellingPricesEntries) : undefined,
  };
  solveFplMilp(restored)
    .then((res) => parentPort?.postMessage({ ok: true, res }))
    .catch((err: any) => parentPort?.postMessage({ ok: false, error: String(err?.message ?? err) }));
}

/**
 * Runs HiGHS MILP in a dedicated worker thread (with cache and safe async fallback
 * if the runtime cannot load a TypeScript worker directly).
 */
export async function solveMilpCached(
  params: MilpParams,
  dataTimestamp?: string,
  useWorker = true,
  scenarioKey?: string,
): Promise<MilpSolveResult> {
  const key = buildMilpCacheKey({
    squadIds: params.squadPlayers.map((p) => p.id),
    bankTenths: params.bankTenths,
    freeTransfers: params.freeTransfers,
    sellingPricesTenths: params.sellingPricesTenths,
    horizonGWs: params.horizonGWs ?? 6,
    discount: params.discount ?? 0.9,
    bankValuePerMillion: params.bankValuePerMillion ?? 0.1,
    dataTimestamp,
    mode: params.mode,
    chipWeek: params.chipWeek,
    scenarioKey,
    nextGwNumber: params.nextGwNumber,
    availableChips: params.availableChips,
    lastFreeHitGw: params.lastFreeHitGw,
  });

  const cached = getCached(key);
  if (cached) return cached;

  let result: MilpSolveResult;
  if (useWorker && isMainThread) {
    try {
      result = await runInWorker(params);
    } catch {
      // Safe fallback to in-process async WASM solve if tsx worker loader isn't available
      result = await solveFplMilp(params);
    }
  } else {
    result = await solveFplMilp(params);
  }

  if (result.bestStatus !== 'error') {
    setCached(key, result);
  }
  return result;
}

function runInWorker(params: MilpParams): Promise<MilpSolveResult> {
  const currentFile = fileURLToPath(import.meta.url);
  const serialized: SerializedMilpParams = {
    ...params,
    sellingPricesEntries: params.sellingPricesTenths ? Array.from(params.sellingPricesTenths.entries()) : undefined,
  };
  delete (serialized as any).sellingPricesTenths;

  return new Promise<MilpSolveResult>((resolve, reject) => {
    const execArgv = currentFile.endsWith('.ts') ? process.execArgv : [];
    const worker = new Worker(currentFile, {
      workerData: { __fplMilpWorker: true, params: serialized },
      execArgv,
    });
    const timeoutMs = ((params.timeLimitSec ?? 20) + 5) * 1000;
    const timer = setTimeout(() => {
      worker.terminate().catch(() => {});
      reject(new Error('MILP worker timed out'));
    }, timeoutMs);

    worker.once('message', (msg: { ok: boolean; res?: MilpSolveResult; error?: string }) => {
      clearTimeout(timer);
      if (msg.ok && msg.res) resolve(msg.res);
      else reject(new Error(msg.error ?? 'MILP worker failed'));
    });
    worker.once('error', (err) => {
      clearTimeout(timer);
      reject(err);
    });
    worker.once('exit', (code) => {
      clearTimeout(timer);
      if (code !== 0) reject(new Error(`MILP worker exited with code ${code}`));
    });
  });
}
