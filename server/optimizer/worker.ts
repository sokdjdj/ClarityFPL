/**
 * Worker-thread runner & LRU cache for the HiGHS MILP optimizer.
 * Keeps the main Express event loop responsive while solving multi-GW plans.
 */
import crypto from 'node:crypto';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { fileURLToPath } from 'node:url';
import { getHighsInstance, solveFplMilp, type MilpParams, type MilpSolveResult } from './milpSolver';
import { runMilpSensitivityAnalysis, type MilpSensitivityResult } from './sensitivity';

const CACHE_MAX_ENTRIES = 64;
const SENS_CACHE_MAX_ENTRIES = 32;
const CACHE_TTL_MS = 10 * 60 * 1000;

interface CacheEntry {
  result: MilpSolveResult;
  expiresAt: number;
}

interface SerializedSensitivityResult {
  drawsCompleted: number;
  drawsRequested: number;
  elapsedMs: number;
  horizonGWs: number;
  poolSize: number;
  actionRobustnessEntries: Array<[string, number]>;
  captainRobustnessEntries: Array<[number, number]>;
}

interface SensCacheEntry {
  result: SerializedSensitivityResult;
  expiresAt: number;
}

export interface SensitivityOptions {
  draws?: number;
  seed?: number;
  maxTotalMs?: number;
  maxPoolSize?: number;
  teamShockSd?: number;
  xPtsNoiseScale?: number;
}

const milpCache = new Map<string, CacheEntry>();
const sensitivityCache = new Map<string, SensCacheEntry>();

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

function deserializeSensitivity(ser: SerializedSensitivityResult): MilpSensitivityResult {
  const actionRobustnessPct = new Map<string, number>(ser.actionRobustnessEntries);
  const captainRobustnessPct = new Map<number, number>(ser.captainRobustnessEntries);
  return {
    drawsCompleted: ser.drawsCompleted,
    drawsRequested: ser.drawsRequested,
    elapsedMs: ser.elapsedMs,
    horizonGWs: ser.horizonGWs,
    poolSize: ser.poolSize,
    actionRobustnessPct,
    captainRobustnessPct,
    isActionFragile: (week0Key: string, gainVsRoll?: number) => {
      const pct = actionRobustnessPct.get(week0Key) ?? 0;
      if (pct < 35) return true;
      if (gainVsRoll !== undefined && gainVsRoll > 0 && gainVsRoll < 0.5) return true;
      return false;
    },
  };
}

function serializeSensitivity(res: MilpSensitivityResult): SerializedSensitivityResult {
  return {
    drawsCompleted: res.drawsCompleted,
    drawsRequested: res.drawsRequested,
    elapsedMs: res.elapsedMs,
    horizonGWs: res.horizonGWs,
    poolSize: res.poolSize,
    actionRobustnessEntries: Array.from(res.actionRobustnessPct.entries()),
    captainRobustnessEntries: Array.from(res.captainRobustnessPct.entries()),
  };
}

// Worker thread entry point
if (!isMainThread && workerData && (workerData as any).__fplMilpWorker) {
  const wData = workerData as any;
  const payload = wData.params as SerializedMilpParams;
  const restored: MilpParams = {
    ...payload,
    sellingPricesTenths: payload.sellingPricesEntries ? new Map(payload.sellingPricesEntries) : undefined,
  };
  if (wData.__fplMilpWorker === 'sensitivity') {
    const opts = (wData.opts ?? {}) as SensitivityOptions;
    getHighsInstance()
      .then((highs) => {
        const res = runMilpSensitivityAnalysis(highs, restored, opts);
        parentPort?.postMessage({ ok: true, res: serializeSensitivity(res) });
      })
      .catch((err: any) => parentPort?.postMessage({ ok: false, error: String(err?.message ?? err) }));
  } else {
    solveFplMilp(restored)
      .then((res) => parentPort?.postMessage({ ok: true, res }))
      .catch((err: any) => parentPort?.postMessage({ ok: false, error: String(err?.message ?? err) }));
  }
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
    } catch (err) {
      // Log and fall back to in-process async WASM solve if tsx worker loader isn't available
      console.error('[milpWorker] MILP worker failed, falling back to in-process solve:', err);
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

function runSensitivityInWorker(
  params: MilpParams,
  opts?: SensitivityOptions,
): Promise<SerializedSensitivityResult> {
  const currentFile = fileURLToPath(import.meta.url);
  const serialized: SerializedMilpParams = {
    ...params,
    sellingPricesEntries: params.sellingPricesTenths ? Array.from(params.sellingPricesTenths.entries()) : undefined,
  };
  delete (serialized as any).sellingPricesTenths;

  return new Promise<SerializedSensitivityResult>((resolve, reject) => {
    const execArgv = currentFile.endsWith('.ts') ? process.execArgv : [];
    const worker = new Worker(currentFile, {
      workerData: { __fplMilpWorker: 'sensitivity', params: serialized, opts },
      execArgv,
    });
    const timeoutMs = (opts?.maxTotalMs ?? 4200) + 6000;
    const timer = setTimeout(() => {
      worker.terminate().catch(() => {});
      reject(new Error('MILP sensitivity worker timed out'));
    }, timeoutMs);

    worker.once('message', (msg: { ok: boolean; res?: SerializedSensitivityResult; error?: string }) => {
      clearTimeout(timer);
      if (msg.ok && msg.res) resolve(msg.res);
      else reject(new Error(msg.error ?? 'MILP sensitivity worker failed'));
    });
    worker.once('error', (err) => {
      clearTimeout(timer);
      reject(err);
    });
    worker.once('exit', (code) => {
      clearTimeout(timer);
      if (code !== 0) reject(new Error(`MILP sensitivity worker exited with code ${code}`));
    });
  });
}

/**
 * Runs perturbed-input MILP sensitivity analysis in a dedicated worker thread with LRU caching,
 * falling back cleanly to in-process WASM execution if needed.
 */
export async function runMilpSensitivityCached(
  params: MilpParams,
  opts?: SensitivityOptions,
  dataTimestamp?: string,
  useWorker = true,
  scenarioKey?: string,
): Promise<MilpSensitivityResult> {
  const baseKey = buildMilpCacheKey({
    squadIds: params.squadPlayers.map((p) => p.id),
    bankTenths: params.bankTenths,
    freeTransfers: params.freeTransfers,
    sellingPricesTenths: params.sellingPricesTenths,
    horizonGWs: params.horizonGWs ?? 6,
    discount: params.discount ?? 0.9,
    bankValuePerMillion: params.bankValuePerMillion ?? 0.1,
    dataTimestamp,
    mode: 'sensitivity',
    scenarioKey,
  });
  const key = `${baseKey}:${opts?.draws ?? 50}:${opts?.seed ?? 20270101}:${opts?.maxPoolSize ?? params.maxPoolSize ?? 120}`;
  const cached = sensitivityCache.get(key);
  if (cached && cached.expiresAt >= Date.now()) {
    return deserializeSensitivity(cached.result);
  }
  if (cached) sensitivityCache.delete(key);

  let ser: SerializedSensitivityResult;
  if (useWorker && isMainThread) {
    try {
      ser = await runSensitivityInWorker(params, opts);
    } catch (err) {
      console.error('[milpWorker] sensitivity worker failed, falling back to in-process solve:', err);
      const highs = await getHighsInstance();
      ser = serializeSensitivity(runMilpSensitivityAnalysis(highs, params, opts));
    }
  } else {
    const highs = await getHighsInstance();
    ser = serializeSensitivity(runMilpSensitivityAnalysis(highs, params, opts));
  }

  if (ser.drawsCompleted > 0) {
    if (sensitivityCache.size >= SENS_CACHE_MAX_ENTRIES) {
      const firstKey = sensitivityCache.keys().next().value;
      if (firstKey) sensitivityCache.delete(firstKey);
    }
    sensitivityCache.set(key, { result: ser, expiresAt: Date.now() + CACHE_TTL_MS });
  }
  return deserializeSensitivity(ser);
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
