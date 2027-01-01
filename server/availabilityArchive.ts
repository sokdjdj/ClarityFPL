/**
 * Loader & SHA-256 verifier for pinned pre-deadline FPL availability snapshots
 * sourced from Randdalf/fplcache (commit d6f7bacdabb7f86683a05e2250b97272c3f2e575).
 *
 * Strictly pre-deadline: every GW snapshot asserts snapshotIso < deadlineIso.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

export const FPL_CACHE_PINNED_COMMIT = 'd6f7bacdabb7f86683a05e2250b97272c3f2e575';

export interface AvailabilityElementRecord {
  status: string;
  chance: number | null;
  news: string;
  sel: number;
  trIn: number;
  trOut: number;
  penOrder: number | null;
  cost: number;
}

export interface AvailabilityGwSnapshot {
  gw: number;
  snapshotPath: string;
  snapshotIso: string;
  deadlineIso: string;
  hoursBeforeDeadline: number;
  totalPlayers: number;
  byCode: Record<string, AvailabilityElementRecord>;
}

export interface AvailabilitySeasonArchive {
  repo: string;
  commit: string;
  season: string;
  variant: 'near' | '48h';
  gwCount: number;
  gws: Record<string, AvailabilityGwSnapshot>;
}

export interface AvailabilityManifest {
  repo: string;
  commit: string;
  files: Record<string, { season: string; variant: string; gwCount: number; sha256: string }>;
}

export interface AvailabilityFeatureMap {
  availChance: number;
  statusA: number;
  statusD: number;
  statusI: number;
  statusS: number;
  hasNews: number;
  selectedByPercent: number;
  netTransfersPerOwner: number;
  transfersOutPerOwner: number;
  penaltiesOrder: number;
  currentPrice: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Exact pre-deadline availability factor mapping from FPL status + chance_of_playing:
 *   - Explicit chance !== null -> chance / 100 clamped [0, 1]
 *   - Null chance: status 'i','s','u','n' -> 0, 'd' -> 0.5, 'a' (or other) -> 1.0
 */
export function deriveAvailabilityFactorFromRecord(rec: AvailabilityElementRecord | null | undefined): number {
  if (!rec) return 1.0;
  if (rec.chance !== null && rec.chance !== undefined && Number.isFinite(rec.chance)) {
    return clamp(rec.chance / 100, 0, 1);
  }
  const st = String(rec.status ?? 'a').toLowerCase();
  if (st === 'i' || st === 's' || st === 'u' || st === 'n') return 0.0;
  if (st === 'd') return 0.5;
  return 1.0;
}

export function extractAvailabilityFeatureMap(
  rec: AvailabilityElementRecord | null | undefined,
  totalPlayers: number,
  fallbackPrice = 0,
): AvailabilityFeatureMap {
  if (!rec) {
    return {
      availChance: 1.0,
      statusA: 1,
      statusD: 0,
      statusI: 0,
      statusS: 0,
      hasNews: 0,
      selectedByPercent: 0,
      netTransfersPerOwner: 0,
      transfersOutPerOwner: 0,
      penaltiesOrder: 0,
      currentPrice: fallbackPrice,
    };
  }
  const st = String(rec.status ?? 'a').toLowerCase();
  const availChance = deriveAvailabilityFactorFromRecord(rec);
  const sel = Number.isFinite(rec.sel) ? Math.max(0, rec.sel) : 0;
  // Estimate owners floor at 5,000 so low-ownership players do not blow up transfer velocity ratios
  const owners = Math.max(5_000, totalPlayers > 0 ? (sel / 100) * totalPlayers : 50_000);
  const trIn = Math.max(0, rec.trIn || 0);
  const trOut = Math.max(0, rec.trOut || 0);
  const netTransfersPerOwner = clamp((trIn - trOut) / owners, -1.0, 2.0);
  const transfersOutPerOwner = clamp(trOut / owners, 0, 1.0);
  // Encode penaltiesOrder: 1 -> 1.0, 2 -> 0.5, 3+ -> 0.25, null/0 -> 0.0
  const penaltiesOrder =
    rec.penOrder === 1 ? 1.0 : rec.penOrder === 2 ? 0.5 : rec.penOrder && rec.penOrder >= 3 ? 0.25 : 0.0;

  return {
    availChance,
    statusA: st === 'a' ? 1 : 0,
    statusD: st === 'd' ? 1 : 0,
    statusI: st === 'i' || st === 'u' || st === 'n' ? 1 : 0,
    statusS: st === 's' ? 1 : 0,
    hasNews: rec.news && rec.news.trim().length > 0 ? 1 : 0,
    selectedByPercent: sel,
    netTransfersPerOwner,
    transfersOutPerOwner,
    penaltiesOrder,
    currentPrice: rec.cost > 0 ? rec.cost : fallbackPrice,
  };
}

export function sha256Buffer(buf: Buffer): string {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

export function verifyArchiveChecksumAndTimestamps(
  filePath: string,
  expectedSha256?: string,
): AvailabilitySeasonArchive {
  const buf = fs.readFileSync(filePath);
  if (expectedSha256) {
    const actual = sha256Buffer(buf);
    if (actual !== expectedSha256) {
      throw new Error(
        `Availability archive SHA-256 mismatch for ${path.basename(filePath)}: expected ${expectedSha256}, got ${actual}`,
      );
    }
  }
  const parsed = JSON.parse(buf.toString('utf8')) as AvailabilitySeasonArchive;
  for (const [gwKey, snap] of Object.entries(parsed.gws ?? {})) {
    const snapMs = Date.parse(snap.snapshotIso);
    const dlMs = Date.parse(snap.deadlineIso);
    if (!Number.isFinite(snapMs) || !Number.isFinite(dlMs) || snapMs >= dlMs) {
      throw new Error(
        `Availability archive leakage guard failed for ${parsed.season} GW${gwKey}: snapshot ${snap.snapshotIso} >= deadline ${snap.deadlineIso}`,
      );
    }
  }
  return parsed;
}

const archiveCache = new Map<string, AvailabilitySeasonArchive | null>();

export function loadAvailabilityArchive(
  seasonSlug: '2324' | '2425' | '2526',
  variant: 'near' | '48h' = 'near',
  cacheDir = path.resolve(process.cwd(), '.cache'),
): AvailabilitySeasonArchive | null {
  const suffix = variant === 'near' ? '' : '-48h';
  const fileName = `fplcache-avail-${seasonSlug}${suffix}.json`;
  const key = `${cacheDir}:${fileName}`;
  if (archiveCache.has(key)) return archiveCache.get(key) ?? null;

  const filePath = path.join(cacheDir, fileName);
  if (!fs.existsSync(filePath)) {
    archiveCache.set(key, null);
    return null;
  }

  let expectedSha: string | undefined;
  const manifestPath = path.join(cacheDir, 'fplcache-manifest.json');
  if (fs.existsSync(manifestPath)) {
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8')) as AvailabilityManifest;
    expectedSha = manifest.files?.[fileName]?.sha256;
  }
  const loaded = verifyArchiveChecksumAndTimestamps(filePath, expectedSha);
  archiveCache.set(key, loaded);
  return loaded;
}

const MONTH_INDEX: Record<string, number> = {
  jan: 0, january: 0,
  feb: 1, february: 1,
  mar: 2, march: 2,
  apr: 3, april: 3,
  may: 4, may_: 4,
  jun: 5, june: 5,
  jul: 6, july: 6,
  aug: 7, august: 7,
  sep: 8, sept: 8, september: 8,
  oct: 9, october: 9,
  nov: 10, november: 10,
  dec: 11, december: 11,
};

export function parseFplReturnDateMs(dayStr: string, monthStr: string, anchorMs: number): number | null {
  const day = Number(dayStr);
  const mon = MONTH_INDEX[monthStr.toLowerCase()];
  if (!Number.isFinite(day) || day < 1 || day > 31 || mon === undefined) return null;
  const anchorYear = new Date(anchorMs).getUTCFullYear();
  let bestMs = Date.UTC(anchorYear, mon, day, 12, 0, 0);
  let bestDist = Math.abs(bestMs - anchorMs);
  for (const yr of [anchorYear - 1, anchorYear + 1]) {
    const cand = Date.UTC(yr, mon, day, 12, 0, 0);
    const dist = Math.abs(cand - anchorMs);
    if (dist < bestDist) {
      bestDist = dist;
      bestMs = cand;
    }
  }
  return bestMs;
}

/**
 * Multi-GW availability factor parser using FPL status + structured `news` return dates:
 * distinguishes 1-match suspensions, explicit "Expected back DD Mon" / "Suspended until DD Mon",
 * long-term "Unknown return date", and unavailable/loaned players ('u') against each fixture kickoff.
 */
export function deriveHorizonAvailabilityFactor(
  el: any,
  baseAvailFactor: number,
  targetKickoffIso: string | null,
  offset: number,
  referenceIso?: string | null,
): number {
  if (offset <= 0) return clamp(baseAvailFactor, 0, 1);
  if (baseAvailFactor >= 0.99) return 1.0;

  const status = String(el?.status ?? 'a');
  if (status === 'u') return 0; // Left club / loaned out / permanently unavailable

  const news = String(el?.news ?? '').trim();
  if (/unknown return date/i.test(news)) {
    return offset <= 2 ? 0.05 : Number(clamp(0.05 + (offset - 2) * 0.12, 0.05, 0.45).toFixed(2));
  }

  const dateMatch = news.match(/(expected back|suspended until)\s+(\d{1,2})\s+([A-Za-z]{3,9})/i);
  if (dateMatch && targetKickoffIso) {
    const targetMs = Date.parse(targetKickoffIso);
    const anchorMs = referenceIso ? Date.parse(referenceIso) : targetMs;
    if (Number.isFinite(targetMs) && Number.isFinite(anchorMs)) {
      const returnMs = parseFplReturnDateMs(dateMatch[2], dateMatch[3], anchorMs);
      if (returnMs !== null) {
        const isSuspension = dateMatch[1].toLowerCase().startsWith('suspended');
        if (isSuspension) {
          return targetMs < returnMs - 12 * 3_600_000 ? 0 : 1.0;
        }
        if (targetMs < returnMs - 24 * 3_600_000) return 0.05;
        if (targetMs < returnMs + 6 * 86_400_000) return 0.75;
        return 0.95;
      }
    }
  }

  if (status === 's') {
    if (/3\s*match|red card|violent/i.test(news)) {
      return offset < 3 ? 0 : 1.0;
    }
    return offset === 1 ? 0.9 : 1.0;
  }

  return baseAvailFactor === 0
    ? Number(Math.min(0.65, offset * 0.14).toFixed(2))
    : Number(Math.min(1.0, baseAvailFactor + offset * 0.18).toFixed(2));
}
