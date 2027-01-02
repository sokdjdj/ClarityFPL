import crypto from 'node:crypto';
import type { NextFunction, Request, Response } from 'express';

/**
 * Extracts best-effort client IP for rate limiting, respecting the first hop of
 * x-forwarded-for when deployed behind a reverse proxy (Cloud Run / AI Studio).
 */
export function getClientIp(req: Pick<Request, 'headers' | 'socket'>): string {
  const fwd = req.headers['x-forwarded-for'];
  if (typeof fwd === 'string' && fwd.trim().length > 0) {
    return fwd.split(',')[0].trim();
  }
  if (Array.isArray(fwd) && fwd[0]) {
    return String(fwd[0]).split(',')[0].trim();
  }
  return req.socket?.remoteAddress ?? 'unknown';
}

/**
 * Constant-time token comparison preventing timing leaks.
 */
export function verifyAccessToken(provided: string | undefined, expected: string | undefined): boolean {
  const exp = expected?.trim();
  if (!exp) return true;
  const prov = provided?.trim();
  if (!prov) return false;
  const a = Buffer.from(prov, 'utf8');
  const b = Buffer.from(exp, 'utf8');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function extractBearerOrHeader(req: Pick<Request, 'headers'>, headerName: string): string | undefined {
  const direct = req.headers[headerName.toLowerCase()];
  if (typeof direct === 'string' && direct.trim()) return direct.trim();
  const auth = req.headers.authorization;
  if (typeof auth === 'string' && auth.toLowerCase().startsWith('bearer ')) {
    return auth.slice(7).trim();
  }
  return undefined;
}

export interface RateLimiterOptions {
  windowMs: number;
  maxRequests: number;
  keyPrefix: string;
}

export interface RateLimiter {
  check: (key: string, nowMs?: number) => { allowed: boolean; retryAfterSec: number; remaining: number };
  middleware: (req: Request, res: Response, next: NextFunction) => void;
}

/**
 * Zero-dependency sliding-window per-IP rate limiter with bounded memory pruning.
 */
export function createRateLimiter(options: RateLimiterOptions): RateLimiter {
  const { windowMs, maxRequests, keyPrefix } = options;
  const buckets = new Map<string, number[]>();

  const pruneStale = (nowMs: number) => {
    if (buckets.size <= 5_000) return;
    const cutoff = nowMs - windowMs;
    for (const [k, stamps] of buckets.entries()) {
      const kept = stamps.filter((t) => t > cutoff);
      if (kept.length === 0) buckets.delete(k);
      else buckets.set(k, kept);
    }
  };

  const check = (rawKey: string, nowMs = Date.now()) => {
    pruneStale(nowMs);
    const key = `${keyPrefix}:${rawKey}`;
    const cutoff = nowMs - windowMs;
    const stamps = (buckets.get(key) ?? []).filter((t) => t > cutoff);
    if (stamps.length >= maxRequests) {
      const oldest = stamps[0] ?? nowMs;
      const retryAfterSec = Math.max(1, Math.ceil((oldest + windowMs - nowMs) / 1000));
      buckets.set(key, stamps);
      return { allowed: false, retryAfterSec, remaining: 0 };
    }
    stamps.push(nowMs);
    buckets.set(key, stamps);
    return { allowed: true, retryAfterSec: 0, remaining: Math.max(0, maxRequests - stamps.length) };
  };

  const middleware = (req: Request, res: Response, next: NextFunction) => {
    const result = check(getClientIp(req));
    if (!result.allowed) {
      res.setHeader('Retry-After', String(result.retryAfterSec));
      res.status(429).json({
        error: `Too many requests. Please wait ${result.retryAfterSec}s before trying again.`,
      });
      return;
    }
    next();
  };

  return { check, middleware };
}

/**
 * Optional access token gate for AI endpoints.
 * When APP_ACCESS_TOKEN is unset, endpoints remain open for local dev / private previews.
 */
export function requireAppToken(req: Request, res: Response, next: NextFunction): void {
  const expected = process.env.APP_ACCESS_TOKEN?.trim();
  if (!expected) {
    next();
    return;
  }
  const provided = extractBearerOrHeader(req, 'x-app-token');
  if (!verifyAccessToken(provided, expected)) {
    res.status(401).json({ error: 'Unauthorized: valid APP_ACCESS_TOKEN required for AI endpoints.' });
    return;
  }
  next();
}

/**
 * Checks optional ADMIN_API_TOKEN for expensive refresh / retrain actions.
 * When unset, callers may still trigger rate-limited refreshes.
 */
export function isAdminAuthorized(req: Pick<Request, 'headers'>): boolean {
  const expected = process.env.ADMIN_API_TOKEN?.trim();
  if (!expected) return true;
  const provided = extractBearerOrHeader(req, 'x-admin-token');
  return verifyAccessToken(provided, expected);
}
