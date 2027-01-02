import test from 'node:test';
import assert from 'node:assert/strict';
import { createRateLimiter, getClientIp, isAdminAuthorized, verifyAccessToken } from './security';

test('v6.2 security: verifyAccessToken performs exact constant-time match and allows open dev mode', () => {
  assert.equal(verifyAccessToken(undefined, undefined), true);
  assert.equal(verifyAccessToken('', ''), true);
  assert.equal(verifyAccessToken('secret-123', 'secret-123'), true);
  assert.equal(verifyAccessToken('secret-124', 'secret-123'), false);
  assert.equal(verifyAccessToken('short', 'secret-123'), false);
  assert.equal(verifyAccessToken(undefined, 'secret-123'), false);
});

test('v6.2 security: sliding-window rate limiter blocks excess requests and resets after window', () => {
  const limiter = createRateLimiter({ windowMs: 60_000, maxRequests: 2, keyPrefix: 'test' });
  const t0 = 1_700_000_000_000;
  assert.equal(limiter.check('1.2.3.4', t0).allowed, true);
  assert.equal(limiter.check('1.2.3.4', t0 + 1000).allowed, true);
  const blocked = limiter.check('1.2.3.4', t0 + 2000);
  assert.equal(blocked.allowed, false);
  assert.ok(blocked.retryAfterSec >= 57 && blocked.retryAfterSec <= 60);
  // Independent IP bucket is unaffected
  assert.equal(limiter.check('5.6.7.8', t0 + 2000).allowed, true);
  // After window expires, requests are allowed again
  assert.equal(limiter.check('1.2.3.4', t0 + 61_000).allowed, true);
});

test('v6.2 security: getClientIp respects first forwarded hop and isAdminAuthorized checks ADMIN_API_TOKEN', () => {
  assert.equal(
    getClientIp({ headers: { 'x-forwarded-for': '203.0.113.9, 10.0.0.1' }, socket: { remoteAddress: '127.0.0.1' } } as any),
    '203.0.113.9',
  );
  const prev = process.env.ADMIN_API_TOKEN;
  try {
    delete process.env.ADMIN_API_TOKEN;
    assert.equal(isAdminAuthorized({ headers: {} }), true);
    process.env.ADMIN_API_TOKEN = 'adm-tok-99';
    assert.equal(isAdminAuthorized({ headers: {} }), false);
    assert.equal(isAdminAuthorized({ headers: { 'x-admin-token': 'wrong' } }), false);
    assert.equal(isAdminAuthorized({ headers: { 'x-admin-token': 'adm-tok-99' } }), true);
    assert.equal(isAdminAuthorized({ headers: { authorization: 'Bearer adm-tok-99' } }), true);
  } finally {
    if (prev === undefined) delete process.env.ADMIN_API_TOKEN;
    else process.env.ADMIN_API_TOKEN = prev;
  }
});
