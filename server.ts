import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import type { TimeWindow } from './src/types/fpl';
import {
  analyzeCustomSquad,
  getDashboardPayload,
  getLeagueStandings,
  getManagerProfile,
  getPlayerDetail,
  getSnapshotChanges,
} from './server/fplService';
import type { FplChipName } from './server/transferSolver';
import { generateScoutingBrief, streamAnalystReply } from './server/aiService';
import { createRateLimiter, getClientIp, isAdminAuthorized, requireAppToken } from './server/security';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const VALID_WINDOWS = new Set<TimeWindow>(['recent_3', 'recent_5', 'recent_8', 'season_ewma']);

function parseWindow(val: unknown): TimeWindow {
  const s = String(val ?? 'season_ewma') as TimeWindow;
  return VALID_WINDOWS.has(s) ? s : 'season_ewma';
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  const aiRateLimiter = createRateLimiter({ windowMs: 15 * 60_000, maxRequests: 15, keyPrefix: 'ai' });
  const refreshRateLimiter = createRateLimiter({ windowMs: 15 * 60_000, maxRequests: 3, keyPrefix: 'refresh' });

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true });
  });

  app.get('/api/fpl/dashboard', async (req, res) => {
    try {
      const window = parseWindow(req.query.window);
      let retrain = req.query.retrain === 'true';
      if (retrain) {
        if (!isAdminAuthorized(req)) {
          retrain = false; // Silently serve cached data when unauthorized
        } else if (!refreshRateLimiter.check(getClientIp(req)).allowed) {
          retrain = false; // Protect free-tier Odds API credits & CPU from rapid retrain loops
        }
      }
      const payload = await getDashboardPayload(window, retrain);
      res.json(payload);
    } catch (err: any) {
      res.status(502).json({ error: err?.message ?? 'Failed to fetch live FPL dashboard data.' });
    }
  });

  app.get('/api/fpl/player/:id', async (req, res) => {
    try {
      const playerId = Number(req.params.id);
      if (!Number.isSafeInteger(playerId) || playerId <= 0) {
        return res.status(400).json({ error: 'Invalid player ID.' });
      }
      const data = await getPlayerDetail(playerId);
      res.json(data);
    } catch (err: any) {
      res.status(502).json({ error: err?.message ?? 'Failed to fetch player details.' });
    }
  });

  app.post('/api/fpl/manager', async (req, res) => {
    try {
      const { urlOrId, window, forceRefresh } = req.body ?? {};
      if (!urlOrId || typeof urlOrId !== 'string') {
        return res.status(400).json({ error: 'Please provide an FPL Manager ID or entry URL.' });
      }
      const wantsForce = Boolean(forceRefresh) && isAdminAuthorized(req) && refreshRateLimiter.check(getClientIp(req)).allowed;
      const data = await getManagerProfile(urlOrId, parseWindow(window), wantsForce);
      res.json(data);
    } catch (err: any) {
      res.status(400).json({ error: err?.message ?? 'Failed to load FPL manager profile.' });
    }
  });

  app.get('/api/fpl/changes', async (_req, res) => {
    try {
      const diff = await getSnapshotChanges();
      res.json(diff);
    } catch (err: any) {
      res.status(502).json({ error: err?.message ?? 'Failed to check live FPL changes.' });
    }
  });

  app.post('/api/fpl/squad-analyze', async (req, res) => {
    try {
      const { playerIds, bank, window, whatIfSchedule, manualOverrides, freeTransfers, sellingPrices, availableChips } =
        req.body ?? {};
      if (!Array.isArray(playerIds)) {
        return res.status(400).json({ error: 'playerIds must be an array of player IDs.' });
      }
      const cleanWhatIf: Record<string, 'blank' | 'double'> = {};
      if (whatIfSchedule && typeof whatIfSchedule === 'object') {
        for (const [k, v] of Object.entries(whatIfSchedule)) {
          if (/^\d+:\d+$/.test(k) && (v === 'blank' || v === 'double')) {
            cleanWhatIf[k] = v;
          }
        }
      }
      const cleanOverrides: Record<number, { pStart: number; expectedMinutes: number }> = {};
      if (manualOverrides && typeof manualOverrides === 'object') {
        for (const [k, v] of Object.entries(manualOverrides)) {
          const id = Number(k);
          const obj = v as any;
          if (Number.isSafeInteger(id) && id > 0 && obj && Number.isFinite(Number(obj.pStart)) && Number.isFinite(Number(obj.expectedMinutes))) {
            cleanOverrides[id] = { pStart: Number(obj.pStart), expectedMinutes: Number(obj.expectedMinutes) };
          }
        }
      }
      const validChips = new Set<FplChipName>(['wildcard', 'freehit', 'bboost', 'tcaptain']);
      const cleanChips = Array.isArray(availableChips)
        ? availableChips.filter((c): c is FplChipName => validChips.has(c as FplChipName))
        : undefined;

      const data = await analyzeCustomSquad(playerIds, Number(bank ?? 0), parseWindow(window), {
        whatIfSchedule: cleanWhatIf,
        manualOverrides: cleanOverrides,
        freeTransfers: Number.isFinite(Number(freeTransfers)) ? Number(freeTransfers) : undefined,
        sellingPrices: sellingPrices && typeof sellingPrices === 'object' ? sellingPrices : undefined,
        availableChips: cleanChips,
      });
      res.json(data);
    } catch (err: any) {
      res.status(400).json({ error: err?.message ?? 'Failed to analyze custom squad.' });
    }
  });

  app.get('/api/fpl/league/:leagueId', async (req, res) => {
    try {
      const leagueId = Number(req.params.leagueId);
      if (!Number.isSafeInteger(leagueId) || leagueId <= 0) {
        return res.status(400).json({ error: 'Invalid classic league ID.' });
      }
      const data = await getLeagueStandings(leagueId);
      res.json(data);
    } catch (err: any) {
      res.status(502).json({ error: err?.message ?? 'Failed to fetch league standings.' });
    }
  });

  app.post('/api/ai/brief', requireAppToken, aiRateLimiter.middleware, async (req, res) => {
    try {
      const window = parseWindow(req.body?.window);
      const brief = await generateScoutingBrief(window);
      res.json(brief);
    } catch (err: any) {
      res.status(500).json({ error: err?.message ?? 'Failed to generate AI scouting brief.' });
    }
  });

  app.post('/api/ai/chat/stream', requireAppToken, aiRateLimiter.middleware, async (req, res) => {
    const { question, history, window, managerContext } = req.body ?? {};
    if (!question || typeof question !== 'string' || !question.trim()) {
      return res.status(400).json({ error: 'Please enter a question for the analyst.' });
    }

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();
    res.write(': connected\n\n');

    let clientClosed = false;
    const heartbeat = setInterval(() => {
      if (!clientClosed && !res.writableEnded) {
        res.write(': keepalive\n\n');
      }
    }, 10_000);

    res.on('close', () => {
      if (!res.writableEnded) {
        clientClosed = true;
      }
      clearInterval(heartbeat);
    });

    const safeHistory = Array.isArray(history)
      ? history
          .filter((h: any) => (h?.role === 'user' || h?.role === 'assistant') && typeof h?.content === 'string')
          .map((h: any) => ({ role: h.role as 'user' | 'assistant', content: h.content.slice(0, 2000) }))
      : [];

    try {
      for await (const delta of streamAnalystReply({
        question: question.trim().slice(0, 1500),
        history: safeHistory,
        window: parseWindow(window),
        managerContext,
      })) {
        if (clientClosed || res.writableEnded) break;
        res.write(`data: ${JSON.stringify({ delta })}\n\n`);
      }
      if (!clientClosed && !res.writableEnded) {
        res.write(`data: ${JSON.stringify({ done: true })}\n\n`);
        res.end();
      }
    } catch (err: any) {
      if (!clientClosed && !res.writableEnded) {
        res.write(`data: ${JSON.stringify({ error: err?.message ?? 'Streaming error occurred.' })}\n\n`);
        res.end();
      }
    } finally {
      clearInterval(heartbeat);
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false, ws: false, watch: null },
      appType: 'spa',
    });
    app.get('/@vite/client', async (_req, res, next) => {
      try {
        const result = await vite.transformRequest('/@vite/client');
        if (!result?.code) return next();
        const code = result.code.replace(
          /transport\.connect\(createHMRHandler\([^)]*\)\);/g,
          '/* HMR WebSocket disabled */',
        );
        res.type('application/javascript').send(code);
      } catch {
        next();
      }
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT ?? 3000);
  app.listen(port, '0.0.0.0', () => {
    console.log(`PitchMetric FPL server listening on http://localhost:${port}`);
  });
}

startServer().catch((err) => {
  console.error('Fatal server startup error:', err);
  process.exit(1);
});
