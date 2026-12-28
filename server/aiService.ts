import { GoogleGenAI } from '@google/genai';
import type { AiScoutingBrief, DashboardPayload, TimeWindow } from '../src/types/fpl';
import { getDashboardPayload } from './fplService';

export const AI_MODEL = 'gemini-3.5-flash-lite';

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

export function parseScoutingBriefResponse(rawText: string | null | undefined): AiScoutingBrief {
  const cleaned = String(rawText ?? '')
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  if (!cleaned) {
    throw new Error('The AI service returned an empty scouting brief.');
  }
  const parsed = JSON.parse(cleaned) as Partial<AiScoutingBrief>;
  if (
    typeof parsed.headline !== 'string' ||
    typeof parsed.tacticalSummary !== 'string' ||
    !parsed.topCaptainPick?.player ||
    !parsed.differentialPick?.player ||
    !parsed.marketWarning?.title ||
    !Array.isArray(parsed.keyRecommendations)
  ) {
    throw new Error('The AI service returned an incomplete scouting brief.');
  }
  return parsed as AiScoutingBrief;
}

function buildCompactContext(dash: DashboardPayload, managerContext?: any): string {
  const top15 = dash.players.slice(0, 15).map((p) => ({
    name: p.webName,
    team: p.teamShort,
    pos: p.position,
    price: p.price,
    xMins: p.expectedMinutes,
    nextXPts: p.nextGwXPts,
    fiveGwXPts: p.fiveGwXPts,
    val5GW: p.ptsPerMillion5GW,
    defConProb: p.defConProb,
    own: p.ownershipPct,
    nextFx: p.nextFixtures.slice(0, 2).map((f) => `${f.opponentShort}(${f.isHome ? 'H' : 'A'})[FDR${f.fdr}]`).join(', '),
    status: p.status === 'a' ? 'Fit' : `${p.chanceOfPlaying}% (${p.news})`,
  }));

  const topValue = [...dash.players]
    .filter((p) => p.status === 'a' && p.expectedMinutes >= 55)
    .sort((a, b) => b.ptsPerMillion5GW - a.ptsPerMillion5GW)
    .slice(0, 8)
    .map((p) => `${p.webName} (${p.teamShort} ${p.position} £${p.price}m): ${p.fiveGwXPts} 5GW xPts (${p.ptsPerMillion5GW}/£m)`);

  const hotIn = dash.mostTransferredIn.slice(0, 4).map((p) => `${p.webName} (+${p.transfersInEvent.toLocaleString()})`);
  const hotOut = dash.mostTransferredOut.slice(0, 4).map((p) => `${p.webName} (-${p.transfersOutEvent.toLocaleString()})`);

  let squadNote = 'No user squad loaded.';
  if (managerContext && managerContext.teamName) {
    const budgetPart =
      typeof managerContext.bank === 'number'
        ? ` Bank £${managerContext.bank.toFixed(1)}m, ${managerContext.freeTransfers ?? 1} FT.`
        : '';
    const pendingPart =
      Array.isArray(managerContext.pendingTransfers) && managerContext.pendingTransfers.length > 0
        ? ` Pending GW${dash.nextGW} transfers already logged: ${managerContext.pendingTransfers.join('; ')}.`
        : '';
    squadNote = `Loaded manager squad "${managerContext.teamName}" (GW${dash.nextGW} xPts ${managerContext.totalNextGwXPts ?? 'n/a'}).${budgetPart}${pendingPart} Starters: ${(managerContext.starters ?? []).join(', ')}. Flagged: ${(managerContext.flagged ?? []).join(', ') || 'None'}.`;
  }

  return [
    `Season ${dash.seasonLabel}, Rules ${dash.scoringConfigVersion} (DEF 10+ CBIT=+2, MID/FWD 12+ CBIRT=+2).`,
    `Completed GW: ${dash.currentCompletedGW}. Next GW: ${dash.nextGW}. Live in progress: ${dash.isLiveGWInProgress}.`,
    `Model: Walk-forward Pure Physics + Logistic Minutes + Dixon-Coles (${dash.window}), RMSE ${dash.model.rmse} (baseline ${dash.model.baselineRmse}), MedAE ${dash.model.medAE}, Within ±2 pts ${dash.model.within2Pct}%, Spearman ${dash.model.spearman}.`,
    `Top 15 Projections: ${JSON.stringify(top15)}`,
    `Best 5-GW Value Picks: ${topValue.join('; ')}`,
    `Most Transferred In: ${hotIn.join(', ')}`,
    `Most Transferred Out: ${hotOut.join(', ')}`,
    squadNote,
  ].join('\n');
}

export async function generateScoutingBrief(window: TimeWindow): Promise<AiScoutingBrief> {
  if (!process.env.GEMINI_API_KEY) {
    throw new Error('GEMINI_API_KEY is not configured in server secrets.');
  }

  const dash = await getDashboardPayload(window, false);
  const context = buildCompactContext(dash);

  const interaction = await ai.interactions.create({
    model: AI_MODEL,
    system_instruction:
      'You are an honest, quantitative Fantasy Premier League analyst. Ground every player name, price, fixture, defensive contribution upside, and expected points figure strictly in the provided PitchMetric data. Never invent stats or use markdown/LaTeX inside JSON string fields.',
    input: `Create a concise GW${dash.nextGW} FPL Scouting Brief from this live dataset:\n\n${context}`,
    store: false,
    response_format: {
      type: 'text',
      mime_type: 'application/json',
      schema: {
        type: 'object',
        properties: {
          headline: { type: 'string', description: 'Short punchy gameweek headline under 12 words.' },
          tacticalSummary: { type: 'string', description: '2-3 crisp sentences summarizing the key GW edges.' },
          topCaptainPick: {
            type: 'object',
            properties: {
              player: { type: 'string' },
              reason: { type: 'string' },
            },
            required: ['player', 'reason'],
          },
          differentialPick: {
            type: 'object',
            properties: {
              player: { type: 'string' },
              reason: { type: 'string' },
            },
            required: ['player', 'reason'],
          },
          marketWarning: {
            type: 'object',
            properties: {
              title: { type: 'string' },
              detail: { type: 'string' },
            },
            required: ['title', 'detail'],
          },
          keyRecommendations: {
            type: 'array',
            items: { type: 'string' },
            description: 'Exactly 4 actionable bullet items for the upcoming deadline.',
          },
        },
        required: [
          'headline',
          'tacticalSummary',
          'topCaptainPick',
          'differentialPick',
          'marketWarning',
          'keyRecommendations',
        ],
      },
    },
  });

  const fallbackText = Array.isArray((interaction as any).outputs)
    ? (interaction as any).outputs
        .filter((o: any) => o?.type === 'text' && typeof o?.text === 'string')
        .map((o: any) => o.text)
        .join('')
    : '';
  const text = interaction.output_text?.trim() || fallbackText.trim();
  return parseScoutingBriefResponse(text);
}

export async function* streamAnalystReply(params: {
  question: string;
  history: Array<{ role: 'user' | 'assistant'; content: string }>;
  window: TimeWindow;
  managerContext?: any;
}): AsyncGenerator<string, void, unknown> {
  if (!process.env.GEMINI_API_KEY) {
    throw new Error('GEMINI_API_KEY is not configured in server secrets.');
  }

  const dash = await getDashboardPayload(params.window, false);
  const context = buildCompactContext(dash, params.managerContext);

  const transcript = params.history
    .slice(-8)
    .map((m) => `${m.role === 'user' ? 'User' : 'Analyst'}: ${m.content}`)
    .join('\n\n');

  const prompt = [
    `LIVE PITCHMETRIC DATA CONTEXT:\n${context}`,
    transcript ? `CONVERSATION HISTORY:\n${transcript}` : '',
    `USER QUESTION:\n${params.question}`,
  ]
    .filter(Boolean)
    .join('\n\n');

  const stream = await ai.interactions.create({
    model: AI_MODEL,
    system_instruction:
      'You are the PitchMetric FPL AI Analyst. Give crisp, evidence-backed Fantasy Premier League advice using ONLY the provided live 2026/27 dataset. Never output raw JSON field names (like nextGwXPts or xGPer90) or LaTeX math ($...$). Format cleanly with short headings, bold player names, and concise bullet lists. Always mention defensive contribution upside when relevant for defenders/midfielders and be honest about minutes/injury uncertainty.',
    input: prompt,
    stream: true,
    store: false,
  });

  let emittedAny = false;
  for await (const event of stream) {
    if (event.event_type === 'step.delta' && event.delta.type === 'text' && event.delta.text) {
      emittedAny = true;
      yield event.delta.text;
    }
  }

  if (!emittedAny) {
    throw new Error('The AI analyst returned an empty response. Please try again.');
  }
}
