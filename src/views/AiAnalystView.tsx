import { useEffect, useRef, useState } from 'react';
import {
  Bot,
  History,
  Loader2,
  Plus,
  RotateCcw,
  Send,
  Trash2,
  User,
} from 'lucide-react';
import type { ChatMessage, ChatSession, DashboardPayload, ManagerProfileResponse } from '../types/fpl';
import { FormattedAiMessage } from '../components/FormattedAiMessage';

const STORAGE_KEY = 'pitchmetric_ai_chat_sessions_v1';
const MAX_SESSIONS = 25;

interface AiAnalystViewProps {
  data: DashboardPayload;
  managerData: ManagerProfileResponse | null;
}

function loadSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, MAX_SESSIONS) : [];
  } catch {
    return [];
  }
}

function saveSessions(sessions: ChatSession[]) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions.slice(0, MAX_SESSIONS)));
  } catch {
    // Ignore storage quota errors safely
  }
}

function shortTimestamp(iso: string): string {
  const d = new Date(iso);
  const now = new Date();
  if (d.toDateString() === now.toDateString()) {
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }
  return d.toLocaleDateString([], { month: 'short', day: 'numeric' });
}

export function AiAnalystView({ data, managerData }: AiAnalystViewProps) {
  const [sessions, setSessions] = useState<ChatSession[]>(() => loadSessions());
  const [activeId, setActiveId] = useState<string | null>(() => loadSessions()[0]?.id ?? null);
  const [showHistory, setShowHistory] = useState(false);
  const [input, setInput] = useState('');
  const [streaming, setStreaming] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [lastFailedPrompt, setLastFailedPrompt] = useState<string | null>(null);

  const scrollEndRef = useRef<HTMLDivElement | null>(null);
  const activeSession = sessions.find((s) => s.id === activeId) ?? null;

  useEffect(() => {
    saveSessions(sessions);
  }, [sessions]);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [activeSession?.messages.length, streaming]);

  const quickPrompts = managerData
    ? [
        `Who should I captain in ${managerData.teamName} for GW${data.nextGW}?`,
        'Which flagged or low-minutes players in my squad should I sell?',
        'Best defensive contribution picks for the next 5 gameweeks?',
        'Should I make a transfer now or roll my free transfer?',
      ]
    : [
        `Who are the top 3 captain picks for GW${data.nextGW}?`,
        'Best defenders with strong 2026/27 defensive contribution upside?',
        'Top budget value enablers under £5.5m for the next 5 GWs?',
        'Compare the most transferred-in players by expected points.',
      ];

  const handleNewChat = () => {
    if (streaming) return;
    setActiveId(null);
    setStreamError(null);
    setLastFailedPrompt(null);
  };

  const handleDeleteSession = (id: string) => {
    const next = sessions.filter((s) => s.id !== id);
    setSessions(next);
    if (activeId === id) setActiveId(next[0]?.id ?? null);
  };

  const handleClearAll = () => {
    setSessions([]);
    setActiveId(null);
  };

  const sendQuestion = async (rawPrompt: string, isRetry = false) => {
    const question = rawPrompt.trim();
    if (!question || streaming) return;

    setStreamError(null);
    setLastFailedPrompt(null);
    if (!isRetry) setInput('');

    const now = new Date().toISOString();
    let sessionId = activeId;
    let historyForApi: Array<{ role: 'user' | 'assistant'; content: string }> = [];

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: 'user',
      content: question,
      timestamp: now,
    };
    const placeholderId = `a-${Date.now() + 1}`;
    const placeholderMsg: ChatMessage = {
      id: placeholderId,
      role: 'assistant',
      content: '',
      timestamp: now,
    };

    if (!sessionId || !sessions.some((s) => s.id === sessionId)) {
      sessionId = `s-${Date.now()}`;
      const newSession: ChatSession = {
        id: sessionId,
        title: question.length > 44 ? `${question.slice(0, 44)}…` : question,
        updatedAt: now,
        messages: [userMsg, placeholderMsg],
      };
      setSessions((prev) => [newSession, ...prev].slice(0, MAX_SESSIONS));
      setActiveId(sessionId);
    } else {
      const existing = sessions.find((s) => s.id === sessionId)!;
      historyForApi = existing.messages
        .filter((m) => m.content.trim().length > 0)
        .map((m) => ({ role: m.role, content: m.content }));
      setSessions((prev) =>
        prev.map((s) =>
          s.id === sessionId
            ? {
                ...s,
                updatedAt: now,
                messages: isRetry ? [...s.messages, placeholderMsg] : [...s.messages, userMsg, placeholderMsg],
              }
            : s,
        ),
      );
    }

    const managerContext = managerData
      ? {
          teamName: managerData.teamName,
          bank: managerData.bank,
          freeTransfers: managerData.freeTransfers,
          pendingTransfers: managerData.pendingTransfersSummary ?? [],
          totalNextGwXPts: managerData.recommendation.totalNextGwXPts,
          starters: managerData.recommendation.startingXI.map((p) => `${p.webName} (${p.nextGwXPts})`),
          flagged: managerData.recommendation.flaggedPlayers.map((p) => `${p.webName} (${p.chanceOfPlaying}%)`),
        }
      : undefined;

    setStreaming(true);
    let receivedAnyToken = false;
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 45_000);

    try {
      const res = await fetch('/api/ai/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          question,
          history: historyForApi,
          window: data.window,
          managerContext,
        }),
      });

      if (!res.ok || !res.body) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.error ?? `Request failed (${res.status})`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith('data:')) continue;
          const jsonStr = trimmed.slice(5).trim();
          if (!jsonStr) continue;
          const evt = JSON.parse(jsonStr) as { delta?: string; done?: boolean; error?: string };
          if (evt.error) throw new Error(evt.error);
          if (evt.delta) {
            receivedAnyToken = true;
            setSessions((prev) =>
              prev.map((s) =>
                s.id === sessionId
                  ? {
                      ...s,
                      updatedAt: new Date().toISOString(),
                      messages: s.messages.map((m) =>
                        m.id === placeholderId ? { ...m, content: m.content + evt.delta } : m,
                      ),
                    }
                  : s,
              ),
            );
          }
        }
      }

      if (!receivedAnyToken) {
        throw new Error('The AI analyst stream ended without a response. Please try again.');
      }
    } catch (err: any) {
      if (!receivedAnyToken) {
        setSessions((prev) =>
          prev.map((s) =>
            s.id === sessionId
              ? { ...s, messages: s.messages.filter((m) => m.id !== placeholderId) }
              : s,
          ),
        );
      }
      const message =
        err?.name === 'AbortError'
          ? 'The AI analyst timed out before replying. Please retry.'
          : err?.message ?? 'Failed to stream response from AI analyst.';
      setStreamError(message);
      setLastFailedPrompt(question);
    } finally {
      window.clearTimeout(timeoutId);
      setStreaming(false);
    }
  };

  return (
    <div className="liquid-glass rounded-3xl overflow-hidden flex h-[calc(100vh-9.5rem)] min-h-[560px]">
      {/* Collapsible Chat History Sidebar */}
      {showHistory && (
        <aside className="w-72 border-r border-slate-200/60 bg-white/55 flex flex-col shrink-0">
          <div className="p-4 border-b border-slate-200/60 flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-slate-800">
              Saved Threads ({sessions.length})
            </span>
            <button
              type="button"
              onClick={handleNewChat}
              className="liquid-btn px-2.5 py-1 rounded-lg bg-[#37003C] text-white text-[11px] font-medium inline-flex items-center gap-1"
            >
              <Plus className="w-3 h-3" />
              <span>New</span>
            </button>
          </div>
          <div className="flex-1 overflow-y-auto p-2 space-y-1">
            {sessions.length === 0 ? (
              <div className="p-4 text-xs text-slate-500 text-center">No saved conversations yet.</div>
            ) : (
              sessions.map((s) => (
                <div
                  key={s.id}
                  className={`group rounded-xl p-2.5 flex items-start justify-between gap-2 transition-colors ${
                    s.id === activeId ? 'bg-[#37003C]/10 text-[#37003C]' : 'hover:bg-slate-100/80 text-slate-700'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => setActiveId(s.id)}
                    className="flex-1 text-left min-w-0"
                  >
                    <div className="text-xs font-medium truncate">{s.title}</div>
                    <div className="text-[10px] font-mono text-slate-500 mt-0.5 tabular-nums">
                      {Math.ceil(s.messages.length / 2)} Qs · {shortTimestamp(s.updatedAt)}
                    </div>
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete conversation ${s.title}`}
                    onClick={() => handleDeleteSession(s.id)}
                    className="opacity-0 group-hover:opacity-100 p-1 rounded-lg hover:bg-rose-100 text-slate-400 hover:text-rose-700 transition-all"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))
            )}
          </div>
          <div className="p-3 border-t border-slate-200/60 flex items-center justify-between text-[11px] text-slate-500">
            <span>Saved locally in browser</span>
            {sessions.length > 1 && (
              <button type="button" onClick={handleClearAll} className="text-rose-700 hover:underline font-medium">
                Clear All
              </button>
            )}
          </div>
        </aside>
      )}

      {/* Main Chat Pane */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Plum Glass Header */}
        <div className="liquid-glass-plum px-5 py-4 text-white flex flex-wrap items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-xl bg-white/12 flex items-center justify-center shrink-0">
              <Bot className="w-5 h-5 text-[#00FF87]" />
            </div>
            <div className="min-w-0">
              <h2 className="text-base font-semibold truncate">PitchMetric AI FPL Analyst</h2>
              <p className="text-[11px] text-white/75 truncate">
                Live GW{data.nextGW} projections
                {managerData ? ` · Squad: ${managerData.teamName}` : ' · No squad linked yet'}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setShowHistory(!showHistory)}
              className={`liquid-btn px-3 py-1.5 rounded-xl text-xs font-medium inline-flex items-center gap-1.5 whitespace-nowrap ${
                showHistory ? 'bg-[#00FF87] text-[#37003C] font-semibold' : 'bg-white/12 text-white hover:bg-white/20'
              }`}
            >
              <History className="w-3.5 h-3.5" />
              <span>History ({sessions.length})</span>
            </button>
            <button
              type="button"
              onClick={handleNewChat}
              className="liquid-btn px-3 py-1.5 rounded-xl bg-white/12 hover:bg-white/20 text-white text-xs font-medium inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>New Chat</span>
            </button>
          </div>
        </div>

        {/* Quick Starter Prompts */}
        <div className="px-5 py-3 border-b border-slate-200/60 bg-white/40 flex flex-wrap gap-2 shrink-0">
          {quickPrompts.map((prompt) => (
            <button
              key={prompt}
              type="button"
              disabled={streaming}
              onClick={() => sendQuestion(prompt)}
              className="liquid-btn px-3 py-1.5 rounded-xl bg-white/80 hover:bg-white border border-slate-200/80 text-[11px] text-slate-700 hover:text-[#37003C] disabled:opacity-50 text-left"
            >
              {prompt}
            </button>
          ))}
        </div>

        {/* Scrolling Message Stream */}
        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {!activeSession || activeSession.messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center max-w-md mx-auto gap-2 py-8">
              <div className="w-12 h-12 rounded-2xl liquid-glass-plum flex items-center justify-center">
                <Bot className="w-6 h-6 text-[#00FF87]" />
              </div>
              <h3 className="text-base font-semibold text-slate-900 mt-1">Ask anything about GW{data.nextGW}</h3>
              <p className="text-xs text-slate-500 leading-relaxed">
                Grounded in the live 2026/27 PitchMetric projections, defensive contribution probabilities, fixture congestion, and your loaded squad if connected.
              </p>
            </div>
          ) : (
            activeSession.messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex items-start gap-2.5 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                {msg.role === 'assistant' && (
                  <div className="w-7 h-7 rounded-lg bg-[#37003C] flex items-center justify-center shrink-0 mt-0.5">
                    <Bot className="w-4 h-4 text-[#00FF87]" />
                  </div>
                )}

                <div
                  className={`max-w-[82%] rounded-2xl px-4 py-3 ${
                    msg.role === 'user'
                      ? 'liquid-glass-plum text-white text-[13.5px] leading-relaxed'
                      : 'liquid-glass-subtle text-slate-800'
                  }`}
                >
                  {msg.role === 'user' ? (
                    msg.content
                  ) : msg.content ? (
                    <FormattedAiMessage content={msg.content} />
                  ) : (
                    <div className="inline-flex items-center gap-2 text-xs text-slate-500">
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-[#37003C]" />
                      <span>Streaming response...</span>
                    </div>
                  )}
                </div>

                {msg.role === 'user' && (
                  <div className="w-7 h-7 rounded-lg bg-slate-200 flex items-center justify-center shrink-0 mt-0.5">
                    <User className="w-4 h-4 text-slate-600" />
                  </div>
                )}
              </div>
            ))
          )}

          {streamError && (
            <div className="rounded-2xl bg-rose-50/90 border border-rose-200 px-4 py-3 flex items-center justify-between gap-3 text-xs text-rose-700">
              <span>{streamError}</span>
              {lastFailedPrompt && (
                <button
                  type="button"
                  onClick={() => sendQuestion(lastFailedPrompt, true)}
                  className="liquid-btn px-3 py-1 rounded-lg bg-rose-700 text-white font-medium inline-flex items-center gap-1 shrink-0"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>Retry</span>
                </button>
              )}
            </div>
          )}

          <div ref={scrollEndRef} />
        </div>

        {/* Composer Footer */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendQuestion(input);
          }}
          className="p-4 border-t border-slate-200/60 bg-white/50 flex items-center gap-2.5 shrink-0"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={`Ask about captains, transfers, or GW${data.nextGW} differentials...`}
            aria-label="Ask the AI FPL Analyst"
            className="flex-1 px-4 py-2.5 rounded-xl bg-white/85 border border-slate-200/80 text-xs sm:text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-[#37003C]/20"
          />
          <button
            type="submit"
            disabled={streaming || !input.trim()}
            className="liquid-btn liquid-glass-plum px-4 py-2.5 rounded-xl text-xs font-semibold text-white inline-flex items-center gap-1.5 disabled:opacity-50 whitespace-nowrap"
          >
            <Send className="w-3.5 h-3.5 text-[#00FF87]" />
            <span>Send</span>
          </button>
        </form>
      </div>
    </div>
  );
}
