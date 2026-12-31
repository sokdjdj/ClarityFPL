import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import {
  BrainCircuit,
  LayoutDashboard,
  Loader2,
  Menu,
  MessageSquareText,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Users,
  X,
  AlertTriangle,
} from 'lucide-react';
import type {
  CaptainRecommendationBundle,
  DashboardPayload,
  ManagerProfileResponse,
  ManualPlayerOverride,
  PendingTransfer,
  PlayerPrediction,
  SquadRecommendation,
  TimeWindow,
  WhatIfScheduleMap,
} from './types/fpl';
import { OverviewView } from './views/OverviewView';
import { PlayersTeamsView } from './views/PlayersTeamsView';
import { PredictionEngineView } from './views/PredictionEngineView';
import { MySquadLeagueView } from './views/MySquadLeagueView';
import { AiAnalystView } from './views/AiAnalystView';
import { PlayerDetailDrawer } from './components/PlayerDetailDrawer';
import {
  applyManualOverridesToPlayers,
  clearManualOverrides,
  clearWhatIfSchedule,
  loadManualOverrides,
  loadWhatIfSchedule,
  recomputeAnalyticalCaptainsClient,
  saveManualOverrides,
  saveWhatIfSchedule,
} from './utils/userOverrides';
import {
  applyPendingTransfersToManager,
  buildInstantPendingLineup,
  loadAllPendingTransfers,
  pruneSettledPendingTransfers,
  saveAllPendingTransfers,
} from './utils/pendingTransfers';

type TabId = 'overview' | 'players' | 'projections' | 'squad' | 'chat';

const NAV_ITEMS: Array<{ id: TabId; label: string; icon: typeof LayoutDashboard }> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'players', label: 'Players & Teams', icon: Users },
  { id: 'projections', label: 'Model & Audit', icon: BrainCircuit },
  { id: 'squad', label: 'My Squad & League', icon: ShieldCheck },
  { id: 'chat', label: 'AI FPL Analyst', icon: MessageSquareText },
];

export const DEFAULT_MANAGER_ID = '5950308';
const MANAGER_STORAGE_KEY = 'pitchmetric_manager_id_v1';

function getInitialManagerId(): string {
  try {
    const saved = window.localStorage.getItem(MANAGER_STORAGE_KEY);
    if (saved && saved.trim()) return saved.trim();
  } catch {
    // ignore storage errors
  }
  return DEFAULT_MANAGER_ID;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [selectedTimeWindow, setSelectedTimeWindow] = useState<TimeWindow>('recent_5');
  const [data, setData] = useState<DashboardPayload | null>(null);
  const [selectedPlayer, setSelectedPlayer] = useState<PlayerPrediction | null>(null);
  const [managerData, setManagerData] = useState<ManagerProfileResponse | null>(null);
  const [activeManagerId, setActiveManagerId] = useState<string>(() => getInitialManagerId());
  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [bgWarning, setBgWarning] = useState<string | null>(null);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const didInitialSyncRef = useRef(false);

  // Strictly isolated localStorage overrides, what-if schedule & pending pre-deadline transfers
  const [manualOverrides, setManualOverrides] = useState<Record<number, ManualPlayerOverride>>(() =>
    loadManualOverrides(),
  );
  const [whatIfSchedule, setWhatIfSchedule] = useState<WhatIfScheduleMap>(() => loadWhatIfSchedule());
  const [pendingTransfers, setPendingTransfers] = useState<PendingTransfer[]>(() =>
    loadAllPendingTransfers(),
  );
  const [pendingAnalysis, setPendingAnalysis] = useState<{
    key: string;
    recommendation: SquadRecommendation;
    captainsSquad: CaptainRecommendationBundle;
  } | null>(null);

  const handleSetManualOverride = useCallback((playerId: number, ov: ManualPlayerOverride) => {
    setManualOverrides((prev) => {
      const next = { ...prev, [playerId]: ov };
      saveManualOverrides(next);
      return next;
    });
  }, []);

  const handleResetSingleOverride = useCallback((playerId: number) => {
    setManualOverrides((prev) => {
      if (!(playerId in prev)) return prev;
      const next = { ...prev };
      delete next[playerId];
      saveManualOverrides(next);
      return next;
    });
  }, []);

  const handleResetAllOverrides = useCallback(() => {
    clearManualOverrides();
    setManualOverrides({});
  }, []);

  const handleUpdateWhatIf = useCallback((teamId: number, gw: number, mode: 'blank' | 'double' | null) => {
    const key = `${teamId}:${gw}`;
    setWhatIfSchedule((prev) => {
      const next = { ...prev };
      if (!mode) delete next[key];
      else next[key] = mode;
      saveWhatIfSchedule(next);
      return next;
    });
  }, []);

  const handleResetWhatIf = useCallback(() => {
    clearWhatIfSchedule();
    setWhatIfSchedule({});
  }, []);

  const handleAddPendingTransfer = useCallback((tr: PendingTransfer) => {
    setPendingTransfers((prev) => {
      const next = [...prev, tr];
      saveAllPendingTransfers(next);
      return next;
    });
  }, []);

  const handleRemovePendingTransfer = useCallback((id: string) => {
    setPendingTransfers((prev) => {
      const next = prev.filter((t) => t.id !== id);
      saveAllPendingTransfers(next);
      return next;
    });
  }, []);

  const handleClearPendingTransfersForEntry = useCallback((entryId: number) => {
    setPendingTransfers((prev) => {
      const next = prev.filter((t) => t.entryId !== entryId);
      saveAllPendingTransfers(next);
      return next;
    });
  }, []);

  const handleSetManagerData = useCallback((m: ManagerProfileResponse | null) => {
    setManagerData(m);
    if (m?.entryId) {
      const idStr = String(m.entryId);
      setActiveManagerId(idStr);
      try {
        window.localStorage.setItem(MANAGER_STORAGE_KEY, idStr);
      } catch {
        // ignore storage errors
      }
      // Automatically clear pending transfers once FPL locks their target gameweek deadline
      setPendingTransfers((prev) => {
        const { kept, prunedCount } = pruneSettledPendingTransfers(prev, m);
        if (prunedCount > 0) {
          saveAllPendingTransfers(kept);
          return kept;
        }
        return prev;
      });
    }
  }, []);

  const fetchManagerProfile = useCallback(
    async (urlOrId: string, win: TimeWindow, forceRefresh = false) => {
      try {
        const res = await fetch('/api/fpl/manager', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          cache: 'no-store',
          body: JSON.stringify({ urlOrId, window: win, forceRefresh }),
        });
        if (!res.ok) return;
        const body = (await res.json()) as ManagerProfileResponse;
        handleSetManagerData(body);
      } catch {
        // Non-fatal on background preload; user can retry in My Squad tab
      }
    },
    [handleSetManagerData],
  );

  const fetchDashboard = useCallback(
    async (win: TimeWindow, opts?: { retrain?: boolean; silent?: boolean }) => {
      const retrain = opts?.retrain ?? false;
      const silent = opts?.silent ?? false;

      if (silent) setBgWarning(null);
      else if (data) setSyncing(true);
      else setLoading(true);

      try {
        const res = await fetch(`/api/fpl/dashboard?window=${win}&retrain=${retrain ? 'true' : 'false'}`, {
          cache: 'no-store',
        });
        const body = await res.json();
        if (!res.ok) throw new Error(body.error ?? `Failed to load dashboard (${res.status})`);
        setData(body as DashboardPayload);
        setError(null);
        setBgWarning(null);
        if (retrain && activeManagerId) {
          // Re-sync live manager picks & transfers against the freshly retrained dashboard
          fetchManagerProfile(activeManagerId, win, false);
        }
      } catch (err: any) {
        const msg = err?.message ?? 'Could not connect to PitchMetric API.';
        if (silent || data) {
          setBgWarning(`Background refresh failed: ${msg}`);
        } else {
          setError(msg);
        }
      } finally {
        setLoading(false);
        setSyncing(false);
      }
    },
    [data, activeManagerId, fetchManagerProfile],
  );

  useEffect(() => {
    const isInitialOpen = !didInitialSyncRef.current;
    didInitialSyncRef.current = true;
    // Always sync & retrain fresh live FPL data on app open; reuse fresh bundle when switching windows
    fetchDashboard(selectedTimeWindow, { retrain: isInitialOpen });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedTimeWindow]);

  // Refresh manager squad when time window changes after initial sync
  useEffect(() => {
    if (!activeManagerId || !data) return;
    fetchManagerProfile(activeManagerId, selectedTimeWindow, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedTimeWindow]);

  // Adaptive silent live polling: every 30s during a live gameweek, 90s otherwise
  useEffect(() => {
    const intervalMs = data?.isLiveGWInProgress ? 30_000 : 90_000;
    const id = window.setInterval(() => {
      fetchDashboard(selectedTimeWindow, { silent: true });
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [selectedTimeWindow, data?.isLiveGWInProgress, fetchDashboard]);

  // Pure derived dashboard view with isolated manual overrides applied (never mutates server data)
  const overrideCount = Object.keys(manualOverrides).length;
  const effectiveData = useMemo<DashboardPayload | null>(() => {
    if (!data) return null;
    if (overrideCount === 0) return data;
    const adjustedPlayers = applyManualOverridesToPlayers(data.players, manualOverrides).sort(
      (a, b) => b.nextGwXPts - a.nextGwXPts,
    );
    return {
      ...data,
      players: adjustedPlayers,
    };
  }, [data, manualOverrides, overrideCount]);

  const appliedPendingState = useMemo(() => {
    if (!managerData || !effectiveData) return null;
    return applyPendingTransfersToManager(managerData, pendingTransfers, effectiveData.players);
  }, [managerData, pendingTransfers, effectiveData]);

  const pendingStateKey = useMemo(() => {
    if (!managerData || !appliedPendingState || appliedPendingState.appliedTransfers.length === 0) return '';
    return `${managerData.entryId}|${selectedTimeWindow}|${appliedPendingState.playerIds.join(',')}|${appliedPendingState.bank}|${appliedPendingState.freeTransfers}`;
  }, [managerData, appliedPendingState, selectedTimeWindow]);

  const appliedPendingRef = useRef(appliedPendingState);
  appliedPendingRef.current = appliedPendingState;

  // Re-run server squad optimizer strictly when pendingStateKey or window changes
  // (using ref for appliedPendingState so background dashboard polls never cancel an in-flight request).
  useEffect(() => {
    const snap = appliedPendingRef.current;
    if (!pendingStateKey || !snap) {
      setPendingAnalysis(null);
      return;
    }
    let cancelled = false;
    fetch('/api/fpl/squad-analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      cache: 'no-store',
      body: JSON.stringify({
        playerIds: snap.playerIds,
        bank: snap.bank,
        window: selectedTimeWindow,
        freeTransfers: snap.freeTransfers,
        sellingPrices: snap.sellingPrices,
        availableChips: managerData?.availableChips,
      }),
    })
      .then((res) => (res.ok ? res.json() : null))
      .then((body) => {
        if (!cancelled && body?.recommendations && body?.captainsSquad) {
          setPendingAnalysis({
            key: pendingStateKey,
            recommendation: body.recommendations as SquadRecommendation,
            captainsSquad: body.captainsSquad as CaptainRecommendationBundle,
          });
        }
      })
      .catch(() => {
        // non-fatal; instant client-side lineup stays visible
      });
    return () => {
      cancelled = true;
    };
  }, [pendingStateKey, selectedTimeWindow]);

  const effectiveManagerData = useMemo<ManagerProfileResponse | null>(() => {
    if (!managerData || !effectiveData) return managerData;
    const byId = new Map(effectiveData.players.map((p) => [p.id, p]));
    let withPending = managerData;
    if (appliedPendingState && appliedPendingState.appliedTransfers.length > 0) {
      const hasServerMatch = pendingAnalysis && pendingAnalysis.key === pendingStateKey;
      const pendingSquadPlayers = appliedPendingState.picks
        .map((pk) => byId.get(pk.element))
        .filter((p): p is PlayerPrediction => Boolean(p));
      withPending = {
        ...managerData,
        picks: appliedPendingState.picks,
        bank: appliedPendingState.bank,
        freeTransfers: appliedPendingState.freeTransfers,
        pendingTransfersSummary: appliedPendingState.summaryLabels,
        recommendation: hasServerMatch
          ? pendingAnalysis.recommendation
          : buildInstantPendingLineup(
              managerData.recommendation,
              pendingSquadPlayers,
              appliedPendingState.bank,
              appliedPendingState.freeTransfers,
            ),
        captainsSquad: hasServerMatch
          ? pendingAnalysis.captainsSquad
          : pendingSquadPlayers.length > 0
            ? recomputeAnalyticalCaptainsClient(pendingSquadPlayers, managerData.captainsSquad)
            : managerData.captainsSquad,
      };
    }

    if (overrideCount === 0) return withPending;
    const squadPlayers = withPending.picks
      .map((pk) => byId.get(pk.element))
      .filter((p): p is PlayerPrediction => Boolean(p));
    if (squadPlayers.length === 0) return withPending;
    return {
      ...withPending,
      captainsSquad: recomputeAnalyticalCaptainsClient(squadPlayers, withPending.captainsSquad),
    };
  }, [managerData, effectiveData, appliedPendingState, pendingAnalysis, pendingStateKey, overrideCount]);

  const effectiveSelectedPlayer = useMemo<PlayerPrediction | null>(() => {
    if (!selectedPlayer) return null;
    if (!effectiveData) return selectedPlayer;
    return effectiveData.players.find((p) => p.id === selectedPlayer.id) ?? selectedPlayer;
  }, [selectedPlayer, effectiveData]);

  const activeNav = NAV_ITEMS.find((n) => n.id === activeTab) ?? NAV_ITEMS[0];

  const handleNavigate = (tab: string) => {
    setActiveTab(tab as TabId);
    setMobileNavOpen(false);
  };

  const renderSidebarContent = () => (
    <div className="flex flex-col h-full p-4 justify-between gap-6">
      <div className="space-y-6">
        <div className="flex items-center justify-between px-2 pt-1">
          <button
            type="button"
            onClick={() => handleNavigate('overview')}
            className="text-left focus:outline-none whitespace-nowrap"
          >
            <span className="text-lg font-semibold tracking-tight text-[#37003C]">PitchMetric FPL</span>
          </button>
          <button
            type="button"
            onClick={() => setMobileNavOpen(false)}
            aria-label="Close navigation menu"
            className="lg:hidden p-1.5 rounded-xl text-slate-500 hover:bg-slate-100"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <nav className="space-y-1" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNavigate(item.id)}
                className={`relative w-full flex items-center gap-3 px-3.5 py-2.5 rounded-2xl text-xs font-medium transition-colors whitespace-nowrap ${
                  isActive ? 'text-white' : 'text-slate-600 hover:text-[#37003C] hover:bg-white/60'
                }`}
              >
                {isActive && (
                  <motion.span
                    layoutId="active-nav-glass"
                    transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                    className="absolute inset-0 liquid-glass-plum rounded-2xl"
                    aria-hidden="true"
                  />
                )}
                <Icon className={`relative z-10 w-4 h-4 shrink-0 ${isActive ? 'text-[#00FF87]' : 'text-slate-500'}`} />
                <span className="relative z-10">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {effectiveData && (
        <div className="liquid-glass-subtle rounded-2xl p-3.5 space-y-1.5 text-[11px] font-mono tabular-nums">
          <div className="flex items-center justify-between text-slate-700 font-semibold font-sans text-xs">
            <span>Season {effectiveData.seasonLabel}</span>
            <span className="text-[#37003C] font-mono">GW{effectiveData.nextGW}</span>
          </div>
          <div className="text-slate-500">Completed: GW{effectiveData.currentCompletedGW} / 38</div>
          <div className="text-slate-500">
            Synced {new Date(effectiveData.lastSyncedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
          </div>
        </div>
      )}
    </div>
  );

  return (
    <MotionConfig reducedMotion="user">
      <div className="liquid-canvas min-h-screen flex text-slate-900">
        {/* Desktop Floating Sidebar */}
        <aside className="hidden lg:block w-62 shrink-0 lg:sticky lg:top-4 lg:h-[calc(100vh-2rem)] lg:ml-4 lg:my-4 rounded-3xl liquid-glass">
          {renderSidebarContent()}
        </aside>

        {/* Mobile Slide-Over Drawer */}
        <AnimatePresence>
          {mobileNavOpen && (
            <div className="fixed inset-0 z-50 lg:hidden flex">
              <motion.button
                type="button"
                aria-label="Close navigation backdrop"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                onClick={() => setMobileNavOpen(false)}
                className="fixed inset-0 bg-slate-900/25 backdrop-blur-xs"
              />
              <motion.aside
                initial={{ x: '-100%' }}
                animate={{ x: 0 }}
                exit={{ x: '-100%' }}
                transition={{ type: 'spring', stiffness: 360, damping: 36 }}
                className="relative z-10 w-68 max-w-[82vw] h-full liquid-glass bg-white/90"
              >
                {renderSidebarContent()}
              </motion.aside>
            </div>
          )}
        </AnimatePresence>

        {/* Main Column */}
        <div className="flex-1 flex flex-col min-w-0">
          {/* Sticky Floating Top Header */}
          <div className="sticky top-3 z-30 px-4 lg:px-6 pt-3">
            <header className="max-w-[1400px] mx-auto liquid-glass rounded-2xl px-4 py-3 flex items-center justify-between gap-4">
              <div className="flex items-center gap-3 min-w-0">
                <button
                  type="button"
                  onClick={() => setMobileNavOpen(true)}
                  aria-label="Open navigation menu"
                  className="lg:hidden p-1.5 rounded-xl hover:bg-slate-100 text-slate-700"
                >
                  <Menu className="w-5 h-5" />
                </button>
                <div className="text-xs sm:text-sm truncate">
                  <span className="text-slate-500">Premier League</span>
                  <span className="text-slate-300 mx-2">/</span>
                  <span className="font-semibold text-slate-900">{activeNav.label}</span>
                </div>
              </div>

              <div className="flex items-center gap-3 shrink-0">
                {effectiveData && (
                  <span className="hidden md:inline text-xs font-mono text-slate-500 tabular-nums whitespace-nowrap">
                    {effectiveData.isLiveGWInProgress
                      ? `GW${effectiveData.liveGWNumber} Live · ${effectiveData.liveFixturesFinished}/${effectiveData.liveFixturesTotal}${effectiveData.liveFixturesInPlay > 0 ? ` · ${effectiveData.liveFixturesInPlay} in play` : ''}`
                      : `GW${effectiveData.nextGW} Ready · ${effectiveData.players.length} Players`}
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => fetchDashboard(selectedTimeWindow, { retrain: true })}
                  disabled={syncing || loading}
                  className="liquid-btn liquid-glass-plum inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold text-white disabled:opacity-60 whitespace-nowrap"
                >
                  {syncing ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-[#00FF87]" />
                  ) : (
                    <RefreshCw className="w-3.5 h-3.5 text-[#00FF87]" />
                  )}
                  <span>Sync Live GW</span>
                </button>
              </div>
            </header>
          </div>

          {/* Main Viewport */}
          <main className="flex-1 max-w-[1400px] w-full mx-auto px-4 py-6 lg:px-6 space-y-5">
            {overrideCount > 0 && (
              <div className="rounded-2xl bg-[#37003C]/[0.05] border border-[#37003C]/20 px-4 py-2.5 text-xs text-slate-800 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <SlidersHorizontal className="w-3.5 h-3.5 text-[#37003C] shrink-0" />
                  <span>
                    <span className="font-semibold text-[#37003C] font-mono tabular-nums">
                      {overrideCount}
                    </span>{' '}
                    local minutes {overrideCount === 1 ? 'override' : 'overrides'} active in browser (isolated from model training &amp; accuracy).
                  </span>
                </div>
                <button
                  type="button"
                  onClick={handleResetAllOverrides}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white border border-slate-200 text-xs font-medium text-slate-700 hover:text-[#37003C]"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>Reset Overrides</span>
                </button>
              </div>
            )}

            {bgWarning && (
              <div className="rounded-2xl bg-rose-50/90 border border-rose-200 px-4 py-3 text-xs text-rose-700 flex items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                  <span>{bgWarning}</span>
                </div>
                <button type="button" onClick={() => setBgWarning(null)} aria-label="Dismiss warning">
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {loading && !effectiveData ? (
              <div className="space-y-6 animate-pulse">
                <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
                  {[0, 1, 2, 3].map((i) => (
                    <div key={i} className="liquid-glass rounded-3xl h-28" />
                  ))}
                </div>
                <div className="liquid-glass rounded-3xl h-32" />
                <div className="liquid-glass rounded-3xl h-96" />
              </div>
            ) : error && !effectiveData ? (
              <div className="max-w-lg mx-auto my-16 liquid-glass rounded-3xl p-8 text-center space-y-4">
                <div className="w-12 h-12 rounded-2xl bg-rose-50 text-rose-700 flex items-center justify-center mx-auto">
                  <AlertTriangle className="w-6 h-6" />
                </div>
                <h2 className="text-lg font-semibold text-slate-900">Unable to load live Premier League data</h2>
                <p className="text-xs text-slate-600 leading-relaxed">{error}</p>
                <button
                  type="button"
                  onClick={() => fetchDashboard(selectedTimeWindow)}
                  className="liquid-btn liquid-glass-plum px-5 py-2.5 rounded-xl text-xs font-semibold text-white"
                >
                  Retry Connection
                </button>
              </div>
            ) : effectiveData ? (
              <AnimatePresence mode="wait">
                <motion.div
                  key={activeTab}
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -4 }}
                  transition={{ duration: 0.18 }}
                >
                  {activeTab === 'overview' && (
                    <OverviewView
                      data={effectiveData}
                      onSelectPlayer={setSelectedPlayer}
                      onNavigate={handleNavigate}
                    />
                  )}
                  {activeTab === 'players' && (
                    <PlayersTeamsView data={effectiveData} onSelectPlayer={setSelectedPlayer} />
                  )}
                  {activeTab === 'projections' && (
                    <PredictionEngineView
                      data={effectiveData}
                      syncing={syncing}
                      onChangeWindow={(w) => setSelectedTimeWindow(w)}
                      onSync={() => fetchDashboard(selectedTimeWindow, { retrain: true })}
                      onSelectPlayer={setSelectedPlayer}
                    />
                  )}
                  {activeTab === 'squad' && (
                    <MySquadLeagueView
                      data={effectiveData}
                      managerData={effectiveManagerData}
                      manualOverrides={manualOverrides}
                      whatIfSchedule={whatIfSchedule}
                      pendingTransfers={
                        managerData
                          ? pendingTransfers.filter(
                              (t) => t.entryId === managerData.entryId && t.targetGW > managerData.picksGW,
                            )
                          : []
                      }
                      onAddPendingTransfer={handleAddPendingTransfer}
                      onRemovePendingTransfer={handleRemovePendingTransfer}
                      onClearPendingTransfers={handleClearPendingTransfersForEntry}
                      onUpdateWhatIf={handleUpdateWhatIf}
                      onResetWhatIf={handleResetWhatIf}
                      onManagerDataChange={handleSetManagerData}
                      onSelectPlayer={setSelectedPlayer}
                    />
                  )}
                  {activeTab === 'chat' && (
                    <AiAnalystView data={effectiveData} managerData={effectiveManagerData} />
                  )}
                </motion.div>
              </AnimatePresence>
            ) : null}
          </main>
        </div>

        {/* Global Player Detail Drawer */}
        <PlayerDetailDrawer
          player={effectiveSelectedPlayer}
          nextGW={effectiveData?.nextGW ?? 1}
          override={effectiveSelectedPlayer ? manualOverrides[effectiveSelectedPlayer.id] ?? null : null}
          onSetOverride={handleSetManualOverride}
          onResetOverride={handleResetSingleOverride}
          onClose={() => setSelectedPlayer(null)}
        />
      </div>
    </MotionConfig>
  );
}
