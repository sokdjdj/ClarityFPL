import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
  ArrowRight,
  CalendarClock,
  CheckCircle2,
  Loader2,
  RefreshCw,
  RotateCcw,
  Search,
  Trophy,
  Upload,
  Users,
  X,
} from 'lucide-react';
import type {
  CaptainRecommendationBundle,
  DashboardPayload,
  LeagueStandingsResponse,
  ManagerProfileResponse,
  ManualPlayerOverride,
  PendingTransfer,
  PlayerPrediction,
  Position,
  SquadRecommendation,
  WhatIfScheduleMap,
} from '../types/fpl';
import { FdrBadge } from '../components/FdrBadge';
import { CaptainView } from './CaptainView';
import { buildPendingTransfersFromPackage, validatePendingTransferCandidate } from '../utils/pendingTransfers';

interface MySquadLeagueViewProps {
  data: DashboardPayload;
  managerData: ManagerProfileResponse | null;
  manualOverrides?: Record<number, ManualPlayerOverride>;
  whatIfSchedule?: WhatIfScheduleMap;
  pendingTransfers?: PendingTransfer[];
  onAddPendingTransfer?: (tr: PendingTransfer) => void;
  onRemovePendingTransfer?: (id: string) => void;
  onClearPendingTransfers?: (entryId: number) => void;
  onUpdateWhatIf?: (teamId: number, gw: number, mode: 'blank' | 'double' | null) => void;
  onResetWhatIf?: () => void;
  onManagerDataChange: (m: ManagerProfileResponse | null) => void;
  onSelectPlayer: (p: PlayerPrediction) => void;
}

export function MySquadLeagueView({
  data,
  managerData,
  manualOverrides = {},
  whatIfSchedule = {},
  pendingTransfers = [],
  onAddPendingTransfer,
  onRemovePendingTransfer,
  onClearPendingTransfers,
  onUpdateWhatIf,
  onResetWhatIf,
  onManagerDataChange,
  onSelectPlayer,
}: MySquadLeagueViewProps) {
  const [urlOrId, setUrlOrId] = useState(() => (managerData ? String(managerData.entryId) : '5950308'));
  const [loadingMgr, setLoadingMgr] = useState(false);
  const [squadError, setSquadError] = useState<string | null>(null);

  // Pending pre-deadline transfer form state (for loaded FPL manager squads)
  const [pendingOutId, setPendingOutId] = useState<number>(0);
  const [pendingInQuery, setPendingInQuery] = useState('');
  const [pendingError, setPendingError] = useState<string | null>(null);

  // Custom squad editor state (when using Template or JSON upload)
  const [customIds, setCustomIds] = useState<number[] | null>(null);
  const [customBank, setCustomBank] = useState<number>(1.5);
  const [customRecs, setCustomRecs] = useState<SquadRecommendation | null>(null);
  const [customCaptainsSquad, setCustomCaptainsSquad] = useState<CaptainRecommendationBundle | null>(null);
  const [searchAdd, setSearchAdd] = useState('');

  // What-If Blank / Double GW Planner state
  const [whatIfOpen, setWhatIfOpen] = useState(false);
  const [whatIfTeamId, setWhatIfTeamId] = useState<number>(() => data.teams[0]?.id ?? 1);
  const [scenarioRecs, setScenarioRecs] = useState<SquadRecommendation | null>(null);
  const [scenarioCaptainsSquad, setScenarioCaptainsSquad] = useState<CaptainRecommendationBundle | null>(null);
  const [loadingScenario, setLoadingScenario] = useState(false);

  // Manual optimizer money/state overrides (labeled "manual" when set)
  const [moneyOverrideOpen, setMoneyOverrideOpen] = useState(false);
  const [bankOverride, setBankOverride] = useState<string>('');
  const [ftOverride, setFtOverride] = useState<string>('');
  const [sellPriceOverrides, setSellPriceOverrides] = useState<Record<number, string>>({});
  const [planApplyMsg, setPlanApplyMsg] = useState<string | null>(null);

  const parsedBankOverride = bankOverride.trim() !== '' && Number.isFinite(Number(bankOverride)) && Number(bankOverride) >= 0 ? Number(bankOverride) : null;
  const parsedFtOverride = ftOverride.trim() !== '' && Number.isFinite(Number(ftOverride)) && Number(ftOverride) >= 0 ? Math.min(5, Math.round(Number(ftOverride))) : null;
  const parsedSellOverrides = useMemo(() => {
    const out: Record<number, number> = {};
    for (const [k, v] of Object.entries(sellPriceOverrides)) {
      const id = Number(k);
      const val = Number(v);
      if (Number.isFinite(id) && v.trim() !== '' && Number.isFinite(val) && val > 0) {
        out[id] = Math.round(val * 10) / 10;
      }
    }
    return out;
  }, [sellPriceOverrides]);
  const hasMoneyOverrides = parsedBankOverride !== null || parsedFtOverride !== null || Object.keys(parsedSellOverrides).length > 0;

  // Mini-league state
  const [leagueIdInput, setLeagueIdInput] = useState('314');
  const [leagueData, setLeagueData] = useState<LeagueStandingsResponse | null>(null);
  const [loadingLeague, setLoadingLeague] = useState(false);
  const [leagueError, setLeagueError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const autoLoadedLeagueForRef = useRef<number | null>(null);

  const whatIfCount = Object.keys(whatIfSchedule).length;
  const overrideCount = Object.keys(manualOverrides).length;
  const hasScenario = whatIfCount > 0 || overrideCount > 0 || hasMoneyOverrides;
  const activeRecs = hasScenario && scenarioRecs ? scenarioRecs : managerData ? managerData.recommendation : customRecs;
  const activeCaptainsSquad =
    hasScenario && scenarioCaptainsSquad
      ? scenarioCaptainsSquad
      : managerData
        ? managerData.captainsSquad
        : customCaptainsSquad;

  // Re-run stateless /api/fpl/squad-analyze whenever What-If schedule or manual overrides change
  useEffect(() => {
    const ids = managerData ? managerData.picks.map((pk) => pk.element) : customIds;
    if (!ids || ids.length < 11 || !hasScenario) {
      setScenarioRecs(null);
      setScenarioCaptainsSquad(null);
      return;
    }
    let cancelled = false;
    setLoadingScenario(true);
    const baseSellingPrices = managerData
      ? Object.fromEntries(managerData.picks.filter((pk) => pk.sellingPrice > 0).map((pk) => [pk.element, pk.sellingPrice]))
      : {};
    const mergedSellingPrices = { ...baseSellingPrices, ...parsedSellOverrides };
    const effectiveBank = parsedBankOverride ?? (managerData ? managerData.bank : customBank);
    const effectiveFt = parsedFtOverride ?? (managerData ? managerData.freeTransfers : 1);
    fetch('/api/fpl/squad-analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        playerIds: ids,
        bank: effectiveBank,
        window: data.window,
        whatIfSchedule,
        manualOverrides,
        freeTransfers: effectiveFt,
        sellingPrices: Object.keys(mergedSellingPrices).length > 0 ? mergedSellingPrices : undefined,
        availableChips: managerData?.availableChips,
      }),
    })
      .then(async (res) => {
        if (!res.ok) return null;
        return res.json();
      })
      .then((body) => {
        if (!cancelled && body?.recommendations) {
          setScenarioRecs(body.recommendations as SquadRecommendation);
          if (body.captainsSquad) {
            setScenarioCaptainsSquad(body.captainsSquad as CaptainRecommendationBundle);
          }
        }
      })
      .catch(() => {
        // ignore transient scenario error
      })
      .finally(() => {
        if (!cancelled) setLoadingScenario(false);
      });
    return () => {
      cancelled = true;
    };
  }, [managerData, customIds, customBank, data.window, whatIfSchedule, manualOverrides, hasScenario, parsedBankOverride, parsedFtOverride, parsedSellOverrides]);

  const loadLeague = async (idStr: string) => {
    const id = Number(idStr.trim());
    if (!Number.isSafeInteger(id) || id <= 0) {
      setLeagueError('Enter a valid positive numeric League ID.');
      return;
    }
    setLoadingLeague(true);
    setLeagueError(null);
    try {
      const res = await fetch(`/api/fpl/league/${id}`);
      const body = await res.json();
      if (!res.ok) throw new Error(body.error ?? 'Failed to load league standings.');
      setLeagueData(body as LeagueStandingsResponse);
      setLeagueIdInput(String(id));
    } catch (err: any) {
      setLeagueError(err?.message ?? 'Could not load mini-league standings.');
    } finally {
      setLoadingLeague(false);
    }
  };

  useEffect(() => {
    if (!managerData) return;
    setUrlOrId(String(managerData.entryId));
    if (
      managerData.classicLeagues.length > 0 &&
      autoLoadedLeagueForRef.current !== managerData.entryId
    ) {
      autoLoadedLeagueForRef.current = managerData.entryId;
      loadLeague(String(managerData.classicLeagues[0].id));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [managerData?.entryId]);

  const handleLoadManager = async (target?: string, forceRefresh = false) => {
    const raw = (target ?? urlOrId).trim();
    if (!raw) {
      setSquadError('Enter your FPL Manager ID or full entry URL.');
      return;
    }
    setLoadingMgr(true);
    setSquadError(null);
    try {
      const res = await fetch('/api/fpl/manager', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        cache: 'no-store',
        body: JSON.stringify({ urlOrId: raw, window: data.window, forceRefresh }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error ?? 'Could not load FPL manager.');
      const mgr = body as ManagerProfileResponse;
      onManagerDataChange(mgr);
      setCustomIds(null);
      setCustomRecs(null);
      setCustomCaptainsSquad(null);
      setUrlOrId(String(mgr.entryId));

      if (mgr.classicLeagues.length > 0) {
        loadLeague(String(mgr.classicLeagues[0].id));
      }
    } catch (err: any) {
      setSquadError(err?.message ?? 'Failed to fetch manager squad.');
    } finally {
      setLoadingMgr(false);
    }
  };

  const analyzeIds = async (ids: number[], bank: number) => {
    setLoadingMgr(true);
    setSquadError(null);
    try {
      const res = await fetch('/api/fpl/squad-analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ playerIds: ids, bank, window: data.window }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error ?? 'Squad analysis failed.');
      onManagerDataChange(null);
      setCustomIds(ids);
      setCustomBank(bank);
      setCustomRecs(body.recommendations as SquadRecommendation);
      setCustomCaptainsSquad((body.captainsSquad as CaptainRecommendationBundle) ?? null);
    } catch (err: any) {
      setSquadError(err?.message ?? 'Could not analyze squad.');
    } finally {
      setLoadingMgr(false);
    }
  };

  const handleLoadTemplate = () => {
    const counts: Record<Position, number> = { GKP: 2, DEF: 5, MID: 5, FWD: 3 };
    const clubCap = new Map<number, number>();
    const ids: number[] = [];

    for (const pos of ['GKP', 'DEF', 'MID', 'FWD'] as Position[]) {
      const pool = data.players
        .filter((p) => p.position === pos && p.status === 'a' && p.chanceOfPlaying >= 75)
        .sort((a, b) => b.ownershipPct - a.ownershipPct);
      for (const p of pool) {
        if (ids.filter((id) => data.players.find((x) => x.id === id)?.position === pos).length >= counts[pos]) break;
        if ((clubCap.get(p.teamId) ?? 0) >= 3) continue;
        ids.push(p.id);
        clubCap.set(p.teamId, (clubCap.get(p.teamId) ?? 0) + 1);
      }
    }
    analyzeIds(ids, 1.5);
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      let ids: number[] = [];
      let bank = 1.0;
      if (Array.isArray(parsed)) {
        ids = parsed.map(Number);
      } else if (Array.isArray(parsed.playerIds)) {
        ids = parsed.playerIds.map(Number);
        if (typeof parsed.bank === 'number') bank = parsed.bank;
      } else if (Array.isArray(parsed.picks)) {
        ids = parsed.picks.map((pk: any) => Number(pk.element ?? pk.id));
      }
      ids = ids.filter((id) => Number.isFinite(id) && id > 0).slice(0, 15);
      if (ids.length < 11) {
        throw new Error('JSON file must contain 11–15 valid player IDs.');
      }
      await analyzeIds(ids, bank);
    } catch (err: any) {
      setSquadError(err?.message ?? 'Invalid JSON squad file.');
    } finally {
      e.target.value = '';
    }
  };

  const playerById = useMemo(
    () => new Map<number, PlayerPrediction>(data.players.map((p) => [p.id, p])),
    [data.players],
  );

  const currentSquadEntries = useMemo(() => {
    if (!managerData) return [];
    const posOrder: Record<Position, number> = { GKP: 0, DEF: 1, MID: 2, FWD: 3 };
    return managerData.picks
      .map((pk) => {
        const player = playerById.get(pk.element);
        if (!player) return null;
        return {
          player,
          sellingPrice: pk.sellingPrice > 0 ? pk.sellingPrice : player.price,
        };
      })
      .filter((x): x is { player: PlayerPrediction; sellingPrice: number } => Boolean(x))
      .sort((a, b) => posOrder[a.player.position] - posOrder[b.player.position] || b.player.price - a.player.price);
  }, [managerData, playerById]);

  const selectedOutEntry = useMemo(() => {
    if (currentSquadEntries.length === 0) return null;
    return currentSquadEntries.find((e) => e.player.id === pendingOutId) ?? currentSquadEntries[0];
  }, [currentSquadEntries, pendingOutId]);

  const pendingInCandidates = useMemo(() => {
    if (!managerData || !selectedOutEntry) return [];
    const q = pendingInQuery.trim().toLowerCase();
    if (q.length < 2) return [];
    const squadPlayers = currentSquadEntries.map((e) => e.player);
    const ownedIds = new Set(squadPlayers.map((p) => p.id));
    return data.players
      .filter(
        (p) =>
          p.position === selectedOutEntry.player.position &&
          !ownedIds.has(p.id) &&
          (p.webName.toLowerCase().includes(q) ||
            p.fullName.toLowerCase().includes(q) ||
            p.teamShort.toLowerCase().includes(q)),
      )
      .sort((a, b) => b.fiveGwXPts - a.fiveGwXPts)
      .slice(0, 7)
      .map((p) => ({
        player: p,
        validation: validatePendingTransferCandidate({
          currentSquadPlayers: squadPlayers,
          outPlayer: selectedOutEntry.player,
          inPlayer: p,
          currentBank: managerData.bank,
          outSellPrice: selectedOutEntry.sellingPrice,
        }),
      }));
  }, [managerData, selectedOutEntry, pendingInQuery, currentSquadEntries, data.players]);

  const handleApplyPendingTransfer = (inPlayer: PlayerPrediction) => {
    if (!managerData || !selectedOutEntry || !onAddPendingTransfer) return;
    const squadPlayers = currentSquadEntries.map((e) => e.player);
    const check = validatePendingTransferCandidate({
      currentSquadPlayers: squadPlayers,
      outPlayer: selectedOutEntry.player,
      inPlayer,
      currentBank: managerData.bank,
      outSellPrice: selectedOutEntry.sellingPrice,
    });
    if (!check.valid) {
      setPendingError(check.reason ?? 'Transfer is not valid.');
      return;
    }
    setPendingError(null);
    onAddPendingTransfer({
      id: `pt-${Date.now()}-${selectedOutEntry.player.id}-${inPlayer.id}`,
      entryId: managerData.entryId,
      targetGW: data.nextGW,
      outPlayerId: selectedOutEntry.player.id,
      inPlayerId: inPlayer.id,
      outPrice: selectedOutEntry.sellingPrice,
      inPrice: inPlayer.price,
      createdAt: new Date().toISOString(),
    });
    setPendingInQuery('');
    setPendingOutId(0);
  };

  const addMatches = useMemo(() => {
    const q = searchAdd.trim().toLowerCase();
    if (q.length < 2 || !customIds) return [];
    const owned = new Set(customIds);
    return data.players
      .filter((p) => !owned.has(p.id) && (p.webName.toLowerCase().includes(q) || p.fullName.toLowerCase().includes(q)))
      .slice(0, 6);
  }, [searchAdd, customIds, data.players]);

  const pitchRows: Position[] = ['GKP', 'DEF', 'MID', 'FWD'];

  return (
    <div className="space-y-6">
      {/* 1. Squad Connection Panel */}
      <section className="liquid-glass rounded-3xl p-5 space-y-3.5">
        <div className="flex flex-col lg:flex-row lg:items-center gap-3">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleLoadManager();
            }}
            className="flex-1 flex flex-col sm:flex-row gap-2.5"
          >
            <input
              type="text"
              value={urlOrId}
              onChange={(e) => setUrlOrId(e.target.value)}
              placeholder="Paste FPL entry URL or numeric Manager ID (e.g. 123456)"
              aria-label="FPL Manager ID or entry URL"
              className="flex-1 px-4 py-2.5 rounded-xl bg-white/80 border border-slate-200/80 text-xs text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-[#37003C]/20"
            />
            <button
              type="submit"
              disabled={loadingMgr}
              className="liquid-btn liquid-glass-plum px-5 py-2.5 rounded-xl text-xs font-semibold text-white inline-flex items-center justify-center gap-2 disabled:opacity-60 whitespace-nowrap"
            >
              {loadingMgr && <Loader2 className="w-3.5 h-3.5 animate-spin text-[#00FF87]" />}
              <span>Load FPL Squad</span>
            </button>
            {managerData && (
              <button
                type="button"
                disabled={loadingMgr}
                onClick={() => handleLoadManager(String(managerData.entryId), true)}
                title="Re-fetch latest live picks and transfers directly from FPL"
                className="liquid-btn liquid-glass-subtle px-3.5 py-2.5 rounded-xl text-xs font-medium text-[#37003C] hover:bg-white inline-flex items-center justify-center gap-1.5 disabled:opacity-60 whitespace-nowrap"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loadingMgr ? 'animate-spin' : ''}`} />
                <span>Refresh Squad</span>
              </button>
            )}
          </form>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <input ref={fileInputRef} type="file" accept=".json" onChange={handleFileUpload} className="hidden" />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="liquid-btn liquid-glass-subtle px-3.5 py-2.5 rounded-xl text-xs font-medium text-slate-700 hover:text-[#37003C] inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>Upload JSON Squad</span>
            </button>
            <button
              type="button"
              onClick={handleLoadTemplate}
              disabled={loadingMgr}
              className="liquid-btn liquid-glass-subtle px-3.5 py-2.5 rounded-xl text-xs font-medium text-[#37003C] hover:bg-white inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <Users className="w-3.5 h-3.5" />
              <span>Load Template XI</span>
            </button>
          </div>
        </div>

        {squadError && (
          <div className="rounded-xl bg-rose-50/90 border border-rose-200 px-4 py-2.5 text-xs text-rose-700">
            {squadError}
          </div>
        )}
      </section>

      {/* 2. Manager Profile Summary */}
      {managerData && (
        <section className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          <div className="lg:col-span-2 liquid-glass rounded-3xl p-5 space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <div className="text-xs text-slate-500 font-mono tabular-nums">
                  {managerData.playerName} · ID #{managerData.entryId} · {managerData.freeTransfers} FT{managerData.freeTransfers !== 1 ? 's' : ''} (est.) · Synced GW{managerData.picksGW}
                  {pendingTransfers.length > 0 && ` (+${pendingTransfers.length} pending GW${data.nextGW})`}
                </div>
                <h2 className="text-xl font-semibold text-[#37003C] mt-0.5">{managerData.teamName}</h2>
                {data.nextGW > managerData.picksGW && (
                  <p className="text-[11px] text-slate-500 mt-0.5">
                    Official FPL locks GW{data.nextGW} transfers privately until deadline; log any move below to update your XI &amp; recommendations now.
                  </p>
                )}
              </div>
              <div className="flex flex-wrap gap-5 font-mono tabular-nums text-right">
                <div>
                  <div className="text-[11px] text-slate-500 font-sans">Overall Pts</div>
                  <div className="text-lg font-semibold text-slate-900">{managerData.overallPoints.toLocaleString()}</div>
                </div>
                <div>
                  <div className="text-[11px] text-slate-500 font-sans">Overall Rank</div>
                  <div className="text-lg font-semibold text-slate-900">
                    {managerData.overallRank ? `#${managerData.overallRank.toLocaleString()}` : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] text-slate-500 font-sans">Value / Bank</div>
                  <div className="text-lg font-semibold text-emerald-700">
                    £{managerData.teamValue.toFixed(1)}m / £{managerData.bank.toFixed(1)}m
                  </div>
                </div>
              </div>
            </div>

            {managerData.recentGWs.length > 0 && (
              <div>
                <div className="text-xs font-medium text-slate-500 mb-2">Recent Gameweek Trajectory</div>
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-2.5">
                  {managerData.recentGWs.map((g) => (
                    <div key={g.event} className="liquid-glass-subtle rounded-xl p-2.5 font-mono tabular-nums text-center">
                      <div className="text-[11px] text-slate-500">GW{g.event}</div>
                      <div className="text-base font-semibold text-[#37003C] mt-0.5">{g.points}</div>
                      <div className="text-[10px] text-slate-500 mt-0.5">
                        {g.transfers} trf{g.transfersCost > 0 ? ` (-${g.transfersCost})` : ''}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="liquid-glass rounded-3xl p-5 flex flex-col max-h-60">
            <h3 className="text-sm font-semibold text-slate-900 mb-2.5 shrink-0">Manager Past Seasons</h3>
            {managerData.pastSeasons.length === 0 ? (
              <p className="text-xs text-slate-500">No prior FPL seasons recorded on this entry.</p>
            ) : (
              <div className="overflow-y-auto divide-y divide-slate-200/50 text-xs font-mono tabular-nums pr-1">
                {managerData.pastSeasons.map((ps) => (
                  <div key={ps.seasonName} className="py-2 flex items-center justify-between">
                    <span className="text-slate-700 font-medium">{ps.seasonName}</span>
                    <span className="text-slate-900">{ps.totalPoints.toLocaleString()} pts</span>
                    <span className="text-slate-500">#{ps.rank.toLocaleString()}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      )}

      {/* 2b. Pending Pre-Deadline GW Transfer Editor & Latest Synced FPL Transfers */}
      {managerData && onAddPendingTransfer && (
        <section className="liquid-glass rounded-3xl p-5 space-y-4">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
            <div className="flex items-start gap-2.5">
              <ArrowLeftRight className="w-4 h-4 text-[#37003C] shrink-0 mt-0.5" />
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Pending GW{data.nextGW} Transfers
                  {pendingTransfers.length > 0 && (
                    <span className="ml-2 font-mono text-xs text-[#37003C] tabular-nums">
                      · {pendingTransfers.length} active
                    </span>
                  )}
                </h3>
                <p className="text-[11px] text-slate-500 mt-0.5">
                  Apply transfers you already made on FPL for GW{data.nextGW}. Updates bank, selling prices, XI, captaincy &amp; transfer plans immediately—auto-clears once GW{data.nextGW} locks.
                </p>
              </div>
            </div>
            {pendingTransfers.length > 0 && onClearPendingTransfers && (
              <button
                type="button"
                onClick={() => onClearPendingTransfers(managerData.entryId)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white/80 border border-slate-200 text-xs font-medium text-slate-700 hover:text-rose-700 self-start lg:self-auto shrink-0"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Reset Pending</span>
              </button>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-start">
            <div className="md:col-span-5">
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Player Sold (Out)</label>
              <select
                value={selectedOutEntry?.player.id ?? ''}
                onChange={(e) => {
                  setPendingOutId(Number(e.target.value));
                  setPendingError(null);
                }}
                aria-label="Select squad player sold"
                className="w-full px-3 py-2 rounded-xl bg-white/85 border border-slate-200 text-xs text-slate-900"
              >
                {currentSquadEntries.map(({ player, sellingPrice }) => (
                  <option key={player.id} value={player.id}>
                    [{player.position}] {player.webName} ({player.teamShort}) — Sell £{sellingPrice.toFixed(1)}m
                  </option>
                ))}
              </select>
            </div>

            <div className="md:col-span-7 relative">
              <label className="block text-[11px] font-medium text-slate-600 mb-1">
                Player Bought (In · {selectedOutEntry?.player.position ?? '—'} · Budget £
                {selectedOutEntry ? (managerData.bank + selectedOutEntry.sellingPrice).toFixed(1) : managerData.bank.toFixed(1)}m)
              </label>
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={pendingInQuery}
                  onChange={(e) => {
                    setPendingInQuery(e.target.value);
                    setPendingError(null);
                  }}
                  placeholder={`Search ${selectedOutEntry?.player.position ?? ''} player by name or club...`}
                  aria-label="Search incoming player for pending transfer"
                  className="w-full pl-9 pr-3 py-2 rounded-xl bg-white/85 border border-slate-200 text-xs text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-[#37003C]/20"
                />
              </div>

              {pendingInCandidates.length > 0 && (
                <div className="absolute right-0 left-0 mt-1 rounded-xl bg-white border border-slate-200 shadow-lg z-30 overflow-hidden divide-y divide-slate-100">
                  {pendingInCandidates.map(({ player, validation }) => (
                    <button
                      key={player.id}
                      type="button"
                      disabled={!validation.valid}
                      onClick={() => handleApplyPendingTransfer(player)}
                      className="w-full px-3 py-2 text-left text-xs hover:bg-slate-50 disabled:opacity-55 disabled:cursor-not-allowed flex items-center justify-between gap-2"
                    >
                      <div className="min-w-0">
                        <span className="font-semibold text-slate-900">{player.webName}</span>
                        <span className="ml-1.5 font-mono text-[11px] text-slate-500">
                          {player.teamShort} · £{player.price.toFixed(1)}m · {player.fiveGwXPts.toFixed(1)} 5-GW xPts
                        </span>
                        {!validation.valid && validation.reason && (
                          <div className="text-[10px] text-rose-600 mt-0.5">{validation.reason}</div>
                        )}
                      </div>
                      <span
                        className={`font-mono text-[11px] shrink-0 tabular-nums ${
                          validation.valid ? 'text-emerald-700 font-semibold' : 'text-rose-600'
                        }`}
                      >
                        {validation.valid ? `Bank £${validation.resultingBank.toFixed(1)}m` : 'Over cap'}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>

          {pendingError && (
            <div className="rounded-xl bg-rose-50/90 border border-rose-200 px-3.5 py-2 text-xs text-rose-700">
              {pendingError}
            </div>
          )}

          {pendingTransfers.length > 0 && (
            <div className="flex flex-wrap gap-2 pt-1">
              {pendingTransfers.map((tr) => {
                const outP = playerById.get(tr.outPlayerId);
                const inP = playerById.get(tr.inPlayerId);
                return (
                  <div
                    key={tr.id}
                    className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#37003C]/[0.06] border border-[#37003C]/20 text-xs"
                  >
                    <span className="font-mono text-[10px] font-semibold text-[#37003C]">GW{tr.targetGW}</span>
                    <span className="text-rose-700 font-medium">{outP?.webName ?? `#${tr.outPlayerId}`}</span>
                    <ArrowRight className="w-3 h-3 text-slate-400" />
                    <span className="text-emerald-800 font-semibold">{inP?.webName ?? `#${tr.inPlayerId}`}</span>
                    <span className="font-mono text-[10px] text-slate-500 tabular-nums">
                      (£{tr.outPrice.toFixed(1)}m → £{tr.inPrice.toFixed(1)}m)
                    </span>
                    {onRemovePendingTransfer && (
                      <button
                        type="button"
                        onClick={() => onRemovePendingTransfer(tr.id)}
                        aria-label={`Undo pending transfer ${outP?.webName ?? ''} to ${inP?.webName ?? ''}`}
                        className="p-0.5 rounded hover:bg-rose-100 text-slate-400 hover:text-rose-700"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {managerData.recentTransfers.length > 0 && (
            <div className="pt-2 border-t border-slate-200/60">
              <div className="text-[11px] font-medium text-slate-500 mb-2">
                Latest Official FPL Transfers (Synced through GW{managerData.picksGW})
              </div>
              <div className="flex flex-wrap gap-2">
                {managerData.recentTransfers.slice(0, 4).map((tr, idx) => {
                  const outP = playerById.get(tr.elementOut);
                  const inP = playerById.get(tr.elementIn);
                  return (
                    <div
                      key={`${tr.event}-${tr.elementOut}-${tr.elementIn}-${idx}`}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white/70 border border-slate-200/70 text-[11px]"
                    >
                      <span className="font-mono text-[10px] text-slate-500">GW{tr.event}</span>
                      <span className="text-slate-600">{outP?.webName ?? `#${tr.elementOut}`}</span>
                      <ArrowRight className="w-3 h-3 text-slate-400" />
                      <span className="font-medium text-slate-900">{inP?.webName ?? `#${tr.elementIn}`}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </section>
      )}

      {/* 3. Custom Squad Editor */}
      {!managerData && customIds && (
        <section className="liquid-glass rounded-2xl p-4 flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <span className="font-semibold text-[#37003C]">Custom Squad</span>
            <span className="font-mono text-slate-500 tabular-nums">
              {customIds.length}/15 players · Bank £{customBank.toFixed(1)}m
            </span>
            <label className="inline-flex items-center gap-1.5 text-slate-600">
              Bank (£m):
              <input
                type="number"
                step="0.1"
                min="0"
                max="30"
                value={customBank}
                onChange={(e) => setCustomBank(Number(e.target.value))}
                className="w-20 px-2 py-1 rounded-lg bg-white/80 border border-slate-200 font-mono text-xs tabular-nums"
              />
            </label>
            <button
              type="button"
              onClick={() => analyzeIds(customIds, customBank)}
              className="liquid-btn px-3 py-1 rounded-lg bg-[#37003C] text-white font-medium text-xs"
            >
              Re-Optimize
            </button>
          </div>

          <div className="relative w-full md:w-64">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchAdd}
              onChange={(e) => setSearchAdd(e.target.value)}
              disabled={customIds.length >= 15}
              placeholder={customIds.length >= 15 ? 'Squad full (15/15)' : 'Add player...'}
              aria-label="Add player to custom squad"
              className="w-full pl-9 pr-3 py-1.5 rounded-xl bg-white/80 border border-slate-200 text-xs focus:outline-none"
            />
            {addMatches.length > 0 && (
              <div className="absolute right-0 left-0 mt-1 rounded-xl bg-white border border-slate-200 shadow-lg z-20 overflow-hidden">
                {addMatches.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      const next = [...customIds, p.id];
                      setSearchAdd('');
                      analyzeIds(next, customBank);
                    }}
                    className="w-full px-3 py-2 text-left text-xs hover:bg-slate-50 flex items-center justify-between"
                  >
                    <span className="font-medium text-slate-900">{p.webName}</span>
                    <span className="font-mono text-slate-500">
                      {p.teamShort} {p.position} £{p.price.toFixed(1)}m
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </section>
      )}

      {/* 4. Injury Alert Banner */}
      {activeRecs && activeRecs.flaggedPlayers.length > 0 && (
        <div className="rounded-2xl bg-rose-50/85 border border-rose-200/80 px-5 py-3.5 space-y-1.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-rose-800">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>Injury & Availability Alerts ({activeRecs.flaggedPlayers.length})</span>
          </div>
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-rose-700">
            {activeRecs.flaggedPlayers.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => onSelectPlayer(p)}
                className="underline decoration-rose-300 hover:decoration-rose-600 text-left"
              >
                <span className="font-medium">{p.webName}</span> ({p.chanceOfPlaying}% fit)
                {p.news ? ` — ${p.news}` : ''}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* 5. Tactical Pitch + Concrete Transfer Suggestions */}
      {activeRecs ? (
        <section className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
          {/* Glass Tactical Pitch */}
          <div className="xl:col-span-5 liquid-glass rounded-3xl overflow-hidden">
            <div className="liquid-glass-plum px-5 py-4 text-white flex items-center justify-between">
              <div>
                <div className="text-[11px] text-[#00FF87] font-mono">Optimal Lineup</div>
                <h3 className="text-base font-semibold">
                  GW{data.nextGW} Starting XI · {activeRecs.formation}
                </h3>
              </div>
              <div className="text-right font-mono tabular-nums">
                <div className="text-xl font-semibold text-[#00FF87]">{activeRecs.totalNextGwXPts.toFixed(1)}</div>
                <div className="text-[10px] text-white/75">xPts (w/ C)</div>
              </div>
            </div>

            <div className="p-4 bg-gradient-to-b from-emerald-500/12 via-emerald-600/8 to-emerald-700/14 space-y-3.5">
              {pitchRows.map((pos) => {
                const rowPlayers = activeRecs.startingXI.filter((p) => p.position === pos);
                return (
                  <div key={pos} className="flex flex-nowrap justify-center gap-1.5 sm:gap-2">
                    {rowPlayers.map((p) => {
                      const isCap = p.id === activeRecs.captainId;
                      const isVc = p.id === activeRecs.viceCaptainId;
                      const flagged = p.status !== 'a' || p.chanceOfPlaying < 100;
                      const nextFx = p.nextFixtures[0];
                      return (
                        <button
                          key={p.id}
                          type="button"
                          onClick={() => onSelectPlayer(p)}
                          className="liquid-btn flex-1 min-w-0 max-w-[104px] rounded-xl bg-white/90 backdrop-blur-md border border-white shadow-sm px-1.5 py-2 text-center hover:-translate-y-0.5 hover:shadow-md flex flex-col items-center gap-1"
                        >
                          <div className="w-full flex items-center justify-between text-[10px] font-mono tabular-nums">
                            <span className="text-slate-500">{p.teamShort}</span>
                            <span className={isCap || isVc ? 'font-bold text-[#37003C]' : 'text-slate-500'}>
                              {isCap ? '(C)' : isVc ? '(VC)' : p.rating10.toFixed(1)}
                            </span>
                          </div>
                          <div className={`text-[11px] font-semibold truncate w-full ${flagged ? 'text-rose-700' : 'text-slate-900'}`}>
                            {p.webName}
                          </div>
                          {nextFx ? (
                            <FdrBadge fdr={nextFx.fdr} label={`${nextFx.opponentShort}(${nextFx.isHome ? 'H' : 'A'})`} />
                          ) : (
                            <span className="text-[10px] font-mono text-slate-400">Blank</span>
                          )}
                          <div className="text-[11px] font-mono font-semibold text-[#37003C] tabular-nums">
                            {p.nextGwXPts.toFixed(1)} xPts
                          </div>
                        </button>
                      );
                    })}
                  </div>
                );
              })}
            </div>

            {/* Recommended Bench Order */}
            <div className="p-4 border-t border-slate-200/60 bg-white/60">
              <div className="text-[11px] font-semibold text-slate-600 mb-2">Recommended Bench Order</div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                {activeRecs.benchOrder.map((p, idx) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => onSelectPlayer(p)}
                    className="rounded-xl bg-white/85 border border-slate-200/70 p-2 text-left hover:border-[#37003C]/30 transition-colors"
                  >
                    <div className="text-[10px] font-mono text-slate-500">
                      {idx === 0 ? 'GK' : `B${idx}`} · {p.teamShort}
                    </div>
                    <div className="text-xs font-medium text-slate-900 truncate">{p.webName}</div>
                    <div className="text-[11px] font-mono text-[#37003C] tabular-nums">{p.nextGwXPts.toFixed(1)} xPts</div>
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Concrete Multi-GW Transfer Plans & Suggestions */}
          <div className="xl:col-span-7 space-y-4">
            {/* Isolated What-If Blank / Double GW Planner */}
            {onUpdateWhatIf && onResetWhatIf && (
              <div className="liquid-glass rounded-3xl overflow-hidden">
                <div className="px-6 py-3.5 flex flex-wrap items-center justify-between gap-3">
                  <button
                    type="button"
                    onClick={() => setWhatIfOpen((v) => !v)}
                    className="flex items-center gap-2 text-left"
                  >
                    <CalendarClock className="w-4 h-4 text-[#37003C] shrink-0" />
                    <div>
                      <div className="text-xs font-semibold text-slate-900">
                        What-If Blank / Double GW Planner (GW{data.nextGW}–{data.nextGW + 5})
                        {whatIfCount > 0 && (
                          <span className="ml-2 font-mono text-[#37003C] tabular-nums">
                            · {whatIfCount} active
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        Test hypothetical Blank or Double GWs on transfer &amp; chip plans. Saved locally; never alters model training.
                      </div>
                    </div>
                  </button>
                  <div className="flex items-center gap-2 shrink-0">
                    {loadingScenario && <Loader2 className="w-3.5 h-3.5 animate-spin text-[#37003C]" />}
                    {whatIfCount > 0 && (
                      <button
                        type="button"
                        onClick={onResetWhatIf}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white border border-slate-200 text-[11px] font-medium text-slate-700 hover:text-[#37003C]"
                      >
                        <RotateCcw className="w-3 h-3" />
                        <span>Reset Schedule</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => setWhatIfOpen((v) => !v)}
                      className="px-2.5 py-1 rounded-lg bg-white/80 border border-slate-200 text-[11px] font-medium text-slate-700 hover:text-[#37003C]"
                    >
                      {whatIfOpen ? 'Hide' : 'Configure'}
                    </button>
                  </div>
                </div>

                {whatIfOpen && (
                  <div className="px-6 py-4 border-t border-slate-200/60 bg-white/45 space-y-3">
                    <div className="flex flex-wrap items-center gap-3">
                      <label className="text-xs text-slate-600 flex items-center gap-2">
                        <span>Club:</span>
                        <select
                          value={whatIfTeamId}
                          onChange={(e) => setWhatIfTeamId(Number(e.target.value))}
                          className="px-2.5 py-1.5 rounded-lg bg-white border border-slate-200 text-xs font-medium text-slate-900"
                        >
                          {[...data.teams]
                            .sort((a, b) => a.shortName.localeCompare(b.shortName))
                            .map((t) => (
                              <option key={t.id} value={t.id}>
                                {t.shortName} — {t.name}
                              </option>
                            ))}
                        </select>
                      </label>
                      <span className="text-[11px] text-slate-500">
                        Click a gameweek to toggle Blank (0×) or Double (1.92×):
                      </span>
                    </div>

                    <div className="grid grid-cols-3 sm:grid-cols-6 gap-2">
                      {[0, 1, 2, 3, 4, 5].map((offset) => {
                        const gw = data.nextGW + offset;
                        const key = `${whatIfTeamId}:${gw}`;
                        const cur = whatIfSchedule[key] ?? null;
                        return (
                          <div
                            key={gw}
                            className="rounded-xl bg-white/90 border border-slate-200/80 p-2 text-center space-y-1.5"
                          >
                            <div className="text-[11px] font-mono font-semibold text-slate-700">GW{gw}</div>
                            <div className="flex gap-1 justify-center">
                              <button
                                type="button"
                                onClick={() => onUpdateWhatIf(whatIfTeamId, gw, cur === 'blank' ? null : 'blank')}
                                className={`flex-1 py-1 rounded text-[10px] font-mono font-semibold transition-colors ${
                                  cur === 'blank'
                                    ? 'bg-rose-600 text-white'
                                    : 'bg-slate-100 text-slate-600 hover:bg-rose-50 hover:text-rose-700'
                                }`}
                              >
                                BGW
                              </button>
                              <button
                                type="button"
                                onClick={() => onUpdateWhatIf(whatIfTeamId, gw, cur === 'double' ? null : 'double')}
                                className={`flex-1 py-1 rounded text-[10px] font-mono font-semibold transition-colors ${
                                  cur === 'double'
                                    ? 'bg-[#37003C] text-[#00FF87]'
                                    : 'bg-slate-100 text-slate-600 hover:bg-[#37003C]/10 hover:text-[#37003C]'
                                }`}
                              >
                                DGW
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {whatIfCount > 0 && (
                      <div className="flex flex-wrap items-center gap-1.5 pt-1 text-[11px] font-mono">
                        {Object.entries(whatIfSchedule).map(([k, mode]) => {
                          const [tidStr, gwStr] = k.split(':');
                          const club = data.teams.find((t) => t.id === Number(tidStr))?.shortName ?? `T${tidStr}`;
                          return (
                            <button
                              key={k}
                              type="button"
                              onClick={() => onUpdateWhatIf(Number(tidStr), Number(gwStr), null)}
                              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] ${
                                mode === 'blank'
                                  ? 'bg-rose-50 border-rose-200 text-rose-800'
                                  : 'bg-emerald-50 border-emerald-200 text-emerald-800'
                              }`}
                            >
                              <span>
                                {club} GW{gwStr}: {mode === 'blank' ? 'BGW' : 'DGW'}
                              </span>
                              <X className="w-2.5 h-2.5" />
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            <div className="liquid-glass rounded-3xl overflow-hidden">
            <div className="px-6 py-4 border-b border-slate-200/60 flex flex-wrap items-start justify-between gap-4">
              <div>
                <h3 className="text-base font-semibold text-slate-900">
                  Multi-GW Transfer Packages ({activeRecs.horizonGWs ?? 6}-GW Horizon)
                  {activeRecs.solverEngine === 'milp' && (
                    <span className="ml-2 text-[10px] font-mono font-semibold px-1.5 py-0.5 rounded bg-[#37003C]/10 text-[#37003C]">
                      HiGHS MILP{(activeRecs.solverGap ?? 0) > 1e-4 ? ` · gap ${((activeRecs.solverGap ?? 0) * 100).toFixed(1)}%` : ''}
                    </span>
                  )}
                  {activeRecs.solverEngine === 'heuristic_fallback' && (
                    <span className="ml-2 text-[10px] font-mono font-semibold px-1.5 py-0.5 rounded bg-amber-100 text-amber-800">
                      Heuristic fallback
                    </span>
                  )}
                  {hasScenario && (
                    <span className="ml-2 text-xs font-mono font-medium text-[#37003C]">
                      · Preview
                    </span>
                  )}
                </h3>
                <p className="text-xs text-slate-500 mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5">
                  <span>
                    Bank: £{(parsedBankOverride ?? activeRecs.bank).toFixed(1)}m{' '}
                    <span className="font-mono text-[10px] px-1 rounded bg-slate-100 text-slate-600">
                      {parsedBankOverride !== null ? 'manual' : managerData?.bankSource ?? 'reconstructed'}
                    </span>
                  </span>
                  <span>
                    FTs: {parsedFtOverride ?? activeRecs.freeTransfers}/5{' '}
                    <span className="font-mono text-[10px] px-1 rounded bg-slate-100 text-slate-600">
                      {parsedFtOverride !== null ? 'manual' : managerData?.ftSource ?? 'reconstructed'}
                    </span>
                  </span>
                  <span>· Auto-sub EV +{activeRecs.autoSubExpectedPts.toFixed(2)}</span>
                  {activeRecs.shadowBankPlusHalfM !== null && activeRecs.shadowBankPlusHalfM !== undefined && (
                    <span className="font-mono text-[10px] text-slate-600">
                      · +£0.5m ITB ≈ +{activeRecs.shadowBankPlusHalfM.toFixed(1)} xPts
                    </span>
                  )}
                </p>
              </div>
              <div className="flex items-center gap-3 shrink-0">
                <button
                  type="button"
                  onClick={() => setMoneyOverrideOpen((v) => !v)}
                  className="px-2.5 py-1 rounded-lg bg-white/80 border border-slate-200 text-[11px] font-medium text-slate-700 hover:text-[#37003C]"
                >
                  {moneyOverrideOpen ? 'Hide Overrides' : 'Edit Bank / FT / Sell'}
                </button>
                <div className="text-right font-mono tabular-nums">
                  <div className={`text-base font-semibold ${activeRecs.netGain5GW > 0 ? 'text-emerald-700' : 'text-slate-600'}`}>
                    {activeRecs.netGain5GW > 0 ? `+${activeRecs.netGain5GW.toFixed(1)}` : '0.0'} xPts
                  </div>
                  <div className="text-[10px] text-slate-500">best {activeRecs.horizonGWs ?? 6}-GW net</div>
                </div>
              </div>
            </div>

            {moneyOverrideOpen && (
              <div className="px-6 py-4 border-b border-slate-200/60 bg-slate-50/70 space-y-3 text-xs">
                <div className="flex flex-wrap items-center gap-3">
                  <label className="flex items-center gap-1.5 text-slate-700">
                    <span>Bank (£m)</span>
                    <input
                      type="number"
                      step="0.1"
                      min="0"
                      value={bankOverride}
                      onChange={(e) => setBankOverride(e.target.value)}
                      placeholder={String(managerData ? managerData.bank : customBank)}
                      className="w-20 px-2 py-1 rounded-lg bg-white border border-slate-200 font-mono text-xs tabular-nums"
                    />
                  </label>
                  <label className="flex items-center gap-1.5 text-slate-700">
                    <span>Free Transfers</span>
                    <input
                      type="number"
                      step="1"
                      min="0"
                      max="5"
                      value={ftOverride}
                      onChange={(e) => setFtOverride(e.target.value)}
                      placeholder={String(activeRecs.freeTransfers)}
                      className="w-16 px-2 py-1 rounded-lg bg-white border border-slate-200 font-mono text-xs tabular-nums"
                    />
                  </label>
                  {hasMoneyOverrides && (
                    <button
                      type="button"
                      onClick={() => {
                        setBankOverride('');
                        setFtOverride('');
                        setSellPriceOverrides({});
                      }}
                      className="text-[11px] font-medium text-rose-700 hover:underline"
                    >
                      Reset overrides
                    </button>
                  )}
                </div>
                {managerData && (
                  <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2">
                    {managerData.picks.map((pk) => {
                      const pl = data.players.find((x) => x.id === pk.element);
                      if (!pl) return null;
                      const src = sellPriceOverrides[pk.element]?.trim()
                        ? 'manual'
                        : pk.priceSource ?? 'reconstructed';
                      return (
                        <label
                          key={pk.element}
                          className="rounded-lg bg-white border border-slate-200/80 px-2 py-1.5 flex flex-col gap-1"
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-[11px] font-medium text-slate-800 truncate">{pl.webName}</span>
                            <span className="font-mono text-[9px] text-slate-500">{src}</span>
                          </div>
                          <input
                            type="number"
                            step="0.1"
                            min="3.5"
                            placeholder={pk.sellingPrice.toFixed(1)}
                            value={sellPriceOverrides[pk.element] ?? ''}
                            onChange={(e) =>
                              setSellPriceOverrides((prev) => ({ ...prev, [pk.element]: e.target.value }))
                            }
                            aria-label={`Selling price for ${pl.webName}`}
                            className="w-full px-1.5 py-0.5 rounded bg-slate-50 border border-slate-200 font-mono text-[11px] tabular-nums"
                          />
                        </label>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {managerData?.restoredFromFreeHit && (
              <div className="px-6 py-2.5 border-b border-amber-200 bg-amber-50/70 text-[11px] text-amber-900">
                Restored your permanent squad and bank from the gameweek before your GW{managerData.lastFreeHitGw} Free Hit.
              </div>
            )}

            {planApplyMsg && (
              <div className="px-6 py-2 border-b border-emerald-200 bg-emerald-50 text-[11px] text-emerald-800 flex items-center justify-between">
                <span>{planApplyMsg}</span>
                <button type="button" onClick={() => setPlanApplyMsg(null)} aria-label="Dismiss notice">
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {activeRecs.solverEngine === 'heuristic_fallback' && (
              <div className="px-6 py-2.5 border-b border-amber-200 bg-amber-50 text-[11px] text-amber-900">
                <strong>Fallback solver used:</strong>{' '}
                {activeRecs.solverFallbackReason ?? 'The exact HiGHS MILP optimizer could not complete; showing heuristic plans instead.'}
              </div>
            )}

            {activeRecs.transferPackages && activeRecs.transferPackages.length > 0 ? (
              <div className="px-6 py-4 border-b border-slate-200/60 bg-white/35 grid grid-cols-1 md:grid-cols-2 gap-3">
                {activeRecs.transferPackages.slice(0, 4).map((pkg, idx) => {
                  const isTop = idx === 0;
                  const sellById = new Map(pkg.sells.map((s) => [s.playerId, s]));
                  const buyById = new Map(pkg.buys.map((b) => [b.playerId, b]));
                  const canApply = Boolean(managerData && onAddPendingTransfer && pkg.buys.length > 0);
                  const gapTag =
                    pkg.solverStatus === 'optimal' && pkg.solverGap <= 1e-4
                      ? 'optimal'
                      : pkg.solverStatus === 'heuristic'
                        ? 'heuristic'
                        : `gap ${(pkg.solverGap * 100).toFixed(1)}%`;

                  return (
                    <div
                      key={`${pkg.gw}-${idx}-${pkg.buys.map((b) => b.playerId).join(',')}`}
                      className={`rounded-2xl p-3.5 border text-xs space-y-2 ${
                        isTop
                          ? 'bg-[#37003C]/[0.05] border-[#37003C]/25'
                          : 'bg-white/75 border-slate-200/70'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span
                            className={`font-mono text-[10px] font-semibold px-1.5 py-0.5 rounded ${
                              isTop ? 'bg-[#37003C] text-[#00FF87]' : 'bg-slate-200 text-slate-700'
                            }`}
                          >
                            {isTop ? 'Recommended' : `Option ${idx + 1}`}
                          </span>
                          {pkg.chipPlayed && (
                            <span className="font-mono text-[10px] font-semibold px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-800">
                              {pkg.chipPlayed === 'wildcard' ? 'WC' : pkg.chipPlayed === 'freehit' ? 'FH' : pkg.chipPlayed === 'bboost' ? 'BB' : 'TC'}
                            </span>
                          )}
                          {pkg.isCloseCall && (
                            <span className="font-mono text-[10px] font-semibold px-1.5 py-0.5 rounded bg-amber-100 text-amber-800">
                              Close call
                            </span>
                          )}
                          <span className="font-mono text-[10px] text-slate-500">{gapTag}</span>
                        </div>
                        <span
                          className={`font-mono font-semibold tabular-nums ${
                            pkg.gainVsRoll > 0 ? 'text-emerald-700' : 'text-slate-600'
                          }`}
                        >
                          {pkg.gainVsRoll > 0 ? '+' : ''}
                          {pkg.gainVsRoll.toFixed(1)} net
                        </span>
                      </div>

                      <div className="font-semibold text-slate-900 leading-snug">{pkg.label}</div>

                      {pkg.moveRoles.length > 0 && (
                        <div className="space-y-1">
                          {pkg.moveRoles.map((mr) => {
                            const outP = data.players.find((p) => p.id === mr.outPlayerId);
                            const inP = data.players.find((p) => p.id === mr.inPlayerId);
                            const s = sellById.get(mr.outPlayerId);
                            const b = buyById.get(mr.inPlayerId);
                            if (!outP || !inP || !s || !b) return null;
                            return (
                              <div
                                key={`${mr.outPlayerId}-${mr.inPlayerId}`}
                                className="flex flex-wrap items-center justify-between gap-1.5 rounded-lg bg-white/90 border border-slate-200/60 px-2 py-1"
                              >
                                <div className="flex items-center gap-1.5 min-w-0">
                                  <span
                                    className={`font-mono text-[9px] font-semibold uppercase px-1 py-0.5 rounded ${
                                      mr.role === 'funder'
                                        ? 'bg-amber-100 text-amber-800'
                                        : mr.role === 'upgrade'
                                          ? 'bg-emerald-100 text-emerald-800'
                                          : 'bg-slate-100 text-slate-700'
                                    }`}
                                  >
                                    {mr.role}
                                  </span>
                                  <span className="truncate font-medium text-slate-800">
                                    {outP.webName} → {inP.webName}
                                  </span>
                                </div>
                                <span className="font-mono text-[10px] text-slate-500 tabular-nums">
                                  £{s.sellPrice.toFixed(1)}m ({s.source}) → £{b.price.toFixed(1)}m
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      )}

                      <div className="font-mono text-[10px] text-slate-500 tabular-nums">
                        FT: {pkg.freeUsed} · Hits: {pkg.hits > 0 ? `-${pkg.hits * 4}` : '0'} · Bank: £{pkg.bankBefore.toFixed(1)}m → £{pkg.bankAfter.toFixed(1)}m · Win: {Math.round(pkg.winRate * 100)}%
                        {pkg.robustnessPct !== undefined ? ` · Robust: ${Math.round(pkg.robustnessPct)}%` : ''}
                      </div>

                      <p className="text-[11px] text-slate-600 leading-snug">{pkg.explanation}</p>

                      {pkg.provisionalWeeks && pkg.provisionalWeeks.length > 0 && (
                        <div className="text-[10px] font-mono text-slate-500">
                          Provisional later GWs:{' '}
                          {pkg.provisionalWeeks
                            .map((pw) => `GW${pw.gw} (${pw.buys.length} move${pw.buys.length === 1 ? '' : 's'})`)
                            .join(' · ')}
                        </div>
                      )}

                      {pkg.priceRiskWarnings.length > 0 && (
                        <div className="text-[10px] text-amber-800 bg-amber-50 border border-amber-200/70 rounded-lg px-2 py-1">
                          {pkg.priceRiskWarnings[0]}
                        </div>
                      )}

                      {canApply && (
                        <button
                          type="button"
                          onClick={() => {
                            if (!managerData || !onAddPendingTransfer) return;
                            const staged = buildPendingTransfersFromPackage({
                              entryId: managerData.entryId,
                              targetGW: pkg.gw,
                              sells: pkg.sells,
                              buys: pkg.buys,
                              moveRoles: pkg.moveRoles,
                            });
                            for (const tr of staged) onAddPendingTransfer(tr);
                            setPlanApplyMsg(
                              `Staged ${staged.length} week-0 transfer${staged.length === 1 ? '' : 's'} for GW${pkg.gw}.`,
                            );
                          }}
                          className="liquid-btn w-full py-1.5 rounded-lg bg-[#37003C] text-[#00FF87] text-[11px] font-semibold hover:opacity-95"
                        >
                          Apply plan ({pkg.buys.length} move{pkg.buys.length === 1 ? '' : 's'})
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            ) : (
              activeRecs.multiGwPlans && activeRecs.multiGwPlans.length > 0 && (
                <div className="px-6 py-4 border-b border-slate-200/60 bg-white/35 grid grid-cols-1 md:grid-cols-3 gap-3">
                  {activeRecs.multiGwPlans.map((plan) => (
                    <div
                      key={plan.rank}
                      className={`rounded-2xl p-3.5 border text-xs space-y-1.5 ${
                        plan.rank === 1
                          ? 'bg-[#37003C]/[0.05] border-[#37003C]/25'
                          : 'bg-white/70 border-slate-200/70'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className={`font-mono text-[10px] font-semibold px-1.5 py-0.5 rounded ${plan.rank === 1 ? 'bg-[#37003C] text-[#00FF87]' : 'bg-slate-200 text-slate-700'}`}>
                          {plan.rank === 1 ? 'Best' : `Alt #${plan.rank}`}
                        </span>
                        <span className={`font-mono font-semibold tabular-nums ${plan.netGain5GW > 0 ? 'text-emerald-700' : 'text-slate-600'}`}>
                          {plan.netGain5GW > 0 ? `+${plan.netGain5GW.toFixed(1)}` : plan.netGain5GW.toFixed(1)} net
                        </span>
                      </div>
                      <div className="font-semibold text-slate-900 leading-snug">{plan.label}</div>
                      <div className="font-mono text-[10px] text-slate-500 tabular-nums">
                        FT: {plan.freeTransfersUsed} · Hits: {plan.hitsTaken > 0 ? `-${plan.hitCost}` : '0'} · Bank: £{plan.bankRemaining.toFixed(1)}m · Risk: {Math.round(plan.minutesRiskAvg * 100)}%
                      </div>
                    </div>
                  ))}
                </div>
              )
            )}

            {activeRecs.transferSuggestions.length === 0 ? (
              <div className="p-8 flex items-start gap-3 text-emerald-800 bg-emerald-50/40">
                <CheckCircle2 className="w-5 h-5 shrink-0 mt-0.5" />
                <div>
                  <div className="text-sm font-semibold">No clear upgrade recommended — roll your Free Transfer</div>
                  <p className="text-xs text-emerald-700 mt-1">
                    No single transfer clears the expected points gain threshold inside your current budget and club caps.
                  </p>
                </div>
              </div>
            ) : (
              <div className="divide-y divide-slate-200/50">
                {activeRecs.recommendRoll && (
                  <div className="px-6 py-3 bg-emerald-50/60 text-xs text-emerald-800 flex items-center gap-2">
                    <CheckCircle2 className="w-4 h-4 shrink-0" />
                    <span>
                      No transfer package clears your {activeRecs.horizonGWs ?? 6}-GW gain bar after accounting for Free Transfer option value — consider rolling your FT.
                    </span>
                  </div>
                )}
                {activeRecs.transferSuggestions.map((sg) => (
                  <div key={sg.rank} className="px-6 py-4 space-y-2 hover:bg-white/40 transition-colors">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex flex-wrap items-center gap-2.5">
                        <span className="font-mono text-xs text-slate-400 tabular-nums">0{sg.rank}.</span>
                        <button
                          type="button"
                          onClick={() => onSelectPlayer(sg.outPlayer)}
                          className="text-left px-2.5 py-1 rounded-lg bg-rose-50 border border-rose-200/70 hover:border-rose-300 transition-colors"
                        >
                          <div className="text-xs font-semibold text-rose-800">{sg.outPlayer.webName}</div>
                          <div className="text-[10px] font-mono text-rose-600 tabular-nums">
                            £{sg.outPlayer.price.toFixed(1)}m · {sg.outPlayer.rating10.toFixed(1)}/10
                          </div>
                        </button>
                        <ArrowRight className="w-4 h-4 text-slate-400 shrink-0" />
                        <button
                          type="button"
                          onClick={() => onSelectPlayer(sg.inPlayer)}
                          className="text-left px-2.5 py-1 rounded-lg bg-emerald-50 border border-emerald-200/70 hover:border-emerald-300 transition-colors"
                        >
                          <div className="text-xs font-semibold text-emerald-800">{sg.inPlayer.webName}</div>
                          <div className="text-[10px] font-mono text-emerald-700 tabular-nums">
                            {sg.inPlayer.teamShort} · £{sg.inPlayer.price.toFixed(1)}m · {sg.inPlayer.rating10.toFixed(1)}/10
                          </div>
                        </button>
                      </div>

                      <div className="text-right font-mono tabular-nums">
                        <div className="text-sm font-semibold text-emerald-700">
                          {sg.delta5GwXPts >= 0 ? '+' : ''}
                          {sg.delta5GwXPts.toFixed(1)} {activeRecs.horizonGWs ?? 6}-GW
                        </div>
                        <div className="text-[11px] text-slate-500">
                          {sg.deltaNextGwXPts >= 0 ? '+' : ''}
                          {sg.deltaNextGwXPts.toFixed(1)} next · {sg.priceDelta >= 0 ? '+' : ''}£{sg.priceDelta.toFixed(1)}m
                        </div>
                      </div>
                    </div>
                    <p className="text-xs text-slate-600 pl-7">{sg.rationale}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
          </div>
        </section>
      ) : (
        <div className="liquid-glass rounded-3xl p-10 text-center space-y-3">
          <div className="text-base font-semibold text-slate-900">Connect your FPL squad to unlock tactical pitch & transfer plans</div>
          <p className="text-xs text-slate-500 max-w-md mx-auto">
            Paste your official FPL entry ID or URL above, upload a JSON squad export, or load a high-ownership template XI to test the optimizer immediately.
          </p>
          <button
            type="button"
            onClick={handleLoadTemplate}
            className="liquid-btn liquid-glass-plum px-5 py-2.5 rounded-xl text-xs font-semibold text-white inline-flex items-center gap-2 mt-1"
          >
            <Users className="w-3.5 h-3.5 text-[#00FF87]" />
            <span>Load High-Ownership Template XI</span>
          </button>
        </div>
      )}

      {/* 5b. Inline Squad Captain Picker (My Squad Only) */}
      {activeRecs && activeCaptainsSquad && (
        <CaptainView
          nextGW={data.nextGW}
          teamName={managerData ? managerData.teamName : 'Custom Squad'}
          bundle={activeCaptainsSquad}
          onSelectPlayer={onSelectPlayer}
        />
      )}

      {/* 6. Classic Mini-League Integration */}
      <section className="liquid-glass rounded-3xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200/60 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Trophy className="w-4 h-4 text-[#37003C]" />
            <h3 className="text-base font-semibold text-slate-900">Classic Mini-League Standings</h3>
            {leagueData && (
              <span className="text-xs text-slate-500">· {leagueData.leagueName}</span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {managerData && managerData.classicLeagues.length > 0 && (
              <select
                value={leagueIdInput}
                onChange={(e) => loadLeague(e.target.value)}
                aria-label="Select manager classic league"
                className="px-3 py-1.5 rounded-xl bg-white/80 border border-slate-200 text-xs text-slate-800 max-w-[220px]"
              >
                {managerData.classicLeagues.map((l) => (
                  <option key={l.id} value={l.id}>
                    {l.name}
                  </option>
                ))}
              </select>
            )}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                loadLeague(leagueIdInput);
              }}
              className="flex items-center gap-2"
            >
              <input
                type="text"
                value={leagueIdInput}
                onChange={(e) => setLeagueIdInput(e.target.value)}
                placeholder="League ID (e.g. 314)"
                aria-label="Classic league ID"
                className="w-32 px-3 py-1.5 rounded-xl bg-white/80 border border-slate-200 text-xs font-mono tabular-nums"
              />
              <button
                type="submit"
                disabled={loadingLeague}
                className="liquid-btn px-3.5 py-1.5 rounded-xl bg-[#37003C] text-white text-xs font-medium inline-flex items-center gap-1.5 disabled:opacity-60 whitespace-nowrap"
              >
                {loadingLeague && <Loader2 className="w-3 h-3 animate-spin" />}
                <span>Load League</span>
              </button>
            </form>
          </div>
        </div>

        {leagueError && (
          <div className="m-4 rounded-xl bg-rose-50 border border-rose-200 px-4 py-2.5 text-xs text-rose-700 flex items-center justify-between">
            <span>{leagueError}</span>
            <button type="button" onClick={() => setLeagueError(null)} aria-label="Dismiss error">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {leagueData ? (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-slate-500 border-b border-slate-200/60 bg-white/40">
                <tr>
                  <th className="text-left pl-6 pr-2 py-3 font-medium">Rank</th>
                  <th className="text-left px-3 py-3 font-medium">Team</th>
                  <th className="text-left px-3 py-3 font-medium">Manager</th>
                  <th className="text-right px-3 py-3 font-medium">GW Pts</th>
                  <th className="text-right pl-3 pr-6 py-3 font-medium">Total Pts</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/50">
                {leagueData.standings.map((row) => {
                  const isMe = managerData?.entryId === row.entryId;
                  const diff = row.lastRank - row.rank;
                  return (
                    <tr
                      key={row.entryId}
                      onClick={() => handleLoadManager(String(row.entryId))}
                      className={`cursor-pointer transition-colors ${
                        isMe ? 'bg-[#37003C]/5 font-medium' : 'hover:bg-[#37003C]/[0.03]'
                      }`}
                    >
                      <td className="pl-6 pr-2 py-2.5 font-mono tabular-nums whitespace-nowrap">
                        <span className="text-slate-900">{row.rank.toLocaleString()}</span>
                        {diff > 0 && <span className="ml-1.5 text-[10px] text-emerald-700">▲{diff}</span>}
                        {diff < 0 && <span className="ml-1.5 text-[10px] text-rose-700">▼{Math.abs(diff)}</span>}
                      </td>
                      <td className="px-3 py-2.5 text-slate-900">{row.entryName}</td>
                      <td className="px-3 py-2.5 text-slate-600">{row.playerName}</td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-700">{row.eventTotal}</td>
                      <td className="pl-3 pr-6 py-2.5 text-right font-mono font-semibold text-[#37003C] tabular-nums">
                        {row.total.toLocaleString()}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="p-8 text-center text-xs text-slate-500">
            Load your FPL squad above or enter a Classic League ID (try <span className="font-mono text-[#37003C]">314</span> for the Overall league) to inspect standings and scout rival squads.
          </div>
        )}
      </section>
    </div>
  );
}
