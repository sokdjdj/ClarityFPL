import { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Loader2, X, AlertTriangle, Calendar, History, RotateCcw, SlidersHorizontal } from 'lucide-react';
import type { ManualPlayerOverride, PlayerDetailData, PlayerPrediction } from '../types/fpl';
import { FdrBadge } from './FdrBadge';

interface PlayerDetailDrawerProps {
  player: PlayerPrediction | null;
  nextGW: number;
  override?: ManualPlayerOverride | null;
  onSetOverride?: (playerId: number, ov: ManualPlayerOverride) => void;
  onResetOverride?: (playerId: number) => void;
  onClose: () => void;
}

const OVERRIDE_PRESETS: Array<{ label: string; pStart: number; expectedMinutes: number }> = [
  { label: 'Likely Start', pStart: 0.9, expectedMinutes: 84 },
  { label: 'Rotation Risk', pStart: 0.55, expectedMinutes: 52 },
  { label: 'Cameo Only', pStart: 0.25, expectedMinutes: 22 },
  { label: 'Ruled Out', pStart: 0, expectedMinutes: 0 },
];

export function PlayerDetailDrawer({
  player,
  nextGW,
  override,
  onSetOverride,
  onResetOverride,
  onClose,
}: PlayerDetailDrawerProps) {
  const [detail, setDetail] = useState<PlayerDetailData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const playerId = player?.id ?? null;

  useEffect(() => {
    if (!playerId) {
      setDetail(null);
      setError(null);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);
    setDetail(null);

    fetch(`/api/fpl/player/${playerId}`)
      .then(async (res) => {
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          throw new Error(body.error ?? `Failed to load player history (${res.status})`);
        }
        return (await res.json()) as PlayerDetailData;
      })
      .then((data) => {
        if (!cancelled) setDetail(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err?.message ?? 'Could not load player history.');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [playerId]);

  useEffect(() => {
    if (!player) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [player, onClose]);

  const signed = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;

  return (
    <AnimatePresence>
      {player && (
        <div className="fixed inset-0 z-50 flex justify-end" role="dialog" aria-modal="true" aria-label={`${player.webName} details`}>
          <motion.button
            type="button"
            aria-label="Close player drawer"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.16 }}
            onClick={onClose}
            className="absolute inset-0 bg-slate-900/25 backdrop-blur-xs cursor-default"
          />

          <motion.aside
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{ type: 'spring', stiffness: 360, damping: 36 }}
            className="relative z-10 w-full max-w-2xl h-full bg-white/88 backdrop-blur-2xl border-l border-white/80 shadow-2xl flex flex-col overflow-hidden"
          >
            {/* Plum Glass Header */}
            <div className="liquid-glass-plum px-6 py-5 text-white shrink-0">
              <div className="flex items-start justify-between gap-4">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-white/80 font-mono tabular-nums">
                    <span>{player.teamShort}</span>
                    <span aria-hidden="true">·</span>
                    <span>{player.position}</span>
                    <span aria-hidden="true">·</span>
                    <span>£{player.price.toFixed(1)}m</span>
                    <span aria-hidden="true">·</span>
                    <span>{player.ownershipPct.toFixed(1)}% owned</span>
                    <span aria-hidden="true">·</span>
                    <span className="text-[#00FF87] font-semibold">Rating {player.rating10.toFixed(1)}/10</span>
                  </div>
                  <h2 className="text-2xl font-semibold tracking-tight mt-1 truncate">{player.fullName}</h2>
                  {player.news && (
                    <div className="mt-2 inline-flex items-center gap-1.5 text-xs font-medium text-[#00FF87]">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                      <span>{player.news} ({player.chanceOfPlaying}% fit)</span>
                    </div>
                  )}
                </div>
                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Close details"
                  className="liquid-btn p-2 rounded-xl bg-white/10 hover:bg-white/20 text-white shrink-0"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            {/* Scrollable Drawer Body */}
            <div className="flex-1 overflow-y-auto p-6 space-y-6">
              {/* Next GW Headline & Breakdown Grid */}
              <section className="space-y-3">
                <div className="flex items-baseline justify-between gap-3">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">GW{nextGW} Projection Breakdown</h3>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Play <span className="font-mono tabular-nums">{Math.round(player.pPlay * 100)}%</span>
                      {' · '}60+ <span className="font-mono tabular-nums">{Math.round(player.p60Plus * 100)}%</span>
                      {' · '}10k Sim ~85% interval (p10–p90) <span className="font-mono tabular-nums">{player.intervalLow.toFixed(1)}–{player.intervalHigh.toFixed(1)}</span>
                    </p>
                  </div>
                  <div className="text-right shrink-0">
                    <div className="text-3xl font-semibold font-mono text-[#37003C] tabular-nums leading-none">
                      {player.nextGwXPts.toFixed(2)}
                    </div>
                    <div className="text-[11px] text-slate-500 mt-1">expected pts</div>
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                  {[
                    { label: 'Appearance', sub: `${player.expectedMinutes.toFixed(0)} xMins`, val: player.breakdown.appearance },
                    { label: 'xGoals (/90)', sub: `${player.xGPer90.toFixed(2)} xG/90`, val: player.breakdown.xG },
                    { label: 'xAssists (/90)', sub: `${player.xAPer90.toFixed(2)} xA/90`, val: player.breakdown.xA },
                    { label: 'xCS & GC', sub: `${player.xGCPer90.toFixed(2)} xGC/90`, val: player.breakdown.xCS },
                    {
                      label: 'Def. Contrib.',
                      sub: player.position === 'GKP' ? 'N/A for GKP' : `${Math.round(player.defConProb * 100)}% prob (+2)`,
                      val: player.breakdown.defCon,
                    },
                    { label: 'Bonus & Saves', sub: `${player.bpsPer90.toFixed(1)} BPS/90`, val: player.breakdown.bonusSaves },
                    { label: 'Cards', sub: `${player.yellowCards} YC / ${player.redCards} RC`, val: player.breakdown.cardsMomentum },
                  ].map((item) => (
                    <div key={item.label} className="liquid-glass-subtle rounded-xl p-3">
                      <div className="text-[11px] text-slate-500">{item.label}</div>
                      <div
                        className={`text-sm font-mono font-semibold tabular-nums mt-0.5 ${
                          item.val > 0.01 ? 'text-emerald-700' : item.val < -0.01 ? 'text-rose-700' : 'text-slate-700'
                        }`}
                      >
                        {signed(item.val)}
                      </div>
                      <div className="text-[11px] text-slate-500 font-mono truncate mt-0.5">{item.sub}</div>
                    </div>
                  ))}
                </div>

                {/* Context Strip */}
                <div className="rounded-xl bg-slate-900/[0.035] border border-slate-200/70 px-3.5 py-2.5 grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] font-mono text-slate-600 tabular-nums">
                  <span>Next: {player.nextOpponentLabel}</span>
                  <span>Opp Mult: {player.opponentStrengthMult.toFixed(2)}x</span>
                  <span>Blank ≤2: {Math.round(player.pBlank2OrLess * 100)}%</span>
                  <span>Haul 10+: {Math.round(player.pHaul10Plus * 100)}%</span>
                  <span>Cons ≥4: {player.consistencyPct}%</span>
                  <span>Fitness: {player.teamFitnessScore}/100</span>
                  <span className="truncate">Set Pieces: {player.setPieceRoles.length ? player.setPieceRoles.join(', ') : 'None'}</span>
                  <span>Prior: {player.matchMethod === 'code' ? 'Code match' : player.matchMethod === 'name' ? 'Name fallback' : 'Current season'}</span>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="liquid-glass-subtle rounded-xl px-4 py-3 flex items-center justify-between">
                    <span className="text-xs text-slate-600">5-GW Projection</span>
                    <span className="text-base font-mono font-semibold text-emerald-700 tabular-nums">
                      {player.fiveGwXPts.toFixed(1)} xPts
                    </span>
                  </div>
                  <div className="liquid-glass-subtle rounded-xl px-4 py-3 flex items-center justify-between">
                    <span className="text-xs text-slate-600">Overall Rating</span>
                    <span className="text-base font-mono font-semibold text-[#37003C] tabular-nums">
                      {player.rating10.toFixed(1)} / 10
                    </span>
                  </div>
                </div>

                {/* Isolated Late Team News Override */}
                {onSetOverride && onResetOverride && (
                  <div className="rounded-2xl bg-slate-50/90 border border-slate-200/80 p-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <SlidersHorizontal className="w-3.5 h-3.5 text-[#37003C]" />
                        <span className="text-xs font-semibold text-slate-900">
                          Late Team News Override (GW{nextGW})
                        </span>
                      </div>
                      {override && (
                        <button
                          type="button"
                          onClick={() => onResetOverride(player.id)}
                          className="inline-flex items-center gap-1 text-[11px] font-medium text-[#37003C] hover:underline"
                        >
                          <RotateCcw className="w-3 h-3" />
                          <span>Reset to Model Default</span>
                        </button>
                      )}
                    </div>

                    <div className="flex flex-wrap gap-1.5">
                      <button
                        type="button"
                        onClick={() => onResetOverride(player.id)}
                        className={`px-2.5 py-1 rounded-lg text-[11px] font-medium transition-colors ${
                          !override
                            ? 'bg-[#37003C] text-[#00FF87]'
                            : 'bg-white border border-slate-200 text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        Model Default
                      </button>
                      {OVERRIDE_PRESETS.map((preset) => {
                        const isSelected =
                          override &&
                          Math.abs(override.pStart - preset.pStart) < 0.02 &&
                          Math.abs(override.expectedMinutes - preset.expectedMinutes) <= 2;
                        return (
                          <button
                            key={preset.label}
                            type="button"
                            onClick={() =>
                              onSetOverride(player.id, {
                                pStart: preset.pStart,
                                expectedMinutes: preset.expectedMinutes,
                                presetLabel: preset.label,
                              })
                            }
                            className={`px-2.5 py-1 rounded-lg text-[11px] font-medium transition-colors ${
                              isSelected
                                ? 'bg-[#37003C] text-[#00FF87]'
                                : 'bg-white border border-slate-200 text-slate-600 hover:text-slate-900'
                            }`}
                          >
                            {preset.label}
                          </button>
                        );
                      })}
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                      <label className="space-y-1 text-[11px] text-slate-600">
                        <div className="flex justify-between font-mono tabular-nums">
                          <span>Start Probability</span>
                          <span className="font-semibold text-slate-900">
                            {Math.round((override?.pStart ?? player.pStart) * 100)}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          step={5}
                          value={Math.round((override?.pStart ?? player.pStart) * 100)}
                          onChange={(e) => {
                            const pStart = Number(e.target.value) / 100;
                            const estMins = pStart <= 0 ? 0 : Math.round(Math.min(90, Math.max(12, pStart * 86 + (1 - pStart) * 15)));
                            onSetOverride(player.id, {
                              pStart,
                              expectedMinutes: override ? (pStart === 0 ? 0 : override.expectedMinutes || estMins) : estMins,
                            });
                          }}
                          className="w-full accent-[#37003C]"
                        />
                      </label>
                      <label className="space-y-1 text-[11px] text-slate-600">
                        <div className="flex justify-between font-mono tabular-nums">
                          <span>Expected Minutes</span>
                          <span className="font-semibold text-slate-900">
                            {Math.round(override?.expectedMinutes ?? player.expectedMinutes)}m
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={90}
                          step={5}
                          value={Math.round(override?.expectedMinutes ?? player.expectedMinutes)}
                          onChange={(e) => {
                            const expectedMinutes = Number(e.target.value);
                            const pStart =
                              expectedMinutes <= 0
                                ? 0
                                : override
                                  ? override.pStart
                                  : Math.min(0.95, Math.max(0.1, expectedMinutes / 86));
                            onSetOverride(player.id, { pStart, expectedMinutes });
                          }}
                          className="w-full accent-[#37003C]"
                        />
                      </label>
                    </div>

                    {player.isManualOverride && player.originalNextGwXPts !== undefined && (
                      <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-slate-200/80 text-[11px] font-mono tabular-nums">
                        <span className="text-slate-500">
                          Model Original: {player.originalNextGwXPts.toFixed(2)} xPts ({(player.originalExpectedMinutes ?? 0).toFixed(0)}m)
                        </span>
                        <span className="font-semibold text-[#37003C]">
                          Adjusted: {player.nextGwXPts.toFixed(2)} xPts ({player.expectedMinutes.toFixed(0)}m)
                        </span>
                      </div>
                    )}

                    <p className="text-[11px] text-slate-500">
                      Saved locally in your browser for GW{nextGW} planning only. Never alters model training, weights, or accuracy records.
                    </p>
                  </div>
                )}
              </section>

              {/* Upcoming Fixtures */}
              <section className="space-y-2.5">
                <div className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                  <Calendar className="w-4 h-4 text-[#37003C]" />
                  <h3>Upcoming Fixtures</h3>
                </div>
                <div className="flex flex-wrap gap-2">
                  {(detail?.fixtures ?? player.nextFixtures).length === 0 ? (
                    <span className="text-xs text-slate-500">No upcoming Premier League fixtures scheduled.</span>
                  ) : (
                    (detail?.fixtures ?? player.nextFixtures).map((fx, idx) => (
                      <div
                        key={`${fx.event ?? 'tbd'}-${fx.opponentId}-${idx}`}
                        className="liquid-glass-subtle rounded-lg px-2.5 py-1.5 flex items-center gap-2 text-xs"
                      >
                        <span className="font-mono text-slate-500 tabular-nums">GW{fx.event ?? '?'}</span>
                        <FdrBadge fdr={fx.fdr} label={`${fx.opponentShort}(${fx.isHome ? 'H' : 'A'})`} />
                      </div>
                    ))
                  )}
                </div>
              </section>

              {loading && (
                <div className="flex items-center justify-center py-8 gap-2 text-xs text-slate-500">
                  <Loader2 className="w-4 h-4 animate-spin text-[#37003C]" />
                  <span>Loading official match log & season history...</span>
                </div>
              )}

              {error && (
                <div className="rounded-xl bg-rose-50/90 border border-rose-200 px-4 py-3 text-xs text-rose-700">
                  {error}
                </div>
              )}

              {!loading && detail && (
                <>
                  {/* Past Seasons */}
                  <section className="space-y-2.5">
                    <div className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                      <History className="w-4 h-4 text-[#37003C]" />
                      <h3>Past Premier League Seasons</h3>
                    </div>
                    {detail.historyPast.length === 0 ? (
                      <div className="liquid-glass-subtle rounded-xl p-4 text-xs text-slate-500">
                        Debut or newly promoted Premier League player — no prior PL seasons on record.
                      </div>
                    ) : (
                      <div className="rounded-xl border border-slate-200/70 overflow-x-auto bg-white/70">
                        <table className="w-full text-xs">
                          <thead className="bg-slate-50/80 text-slate-500 border-b border-slate-200/60">
                            <tr>
                              <th className="text-left px-3 py-2 font-medium">Season</th>
                              <th className="text-right px-2 py-2 font-medium">Mins</th>
                              <th className="text-right px-2 py-2 font-medium">Pts</th>
                              <th className="text-right px-2 py-2 font-medium">G</th>
                              <th className="text-right px-2 py-2 font-medium">A</th>
                              <th className="text-right px-2 py-2 font-medium">CS</th>
                              <th className="text-right px-2 py-2 font-medium">xG</th>
                              <th className="text-right px-2 py-2 font-medium">xA</th>
                              <th className="text-right px-3 py-2 font-medium">End £</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-200/50 font-mono tabular-nums">
                            {detail.historyPast.slice().reverse().map((s) => (
                              <tr key={s.seasonName} className="hover:bg-slate-50/70">
                                <td className="px-3 py-2 text-slate-900 font-medium">{s.seasonName}</td>
                                <td className="px-2 py-2 text-right text-slate-600">{s.minutes}</td>
                                <td className="px-2 py-2 text-right font-semibold text-[#37003C]">{s.totalPoints}</td>
                                <td className="px-2 py-2 text-right text-slate-700">{s.goalsScored}</td>
                                <td className="px-2 py-2 text-right text-slate-700">{s.assists}</td>
                                <td className="px-2 py-2 text-right text-slate-700">{s.cleanSheets}</td>
                                <td className="px-2 py-2 text-right text-slate-600">{s.xG.toFixed(1)}</td>
                                <td className="px-2 py-2 text-right text-slate-600">{s.xA.toFixed(1)}</td>
                                <td className="px-3 py-2 text-right text-slate-600">£{s.endCost.toFixed(1)}m</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </section>

                  {/* Current Season GW Log */}
                  <section className="space-y-2.5">
                    <h3 className="text-sm font-semibold text-slate-900">Current Season Gameweek Log</h3>
                    <div className="rounded-xl border border-slate-200/70 overflow-x-auto max-h-80 overflow-y-auto bg-white/70">
                      <table className="w-full text-xs">
                        <thead className="sticky top-0 bg-slate-50/95 backdrop-blur-sm text-slate-500 border-b border-slate-200/60">
                          <tr>
                            <th className="text-left px-3 py-2 font-medium">GW</th>
                            <th className="text-left px-2 py-2 font-medium">Opp</th>
                            <th className="text-right px-2 py-2 font-medium">Min</th>
                            <th className="text-right px-2 py-2 font-medium">Pts</th>
                            <th className="text-right px-2 py-2 font-medium">G</th>
                            <th className="text-right px-2 py-2 font-medium">A</th>
                            <th className="text-right px-2 py-2 font-medium">DC</th>
                            <th className="text-right px-2 py-2 font-medium">xG</th>
                            <th className="text-right px-2 py-2 font-medium">xA</th>
                            <th className="text-right px-3 py-2 font-medium">BPS</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-200/50 font-mono tabular-nums">
                          {detail.history
                            .slice()
                            .reverse()
                            .map((h, i) => (
                              <tr key={`${h.round}-${h.opponentShort}-${i}`} className="hover:bg-slate-50/70">
                                <td className="px-3 py-2 text-slate-900">{h.round}</td>
                                <td className="px-2 py-2 text-slate-600 whitespace-nowrap">
                                  {h.opponentShort} ({h.wasHome ? 'H' : 'A'})
                                </td>
                                <td className="px-2 py-2 text-right text-slate-600">{h.minutes}</td>
                                <td className="px-2 py-2 text-right font-semibold text-[#37003C]">{h.totalPoints}</td>
                                <td className="px-2 py-2 text-right text-slate-700">{h.goalsScored}</td>
                                <td className="px-2 py-2 text-right text-slate-700">{h.assists}</td>
                                <td className="px-2 py-2 text-right text-slate-700">{h.defCon}</td>
                                <td className="px-2 py-2 text-right text-slate-600">{h.xG.toFixed(2)}</td>
                                <td className="px-2 py-2 text-right text-slate-600">{h.xA.toFixed(2)}</td>
                                <td className="px-3 py-2 text-right text-slate-600">{h.bps}</td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                </>
              )}
            </div>
          </motion.aside>
        </div>
      )}
    </AnimatePresence>
  );
}
