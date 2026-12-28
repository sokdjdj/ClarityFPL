import { useState } from 'react';
import { ArrowDownRight, ArrowRight, ArrowUpRight, Loader2, Sparkles, MessageSquareText } from 'lucide-react';
import type { AiScoutingBrief, DashboardPayload, PlayerPrediction } from '../types/fpl';
import { FdrBadge, FixtureStrip } from '../components/FdrBadge';
import { StatTooltip } from '../components/StatTooltip';
import { formatShortNumber } from '../utils/squadOptimizer';

interface OverviewViewProps {
  data: DashboardPayload;
  onSelectPlayer: (p: PlayerPrediction) => void;
  onNavigate: (tab: string) => void;
}

export function OverviewView({ data, onSelectPlayer, onNavigate }: OverviewViewProps) {
  const [brief, setBrief] = useState<AiScoutingBrief | null>(null);
  const [briefLoading, setBriefLoading] = useState(false);
  const [briefError, setBriefError] = useState<string | null>(null);

  const spotlight = data.players.slice(0, 5);
  const top10 = data.players.slice(0, 10);
  const bestValue = [...data.players]
    .filter((p) => p.status === 'a' && p.chanceOfPlaying >= 75 && p.expectedMinutes >= 55)
    .sort((a, b) => b.ptsPerMillion5GW - a.ptsPerMillion5GW)
    .slice(0, 6);

  const maxSpotlightXPts = Math.max(1, spotlight[0]?.nextGwXPts ?? 1);
  const topProj = spotlight[0];

  const handleGenerateBrief = async () => {
    setBriefLoading(true);
    setBriefError(null);
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 30_000);
    try {
      const res = await fetch('/api/ai/brief', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ window: data.window }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.error ?? 'Failed to generate AI brief.');
      setBrief(body as AiScoutingBrief);
    } catch (err: any) {
      setBriefError(
        err?.name === 'AbortError'
          ? 'AI scouting brief timed out. Please try again.'
          : err?.message ?? 'Could not generate AI scouting brief.',
      );
    } finally {
      window.clearTimeout(timeoutId);
      setBriefLoading(false);
    }
  };

  return (
    <div className="space-y-7">
      {/* 1. 4-Column Liquid Glass KPI Strip */}
      <section className="liquid-glass rounded-3xl grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-slate-200/50 overflow-hidden">
        <div className="p-5">
          <div className="text-xs text-slate-500">Season Progress</div>
          <div className="text-2xl font-semibold font-mono text-slate-900 tabular-nums mt-1.5">
            GW {data.currentCompletedGW} / 38
          </div>
          <div className="text-xs text-slate-500 mt-1">
            {data.seasonLabel} · Next: GW{data.nextGW}
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-500">GW{data.nextGW} Top Projected</div>
          {topProj ? (
            <button
              type="button"
              onClick={() => onSelectPlayer(topProj)}
              className="text-left group mt-1.5 block w-full"
            >
              <div className="text-2xl font-semibold text-[#37003C] group-hover:text-[#4A0052] truncate transition-colors">
                {topProj.webName}
              </div>
              <div className="text-xs text-slate-500 font-mono tabular-nums mt-1">
                {topProj.teamShort} · {topProj.nextGwXPts.toFixed(2)} xPts · £{topProj.price.toFixed(1)}m
              </div>
            </button>
          ) : (
            <div className="text-lg font-medium text-slate-400 mt-2">—</div>
          )}
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-500 flex items-center gap-1">
            <StatTooltip
              label="Validation Accuracy"
              tip="Honest walk-forward out-of-sample evaluation across completed gameweeks. Each GW k model is fitted strictly on GW < k."
            />
          </div>
          <div className="text-2xl font-semibold font-mono text-emerald-700 tabular-nums mt-1.5">
            {data.model.within2Pct.toFixed(1)}%
            <span className="text-xs font-normal text-slate-500 ml-1.5">±2 pts</span>
          </div>
          <div className="text-xs text-slate-500 font-mono tabular-nums mt-1">
            <StatTooltip label={`RMSE ${data.model.rmse.toFixed(2)}`} tip={`Primary error metric. Baseline Last-5 Avg RMSE: ${data.model.baselineRmse.toFixed(2)}.`} />
            {' · '}
            <StatTooltip label={`MedAE ${data.model.medAE.toFixed(2)}`} tip="Median absolute error across active player-fixtures." />
            {' · '}
            <span>
              {data.window === 'recent_3'
                ? 'Last 3 GWs'
                : data.window === 'recent_5'
                  ? 'Last 5 GWs'
                  : data.window === 'recent_8'
                    ? 'Last 8 GWs'
                    : 'Season EWMA'}
            </span>
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-slate-500">Live & Post-GW Sync</div>
          {data.isLiveGWInProgress ? (
            <>
              <div className="text-2xl font-semibold font-mono text-amber-700 tabular-nums mt-1.5">
                GW {data.liveGWNumber} ({data.liveFixturesFinished}/{data.liveFixturesTotal})
              </div>
              <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                {data.liveFixturesInPlay > 0 ? `${data.liveFixturesInPlay} live · ` : ''}
                {data.liveFixturesUpcoming > 0 ? `${data.liveFixturesUpcoming} upcoming · ` : ''}
                {data.liveActivePlayers} played
              </div>
            </>
          ) : (
            <>
              <div className="text-2xl font-semibold font-mono text-emerald-700 tabular-nums mt-1.5">
                GW {data.currentCompletedGW} Finalized
              </div>
              <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                {data.teams.filter((t) => t.played > 0).length} clubs
                {data.postponedFixturesCount > 0 ? ` · ${data.postponedFixturesCount} ppd` : ''}
                {' · '}
                {new Date(data.lastSyncedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
              </div>
            </>
          )}
        </div>
      </section>

      {/* 2. Gameweek Spotlight Performers (Top 5 Cards) */}
      <section className="space-y-3">
        <div className="flex items-center justify-between gap-4">
          <h2 className="text-lg font-semibold text-slate-900">GW{data.nextGW} Spotlight Performers</h2>
          <button
            type="button"
            onClick={() => onNavigate('players')}
            className="text-xs font-medium text-[#37003C] hover:text-[#4A0052] inline-flex items-center gap-1 whitespace-nowrap shrink-0"
          >
            Explore all {data.players.length} players
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
          {spotlight.map((p, idx) => {
            const nextFx = p.nextFixtures[0];
            const barPct = Math.min(100, Math.round((p.nextGwXPts / maxSpotlightXPts) * 100));
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => onSelectPlayer(p)}
                className="liquid-glass rounded-2xl p-4 text-left transition-all duration-200 hover:-translate-y-0.5 hover:shadow-lg flex flex-col justify-between gap-3 group"
              >
                <div className="w-full space-y-2">
                  <div className="flex items-center justify-between text-[11px] font-mono text-slate-500 tabular-nums">
                    <span className="font-semibold text-[#37003C]">0{idx + 1}.</span>
                    <span>{p.teamShort} · {p.position}</span>
                  </div>
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="text-base font-semibold text-slate-900 group-hover:text-[#37003C] truncate transition-colors">
                      {p.webName}
                    </span>
                    <span className="text-xs font-mono text-slate-500 tabular-nums shrink-0">£{p.price.toFixed(1)}m</span>
                  </div>
                  <div className="flex items-center justify-between gap-2 pt-0.5">
                    <div className="font-mono tabular-nums">
                      <span className="text-2xl font-semibold text-[#37003C]">{p.nextGwXPts.toFixed(1)}</span>
                      <span className="text-[11px] text-slate-500 ml-1">xPts</span>
                    </div>
                    {p.isBlankNext ? (
                      <span className="px-1.5 py-0.5 text-[11px] font-mono rounded bg-slate-100 text-slate-500 border border-slate-200">
                        Blank
                      </span>
                    ) : nextFx ? (
                      <div className="flex items-center gap-1">
                        {p.isDgwNext && (
                          <span className="px-1 py-0.5 text-[10px] font-mono font-semibold rounded bg-[#37003C] text-[#00FF87]">
                            DGW
                          </span>
                        )}
                        <FdrBadge fdr={nextFx.fdr} label={`${nextFx.opponentShort}(${nextFx.isHome ? 'H' : 'A'})`} />
                      </div>
                    ) : null}
                  </div>
                </div>

                <div className="w-full space-y-2">
                  <div className="h-1.5 w-full rounded-full bg-slate-200/70 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-[#37003C] to-[#00FF87]"
                      style={{ width: `${barPct}%` }}
                    />
                  </div>
                  <div className="flex items-center justify-between text-[11px] font-mono text-slate-500 tabular-nums">
                    <span>{p.expectedMinutes.toFixed(0)} xMins</span>
                    <span>Rating {p.rating10.toFixed(1)}/10</span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* 3. AI Scouting Brief Banner */}
      <section className="liquid-glass rounded-3xl overflow-hidden">
        <div className="liquid-glass-plum px-6 py-4 flex flex-col md:flex-row md:items-center justify-between gap-4 text-white">
          <div className="min-w-0">
            <div className="text-xs text-[#00FF87] font-medium flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5" />
              <span>GW{data.nextGW} Tactical Scouting Brief</span>
            </div>
            <h3 className="text-lg font-semibold mt-0.5 text-balance">
              {brief ? brief.headline : 'Generate an AI tactical read grounded in the live 2026/27 projections'}
            </h3>
          </div>
          <div className="flex items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={handleGenerateBrief}
              disabled={briefLoading}
              className="liquid-btn inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#00FF87] text-[#37003C] font-semibold text-xs hover:bg-[#33ff9f] disabled:opacity-60 whitespace-nowrap"
            >
              {briefLoading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
              <span>{brief ? 'Refresh AI Brief' : 'Generate AI Brief'}</span>
            </button>
            <button
              type="button"
              onClick={() => onNavigate('chat')}
              className="liquid-btn inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-white/12 hover:bg-white/20 text-white font-medium text-xs whitespace-nowrap"
            >
              <MessageSquareText className="w-3.5 h-3.5" />
              <span>Ask AI Analyst</span>
            </button>
          </div>
        </div>

        {briefError && (
          <div className="m-5 rounded-xl bg-rose-50/90 border border-rose-200 px-4 py-3 text-xs text-rose-700">
            {briefError}
          </div>
        )}

        {brief && (
          <div className="p-6 space-y-5">
            <p className="text-sm text-slate-700 leading-relaxed max-w-4xl">{brief.tacticalSummary}</p>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
              <div className="liquid-glass-subtle rounded-2xl p-4">
                <div className="text-xs text-slate-500">Primary Captain Pick</div>
                <div className="text-base font-semibold text-[#37003C] mt-1">{brief.topCaptainPick.player}</div>
                <p className="text-xs text-slate-600 mt-1.5 leading-relaxed">{brief.topCaptainPick.reason}</p>
              </div>
              <div className="liquid-glass-subtle rounded-2xl p-4">
                <div className="text-xs text-slate-500">Differential Target</div>
                <div className="text-base font-semibold text-emerald-700 mt-1">{brief.differentialPick.player}</div>
                <p className="text-xs text-slate-600 mt-1.5 leading-relaxed">{brief.differentialPick.reason}</p>
              </div>
              <div className="liquid-glass-subtle rounded-2xl p-4">
                <div className="text-xs text-slate-500">Transfer Market Signal</div>
                <div className="text-base font-semibold text-amber-700 mt-1">{brief.marketWarning.title}</div>
                <p className="text-xs text-slate-600 mt-1.5 leading-relaxed">{brief.marketWarning.detail}</p>
              </div>
            </div>

            <div className="pt-2 border-t border-slate-200/60">
              <div className="text-xs font-semibold text-slate-900 mb-2.5">Action Checklist</div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                {brief.keyRecommendations.map((item, i) => (
                  <div key={i} className="flex items-start gap-2.5 text-xs text-slate-700 leading-relaxed">
                    <span className="font-mono font-semibold text-[#37003C] tabular-nums shrink-0">0{i + 1}.</span>
                    <span>{item}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </section>

      {/* 4. Main Grid (2/3 + 1/3) */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-start">
        {/* Left: Top 10 Projections Table */}
        <div className="lg:col-span-2 liquid-glass rounded-3xl overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200/60 flex items-center justify-between gap-4">
            <h2 className="text-base font-semibold text-slate-900">GW{data.nextGW} Top Projections</h2>
            <button
              type="button"
              onClick={() => onNavigate('projections')}
              className="text-xs font-medium text-[#37003C] hover:text-[#4A0052] inline-flex items-center gap-1 whitespace-nowrap"
            >
              View full breakdown
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-slate-500 border-b border-slate-200/60 bg-white/40">
                <tr>
                  <th className="text-left px-5 py-3 font-medium">Player</th>
                  <th className="text-left px-2 py-3 font-medium">Pos</th>
                  <th className="text-right px-2 py-3 font-medium">£m</th>
                  <th className="text-right px-2 py-3 font-medium">xMins</th>
                  <th className="text-right px-2 py-3 font-medium">xG90</th>
                  <th className="text-right px-2 py-3 font-medium">xA90</th>
                  <th className="text-left px-3 py-3 font-medium">Next 3</th>
                  <th className="text-right px-2 py-3 font-medium">GW{data.nextGW}</th>
                  <th className="text-right px-2 py-3 font-medium">5-GW</th>
                  <th className="text-right px-5 py-3 font-medium">Rating</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/50">
                {top10.map((p) => (
                  <tr
                    key={p.id}
                    onClick={() => onSelectPlayer(p)}
                    className="hover:bg-[#37003C]/[0.03] cursor-pointer transition-colors"
                  >
                    <td className="px-5 py-3">
                      <div className="font-medium text-slate-900">{p.webName}</div>
                      <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                        {p.teamShort} · {p.totalPoints} pts
                      </div>
                    </td>
                    <td className="px-2 py-3 font-mono text-slate-600">{p.position}</td>
                    <td className="px-2 py-3 text-right font-mono tabular-nums text-slate-700">{p.price.toFixed(1)}</td>
                    <td className="px-2 py-3 text-right font-mono tabular-nums text-slate-600">{p.expectedMinutes.toFixed(0)}</td>
                    <td className="px-2 py-3 text-right font-mono tabular-nums text-slate-600">{p.xGPer90.toFixed(2)}</td>
                    <td className="px-2 py-3 text-right font-mono tabular-nums text-slate-600">{p.xAPer90.toFixed(2)}</td>
                    <td className="px-3 py-3"><FixtureStrip fixtures={p.nextFixtures} /></td>
                    <td className="px-2 py-3 text-right font-mono font-semibold text-[#37003C] tabular-nums">{p.nextGwXPts.toFixed(2)}</td>
                    <td className="px-2 py-3 text-right font-mono font-medium text-emerald-700 tabular-nums">{p.fiveGwXPts.toFixed(1)}</td>
                    <td className="px-5 py-3 text-right font-mono tabular-nums text-slate-700">{p.rating10.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Right: Best Value Efficiency List */}
        <div className="liquid-glass rounded-3xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200/60 flex items-center justify-between gap-3">
            <h2 className="text-base font-semibold text-slate-900">Best Value Efficiency</h2>
            <button
              type="button"
              onClick={() => onNavigate('players')}
              className="text-xs font-medium text-[#37003C] hover:text-[#4A0052] whitespace-nowrap"
            >
              All Players
            </button>
          </div>
          <div className="divide-y divide-slate-200/50">
            {bestValue.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => onSelectPlayer(p)}
                className="w-full px-5 py-3.5 text-left hover:bg-[#37003C]/[0.03] transition-colors flex items-center justify-between gap-3"
              >
                <div className="min-w-0">
                  <div className="text-sm font-medium text-slate-900 truncate">{p.webName}</div>
                  <div className="text-[11px] text-slate-500 font-mono tabular-nums mt-0.5">
                    {p.teamShort} · {p.position} · £{p.price.toFixed(1)}m · {p.expectedMinutes.toFixed(0)}m
                  </div>
                </div>
                <div className="text-right shrink-0 font-mono tabular-nums">
                  <div className="text-sm font-semibold text-emerald-700">{p.ptsPerMillion5GW.toFixed(2)}/£m</div>
                  <div className="text-[11px] text-slate-500">{p.fiveGwXPts.toFixed(1)} 5-GW</div>
                </div>
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* 5. Transfer Market Momentum */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="liquid-glass rounded-3xl overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200/60 flex items-center gap-2">
            <ArrowUpRight className="w-4 h-4 text-emerald-700" />
            <h2 className="text-base font-semibold text-slate-900">Most Transferred In</h2>
          </div>
          <div className="divide-y divide-slate-200/50">
            {data.mostTransferredIn.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => onSelectPlayer(p)}
                className="w-full px-6 py-3 text-left hover:bg-emerald-50/40 transition-colors flex items-center justify-between gap-3"
              >
                <div className="min-w-0">
                  <div className="text-sm font-medium text-slate-900 truncate">{p.webName}</div>
                  <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                    {p.teamShort} · {p.position} · £{p.price.toFixed(1)}m · {p.ownershipPct.toFixed(1)}% own
                  </div>
                </div>
                <div className="text-right font-mono tabular-nums shrink-0">
                  <div className="text-sm font-semibold text-emerald-700">+{formatShortNumber(p.transfersInEvent)}</div>
                  <div className="text-[11px] text-slate-500">{p.nextGwXPts.toFixed(2)} xPts</div>
                </div>
              </button>
            ))}
          </div>
        </div>

        <div className="liquid-glass rounded-3xl overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200/60 flex items-center gap-2">
            <ArrowDownRight className="w-4 h-4 text-rose-700" />
            <h2 className="text-base font-semibold text-slate-900">Most Transferred Out</h2>
          </div>
          <div className="divide-y divide-slate-200/50">
            {data.mostTransferredOut.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => onSelectPlayer(p)}
                className="w-full px-6 py-3 text-left hover:bg-rose-50/40 transition-colors flex items-center justify-between gap-3"
              >
                <div className="min-w-0">
                  <div className="text-sm font-medium text-slate-900 truncate">{p.webName}</div>
                  <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                    {p.teamShort} · {p.position} · £{p.price.toFixed(1)}m · {p.ownershipPct.toFixed(1)}% own
                  </div>
                </div>
                <div className="text-right font-mono tabular-nums shrink-0">
                  <div className="text-sm font-semibold text-rose-700">-{formatShortNumber(p.transfersOutEvent)}</div>
                  <div className="text-[11px] text-slate-500">{p.nextGwXPts.toFixed(2)} xPts</div>
                </div>
              </button>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
