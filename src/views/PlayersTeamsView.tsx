import { useMemo, useState } from 'react';
import { ArrowUpDown, Search, AlertTriangle } from 'lucide-react';
import type { DashboardPayload, PlayerPrediction, Position } from '../types/fpl';
import { FixtureStrip } from '../components/FdrBadge';
import { StatTooltip } from '../components/StatTooltip';
import { formatShortNumber } from '../utils/squadOptimizer';

interface PlayersTeamsViewProps {
  data: DashboardPayload;
  onSelectPlayer: (p: PlayerPrediction) => void;
}

type SortKey =
  | 'webName'
  | 'price'
  | 'totalPoints'
  | 'goalsScored'
  | 'assists'
  | 'cleanSheets'
  | 'xGPer90'
  | 'xAPer90'
  | 'consistencyPct'
  | 'netTransfers'
  | 'nextGwXPts'
  | 'fiveGwXPts'
  | 'ptsPerMillion5GW'
  | 'rating10';

export function PlayersTeamsView({ data, onSelectPlayer }: PlayersTeamsViewProps) {
  const [mode, setMode] = useState<'players' | 'teams'>('players');
  const [search, setSearch] = useState('');
  const [posFilter, setPosFilter] = useState<'ALL' | Position>('ALL');
  const [clubFilter, setClubFilter] = useState<string>('ALL');
  const [minMinutes, setMinMinutes] = useState<number>(0);
  const [sortKey, setSortKey] = useState<SortKey>('totalPoints');
  const [sortAsc, setSortAsc] = useState(false);

  const clubs = useMemo(
    () => [...data.teams].sort((a, b) => a.name.localeCompare(b.name)),
    [data.teams],
  );

  const filteredPlayers = useMemo(() => {
    const q = search.trim().toLowerCase();
    return data.players
      .filter((p) => {
        if (posFilter !== 'ALL' && p.position !== posFilter) return false;
        if (clubFilter !== 'ALL' && p.teamShort !== clubFilter) return false;
        if (p.minutes < minMinutes) return false;
        if (q) {
          const hit =
            p.webName.toLowerCase().includes(q) ||
            p.fullName.toLowerCase().includes(q) ||
            p.teamShort.toLowerCase().includes(q);
          if (!hit) return false;
        }
        return true;
      })
      .sort((a, b) => {
        const av = sortKey === 'netTransfers' ? a.transfersInEvent - a.transfersOutEvent : a[sortKey];
        const bv = sortKey === 'netTransfers' ? b.transfersInEvent - b.transfersOutEvent : b[sortKey];
        if (typeof av === 'string' && typeof bv === 'string') {
          return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
        }
        return sortAsc ? Number(av) - Number(bv) : Number(bv) - Number(av);
      })
      .slice(0, 120);
  }, [data.players, search, posFilter, clubFilter, minMinutes, sortKey, sortAsc]);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) setSortAsc(!sortAsc);
    else {
      setSortKey(key);
      setSortAsc(key === 'webName');
    }
  };

  return (
    <div className="space-y-5">
      {/* Top Toolbar */}
      <div className="liquid-glass rounded-2xl p-4 flex flex-col gap-3.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="liquid-segmented p-1 rounded-xl inline-flex items-center gap-1">
            <button
              type="button"
              onClick={() => setMode('players')}
              className={`px-3.5 py-1.5 text-xs rounded-lg transition-all whitespace-nowrap ${
                mode === 'players' ? 'bg-white text-[#37003C] shadow-sm font-semibold' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Players ({data.players.length})
            </button>
            <button
              type="button"
              onClick={() => setMode('teams')}
              className={`px-3.5 py-1.5 text-xs rounded-lg transition-all whitespace-nowrap ${
                mode === 'teams' ? 'bg-white text-[#37003C] shadow-sm font-semibold' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Premier League Teams ({data.teams.length})
            </button>
          </div>

          {mode === 'players' && (
            <div className="text-xs text-slate-500 font-mono tabular-nums">
              Showing {filteredPlayers.length} players · Sorted by {sortKey} ({sortAsc ? 'asc' : 'desc'})
            </div>
          )}
        </div>

        {mode === 'players' && (
          <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-center">
            <div className="relative md:col-span-4">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search player or club..."
                aria-label="Search players or clubs"
                className="w-full pl-9 pr-3 py-2 rounded-xl bg-white/75 border border-slate-200/80 text-xs text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-[#37003C]/20"
              />
            </div>

            <div className="liquid-segmented p-1 rounded-xl inline-flex items-center gap-0.5 md:col-span-4 overflow-x-auto">
              {(['ALL', 'GKP', 'DEF', 'MID', 'FWD'] as const).map((pos) => (
                <button
                  key={pos}
                  type="button"
                  onClick={() => setPosFilter(pos)}
                  className={`flex-1 px-2.5 py-1.5 text-[11px] rounded-lg transition-all whitespace-nowrap ${
                    posFilter === pos ? 'bg-white text-[#37003C] shadow-sm font-semibold' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {pos}
                </button>
              ))}
            </div>

            <div className="md:col-span-2">
              <select
                value={clubFilter}
                onChange={(e) => setClubFilter(e.target.value)}
                aria-label="Filter by club"
                className="w-full px-3 py-2 rounded-xl bg-white/75 border border-slate-200/80 text-xs text-slate-900 focus:outline-none focus:ring-2 focus:ring-[#37003C]/20"
              >
                <option value="ALL">All Clubs</option>
                {clubs.map((c) => (
                  <option key={c.id} value={c.shortName}>
                    {c.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="md:col-span-2">
              <select
                value={minMinutes}
                onChange={(e) => setMinMinutes(Number(e.target.value))}
                aria-label="Minimum minutes played"
                className="w-full px-3 py-2 rounded-xl bg-white/75 border border-slate-200/80 text-xs text-slate-900 focus:outline-none focus:ring-2 focus:ring-[#37003C]/20"
              >
                <option value={0}>All Minutes</option>
                <option value={90}>90+ Mins</option>
                <option value={270}>270+ Mins</option>
                <option value={540}>540+ Mins</option>
              </select>
            </div>
          </div>
        )}
      </div>

      {mode === 'players' ? (
        <div className="liquid-glass rounded-3xl overflow-hidden">
          {filteredPlayers.length === 0 ? (
            <div className="p-12 text-center space-y-2">
              <div className="text-sm font-medium text-slate-800">No players match these filters</div>
              <p className="text-xs text-slate-500">Try clearing the search box or lowering the minimum minutes filter.</p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="text-slate-500 border-b border-slate-200/60 bg-white/45">
                  <tr>
                    {[
                      { k: 'webName' as SortKey, label: 'Player', align: 'left' },
                      { k: null, label: 'Pos', align: 'left' },
                      { k: 'price' as SortKey, label: '£m', align: 'right' },
                      { k: 'totalPoints' as SortKey, label: 'Pts', align: 'right' },
                      { k: 'goalsScored' as SortKey, label: 'G', align: 'right' },
                      { k: 'assists' as SortKey, label: 'A', align: 'right' },
                      { k: 'cleanSheets' as SortKey, label: 'CS', align: 'right' },
                      { k: 'xGPer90' as SortKey, label: 'xG90', align: 'right' },
                      { k: 'xAPer90' as SortKey, label: 'xA90', align: 'right' },
                      { k: 'consistencyPct' as SortKey, label: 'Cons%', align: 'right' },
                      { k: 'netTransfers' as SortKey, label: 'Net Trf', align: 'right' },
                      { k: null, label: 'Next 3', align: 'left' },
                      { k: 'nextGwXPts' as SortKey, label: `xPts GW${data.nextGW}`, align: 'right' },
                      { k: 'fiveGwXPts' as SortKey, label: '5-GW xPts', align: 'right' },
                      { k: 'ptsPerMillion5GW' as SortKey, label: '5GW/£m', align: 'right' },
                      { k: 'rating10' as SortKey, label: 'Rating', align: 'right' },
                    ].map((col, idx, arr) => (
                      <th
                        key={col.label + idx}
                        className={`px-2.5 py-3 font-medium whitespace-nowrap ${
                          col.align === 'right' ? 'text-right' : 'text-left'
                        } ${idx === 0 ? 'pl-5' : ''} ${idx === arr.length - 1 ? 'pr-5' : ''}`}
                      >
                        {col.k ? (
                          <button
                            type="button"
                            onClick={() => handleSort(col.k!)}
                            className={`inline-flex items-center gap-1 hover:text-[#37003C] transition-colors ${
                              sortKey === col.k ? 'text-[#37003C] font-semibold' : ''
                            }`}
                          >
                            <span>{col.label}</span>
                            <ArrowUpDown className="w-3 h-3 opacity-60" />
                          </button>
                        ) : (
                          col.label
                        )}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/50">
                  {filteredPlayers.map((p) => {
                    const flagged = p.status !== 'a' || p.chanceOfPlaying < 100;
                    const ratingCls =
                      p.rating10 >= 8 ? 'text-emerald-700 font-semibold' : p.rating10 >= 6 ? 'text-[#37003C] font-semibold' : 'text-slate-600';
                    return (
                      <tr
                        key={p.id}
                        onClick={() => onSelectPlayer(p)}
                        className="hover:bg-[#37003C]/[0.03] cursor-pointer transition-colors"
                      >
                        <td className="pl-5 pr-2.5 py-2.5 whitespace-nowrap">
                          <div className="flex items-center gap-1.5">
                            <span className="font-medium text-slate-900">{p.webName}</span>
                            {flagged && (
                              <StatTooltip
                                label={<AlertTriangle className="w-3.5 h-3.5 text-rose-600" />}
                                tip={p.news ? `${p.news} (${p.chanceOfPlaying}% fit)` : `${p.chanceOfPlaying}% chance of playing`}
                              />
                            )}
                          </div>
                          <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                            {p.teamShort} · {p.minutes}m · {p.ownershipPct.toFixed(1)}%
                            {p.setPieceRoles[0] ? ` · ${p.setPieceRoles[0]}` : ''}
                          </div>
                        </td>
                        <td className="px-2.5 py-2.5 font-mono text-slate-600">{p.position}</td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-700">{p.price.toFixed(1)}</td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums font-medium text-slate-900">{p.totalPoints}</td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-600">{p.goalsScored}</td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-600">{p.assists}</td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-600">{p.cleanSheets}</td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-600">{p.xGPer90.toFixed(2)}</td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-600">{p.xAPer90.toFixed(2)}</td>
                        <td className="px-2.5 py-2.5 text-right font-mono tabular-nums text-slate-600">{p.consistencyPct}%</td>
                        <td
                          className={`px-2.5 py-2.5 text-right font-mono tabular-nums whitespace-nowrap ${
                            p.transfersInEvent - p.transfersOutEvent > 0 ? 'text-emerald-700' : p.transfersInEvent - p.transfersOutEvent < 0 ? 'text-rose-700' : 'text-slate-500'
                          }`}
                        >
                          {p.transfersInEvent - p.transfersOutEvent > 0 ? '+' : ''}
                          {formatShortNumber(p.transfersInEvent - p.transfersOutEvent)}
                        </td>
                        <td className="px-2.5 py-2.5">
                          <FixtureStrip fixtures={p.nextFixtures} />
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono font-semibold text-[#37003C] tabular-nums">
                          {p.nextGwXPts.toFixed(2)}
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono font-semibold text-emerald-700 tabular-nums">
                          {p.fiveGwXPts.toFixed(1)}
                        </td>
                        <td className="px-2.5 py-2.5 text-right font-mono text-slate-600 tabular-nums">
                          {p.ptsPerMillion5GW.toFixed(2)}
                        </td>
                        <td className={`pl-2.5 pr-5 py-2.5 text-right font-mono tabular-nums ${ratingCls}`}>
                          {p.rating10.toFixed(1)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ) : (
        <div className="liquid-glass rounded-3xl overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200/60">
            <h2 className="text-base font-semibold text-slate-900">Premier League Standings & Schedule Fitness</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Strength multipliers and fixture congestion are computed dynamically from completed official Premier League fixtures prior to GW{data.nextGW}.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-slate-500 border-b border-slate-200/60 bg-white/45">
                <tr>
                  <th className="text-left pl-5 pr-2 py-3 font-medium">Pos</th>
                  <th className="text-left px-2 py-3 font-medium">Club</th>
                  <th className="text-right px-2 py-3 font-medium">P</th>
                  <th className="text-center px-2 py-3 font-medium">W-D-L</th>
                  <th className="text-right px-2 py-3 font-medium">GF</th>
                  <th className="text-right px-2 py-3 font-medium">GA</th>
                  <th className="text-right px-2 py-3 font-medium">CS</th>
                  <th className="text-right px-2 py-3 font-medium">xG</th>
                  <th className="text-right px-2 py-3 font-medium">xGC</th>
                  <th className="text-center px-2 py-3 font-medium">
                    <StatTooltip label="Atk / Def" tip="Pre-deadline time-weighted Dixon-Coles attack & defence strength multipliers relative to league average (1.00x)." />
                  </th>
                  <th className="text-center px-2 py-3 font-medium">
                    <StatTooltip label="Team Fitness" tip="Estimated squad freshness (0–100) from official PL rest days and 14-day match density." />
                  </th>
                  <th className="text-left px-2 py-3 font-medium">Recent PL Schedule</th>
                  <th className="text-left px-2 py-3 font-medium">Next 3 PL</th>
                  <th className="text-right pl-2 pr-5 py-3 font-medium">PL Pts</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/50">
                {data.teams.map((t) => {
                  const fitCls =
                    t.teamFitnessScore >= 82
                      ? 'text-emerald-700'
                      : t.teamFitnessScore >= 68
                        ? 'text-amber-700'
                        : 'text-rose-700';
                  return (
                    <tr key={t.id} className="hover:bg-[#37003C]/[0.025] transition-colors">
                      <td className="pl-5 pr-2 py-3 font-mono text-slate-500 tabular-nums">{t.position}</td>
                      <td className="px-2 py-3 whitespace-nowrap">
                        <div className="font-medium text-slate-900">{t.name}</div>
                        <div className="text-[11px] font-mono text-slate-500">{t.shortName}</div>
                      </td>
                      <td className="px-2 py-3 text-right font-mono tabular-nums text-slate-700">{t.played}</td>
                      <td className="px-2 py-3 text-center font-mono tabular-nums text-slate-600 whitespace-nowrap">
                        {t.wins}-{t.draws}-{t.losses}
                      </td>
                      <td className="px-2 py-3 text-right font-mono tabular-nums text-slate-700">{t.gf}</td>
                      <td className="px-2 py-3 text-right font-mono tabular-nums text-slate-700">{t.ga}</td>
                      <td className="px-2 py-3 text-right font-mono tabular-nums text-slate-700">{t.cs}</td>
                      <td className="px-2 py-3 text-right font-mono tabular-nums text-slate-600">{t.xG.toFixed(1)}</td>
                      <td className="px-2 py-3 text-right font-mono tabular-nums text-slate-600">{t.xGC.toFixed(1)}</td>
                      <td className="px-2 py-3 text-center font-mono tabular-nums whitespace-nowrap">
                        <span className={t.attackMult >= 1 ? 'text-emerald-700' : 'text-rose-700'}>
                          {t.attackMult.toFixed(2)}x
                        </span>
                        <span className="text-slate-400 mx-1">/</span>
                        <span className={t.defenceMult >= 1 ? 'text-emerald-700' : 'text-rose-700'}>
                          {t.defenceMult.toFixed(2)}x
                        </span>
                      </td>
                      <td className="px-2 py-3 text-center whitespace-nowrap">
                        <div className={`font-mono font-semibold tabular-nums ${fitCls}`}>
                          {t.teamFitnessScore}/100
                        </div>
                        <div className="text-[10px] font-mono text-slate-500 tabular-nums">
                          {t.restDaysNext}d rest · {t.matchesLast14Days}m/14d
                        </div>
                      </td>
                      <td className="px-2 py-3">
                        <div className="flex items-center gap-1 whitespace-nowrap">
                          {t.recentAllCompMatches.map((m, i) => (
                            <span
                              key={`${t.id}-${i}`}
                              title={`${m.date} · ${m.isHome ? 'vs' : '@'} ${m.opponentShort} (${m.result})`}
                              className={`px-1.5 py-0.5 text-[10px] font-mono rounded ${
                                m.isCup
                                  ? 'bg-[#37003C]/10 text-[#37003C]'
                                  : 'bg-slate-100 text-slate-700'
                              }`}
                            >
                              {m.competition} {m.opponentShort}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td className="px-2 py-3">
                        <FixtureStrip fixtures={t.nextFixtures} />
                      </td>
                      <td className="pl-2 pr-5 py-3 text-right font-mono font-semibold text-[#37003C] tabular-nums">
                        {t.points}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
