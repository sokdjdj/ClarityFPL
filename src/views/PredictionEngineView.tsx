import { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, Download, Loader2, RefreshCw } from 'lucide-react';
import type { DashboardPayload, PlayerPrediction, Position, TimeWindow } from '../types/fpl';
import { StatTooltip } from '../components/StatTooltip';

interface PredictionEngineViewProps {
  data: DashboardPayload;
  syncing: boolean;
  onChangeWindow: (w: TimeWindow) => void;
  onSync: () => void;
  onSelectPlayer: (p: PlayerPrediction) => void;
}

const WINDOWS: Array<{ id: TimeWindow; label: string }> = [
  { id: 'recent_3', label: 'Last 3 GWs' },
  { id: 'recent_5', label: 'Last 5 GWs' },
  { id: 'recent_8', label: 'Last 8 GWs' },
  { id: 'season_ewma', label: 'Season EWMA' },
];

type BreakdownSortKey =
  | 'nextGwXPts'
  | 'fiveGwXPts'
  | 'rating10'
  | 'expectedMinutes'
  | 'defConProb'
  | 'consistencyPct'
  | 'price'
  | 'webName'
  | 'appearance'
  | 'xG'
  | 'xA'
  | 'xCS'
  | 'defCon'
  | 'bonusSaves'
  | 'cardsMomentum';

export function PredictionEngineView({
  data,
  syncing,
  onChangeWindow,
  onSync,
  onSelectPlayer,
}: PredictionEngineViewProps) {
  const [showAllAudit, setShowAllAudit] = useState(false);
  const [activePos, setActivePos] = useState<Position>('MID');
  const [tablePos, setTablePos] = useState<'ALL' | Position>('ALL');
  const [sortBy, setSortBy] = useState<BreakdownSortKey>('nextGwXPts');
  const [sortAsc, setSortAsc] = useState(false);

  const liveAuditRow = useMemo(
    () => data.model.auditRows.find((r) => r.status === 'live') ?? null,
    [data.model.auditRows],
  );

  const auditRows = useMemo(() => {
    const rev = [...data.model.auditRows].reverse();
    return showAllAudit ? rev : rev.slice(0, 5);
  }, [data.model.auditRows, showAllAudit]);

  const chartSeries = data.model.auditRows;
  const maxErr = Math.max(3.5, ...chartSeries.map((r) => Math.max(r.mae, r.rmse, r.preMedAE)));

  const sortedPlayers = useMemo(() => {
    return data.players
      .filter((p) => (tablePos === 'ALL' ? true : p.position === tablePos))
      .sort((a, b) => {
        const getVal = (p: PlayerPrediction): number | string => {
          switch (sortBy) {
            case 'appearance':
              return p.breakdown.appearance;
            case 'xG':
              return p.breakdown.xG;
            case 'xA':
              return p.breakdown.xA;
            case 'xCS':
              return p.breakdown.xCS;
            case 'defCon':
              return p.breakdown.defCon;
            case 'bonusSaves':
              return p.breakdown.bonusSaves;
            case 'cardsMomentum':
              return p.breakdown.cardsMomentum;
            default:
              return p[sortBy];
          }
        };
        const av = getVal(a);
        const bv = getVal(b);
        if (typeof av === 'string' && typeof bv === 'string') {
          return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
        }
        return sortAsc ? Number(av) - Number(bv) : Number(bv) - Number(av);
      })
      .slice(0, 60);
  }, [data.players, tablePos, sortBy, sortAsc]);

  const handleExport = () => {
    const payload = {
      model: data.model.modelName,
      scoringConfig: data.scoringConfigVersion,
      window: data.window,
      nextGW: data.nextGW,
      summary: {
        rmse: data.model.rmse,
        baselineRmse: data.model.baselineRmse,
        within2Pct: data.model.within2Pct,
        medAE: data.model.medAE,
        mae: data.model.mae,
        spearman: data.model.spearman,
      },
      projections: data.players.slice(0, 120),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `pitchmetric-gw${data.nextGW}-predictions.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const posModel = data.model.positionFactors[activePos];

  // SVG chart helpers (viewBox 640x200)
  const padL = 36;
  const padR = 40;
  const padT = 18;
  const padB = 28;
  const W = 640 - padL - padR;
  const H = 200 - padT - padB;
  const xAt = (i: number) => (chartSeries.length <= 1 ? padL : padL + (i / (chartSeries.length - 1)) * W);
  const yErr = (v: number) => padT + H - (Math.min(maxErr, Math.max(0, v)) / maxErr) * H;
  const yPct = (v: number) => padT + H - (Math.min(100, Math.max(0, v)) / 100) * H;

  const signed = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;

  return (
    <div className="space-y-6">
      {/* 1. Controls Bar */}
      <div className="liquid-glass rounded-3xl p-5 flex flex-col gap-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">Walk-Forward Model &amp; Audit ({data.model.modelName})</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Scoring config {data.scoringConfigVersion} · {data.model.multiSeasonRowsUsed.toLocaleString()} historical rows ({data.model.codeMatchedPlayers} code-matched / {data.model.nameFallbackPlayers} name fallback) · Eval ({data.model.evalRowCount.toLocaleString()} rows) · Cards ≤0 · GKP def-con = 0.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={onSync}
              disabled={syncing}
              className="liquid-btn liquid-glass-plum inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold text-white disabled:opacity-60 whitespace-nowrap"
            >
              {syncing ? <Loader2 className="w-3.5 h-3.5 animate-spin text-[#00FF87]" /> : <RefreshCw className="w-3.5 h-3.5 text-[#00FF87]" />}
              <span>
                {data.isLiveGWInProgress
                  ? `Refresh & Sync GW 1–${data.liveGWNumber} (live)`
                  : `Refresh & Sync GW 1–${data.currentCompletedGW}`}
              </span>
            </button>
            <button
              type="button"
              onClick={handleExport}
              className="liquid-btn liquid-glass-subtle inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium text-slate-700 hover:text-[#37003C] whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export JSON</span>
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="liquid-segmented p-1 rounded-xl inline-flex flex-wrap items-center gap-1">
            {WINDOWS.map((w) => (
              <button
                key={w.id}
                type="button"
                onClick={() => onChangeWindow(w.id)}
                className={`px-3 py-1.5 text-xs rounded-lg transition-all whitespace-nowrap ${
                  data.window === w.id ? 'bg-white text-[#37003C] shadow-sm font-semibold' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {w.label}
              </button>
            ))}
          </div>
          <div className="text-[11px] font-mono text-slate-500 tabular-nums">
            95% GW Bootstrap CI vs Last-5: [{data.model.bootstrapVsBaseCI95[0].toFixed(3)}, {data.model.bootstrapVsBaseCI95[1].toFixed(3)}] · Captain Avg: {data.model.captainPtsAvg.toFixed(2)} pts/GW
          </div>
        </div>
      </div>

      {/* 2. 4-Column Summary KPI Strip */}
      <div className="liquid-glass rounded-3xl grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-slate-200/50">
        <div className="p-5">
          <div className="text-xs text-slate-500">Evaluation Band</div>
          <div className="text-xl font-semibold text-slate-900 mt-1">GW 4–{Math.max(4, data.currentCompletedGW)} Walk-Forward</div>
          <div className="text-xs font-mono text-slate-500 mt-1 tabular-nums">
            Spearman ρ = {data.model.spearman.toFixed(3)}
            {liveAuditRow ? ` · +GW${liveAuditRow.gw} live` : ''}
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs text-slate-500">Primary RMSE (vs Last-5 Avg)</div>
          <div className="text-2xl font-semibold font-mono text-[#37003C] tabular-nums mt-1">
            {data.model.rmse.toFixed(2)}
            <span className="text-xs font-normal text-slate-500 ml-1.5">vs {data.model.baselineRmse.toFixed(2)}</span>
          </div>
          <div className={`text-xs font-mono mt-1 tabular-nums ${data.model.rmseDelta >= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
            {data.model.rmseDelta >= 0 ? `-${data.model.rmseDelta.toFixed(2)} lower error` : `+${Math.abs(data.model.rmseDelta).toFixed(2)} vs baseline`}
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs text-slate-500">Within ±2 Pts Hit Rate</div>
          <div className="text-2xl font-semibold font-mono text-emerald-700 tabular-nums mt-1">
            {data.model.within2Pct.toFixed(1)}%
          </div>
          <div className="text-xs font-mono text-slate-500 mt-1 tabular-nums">
            Baseline Last-5: {data.model.baselineWithin2Pct.toFixed(1)}%
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs text-slate-500">Median / Mean Error</div>
          <div className="text-2xl font-semibold font-mono text-slate-900 tabular-nums mt-1">
            {data.model.medAE.toFixed(2)} / {data.model.mae.toFixed(2)}
          </div>
          <div className="text-xs font-mono text-slate-500 mt-1 tabular-nums">
            Top-5 Capture: {data.model.top5CapturePct.toFixed(0)}% · Bias {signed(data.model.calibrationBias)}
          </div>
        </div>
      </div>

      {/* 3. Gameweek Calibration Audit Panel */}
      <section className="liquid-glass rounded-3xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200/60 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <h3 className="text-base font-semibold text-slate-900">Gameweek Walk-Forward Audit</h3>
            {data.isLiveGWInProgress ? (
              <span className="px-2 py-0.5 text-[11px] font-mono rounded-md bg-amber-50 text-amber-800 border border-amber-200/80">
                GW{data.liveGWNumber}: {data.liveFixturesFinished}/{data.liveFixturesTotal} FT
                {data.liveFixturesInPlay > 0 ? ` · ${data.liveFixturesInPlay} live` : ''}
                {data.liveFixturesUpcoming > 0 ? ` · ${data.liveFixturesUpcoming} upc` : ''}
              </span>
            ) : (
              <span className="px-2 py-0.5 text-[11px] font-mono rounded-md bg-emerald-50 text-emerald-800 border border-emerald-200/80">
                Finalized: GW 1–{data.currentCompletedGW}
              </span>
            )}
            {data.postponedFixturesCount > 0 && (
              <span className="px-2 py-0.5 text-[11px] font-mono rounded-md bg-slate-100 text-slate-600 border border-slate-200">
                {data.postponedFixturesCount} ppd
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={() => setShowAllAudit(!showAllAudit)}
            className="text-xs font-medium text-[#37003C] hover:text-[#4A0052]"
          >
            {showAllAudit ? 'Show Latest 5 GWs' : `Show All ${data.model.auditRows.length} GWs`}
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="text-slate-500 border-b border-slate-200/60 bg-white/40">
              <tr>
                <th className="text-left pl-6 pr-2 py-2.5 font-medium">GW</th>
                <th className="text-right px-2 py-2.5 font-medium">Active</th>
                <th className="text-right px-2 py-2.5 font-medium">RMSE</th>
                <th className="text-right px-2 py-2.5 font-medium">Base RMSE</th>
                <th className="text-right px-2 py-2.5 font-medium">±2%</th>
                <th className="text-right px-2 py-2.5 font-medium">MedAE</th>
                <th className="text-right px-2 py-2.5 font-medium">MAE</th>
                <th className="text-right px-2 py-2.5 font-medium">Bias</th>
                <th className="text-left px-3 py-2.5 font-medium">Top Projected</th>
                <th className="text-left px-2 py-2.5 font-medium">Actual Top</th>
                <th className="text-right pl-2 pr-6 py-2.5 font-medium">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/50 font-mono tabular-nums">
              {auditRows.map((row) => (
                <tr
                  key={row.gw}
                  className={row.status === 'live' ? 'bg-amber-50/40 hover:bg-amber-50/70' : 'hover:bg-slate-50/60'}
                  title={row.notes}
                >
                  <td className="pl-6 pr-2 py-2.5 font-semibold text-slate-900 whitespace-nowrap">
                    GW{row.gw}
                    {row.postponedCount > 0 && (
                      <span className="ml-1.5 text-[10px] text-slate-500 font-normal">ppd</span>
                    )}
                  </td>
                  <td className="px-2 py-2.5 text-right text-slate-600">{row.activePlayers}</td>
                  <td className="px-2 py-2.5 text-right text-[#37003C] font-semibold">{row.rmse.toFixed(2)}</td>
                  <td className="px-2 py-2.5 text-right text-slate-500">{row.baselineRmse.toFixed(2)}</td>
                  <td className="px-2 py-2.5 text-right text-emerald-700">{row.preWithin2Pct.toFixed(1)}%</td>
                  <td className="px-2 py-2.5 text-right text-slate-700">{row.preMedAE.toFixed(2)}</td>
                  <td className="px-2 py-2.5 text-right text-slate-600">{row.mae.toFixed(2)}</td>
                  <td className={`px-2 py-2.5 text-right ${Math.abs(row.bias) > 0.6 ? 'text-amber-700' : 'text-slate-600'}`}>
                    {signed(row.bias)}
                  </td>
                  <td className="px-3 py-2.5 font-sans text-slate-700 whitespace-nowrap">
                    {row.topPickName}{' '}
                    <span className="font-mono text-slate-500">
                      ({row.topPickProj.toFixed(1)}→{row.topPickActual})
                    </span>
                  </td>
                  <td className="px-2 py-2.5 font-sans text-slate-700 whitespace-nowrap">
                    {row.actualTopName}{' '}
                    <span className="font-mono text-slate-500">({row.actualTopPts})</span>
                  </td>
                  <td className="pl-2 pr-6 py-2.5 text-right">
                    <span
                      className={`inline-block px-2 py-0.5 rounded text-[10px] font-medium whitespace-nowrap ${
                        row.status === 'live'
                          ? 'bg-amber-50 text-amber-800 border border-amber-300'
                          : 'bg-emerald-50 text-emerald-800 border border-emerald-200'
                      }`}
                    >
                      {row.status === 'live'
                        ? `live (${row.fixturesPlayed}/${row.fixturesTotal}${data.liveFixturesInPlay > 0 && row.gw === data.liveGWNumber ? `, ${data.liveFixturesInPlay} in play` : ''})`
                        : row.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {liveAuditRow && (
          <div className="px-6 py-2.5 border-t border-amber-200/60 bg-amber-50/40 text-[11px] text-amber-900">
            GW{liveAuditRow.gw} row is provisional and evaluates started/finished fixtures only ({liveAuditRow.activePlayers} active player-fixtures) using pre-GW{liveAuditRow.gw} finalized models. It is excluded from training, calibration, and overall KPIs until finalized.
          </div>
        )}
      </section>

      {/* 4. 2-Column Analytics Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-start">
        {/* Dual-Axis SVG Performance Chart */}
        <section className="lg:col-span-2 liquid-glass rounded-3xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-900">Walk-Forward Calibration History</h3>
              <p className="text-xs text-slate-500">Strict out-of-sample errors per gameweek (fitted only on GW &lt; k)</p>
            </div>
            <div className="flex items-center gap-4 text-[11px] font-mono text-slate-600">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-[#059669] inline-block" />±2 Pts %
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-[#37003C] inline-block" />MedAE
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-3 h-0.5 border-t border-dashed border-slate-400 inline-block" />MAE
              </span>
            </div>
          </div>

          <div className="w-full overflow-x-auto">
            <svg viewBox="0 0 640 200" className="w-full min-w-[460px] h-auto" role="img" aria-label="Walk-forward model accuracy chart">
              {[0, 0.25, 0.5, 0.75, 1].map((t) => {
                const y = padT + H * (1 - t);
                return (
                  <g key={t}>
                    <line x1={padL} y1={y} x2={640 - padR} y2={y} stroke="#e2e8f0" strokeDasharray="3 3" strokeWidth={1} />
                    <text x={padL - 6} y={y + 3} textAnchor="end" fontSize={10} fill="#64748b" fontFamily="monospace">
                      {(maxErr * t).toFixed(1)}
                    </text>
                    <text x={640 - padR + 6} y={y + 3} textAnchor="start" fontSize={10} fill="#059669" fontFamily="monospace">
                      {Math.round(t * 100)}%
                    </text>
                  </g>
                );
              })}

              {/* Lines */}
              {chartSeries.length > 1 && (
                <>
                  <polyline
                    fill="none"
                    stroke="#059669"
                    strokeWidth={2}
                    points={chartSeries.map((r, i) => `${xAt(i)},${yPct(r.preWithin2Pct)}`).join(' ')}
                  />
                  <polyline
                    fill="none"
                    stroke="#37003C"
                    strokeWidth={2}
                    points={chartSeries.map((r, i) => `${xAt(i)},${yErr(r.preMedAE)}`).join(' ')}
                  />
                  <polyline
                    fill="none"
                    stroke="#94A3B8"
                    strokeWidth={1.6}
                    strokeDasharray="4 3"
                    points={chartSeries.map((r, i) => `${xAt(i)},${yErr(r.mae)}`).join(' ')}
                  />
                </>
              )}

              {chartSeries.map((r, i) => {
                const isLivePt = r.status === 'live';
                return (
                  <g key={r.gw}>
                    {isLivePt && (
                      <>
                        <circle cx={xAt(i)} cy={yPct(r.preWithin2Pct)} r={6} fill="none" stroke="#D97706" strokeWidth={1.2} strokeDasharray="2 2" />
                        <circle cx={xAt(i)} cy={yErr(r.preMedAE)} r={6} fill="none" stroke="#D97706" strokeWidth={1.2} strokeDasharray="2 2" />
                      </>
                    )}
                    <circle cx={xAt(i)} cy={yPct(r.preWithin2Pct)} r={3} fill={isLivePt ? '#D97706' : '#059669'} />
                    <circle cx={xAt(i)} cy={yErr(r.preMedAE)} r={3} fill={isLivePt ? '#D97706' : '#37003C'} />
                    <text x={xAt(i)} y={190} textAnchor="middle" fontSize={10} fill={isLivePt ? '#B45309' : '#64748b'} fontFamily="monospace" fontWeight={isLivePt ? 600 : 400}>
                      GW{r.gw}{isLivePt ? '*' : ''}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </section>

        {/* Positional Factor Breakdown Card */}
        <section className="liquid-glass rounded-3xl p-5 space-y-4">
          <div className="space-y-2.5">
            <div>
              <h3 className="text-base font-semibold text-slate-900">Positional Scales &amp; Avg Terms</h3>
              <p className="text-[11px] text-slate-500 mt-0.5">Learned physics scales, out-of-sample bias &amp; signed avg pts/GW</p>
            </div>
            <div className="liquid-segmented p-1 rounded-xl grid grid-cols-4 gap-1">
              {(['GKP', 'DEF', 'MID', 'FWD'] as Position[]).map((pos) => (
                <button
                  key={pos}
                  type="button"
                  onClick={() => setActivePos(pos)}
                  className={`py-1.5 text-xs rounded-lg transition-all ${
                    activePos === pos ? 'bg-white text-[#37003C] shadow-sm font-semibold' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {pos}
                </button>
              ))}
            </div>
          </div>

          <div className="rounded-xl bg-slate-900/[0.035] px-3.5 py-2.5 flex items-center justify-between text-xs font-mono tabular-nums">
            <span className="text-slate-600">RMSE {posModel.rmse.toFixed(2)} · ±2% {posModel.within2Pct.toFixed(1)}%</span>
            <span className="text-[#37003C] font-semibold">ρ = {posModel.spearman.toFixed(2)}</span>
          </div>

          <div className="divide-y divide-slate-200/50 text-xs">
            {Object.entries(posModel.coefficients).map(([k, v]) => (
              <div key={k} className="py-2 flex items-center justify-between">
                <span className="text-slate-600">{k}</span>
                <span
                  className={`font-mono font-semibold tabular-nums ${
                    v > 0.01 ? 'text-emerald-700' : v < -0.01 ? 'text-rose-700' : 'text-slate-500'
                  }`}
                >
                  {v >= 0 ? '+' : ''}
                  {v.toFixed(3)}
                </span>
              </div>
            ))}
          </div>

          <div className="text-[11px] font-mono text-slate-500 pt-1 border-t border-slate-200/60 tabular-nums space-y-0.5">
            <div>
              {posModel.trainRows} fit rows (n_eff={posModel.effectiveSampleSize})
              {posModel.ridgeLambda > 0 ? ` · λ=${posModel.ridgeLambda}` : ''} · decay={posModel.decayFactor}
            </div>
            <div>Bias {signed(posModel.bias)} ({posModel.meanPred.toFixed(2)} vs {posModel.meanActual.toFixed(2)}) · DC α={posModel.defConDispersion}</div>
          </div>
        </section>
      </div>

      {/* 4b. Calibration Bands & Brier Skill Scores */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 items-start">
        <section className="liquid-glass rounded-3xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200/60 flex items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-900">Calibration by Prediction Band</h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Evaluated on {data.model.evalRowCount.toLocaleString()} out-of-sample rows
              </p>
            </div>
            <span className="text-[11px] font-mono text-slate-500 tabular-nums">
              Slope {data.model.calibrationSlope.toFixed(2)}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-slate-500 border-b border-slate-200/60 bg-white/40">
                <tr>
                  <th className="text-left pl-5 pr-2 py-2.5 font-medium">Band (xPts)</th>
                  <th className="text-right px-2 py-2.5 font-medium">Rows</th>
                  <th className="text-right px-2 py-2.5 font-medium">Mean Pred</th>
                  <th className="text-right px-2 py-2.5 font-medium">Mean Act</th>
                  <th className="text-right px-2 py-2.5 font-medium">Bias</th>
                  <th className="text-right pl-2 pr-5 py-2.5 font-medium">RMSE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/50 font-mono tabular-nums">
                {data.model.calibrationBands.map((b) => (
                  <tr key={b.label}>
                    <td className="pl-5 pr-2 py-2.5 text-slate-800">{b.label}</td>
                    <td className="px-2 py-2.5 text-right text-slate-500">{b.n.toLocaleString()}</td>
                    <td className="px-2 py-2.5 text-right text-slate-700">{b.meanPred.toFixed(2)}</td>
                    <td className="px-2 py-2.5 text-right text-slate-700">{b.meanActual.toFixed(2)}</td>
                    <td className={`px-2 py-2.5 text-right font-semibold ${Math.abs(b.bias) <= 0.25 ? 'text-emerald-700' : 'text-amber-700'}`}>
                      {signed(b.bias)}
                    </td>
                    <td className="pl-2 pr-5 py-2.5 text-right text-slate-600">{b.rmse.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="liquid-glass rounded-3xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200/60">
            <h3 className="text-base font-semibold text-slate-900">Brier Scores &amp; Skill vs Base Rate</h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Probabilistic calibration across minutes, clean sheets, def-con &amp; hauls
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-slate-500 border-b border-slate-200/60 bg-white/40">
                <tr>
                  <th className="text-left pl-5 pr-2 py-2.5 font-medium">Event</th>
                  <th className="text-right px-2 py-2.5 font-medium">Brier</th>
                  <th className="text-right px-2 py-2.5 font-medium">Base Rate</th>
                  <th className="text-right px-2 py-2.5 font-medium">Ref Brier</th>
                  <th className="text-right pl-2 pr-5 py-2.5 font-medium">BSS</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/50 font-mono tabular-nums">
                {data.model.brierDetails.map((b) => (
                  <tr key={b.label}>
                    <td className="pl-5 pr-2 py-2.5 font-sans text-slate-800">{b.label}</td>
                    <td className="px-2 py-2.5 text-right text-slate-900">{b.brier.toFixed(3)}</td>
                    <td className="px-2 py-2.5 text-right text-slate-500">{(b.baseRate * 100).toFixed(1)}%</td>
                    <td className="px-2 py-2.5 text-right text-slate-500">{b.brierRef.toFixed(3)}</td>
                    <td className={`pl-2 pr-5 py-2.5 text-right font-semibold ${b.skillScore > 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
                      {b.skillScore >= 0 ? '+' : ''}{b.skillScore.toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* 4c. Component Calibration Audit & Archive Coverage */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 items-start">
        <section className="liquid-glass rounded-3xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200/60">
            <h3 className="text-base font-semibold text-slate-900">Component Calibration Audit</h3>
            <p className="text-xs text-slate-500 mt-0.5">Mean predicted points per player-fixture vs actual across all walk-forward rows.</p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-slate-500 border-b border-slate-200/60 bg-white/40">
                <tr>
                  <th className="text-left pl-5 pr-2 py-2.5 font-medium">Component</th>
                  <th className="text-right px-2 py-2.5 font-medium">Predicted</th>
                  <th className="text-right px-2 py-2.5 font-medium">Actual</th>
                  <th className="text-right pl-2 pr-5 py-2.5 font-medium">Bias</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/50 font-mono tabular-nums">
                {data.model.componentAudit.map((row) => (
                  <tr key={row.component}>
                    <td className="pl-5 pr-2 py-2 font-sans font-medium text-slate-900">{row.component}</td>
                    <td className="px-2 py-2 text-right text-[#37003C] font-semibold">{row.meanPred.toFixed(4)}</td>
                    <td className="px-2 py-2 text-right text-slate-700">{row.meanActual.toFixed(4)}</td>
                    <td className={`pl-2 pr-5 py-2 text-right font-semibold ${Math.abs(row.bias) <= 0.04 ? 'text-emerald-700' : 'text-amber-700'}`}>
                      {row.bias >= 0 ? '+' : ''}{row.bias.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="liquid-glass rounded-3xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200/60">
            <h3 className="text-base font-semibold text-slate-900">Historical Archive Coverage</h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Persistent FPL code match: {data.model.codeMatchedPlayers} · Name fallback: {data.model.nameFallbackPlayers} · Unmatched: {data.model.unmatchedPlayers}
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-slate-500 border-b border-slate-200/60 bg-white/40">
                <tr>
                  <th className="text-left pl-5 pr-2 py-2.5 font-medium">Season</th>
                  <th className="text-right px-2 py-2.5 font-medium">Rows</th>
                  <th className="text-right px-2 py-2.5 font-medium">Players</th>
                  <th className="text-right px-2 py-2.5 font-medium">Code %</th>
                  <th className="text-right pl-2 pr-5 py-2.5 font-medium">Def-Con</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/50 font-mono tabular-nums">
                {data.model.coverage.map((c) => (
                  <tr key={c.season}>
                    <td className="pl-5 pr-2 py-2 font-sans font-medium text-slate-900">{c.season}</td>
                    <td className="px-2 py-2 text-right text-slate-700">{c.rows.toLocaleString()}</td>
                    <td className="px-2 py-2 text-right text-slate-700">{c.players.toLocaleString()}</td>
                    <td className="px-2 py-2 text-right text-emerald-700">{c.rows > 0 ? Math.round((c.withCode / c.rows) * 100) : 0}%</td>
                    <td className="pl-2 pr-5 py-2 text-right text-slate-600">
                      {c.withDefCon > 0 ? (
                        c.withDefCon.toLocaleString()
                      ) : (
                        <span className="font-sans text-slate-400">N/A (pre-rule)</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="px-5 py-3 border-t border-slate-200/50 bg-white/30 text-[11px] text-slate-500 space-y-1">
            <div>FPL introduced Defensive Contribution stats in 2025/26; 2024/25 rows supply xG, xA, minutes &amp; BPS priors only.</div>
            <div>Selected reason: {data.model.selectedReason}</div>
          </div>
        </section>
      </div>

      {/* 5. GW Point Component Breakdown Table */}
      <section className="liquid-glass rounded-3xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200/60 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <h3 className="text-base font-semibold text-slate-900">GW{data.nextGW} Point Component Breakdown (Top 60)</h3>
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="liquid-segmented p-1 rounded-xl inline-flex items-center gap-0.5">
              {(['ALL', 'GKP', 'DEF', 'MID', 'FWD'] as const).map((pos) => (
                <button
                  key={pos}
                  type="button"
                  onClick={() => setTablePos(pos)}
                  className={`px-2.5 py-1 text-[11px] rounded-lg transition-all ${
                    tablePos === pos ? 'bg-white text-[#37003C] shadow-sm font-semibold' : 'text-slate-600'
                  }`}
                >
                  {pos}
                </button>
              ))}
            </div>
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as BreakdownSortKey)}
              aria-label="Sort component breakdown"
              className="px-3 py-1.5 rounded-xl bg-white/75 border border-slate-200/80 text-xs text-slate-800 focus:outline-none"
            >
              <option value="nextGwXPts">GW{data.nextGW} xPts</option>
              <option value="fiveGwXPts">5-GW xPts</option>
              <option value="rating10">Rating /10</option>
              <option value="appearance">Appearance Pts</option>
              <option value="xG">xG Points</option>
              <option value="xA">xA Points</option>
              <option value="xCS">xCS + GC Points</option>
              <option value="defCon">Def-Con Points</option>
              <option value="bonusSaves">Bonus &amp; Saves</option>
              <option value="cardsMomentum">Card Penalty (≤0)</option>
              <option value="consistencyPct">Consistency %</option>
              <option value="expectedMinutes">Expected Minutes</option>
              <option value="price">Price (£m)</option>
              <option value="webName">Player Name</option>
            </select>
            <button
              type="button"
              onClick={() => setSortAsc(!sortAsc)}
              aria-label="Toggle sort direction"
              className="liquid-btn p-1.5 rounded-xl bg-white/75 border border-slate-200/80 text-slate-700 hover:text-[#37003C]"
            >
              {sortAsc ? <ArrowUp className="w-3.5 h-3.5" /> : <ArrowDown className="w-3.5 h-3.5" />}
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="text-slate-500 border-b border-slate-200/60 bg-white/40">
              <tr>
                <th className="text-left pl-5 pr-2 py-3 font-medium">Player</th>
                <th className="text-right px-2 py-3 font-medium">xMins</th>
                <th className="text-right px-2 py-3 font-medium">App</th>
                <th className="text-right px-2 py-3 font-medium">xG Pts</th>
                <th className="text-right px-2 py-3 font-medium">xA Pts</th>
                <th className="text-right px-2 py-3 font-medium">
                  <StatTooltip label="xCS+GC" tip="Clean sheet expected points minus exact discrete Poisson goals conceded penalty -E[⌊G/2⌋] for GKP/DEF." />
                </th>
                <th className="text-right px-2 py-3 font-medium">
                  <StatTooltip label="DefCon" tip="2026/27 Defensive Contribution (+2 pts): DEF 10+ CBIT, MID/FWD 12+ CBIRT via Negative Binomial probability." />
                </th>
                <th className="text-right px-2 py-3 font-medium">Bonus/Sv</th>
                <th className="text-right px-2 py-3 font-medium">
                  <StatTooltip label="Cards" tip="Expected yellow (-1) and red (-3) card penalty — strictly ≤ 0 using single minutes fraction (pPlay × avgMins/90)." />
                </th>
                <th className="text-right px-2 py-3 font-medium">Cons%</th>
                <th className="text-right px-2 py-3 font-medium">GW{data.nextGW}</th>
                <th className="text-right px-2 py-3 font-medium">5-GW</th>
                <th className="text-right pl-2 pr-5 py-3 font-medium">Rating</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/50">
              {sortedPlayers.map((p) => (
                <tr
                  key={p.id}
                  onClick={() => onSelectPlayer(p)}
                  className="hover:bg-[#37003C]/[0.03] cursor-pointer transition-colors"
                >
                  <td className="pl-5 pr-2 py-2.5 whitespace-nowrap">
                    <div className="flex items-center gap-1.5">
                      <span className="font-medium text-slate-900">{p.webName}</span>
                      {p.isBlankNext && (
                        <span className="px-1 py-0.5 text-[10px] font-mono rounded bg-slate-100 text-slate-500">Blank</span>
                      )}
                      {p.isDgwNext && (
                        <span className="px-1 py-0.5 text-[10px] font-mono font-semibold rounded bg-[#37003C] text-[#00FF87]">DGW</span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                      {p.teamShort} · {p.position} · £{p.price.toFixed(1)}m
                      {p.setPieceRoles[0] ? ` · ${p.setPieceRoles[0]}` : ''}
                    </div>
                  </td>
                  <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-600">{p.expectedMinutes.toFixed(0)}</td>
                  <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-700">{p.breakdown.appearance.toFixed(2)}</td>
                  <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-700">{p.breakdown.xG.toFixed(2)}</td>
                  <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-700">{p.breakdown.xA.toFixed(2)}</td>
                  <td className={`px-2 py-2.5 text-right font-mono tabular-nums ${p.breakdown.xCS < 0 ? 'text-rose-700' : 'text-slate-700'}`}>
                    {p.breakdown.xCS.toFixed(2)}
                  </td>
                  <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-700">
                    {p.position === 'GKP' ? '—' : p.breakdown.defCon.toFixed(2)}
                  </td>
                  <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-600">{p.breakdown.bonusSaves.toFixed(2)}</td>
                  <td className="px-2 py-2.5 text-right font-mono tabular-nums text-rose-700">
                    {p.breakdown.cardsMomentum.toFixed(2)}
                  </td>
                  <td className="px-2 py-2.5 text-right font-mono tabular-nums text-slate-600">{p.consistencyPct}%</td>
                  <td className="px-2 py-2.5 text-right font-mono font-semibold text-[#37003C] tabular-nums">{p.nextGwXPts.toFixed(2)}</td>
                  <td className="px-2 py-2.5 text-right font-mono text-emerald-700 tabular-nums">{p.fiveGwXPts.toFixed(1)}</td>
                  <td className="pl-2 pr-5 py-2.5 text-right font-mono tabular-nums text-slate-700">{p.rating10.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
