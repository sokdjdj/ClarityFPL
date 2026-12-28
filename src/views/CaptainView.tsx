import { AlertTriangle, Crown, Shield, Sparkles, TrendingUp } from 'lucide-react';
import type { CaptainCandidate, CaptainRecommendationBundle, PlayerPrediction } from '../types/fpl';
import { FdrBadge } from '../components/FdrBadge';

interface CaptainViewProps {
  nextGW: number;
  teamName?: string;
  bundle: CaptainRecommendationBundle;
  onSelectPlayer: (p: PlayerPrediction) => void;
}

function labelBadgeClass(label: CaptainCandidate['labels'][number]): string {
  switch (label) {
    case 'Captain':
      return 'bg-[#37003C] text-[#00FF87]';
    case 'Vice':
      return 'bg-slate-800 text-white';
    case 'Safer pick':
      return 'bg-emerald-50 text-emerald-700 border border-emerald-200';
    case 'Differential':
      return 'bg-amber-50 text-amber-800 border border-amber-200';
  }
}

export function CaptainView({ nextGW, teamName, bundle, onSelectPlayer }: CaptainViewProps) {
  const captain = bundle.captain;
  const vice = bundle.viceCaptain;

  if (!captain && bundle.candidates.length === 0) {
    return null;
  }

  return (
    <section className="space-y-4" aria-label={`GW${nextGW} Squad Captain Picker`}>
      {/* Section Header */}
      <div className="liquid-glass rounded-3xl px-6 py-4 flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Crown className="w-4 h-4 text-[#37003C] shrink-0" />
            <h3 className="text-base font-semibold text-slate-900">
              GW{nextGW} Squad Captain Picker
              {teamName ? <span className="text-slate-500 font-normal"> · {teamName}</span> : null}
            </h3>
          </div>
          <p className="text-xs text-slate-500 mt-1">
            Ranks your squad&apos;s distinct (C, VC) pairs by analytical v5 expected points (C.xPts + (1 − C.pPlay) × VC.xPts) with 10,000-draw Dixon–Coles risk bands. Blank fixtures and 0% play probability players are excluded.
          </p>
        </div>
        <div className="text-[11px] font-mono text-slate-500 tabular-nums whitespace-nowrap shrink-0">
          Updated {new Date(bundle.lastUpdated).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
        </div>
      </div>

      {/* Recommended Analytical (C + VC) Hero Strip */}
      {captain && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="lg:col-span-2 liquid-glass-plum rounded-3xl p-6 text-white flex flex-col justify-between gap-5">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <div className="inline-flex items-center gap-1.5 text-xs font-medium text-[#00FF87]">
                  <Crown className="w-3.5 h-3.5" />
                  <span>Analytical Captain + Vice Pair · GW{nextGW}</span>
                </div>
                <div className="flex flex-wrap items-baseline gap-3 mt-2">
                  <button
                    type="button"
                    onClick={() => onSelectPlayer(captain.player)}
                    className="text-3xl font-semibold tracking-tight hover:text-[#00FF87] transition-colors text-left"
                  >
                    {captain.player.webName}
                  </button>
                  <span className="text-sm font-mono text-white/75 tabular-nums">
                    {captain.player.teamShort} · {captain.player.position} · £{captain.player.price.toFixed(1)}m
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2 mt-2">
                  {captain.player.nextFixtures[0] && (
                    <FdrBadge
                      fdr={captain.player.nextFixtures[0].fdr}
                      label={`${captain.player.nextFixtures[0].opponentShort}(${captain.player.nextFixtures[0].isHome ? 'H' : 'A'})`}
                    />
                  )}
                  <span className="text-xs font-mono text-white/80">
                    {captain.reasons.join(' · ')}
                  </span>
                </div>
              </div>

              <div className="text-right font-mono tabular-nums shrink-0">
                <div className="text-xs text-white/70">Doubled (C)</div>
                <div className="text-3xl font-semibold text-[#00FF87] leading-tight">
                  {captain.doubledPts.toFixed(2)}
                </div>
                <div className="text-[11px] text-white/70">
                  {captain.expectedPts.toFixed(2)} xPts · Rating {captain.captainRating.toFixed(1)}/10
                </div>
              </div>
            </div>

            {captain.injuryWarning && (
              <div className="rounded-xl bg-amber-500/20 border border-amber-300/40 px-3.5 py-2 text-xs text-amber-100 flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span>Fitness alert: {captain.injuryWarning}</span>
              </div>
            )}

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-3 border-t border-white/15 font-mono tabular-nums text-xs">
              <div>
                <div className="text-white/60 text-[11px] font-sans">~85% Interval (p10–p90)</div>
                <div className="text-white font-semibold mt-0.5">
                  {captain.intervalLow.toFixed(1)} – {captain.intervalHigh.toFixed(1)}
                </div>
              </div>
              <div>
                <div className="text-white/60 text-[11px] font-sans">Blank (≤2 pts)</div>
                <div className="text-white font-semibold mt-0.5">{Math.round(captain.pBlank2OrLess * 100)}%</div>
              </div>
              <div>
                <div className="text-white/60 text-[11px] font-sans">Haul (10+ pts)</div>
                <div className="text-[#00FF87] font-semibold mt-0.5">{Math.round(captain.pHaul10Plus * 100)}%</div>
              </div>
              <div>
                <div className="text-white/60 text-[11px] font-sans">Triple Captain Gain</div>
                <div className="text-white font-semibold mt-0.5">+{bundle.tripleCaptainGain.toFixed(2)} xPts</div>
              </div>
            </div>
          </div>

          <div className="liquid-glass rounded-3xl p-5 flex flex-col justify-between gap-4">
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-800 inline-flex items-center gap-1.5">
                  <Shield className="w-4 h-4 text-[#37003C]" />
                  <span>Analytical Vice-Captain</span>
                </span>
                <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                  Pair EV: {bundle.pairExpectedPts.toFixed(2)}
                </span>
              </div>

              {vice ? (
                <button
                  type="button"
                  onClick={() => onSelectPlayer(vice.player)}
                  className="w-full liquid-glass-subtle rounded-2xl p-4 text-left hover:border-[#37003C]/30 transition-colors"
                >
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="text-lg font-semibold text-slate-900">{vice.player.webName}</span>
                    <span className="text-sm font-mono font-semibold text-[#37003C] tabular-nums">
                      {vice.expectedPts.toFixed(2)} xPts
                    </span>
                  </div>
                  <div className="text-xs font-mono text-slate-500 tabular-nums mt-1">
                    {vice.player.teamShort} · {vice.player.position} · {Math.round(vice.pPlay * 100)}% play · {vice.ownershipPct.toFixed(1)}% own
                  </div>
                  <div className="text-[11px] text-slate-600 mt-1.5">{vice.reasons.join(' · ')}</div>
                </button>
              ) : (
                <div className="text-xs text-slate-500">No alternate vice-captain available.</div>
              )}
            </div>

            <div
              className={`rounded-2xl p-3.5 text-xs ${
                bundle.isCloseCall
                  ? 'bg-amber-50/90 border border-amber-200 text-amber-900'
                  : 'bg-emerald-50/90 border border-emerald-200 text-emerald-900'
              }`}
            >
              <div className="font-semibold flex items-center gap-1.5">
                {bundle.isCloseCall ? <AlertTriangle className="w-3.5 h-3.5" /> : <Sparkles className="w-3.5 h-3.5" />}
                <span>{bundle.isCloseCall ? 'Close Call' : 'Clear Frontrunner'}</span>
              </div>
              <p className="mt-1 leading-relaxed">
                {bundle.isCloseCall
                  ? `Top two differ by only ${bundle.closeCallDelta.toFixed(2)} xPts (within ±${bundle.uncertaintyThreshold.toFixed(2)} threshold). Use Blank % and ownership to break the tie.`
                  : `Top pick leads #2 by ${bundle.closeCallDelta.toFixed(2)} xPts — above the ±${bundle.uncertaintyThreshold.toFixed(2)} uncertainty band.`}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Ranked Squad Captain Table */}
      <div className="liquid-glass rounded-3xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200/60 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h4 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-[#37003C]" />
              <span>Squad Captain Candidates ({bundle.candidates.length})</span>
            </h4>
            <p className="text-xs text-slate-500 mt-0.5">
              Captain Rating = 10 × xPts / max(xPts in squad). Safer pick &amp; Differential labels apply to candidates rated ≥ 8.0.
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="text-slate-500 border-b border-slate-200/60 bg-white/40">
              <tr>
                <th className="text-left pl-5 pr-2 py-3 font-medium">#</th>
                <th className="text-left px-2 py-3 font-medium">Player &amp; Fixture</th>
                <th className="text-right px-2 py-3 font-medium">Rating</th>
                <th className="text-right px-2 py-3 font-medium">xPts</th>
                <th className="text-right px-2 py-3 font-medium">Doubled</th>
                <th className="text-right px-2 py-3 font-medium">Gap</th>
                <th className="text-right px-2 py-3 font-medium">Play / 60+</th>
                <th className="text-right px-2 py-3 font-medium">Blank ≤2</th>
                <th className="text-right px-2 py-3 font-medium">Haul 10+</th>
                <th className="text-right px-2 py-3 font-medium">~85% (p10–p90)</th>
                <th className="text-right px-2 py-3 font-medium">Own%</th>
                <th className="text-left pl-2 pr-5 py-3 font-medium">Key Drivers</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/50">
              {bundle.candidates.map((c) => {
                const fx = c.player.nextFixtures[0];
                return (
                  <tr
                    key={c.player.id}
                    onClick={() => onSelectPlayer(c.player)}
                    className="hover:bg-[#37003C]/[0.03] cursor-pointer transition-colors"
                  >
                    <td className="pl-5 pr-2 py-3 font-mono text-slate-500 tabular-nums">{c.rank}</td>
                    <td className="px-2 py-3 whitespace-nowrap">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-semibold text-slate-900">{c.player.webName}</span>
                        {c.labels.map((lb) => (
                          <span key={lb} className={`px-1.5 py-0.5 text-[10px] font-mono font-semibold rounded ${labelBadgeClass(lb)}`}>
                            {lb}
                          </span>
                        ))}
                        {c.player.isDgwNext && (
                          <span className="px-1 py-0.5 text-[10px] font-mono font-semibold rounded bg-[#37003C]/10 text-[#37003C]">
                            DGW
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-1.5 mt-1 text-[11px] font-mono text-slate-500 tabular-nums">
                        <span>{c.player.teamShort} · {c.player.position} · £{c.player.price.toFixed(1)}m</span>
                        {fx && <FdrBadge fdr={fx.fdr} label={`${fx.opponentShort}(${fx.isHome ? 'H' : 'A'})`} />}
                      </div>
                      {c.injuryWarning && (
                        <div className="mt-1 text-[10px] text-amber-700 font-medium flex items-center gap-1">
                          <AlertTriangle className="w-3 h-3 shrink-0" />
                          <span className="truncate max-w-[200px]">{c.injuryWarning}</span>
                        </div>
                      )}
                    </td>
                    <td className="px-2 py-3 text-right font-mono font-semibold text-[#37003C] tabular-nums">
                      {c.captainRating.toFixed(1)}
                    </td>
                    <td className="px-2 py-3 text-right font-mono font-semibold text-slate-900 tabular-nums">
                      {c.expectedPts.toFixed(2)}
                    </td>
                    <td className="px-2 py-3 text-right font-mono text-emerald-700 font-semibold tabular-nums">
                      {c.doubledPts.toFixed(2)}
                    </td>
                    <td className="px-2 py-3 text-right font-mono text-slate-500 tabular-nums">
                      {c.gapToTop === 0 ? '—' : `-${c.gapToTop.toFixed(2)}`}
                    </td>
                    <td className="px-2 py-3 text-right font-mono text-slate-700 tabular-nums whitespace-nowrap">
                      {Math.round(c.pPlay * 100)}% / {Math.round(c.p60Plus * 100)}%
                    </td>
                    <td className="px-2 py-3 text-right font-mono text-slate-700 tabular-nums">
                      {Math.round(c.pBlank2OrLess * 100)}%
                    </td>
                    <td className="px-2 py-3 text-right font-mono text-emerald-700 tabular-nums">
                      {Math.round(c.pHaul10Plus * 100)}%
                    </td>
                    <td className="px-2 py-3 text-right font-mono text-slate-600 tabular-nums whitespace-nowrap">
                      {c.intervalLow.toFixed(1)}–{c.intervalHigh.toFixed(1)}
                    </td>
                    <td className="px-2 py-3 text-right font-mono text-slate-600 tabular-nums">
                      {c.ownershipPct.toFixed(1)}%
                    </td>
                    <td className="pl-2 pr-5 py-3 text-[11px] text-slate-600 whitespace-nowrap">
                      {c.reasons.join(' · ')}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
