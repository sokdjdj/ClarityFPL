import type { UpcomingFixture } from '../types/fpl';

const FDR_CLASSES: Record<number, string> = {
  1: 'bg-[#018749] text-white',
  2: 'bg-[#00FF87]/25 text-[#064E3B] border border-[#059669]/30',
  3: 'bg-slate-100 text-slate-800 border border-slate-200',
  4: 'bg-[#FF1751] text-white',
  5: 'bg-[#80072D] text-white',
};

export function FdrBadge({ fdr, label }: { fdr: number; label: string }) {
  const safeFdr = Math.max(1, Math.min(5, Math.round(fdr)));
  return (
    <span
      title={`FDR ${safeFdr}`}
      className={`inline-flex items-center px-1.5 py-0.5 text-[11px] font-mono font-medium rounded whitespace-nowrap shrink-0 tabular-nums ${FDR_CLASSES[safeFdr]}`}
    >
      {label}
    </span>
  );
}

export function FixtureStrip({ fixtures }: { fixtures: UpcomingFixture[] }) {
  if (!fixtures || fixtures.length === 0) {
    return (
      <span className="inline-flex items-center px-1.5 py-0.5 text-[11px] font-mono font-medium rounded bg-slate-100 text-slate-500 border border-slate-200 whitespace-nowrap shrink-0">
        Blank
      </span>
    );
  }

  return (
    <div className="flex items-center gap-1 whitespace-nowrap">
      {fixtures.slice(0, 3).map((fx, idx) => (
        <FdrBadge
          key={`${fx.event ?? 'na'}-${fx.opponentId}-${idx}`}
          fdr={fx.fdr}
          label={`${fx.opponentShort}(${fx.isHome ? 'H' : 'A'})`}
        />
      ))}
    </div>
  );
}
