import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

interface StatTooltipProps {
  label: React.ReactNode;
  tip: string;
  className?: string;
}

export function StatTooltip({ label, tip, className = '' }: StatTooltipProps) {
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number; below: boolean }>({
    top: 0,
    left: 0,
    below: false,
  });
  const triggerRef = useRef<HTMLSpanElement | null>(null);

  const updatePos = useCallback(() => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const below = rect.top < 96;
    const width = 232;
    const pad = 12;
    let left = rect.left + rect.width / 2 - width / 2;
    left = Math.max(pad, Math.min(window.innerWidth - width - pad, left));
    const top = below ? rect.bottom + 8 : rect.top - 8;
    setCoords({ top, left, below });
  }, []);

  useEffect(() => {
    if (!open) return;
    updatePos();
    window.addEventListener('scroll', updatePos, true);
    window.addEventListener('resize', updatePos);
    return () => {
      window.removeEventListener('scroll', updatePos, true);
      window.removeEventListener('resize', updatePos);
    };
  }, [open, updatePos]);

  return (
    <>
      <span
        ref={triggerRef}
        tabIndex={0}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        className={`underline decoration-dotted decoration-slate-400/80 underline-offset-2 cursor-help focus:outline-none focus-visible:ring-2 focus-visible:ring-[#37003C]/30 rounded-sm ${className}`}
      >
        {label}
      </span>
      {open &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            role="tooltip"
            style={{
              position: 'fixed',
              top: coords.top,
              left: coords.left,
              width: 232,
              transform: coords.below ? 'translateY(0)' : 'translateY(-100%)',
              zIndex: 9999,
            }}
            className="pointer-events-none bg-slate-900/95 backdrop-blur-xl text-white border border-white/15 rounded-xl px-3 py-2 text-[11px] leading-relaxed shadow-xl font-normal normal-case tracking-normal"
          >
            {tip}
          </div>,
          document.body,
        )}
    </>
  );
}
