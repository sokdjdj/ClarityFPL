import React from 'react';

const KEY_REPLACEMENTS: Array<[RegExp, string]> = [
  [/\bnextGwXPts\b/g, 'Next-GW xPts'],
  [/\bfiveGwXPts\b/g, '5-GW xPts'],
  [/\bxGPer90\b/g, 'xG/90'],
  [/\bxAPer90\b/g, 'xA/90'],
  [/\bxGCPer90\b/g, 'xGC/90'],
  [/\bexpectedMinutes\b/g, 'xMins'],
  [/\bexpectedMins\b/g, 'xMins'],
  [/\bptsPerMillion5GW\b/g, '5-GW Value (xPts/£m)'],
  [/\bdefConProb\b/g, 'Def-Con Prob'],
  [/\bdefConPer90\b/g, 'Def-Con/90'],
  [/\bownershipPct\b/g, 'Ownership %'],
  [/\bchanceOfPlaying\b/g, 'Fit %'],
];

function sanitizeText(raw: string): string {
  let out = raw.replace(/```[\s\S]*?```/g, (block) => block.replace(/```[a-z]*\n?/gi, '').replace(/```/g, ''));
  out = out.replace(/\$([^$\n]{1,60})\$/g, '$1');
  for (const [re, replacement] of KEY_REPLACEMENTS) {
    out = out.replace(re, replacement);
  }
  return out;
}

function renderInline(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const pattern = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let idx = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith('**') && token.endsWith('**')) {
      nodes.push(
        <strong key={idx++} className="font-semibold text-slate-900">
          {token.slice(2, -2)}
        </strong>,
      );
    } else if (token.startsWith('*') && token.endsWith('*')) {
      nodes.push(
        <em key={idx++} className="italic text-slate-700">
          {token.slice(1, -1)}
        </em>,
      );
    } else if (token.startsWith('`') && token.endsWith('`')) {
      nodes.push(
        <code
          key={idx++}
          className="px-1 py-0.5 rounded bg-[#37003C]/8 text-[#37003C] font-mono text-[12px]"
        >
          {token.slice(1, -1)}
        </code>,
      );
    }
    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

export function FormattedAiMessage({ content }: { content: string }) {
  const cleaned = sanitizeText(content);
  const lines = cleaned.split(/\r?\n/);
  const blocks: React.ReactNode[] = [];

  let listItems: string[] = [];
  let orderedItems: string[] = [];

  const flushLists = (keyPrefix: string) => {
    if (listItems.length > 0) {
      blocks.push(
        <ul key={`${keyPrefix}-ul`} className="space-y-1.5 my-2 pl-1">
          {listItems.map((item, i) => (
            <li key={i} className="flex items-start gap-2 text-[13.5px] leading-relaxed text-slate-700">
              <span className="mt-2 w-1.5 h-1.5 rounded-full bg-[#37003C]/70 shrink-0" aria-hidden="true" />
              <span>{renderInline(item)}</span>
            </li>
          ))}
        </ul>,
      );
      listItems = [];
    }
    if (orderedItems.length > 0) {
      blocks.push(
        <ol key={`${keyPrefix}-ol`} className="space-y-1.5 my-2 pl-1">
          {orderedItems.map((item, i) => (
            <li key={i} className="flex items-start gap-2 text-[13.5px] leading-relaxed text-slate-700">
              <span className="font-mono text-[11px] font-semibold text-[#37003C] mt-0.5 w-4 shrink-0 tabular-nums">
                {i + 1}.
              </span>
              <span>{renderInline(item)}</span>
            </li>
          ))}
        </ol>,
      );
      orderedItems = [];
    }
  };

  lines.forEach((line, idx) => {
    const trimmed = line.trim();
    if (!trimmed) {
      flushLists(`b-${idx}`);
      return;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (headingMatch) {
      flushLists(`h-${idx}`);
      const level = headingMatch[1].length;
      const cls =
        level <= 2
          ? 'text-[15px] font-semibold text-[#37003C] mt-3 mb-1.5'
          : 'text-[13.5px] font-semibold text-slate-900 mt-2.5 mb-1';
      blocks.push(
        <h4 key={`h-${idx}`} className={cls}>
          {renderInline(headingMatch[2])}
        </h4>,
      );
      return;
    }

    const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/);
    if (ulMatch) {
      if (orderedItems.length > 0) flushLists(`sw-${idx}`);
      listItems.push(ulMatch[1]);
      return;
    }

    const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
    if (olMatch) {
      if (listItems.length > 0) flushLists(`sw-${idx}`);
      orderedItems.push(olMatch[1]);
      return;
    }

    flushLists(`p-${idx}`);
    blocks.push(
      <p key={`p-${idx}`} className="text-[13.5px] leading-relaxed text-slate-700 my-1.5">
        {renderInline(trimmed)}
      </p>,
    );
  });

  flushLists('end');

  return <div className="space-y-0.5">{blocks}</div>;
}
