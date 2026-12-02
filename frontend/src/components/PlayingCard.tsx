import React from 'react';

interface PlayingCardProps {
  card?: string; // e.g., "As", "Td", or undefined for face-down
  faceDown?: boolean;
  fourColor?: boolean;
  size?: 'xs' | 'sm' | 'md' | 'lg';
  highlight?: boolean;
  dimmed?: boolean;
}

const SUIT_SYMBOLS: Record<string, string> = {
  s: '♠',
  h: '♥',
  d: '♦',
  c: '♣',
};

const SIZE_CLASSES: Record<string, string> = {
  xs: 'w-8 h-11 text-xs rounded',
  sm: 'w-11 h-16 text-sm rounded-md',
  md: 'w-14 h-20 text-base rounded-lg',
  lg: 'w-16 h-24 text-lg rounded-lg',
};

export const PlayingCard: React.FC<PlayingCardProps> = ({
  card,
  faceDown = false,
  fourColor = false,
  size = 'md',
  highlight = false,
  dimmed = false,
}) => {
  const sizeCls = SIZE_CLASSES[size] || SIZE_CLASSES.md;

  if (faceDown || !card) {
    return (
      <div
        className={`${sizeCls} animate-deal relative select-none border border-slate-500/50 bg-gradient-to-br from-emerald-900 via-slate-900 to-emerald-950 shadow-lg flex items-center justify-center overflow-hidden ${
          dimmed ? 'opacity-45' : ''
        }`}
      >
        <div
          className="w-[82%] h-[84%] rounded-sm border border-emerald-400/30 opacity-80"
          style={{
            backgroundImage:
              'repeating-linear-gradient(45deg, rgba(16,185,129,0.16) 0px, rgba(16,185,129,0.16) 2px, transparent 2px, transparent 6px)',
          }}
        />
      </div>
    );
  }

  const rawRank = card[0];
  const rank = rawRank === 'T' ? '10' : rawRank;
  const suit = card[1]?.toLowerCase() || 's';
  const symbol = SUIT_SYMBOLS[suit] || '♠';

  let colorClass = 'text-slate-900';
  if (suit === 'h') colorClass = 'text-rose-600';
  else if (suit === 'd') colorClass = fourColor ? 'text-blue-600' : 'text-rose-600';
  else if (suit === 'c') colorClass = fourColor ? 'text-emerald-600' : 'text-slate-900';

  return (
    <div
      className={`${sizeCls} animate-deal relative select-none bg-gradient-to-b from-white to-slate-100 shadow-lg flex flex-col justify-between p-1 border ${
        highlight
          ? 'border-amber-400 ring-2 ring-amber-400/80 shadow-amber-500/30'
          : 'border-slate-300'
      } ${dimmed ? 'opacity-50 grayscale-[40%]' : ''}`}
    >
      <div className={`leading-none font-bold tracking-tighter flex flex-col items-center self-start ${colorClass}`}>
        <span>{rank}</span>
        <span className="text-[0.78em] -mt-0.5">{symbol}</span>
      </div>
      <div className={`self-center leading-none ${size === 'xs' ? 'text-sm' : size === 'sm' ? 'text-lg' : 'text-2xl'} ${colorClass}`}>
        {symbol}
      </div>
      <div className={`leading-none font-bold tracking-tighter flex flex-col items-center self-end rotate-180 ${colorClass}`}>
        <span>{rank}</span>
      </div>
    </div>
  );
};
