import React from 'react';
import type { HudStat, SeatState } from '../types/poker';
import { PlayingCard } from './PlayingCard';

interface PlayerSeatProps {
  seat: SeatState;
  hud?: HudStat;
  showHud: boolean;
  fourColor: boolean;
  isWinner: boolean;
  isLatestActor?: boolean;
  winAmount?: number;
  compact?: boolean;
}

const PROFILE_LABELS: Record<string, string> = {
  human: 'SEN',
  gto_pro: 'GTO+',
  tag: 'TAG',
  lag: 'LAG',
  calling_station: 'CS',
};

const ACTION_BADGE_STYLE: Record<string, string> = {
  fold: 'bg-slate-800 text-slate-300 border-slate-600',
  check: 'bg-sky-950/90 text-sky-200 border-sky-500/50',
  call: 'bg-sky-600 text-white border-sky-400',
  bet: 'bg-amber-600 text-white border-amber-400',
  raise: 'bg-orange-600 text-white border-orange-400',
  all_in: 'bg-rose-600 text-white border-rose-400 font-bold',
  sb: 'bg-slate-800/90 text-slate-300 border-slate-600',
  bb: 'bg-slate-800/90 text-slate-300 border-slate-600',
};

function formatActionLabel(action: string, amount: number): string {
  switch (action) {
    case 'fold':
      return 'FOLD';
    case 'check':
      return 'CHECK';
    case 'call':
      return amount > 0 ? `CALL ${amount}` : 'CALL';
    case 'bet':
      return `BET ${amount}`;
    case 'raise':
      return `RAISE → ${amount}`;
    case 'all_in':
      return amount > 0 ? `ALL-IN ${amount}` : 'ALL-IN';
    case 'sb':
      return `SB ${amount}`;
    case 'bb':
      return `BB ${amount}`;
    default:
      return action.toUpperCase();
  }
}

export const PlayerSeat: React.FC<PlayerSeatProps> = ({
  seat,
  hud,
  showHud,
  fourColor,
  isWinner,
  isLatestActor = false,
  winAmount,
  compact = false,
}) => {
  const showFaceUp = seat.hole_cards && seat.hole_cards.length === 2;
  const showFaceDown = !showFaceUp && seat.has_cards && !seat.folded;

  return (
    <div
      className={`flex flex-col items-center gap-1.5 select-none transition-opacity duration-200 ${
        seat.folded ? 'opacity-45' : ''
      }`}
    >
      {/* Cards */}
      <div className="flex items-center gap-1 min-h-[54px]">
        {showFaceUp &&
          seat.hole_cards.map((c, idx) => (
            <PlayingCard
              key={`${c}-${idx}`}
              card={c}
              fourColor={fourColor}
              size={seat.is_human ? 'md' : compact ? 'sm' : 'md'}
              highlight={isWinner}
              dimmed={seat.folded}
            />
          ))}
        {showFaceDown && (
          <>
            <PlayingCard faceDown size={compact ? 'xs' : 'sm'} />
            <PlayingCard faceDown size={compact ? 'xs' : 'sm'} />
          </>
        )}
      </div>

      {/* Clean Seat Card */}
      <div
        className={`relative min-w-[144px] max-w-[180px] rounded-2xl px-3 py-2 border backdrop-blur-md transition-all ${
          isWinner
            ? 'bg-amber-950/90 border-amber-400 shadow-lg shadow-amber-500/20'
            : seat.is_turn
            ? 'bg-slate-900 border-emerald-400 animate-turn-glow'
            : isLatestActor
            ? 'bg-slate-900 border-sky-400/70 shadow-lg shadow-sky-500/10'
            : 'bg-slate-900/90 border-slate-800 shadow-md'
        }`}
      >
        {/* Dealer Puck */}
        {seat.is_dealer && (
          <span
            title="Dealer (BTN)"
            className="absolute -top-2 -right-2 w-5 h-5 rounded-full bg-amber-400 text-slate-950 font-black text-[11px] flex items-center justify-center shadow border border-amber-200"
          >
            D
          </span>
        )}

        {/* Row 1: Name + Position */}
        <div className="flex items-center justify-between gap-1.5">
          <span className="font-semibold text-xs text-white truncate">{seat.name}</span>
          {seat.position && (
            <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 font-semibold shrink-0">
              {seat.position}
            </span>
          )}
        </div>

        {/* Row 2: Stack + Profile/Turn Tag */}
        <div className="flex items-center justify-between mt-1 gap-2">
          <span className="text-sm font-bold text-emerald-300 tabular-nums">
            {seat.chips.toLocaleString('tr-TR')}
          </span>
          {seat.all_in ? (
            <span className="text-[9px] font-bold uppercase px-1.5 py-0.5 rounded bg-rose-600 text-white">
              ALL-IN
            </span>
          ) : seat.is_turn ? (
            <span className="text-[9px] font-bold px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300">
              Sıra
            </span>
          ) : (
            <span className="text-[10px] text-slate-500 font-medium">
              {PROFILE_LABELS[seat.profile] || seat.profile.toUpperCase()}
            </span>
          )}
        </div>

        {/* Winner payout or subtle hand label on showdown / hero */}
        {isWinner && winAmount ? (
          <div className="mt-1 text-[11px] font-bold text-amber-300 truncate">
            +{winAmount.toLocaleString('tr-TR')} çip kazandı
          </div>
        ) : seat.is_human && seat.hand_description && !seat.folded ? (
          <div className="mt-0.5 text-[10px] text-slate-400 truncate">{seat.hand_description}</div>
        ) : null}

        {/* Optional HUD (Hidden by default for cleanliness) */}
        {showHud && hud && hud.hands > 0 && (
          <div className="mt-1.5 pt-1 border-t border-slate-800 flex items-center justify-between text-[10px] text-slate-400 tabular-nums">
            <span>V {hud.vpip}%</span>
            <span>P {hud.pfr}%</span>
            <span>AF {hud.af}</span>
          </div>
        )}
      </div>

      {/* Clear Action Callout + Current Street Bet */}
      <div className="flex items-center justify-center gap-1.5 min-h-[24px]">
        {seat.last_action && (
          <span
            className={`px-2.5 py-0.5 rounded-full text-[10px] font-bold tracking-wide border shadow-sm transition-transform ${
              ACTION_BADGE_STYLE[seat.last_action] || 'bg-slate-800 text-slate-200 border-slate-700'
            } ${isLatestActor ? 'ring-2 ring-white/60 scale-105' : ''}`}
          >
            {formatActionLabel(seat.last_action, seat.last_action_amount)}
          </span>
        )}
        {seat.street_bet > 0 && !seat.last_action && (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-amber-500/15 border border-amber-400/40 text-amber-200 text-[10px] font-bold tabular-nums">
            <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
            {seat.street_bet}
          </span>
        )}
      </div>
    </div>
  );
};
