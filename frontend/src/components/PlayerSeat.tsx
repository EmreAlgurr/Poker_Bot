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
  fold: 'bg-zinc-900 text-zinc-400 border-zinc-800',
  check: 'bg-zinc-800 text-zinc-200 border-zinc-700',
  call: 'bg-blue-950/80 text-blue-200 border-blue-800/70',
  bet: 'bg-emerald-950/80 text-emerald-200 border-emerald-800/70',
  raise: 'bg-amber-950/80 text-amber-200 border-amber-800/70',
  all_in: 'bg-rose-950/90 text-rose-200 border-rose-700 font-semibold',
  sb: 'bg-zinc-900 text-zinc-400 border-zinc-800',
  bb: 'bg-zinc-900 text-zinc-400 border-zinc-800',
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
        className={`relative min-w-[144px] max-w-[180px] rounded-xl px-3 py-2 border transition-all ${
          isWinner
            ? 'bg-[#1d1c16] border-amber-500/60'
            : seat.is_turn
            ? 'bg-[#1a1d24] border-zinc-300 animate-turn-glow'
            : isLatestActor
            ? 'bg-[#181b21] border-zinc-600'
            : 'bg-[#14161a] border-zinc-800'
        }`}
      >
        {/* Dealer Puck */}
        {seat.is_dealer && (
          <span
            title="Dealer (BTN)"
            className="absolute -top-2 -right-2 w-5 h-5 rounded-full bg-zinc-200 text-zinc-950 font-bold text-[10px] flex items-center justify-center border border-zinc-400"
          >
            D
          </span>
        )}

        {/* Row 1: Name + Position */}
        <div className="flex items-center justify-between gap-1.5">
          <span className="font-medium text-xs text-zinc-100 truncate">{seat.name}</span>
          {seat.position && (
            <span className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-800/90 text-zinc-300 font-medium shrink-0">
              {seat.position}
            </span>
          )}
        </div>

        {/* Row 2: Stack + Profile/Turn Tag */}
        <div className="flex items-center justify-between mt-1 gap-2">
          <span className="text-sm font-semibold text-zinc-100 tabular-nums">
            {seat.chips.toLocaleString('tr-TR')}
          </span>
          {seat.all_in ? (
            <span className="text-[9px] font-semibold uppercase px-1.5 py-0.5 rounded bg-rose-900/80 text-rose-200 border border-rose-700/60">
              ALL-IN
            </span>
          ) : seat.is_turn ? (
            <span className="text-[9px] font-semibold px-1.5 py-0.5 rounded bg-zinc-200 text-zinc-950">
              Sıra
            </span>
          ) : (
            <span className="text-[10px] text-zinc-500 font-medium">
              {PROFILE_LABELS[seat.profile] || seat.profile.toUpperCase()}
            </span>
          )}
        </div>

        {/* Winner payout or subtle hand label on showdown / hero */}
        {isWinner && winAmount ? (
          <div className="mt-1 text-[11px] font-semibold text-amber-300 truncate">
            +{winAmount.toLocaleString('tr-TR')} çip kazandı
          </div>
        ) : seat.is_human && seat.hand_description && !seat.folded ? (
          <div className="mt-0.5 text-[10px] text-zinc-400 truncate">{seat.hand_description}</div>
        ) : null}

        {/* Optional HUD (Hidden by default for cleanliness) */}
        {showHud && hud && hud.hands > 0 && (
          <div className="mt-1.5 pt-1 border-t border-zinc-800 flex items-center justify-between text-[10px] text-zinc-400 tabular-nums">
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
            className={`px-2.5 py-0.5 rounded-md text-[10px] font-semibold tracking-wide border transition ${
              ACTION_BADGE_STYLE[seat.last_action] || 'bg-zinc-900 text-zinc-200 border-zinc-700'
            }`}
          >
            {formatActionLabel(seat.last_action, seat.last_action_amount)}
          </span>
        )}
        {seat.street_bet > 0 && !seat.last_action && (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-zinc-900 border border-zinc-700 text-zinc-200 text-[10px] font-semibold tabular-nums">
            <span className="w-1.5 h-1.5 rounded-full bg-zinc-400" />
            {seat.street_bet}
          </span>
        )}
      </div>
    </div>
  );
};
