import React, { useEffect, useState } from 'react';
import { FastForward } from 'lucide-react';
import type { LegalActions } from '../types/poker';

interface ActionBarProps {
  legal: LegalActions | null;
  pot: number;
  bigBlind: number;
  phase: string;
  heroChips: number;
  disabled: boolean;
  isPlaying?: boolean;
  waitingActorName?: string;
  suggestedBet?: number;
  onSkipPlayback?: () => void;
  onAction: (action: string, amount?: number) => void;
  onNextHand: () => void;
  onRebuy: () => void;
}

export const ActionBar: React.FC<ActionBarProps> = ({
  legal,
  pot,
  bigBlind,
  phase,
  heroChips,
  disabled,
  isPlaying = false,
  waitingActorName,
  suggestedBet = 0,
  onSkipPlayback,
  onAction,
  onNextHand,
  onRebuy,
}) => {
  const [betTo, setBetTo] = useState<number>(0);

  useEffect(() => {
    if (legal) {
      setBetTo(legal.min_raise_to);
    }
  }, [legal]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (disabled) return;
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      const key = e.key.toLowerCase();
      if (phase === 'showdown') {
        if (key === ' ' || key === 'enter') {
          e.preventDefault();
          if (heroChips <= 0) onRebuy();
          else onNextHand();
        }
        return;
      }

      if (!legal) return;
      if (key === 'f' && legal.can_fold) {
        e.preventDefault();
        onAction('fold');
      } else if (key === 'c') {
        e.preventDefault();
        if (legal.can_check) onAction('check');
        else if (legal.call_amount > 0) onAction('call');
      } else if (key === 'r' && (legal.can_bet || legal.can_raise)) {
        e.preventDefault();
        onAction(legal.can_bet ? 'bet' : 'raise', betTo);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [disabled, phase, legal, betTo, heroChips, onAction, onNextHand, onRebuy]);

  if (phase === 'showdown' || phase === 'idle') {
    return (
      <div className="bg-slate-900/95 border border-slate-800 rounded-2xl px-5 py-3.5 flex flex-wrap items-center justify-center gap-3 shadow-xl">
        {heroChips <= 0 ? (
          <button
            onClick={onRebuy}
            disabled={disabled}
            className="px-6 py-2.5 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold text-sm transition cursor-pointer disabled:opacity-50"
          >
            Çip Bitti — Rebuy Yap & Devam Et
          </button>
        ) : (
          <button
            onClick={onNextHand}
            disabled={disabled}
            className="px-7 py-2.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-sm transition shadow-lg shadow-emerald-500/20 cursor-pointer disabled:opacity-50"
          >
            Yeni El Dağıt (Space)
          </button>
        )}
      </div>
    );
  }

  if (!legal) {
    return (
      <div className="bg-slate-900/90 border border-slate-800 rounded-2xl px-5 py-3 flex items-center justify-center gap-3 text-sm text-slate-300">
        <span>
          {waitingActorName ? `${waitingActorName} hamle yapıyor...` : 'Rakiplerin hamlesi bekleniyor...'}
        </span>
        {isPlaying && onSkipPlayback && (
          <button
            type="button"
            onClick={onSkipPlayback}
            className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-emerald-300 inline-flex items-center gap-1 cursor-pointer"
          >
            <FastForward className="w-3.5 h-3.5" />
            Atla
          </button>
        )}
      </div>
    );
  }

  const canAggress = legal.can_bet || legal.can_raise;
  const minR = legal.min_raise_to;
  const maxR = legal.max_raise_to;

  const setFractionPot = (frac: number) => {
    const potAfterCall = pot + legal.call_amount;
    const raw = legal.current_bet + Math.round(potAfterCall * frac);
    const clamped = Math.max(minR, Math.min(maxR, raw));
    setBetTo(clamped);
  };

  const quickButtons = [
    { label: 'Min', action: () => setBetTo(minR) },
    { label: '1/3 Pot', action: () => setFractionPot(0.33) },
    { label: '1/2 Pot', action: () => setFractionPot(0.5) },
    { label: '3/4 Pot', action: () => setFractionPot(0.75) },
    { label: 'Pot', action: () => setFractionPot(1.0) },
    { label: 'All-in', action: () => setBetTo(maxR) },
  ];

  return (
    <div className="bg-slate-900/95 border border-slate-800 rounded-2xl p-3.5 shadow-xl flex flex-col gap-2.5">
      {/* Crisp 1-line decision prompt */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs px-1">
        <span className="font-semibold text-emerald-300">
          {legal.can_check
            ? 'Sıra sende · Önünde bahis yok (Check ücretsiz)'
            : `Sıra sende · Görmek için ${legal.call_amount.toLocaleString('tr-TR')} çip gerekiyor`}
        </span>
        {canAggress && suggestedBet > 0 && (
          <button
            type="button"
            onClick={() => setBetTo(Math.max(minR, Math.min(maxR, suggestedBet)))}
            className="text-[11px] px-2 py-0.5 rounded-md bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 hover:bg-emerald-500/25 cursor-pointer"
          >
            Koç Önerisi: {suggestedBet} çip (Uygula)
          </button>
        )}
      </div>

      {canAggress && (
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 flex-wrap">
            {quickButtons.map((b) => (
              <button
                key={b.label}
                type="button"
                disabled={disabled}
                onClick={b.action}
                className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700 transition cursor-pointer disabled:opacity-40"
              >
                {b.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2 flex-1 min-w-[200px]">
            <input
              type="range"
              min={minR}
              max={maxR}
              step={Math.max(1, Math.floor(bigBlind / 2))}
              value={betTo}
              disabled={disabled}
              onChange={(e) => setBetTo(Number(e.target.value))}
              className="flex-1 accent-emerald-500 cursor-pointer"
            />
            <input
              type="number"
              min={minR}
              max={maxR}
              value={betTo}
              disabled={disabled}
              onChange={(e) => setBetTo(Math.max(minR, Math.min(maxR, Number(e.target.value) || minR)))}
              className="w-20 bg-slate-950 border border-slate-700 rounded-lg px-2 py-1 text-right text-sm font-bold text-amber-300 tabular-nums"
            />
          </div>
        </div>
      )}

      <div className="grid grid-cols-3 gap-2.5">
        <button
          type="button"
          disabled={disabled || !legal.can_fold}
          onClick={() => onAction('fold')}
          className="py-2.5 px-4 rounded-xl bg-slate-800 hover:bg-rose-950/80 hover:border-rose-500/60 border border-slate-700 text-slate-200 font-bold text-sm transition cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed"
        >
          Fold <span className="text-xs text-slate-400 font-normal">(F)</span>
        </button>

        {legal.can_check ? (
          <button
            type="button"
            disabled={disabled}
            onClick={() => onAction('check')}
            className="py-2.5 px-4 rounded-xl bg-sky-600 hover:bg-sky-500 text-white font-bold text-sm transition shadow-lg shadow-sky-600/20 cursor-pointer disabled:opacity-40"
          >
            Check <span className="text-xs text-sky-200 font-normal">(C)</span>
          </button>
        ) : (
          <button
            type="button"
            disabled={disabled || legal.call_amount <= 0}
            onClick={() => onAction('call')}
            className="py-2.5 px-4 rounded-xl bg-sky-600 hover:bg-sky-500 text-white font-bold text-sm transition shadow-lg shadow-sky-600/20 cursor-pointer disabled:opacity-40"
          >
            Call {legal.call_amount} <span className="text-xs text-sky-200 font-normal">(C)</span>
          </button>
        )}

        {canAggress ? (
          <button
            type="button"
            disabled={disabled}
            onClick={() => onAction(betTo >= maxR ? 'all_in' : legal.can_bet ? 'bet' : 'raise', betTo)}
            className="py-2.5 px-4 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-sm transition shadow-lg shadow-emerald-500/20 cursor-pointer disabled:opacity-40"
          >
            {betTo >= maxR
              ? `All-in (${maxR})`
              : legal.can_bet
              ? `Bet ${betTo}`
              : `Raise → ${betTo}`}{' '}
            <span className="text-xs text-emerald-950/75 font-normal">(R)</span>
          </button>
        ) : (
          <div className="py-2.5 px-4 rounded-xl bg-slate-800/40 border border-slate-800 text-slate-500 text-xs flex items-center justify-center">
            Raise Kapalı
          </div>
        )}
      </div>
    </div>
  );
};
