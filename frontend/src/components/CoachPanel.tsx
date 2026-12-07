import React from 'react';
import { Compass } from 'lucide-react';
import type { CoachAdvice } from '../types/poker';

interface CoachPanelProps {
  gameId: string;
  handNumber: number;
  advice: CoachAdvice | null;
  loadingAdvice: boolean;
  phase: string;
}

export const CoachPanel: React.FC<CoachPanelProps> = ({
  handNumber,
  advice,
  loadingAdvice,
}) => {
  const subgameFactor = advice?.bot_strategy_factors?.find((f) => f.key === 'cpp_subgame');

  return (
    <aside className="w-full lg:w-[370px] xl:w-[395px] bg-[#14161a] border border-zinc-800 rounded-xl flex flex-col overflow-hidden max-h-[84vh]">
      <div className="px-4 py-2.5 border-b border-zinc-800 bg-[#101216] shrink-0 flex items-center justify-between">
        <div className="text-xs font-semibold text-zinc-100 flex items-center gap-1.5">
          <Compass className="w-3.5 h-3.5 text-emerald-400" />
          Canlı GTO Koç
        </div>
        <span className="text-[10px] text-zinc-500">El #{handNumber}</span>
      </div>

      <div className="p-4 overflow-y-auto flex-1 flex flex-col gap-3.5 text-xs">
        {loadingAdvice ? (
          <div className="text-zinc-500 py-12 text-center">
            Strateji ve olasılıklar hesaplanıyor...
          </div>
        ) : advice && advice.available ? (
          <div className="rounded-xl bg-[#191c22] border border-zinc-800 p-3.5 flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-sm text-zinc-100">{advice.hand_label}</span>
              {advice.math_vs_bot_comparison && (
                <span
                  className={`text-[10px] px-2 py-0.5 rounded-md font-medium border ${
                    advice.math_vs_bot_comparison.aligned
                      ? 'bg-emerald-950/60 text-emerald-300 border-emerald-800/60'
                      : 'bg-amber-950/60 text-amber-300 border-amber-800/60'
                  }`}
                >
                  {advice.math_vs_bot_comparison.aligned ? 'Aynı Fikirde' : 'GTO Farklılaşıyor'}
                </span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-lg bg-[#121418] border border-zinc-800 p-2.5">
                <div className="text-[10px] font-medium uppercase tracking-wide text-zinc-400">
                  Saf Matematik EV
                </div>
                <div className="text-xs font-semibold text-zinc-100 mt-1 leading-snug">
                  {advice.math_vs_bot_comparison?.math_pick || advice.ev_verdict}
                </div>
              </div>
              <div className="rounded-lg bg-[#121418] border border-zinc-700/80 p-2.5">
                <div className="text-[10px] font-medium uppercase tracking-wide text-emerald-400/90">
                  Bot GTO Önerisi
                </div>
                <div className="text-xs font-semibold text-white mt-1 leading-snug">
                  {advice.math_vs_bot_comparison?.bot_pick || advice.headline_action}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2 pt-2.5 border-t border-zinc-800">
              <div className="rounded-lg bg-[#121418] px-2 py-2 text-center border border-zinc-800/70">
                <div className="text-[9px] uppercase text-zinc-500 font-medium">Kazanma</div>
                <div className="text-xs font-bold text-zinc-100 tabular-nums mt-0.5">
                  %{advice.equity_pct ?? 0}
                </div>
              </div>
              <div className="rounded-lg bg-[#121418] px-2 py-2 text-center border border-zinc-800/70">
                <div className="text-[9px] uppercase text-zinc-500 font-medium">Pot Oranı</div>
                <div className="text-xs font-bold text-zinc-100 tabular-nums mt-0.5">
                  {advice.call_chips && advice.call_chips > 0 ? `%${advice.pot_odds_pct ?? 0}` : 'Ücretsiz'}
                </div>
              </div>
              <div className="rounded-lg bg-[#121418] px-2 py-2 text-center border border-zinc-800/70">
                <div className="text-[9px] uppercase text-zinc-500 font-medium">Out</div>
                <div className="text-xs font-bold text-zinc-100 tabular-nums mt-0.5">
                  {advice.outs_analysis?.total_outs
                    ? `${advice.outs_analysis.total_outs} Out`
                    : advice.street === 'preflop'
                    ? 'Preflop'
                    : '0'}
                </div>
              </div>
            </div>

            {advice.gto_probs && (
              <div className="flex flex-col gap-1.5 pt-2 border-t border-zinc-800">
                <div className="flex items-center justify-between text-[10px] text-zinc-500">
                  <span>v6.1 GTO Dağılımı</span>
                  {subgameFactor && (
                    <span className="text-zinc-400 font-mono text-[9px]">
                      C++ DCFR · {subgameFactor.badge}
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-3 gap-1.5 text-[11px] tabular-nums">
                  <div className="rounded-md bg-[#121418] border border-zinc-800 px-2 py-1 flex items-center justify-between">
                    <span className="text-zinc-400">Raise</span>
                    <span className="font-semibold text-zinc-100">%{advice.gto_probs.raise ?? 0}</span>
                  </div>
                  <div className="rounded-md bg-[#121418] border border-zinc-800 px-2 py-1 flex items-center justify-between">
                    <span className="text-zinc-400">Call</span>
                    <span className="font-semibold text-zinc-100">%{advice.gto_probs.call ?? 0}</span>
                  </div>
                  <div className="rounded-md bg-[#121418] border border-zinc-800 px-2 py-1 flex items-center justify-between">
                    <span className="text-zinc-400">Fold</span>
                    <span className="font-semibold text-zinc-100">%{advice.gto_probs.fold ?? 0}</span>
                  </div>
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="text-zinc-500 py-12 text-center leading-relaxed">
            Sıra sana geldiğinde elin matematiği, out sayısı ve v6.1 GTO önerisi burada görünür.
          </div>
        )}
      </div>
    </aside>
  );
};
