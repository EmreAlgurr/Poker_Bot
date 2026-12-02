import React, { useEffect, useState } from 'react';
import { ChevronLeft, ChevronRight, History, X } from 'lucide-react';
import { api } from '../api/client';
import type { HistoryDetail, HistorySummary } from '../types/poker';
import { PlayingCard } from './PlayingCard';

interface HandHistoryModalProps {
  open: boolean;
  fourColor: boolean;
  onClose: () => void;
}

export const HandHistoryModal: React.FC<HandHistoryModalProps> = ({
  open,
  fourColor,
  onClose,
}) => {
  const [filter, setFilter] = useState<'all' | 'won' | 'lost'>('all');
  const [summaries, setSummaries] = useState<HistorySummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [selected, setSelected] = useState<HistoryDetail | null>(null);
  const [stepIdx, setStepIdx] = useState(0);

  useEffect(() => {
    if (!open) return;
    setLoading(true);
    api
      .listHistory()
      .then((res) => setSummaries(res.hands))
      .catch(() => {})
      .finally(() => setLoading(false));
  }, [open]);

  if (!open) return null;

  const filtered = summaries.filter((h) => {
    if (filter === 'won') return h.hero_net > 0;
    if (filter === 'lost') return h.hero_net < 0;
    return true;
  });

  const openReplay = async (handId: string) => {
    setLoading(true);
    try {
      const detail = await api.getHistoryDetail(handId);
      setSelected(detail);
      setStepIdx(Math.max(0, detail.events.length - 1));
    } finally {
      setLoading(false);
    }
  };

  const currentEv = selected ? selected.events[stepIdx] : null;

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="bg-slate-900 border border-slate-700 rounded-3xl w-full max-w-4xl max-h-[88vh] flex flex-col overflow-hidden shadow-2xl">
        {/* Header */}
        <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <History className="w-5 h-5 text-amber-400" />
            <h2 className="font-bold text-base text-white">
              {selected ? `El #${selected.hand_number} Tekrarı (Replay)` : 'El Geçmişi (Hand History)'}
            </h2>
          </div>
          <div className="flex items-center gap-2">
            {selected && (
              <button
                type="button"
                onClick={() => setSelected(null)}
                className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-200 cursor-pointer"
              >
                ← Listeye Dön
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              className="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white cursor-pointer"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        <div className="p-5 overflow-y-auto flex-1">
          {!selected ? (
            <>
              <div className="flex items-center gap-2 mb-4">
                {(['all', 'won', 'lost'] as const).map((f) => (
                  <button
                    key={f}
                    type="button"
                    onClick={() => setFilter(f)}
                    className={`px-3 py-1.5 rounded-xl text-xs font-bold cursor-pointer ${
                      filter === f
                        ? 'bg-emerald-500 text-slate-950'
                        : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                    }`}
                  >
                    {f === 'all' ? 'Tümü' : f === 'won' ? 'Kazandıklarım' : 'Kaybettiklerim'}
                  </button>
                ))}
              </div>

              {loading ? (
                <div className="text-center py-10 text-slate-400 text-sm">Yükleniyor...</div>
              ) : filtered.length === 0 ? (
                <div className="text-center py-10 text-slate-400 text-sm">
                  Henüz kaydedilmiş el bulunmuyor.
                </div>
              ) : (
                <div className="flex flex-col gap-2">
                  {filtered.map((h) => (
                    <button
                      key={h.hand_id}
                      type="button"
                      onClick={() => openReplay(h.hand_id)}
                      className="w-full p-3.5 rounded-2xl bg-slate-950/70 hover:bg-slate-800/80 border border-slate-800 flex flex-wrap items-center justify-between gap-3 text-left transition cursor-pointer"
                    >
                      <div className="flex items-center gap-3">
                        <span className="text-xs font-bold text-slate-400">#{h.hand_number}</span>
                        <div className="flex items-center gap-1">
                          {h.hero_cards.map((c, idx) => (
                            <PlayingCard key={idx} card={c} size="xs" fourColor={fourColor} />
                          ))}
                        </div>
                        <div>
                          <div className="text-xs font-semibold text-slate-200">
                            {h.mode === 'heads_up' ? '1v1 Heads-Up' : '6-Max'} · Blind {h.blinds}
                          </div>
                          <div className="text-[11px] text-slate-400">
                            Board: {h.board.length ? h.board.join(' ') : 'Preflop bitti'} · Pot: {h.pot}
                          </div>
                        </div>
                      </div>

                      <div className="flex items-center gap-3">
                        <span
                          className={`text-sm font-black tabular-nums ${
                            h.hero_net > 0
                              ? 'text-emerald-400'
                              : h.hero_net < 0
                              ? 'text-rose-400'
                              : 'text-slate-300'
                          }`}
                        >
                          {h.hero_net > 0 ? `+${h.hero_net}` : h.hero_net} çip
                        </span>
                        <span className="text-xs text-emerald-400 font-semibold">İncele →</span>
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </>
          ) : (
            <div className="flex flex-col gap-4">
              {/* Revealed Players */}
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                {selected.players.map((p) => (
                  <div
                    key={p.seat_idx}
                    className="p-3 rounded-2xl bg-slate-950/80 border border-slate-800 flex items-center justify-between gap-2"
                  >
                    <div>
                      <div className="text-xs font-bold text-white">
                        {p.name} <span className="text-[10px] text-slate-400">({p.position})</span>
                      </div>
                      <div
                        className={`text-xs font-bold mt-0.5 tabular-nums ${
                          p.net_delta > 0
                            ? 'text-emerald-400'
                            : p.net_delta < 0
                            ? 'text-rose-400'
                            : 'text-slate-400'
                        }`}
                      >
                        {p.net_delta > 0 ? `+${p.net_delta}` : p.net_delta} çip
                      </div>
                    </div>
                    <div className="flex gap-1">
                      {p.hole_cards.map((c, idx) => (
                        <PlayingCard key={idx} card={c} size="xs" fourColor={fourColor} />
                      ))}
                    </div>
                  </div>
                ))}
              </div>

              {/* Step-by-step Board & Pot at current step */}
              <div className="p-4 rounded-2xl bg-emerald-950/40 border border-emerald-700/40 flex flex-col items-center gap-3">
                <div className="text-xs font-bold uppercase tracking-wider text-emerald-300">
                  Adım {stepIdx + 1} / {selected.events.length} · {currentEv?.street?.toUpperCase()} · Pot:{' '}
                  {currentEv?.pot_after ?? selected.total_pot}
                </div>
                <div className="flex items-center gap-2 min-h-[64px]">
                  {(currentEv?.board ?? selected.board).length > 0 ? (
                    (currentEv?.board ?? selected.board).map((c, idx) => (
                      <PlayingCard key={idx} card={c} size="sm" fourColor={fourColor} />
                    ))
                  ) : (
                    <span className="text-xs text-slate-400">Preflop (Board henüz açılmadı)</span>
                  )}
                </div>
                <div className="text-sm font-semibold text-white text-center">
                  {currentEv?.description}
                </div>
                {currentEv?.thought && (
                  <div className="w-full max-w-xl bg-slate-950/80 border border-slate-800 rounded-xl p-2.5 text-xs text-slate-300">
                    <span className="text-amber-300 font-bold">Bot Düşüncesi: </span>
                    {currentEv.thought.decision_reason} ({currentEv.thought.exploit_note})
                  </div>
                )}
              </div>

              {/* Step Controls */}
              <div className="flex items-center justify-between gap-2">
                <button
                  type="button"
                  disabled={stepIdx <= 0}
                  onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
                  className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-bold text-white flex items-center gap-1 cursor-pointer disabled:opacity-40"
                >
                  <ChevronLeft className="w-4 h-4" /> Önceki Adım
                </button>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, selected.events.length - 1)}
                  value={stepIdx}
                  onChange={(e) => setStepIdx(Number(e.target.value))}
                  className="flex-1 accent-emerald-500"
                />
                <button
                  type="button"
                  disabled={stepIdx >= selected.events.length - 1}
                  onClick={() => setStepIdx((i) => Math.min(selected.events.length - 1, i + 1))}
                  className="px-4 py-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-xs font-bold text-slate-950 flex items-center gap-1 cursor-pointer disabled:opacity-40"
                >
                  Sonraki Adım <ChevronRight className="w-4 h-4" />
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
