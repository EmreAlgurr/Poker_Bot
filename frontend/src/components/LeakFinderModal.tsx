import React, { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, ChevronDown, ChevronUp, Cpu, ShieldAlert, Sparkles, Trash2, X } from 'lucide-react';
import { api } from '../api/client';
import type { DeepSolverStatus, LeakEntry, LeaksResponse } from '../types/poker';
import { PlayingCard } from './PlayingCard';

const SIX_MAX_SEATS: { pos: string; x: string; y: string }[] = [
  { pos: 'CO', x: '26%', y: '10%' },
  { pos: 'BTN', x: '74%', y: '10%' },
  { pos: 'SB', x: '92%', y: '50%' },
  { pos: 'BB', x: '74%', y: '90%' },
  { pos: 'UTG', x: '26%', y: '90%' },
  { pos: 'HJ', x: '8%', y: '50%' },
];

interface LeakFinderModalProps {
  open: boolean;
  fourColor: boolean;
  onClose: () => void;
}

const STREET_LABELS: Record<string, string> = {
  preflop: 'Preflop',
  flop: 'Flop',
  turn: 'Turn',
  river: 'River',
};

export const LeakFinderModal: React.FC<LeakFinderModalProps> = ({ open, fourColor, onClose }) => {
  const [data, setData] = useState<LeaksResponse | null>(null);
  const [solverStatus, setSolverStatus] = useState<DeepSolverStatus | null>(null);
  const [severityFilter, setSeverityFilter] = useState<'all' | 'blunder' | 'mistake'>('all');
  const [streetFilter, setStreetFilter] = useState<'all' | 'preflop' | 'flop' | 'turn' | 'river'>('all');
  const [solvingId, setSolvingId] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [error, setError] = useState('');

  const refresh = useCallback(
    (sev = severityFilter, st = streetFilter) => {
      api
        .getLeaks(sev, st)
        .then((res) => setData(res))
        .catch(() => setError('Leak Finder verileri yüklenemedi'));
    },
    [severityFilter, streetFilter]
  );

  useEffect(() => {
    if (!open) return;
    refresh(severityFilter, streetFilter);
    api
      .getDeepSolverStatus()
      .then((s) => setSolverStatus(s))
      .catch(() => {});
  }, [open, severityFilter, streetFilter, refresh]);

  const handleDeepSolve = async (leak: LeakEntry) => {
    setError('');
    setSolvingId(leak.id);
    try {
      await api.deepSolveLeak(leak.id);
      refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Derin analiz yapılamadı');
    } finally {
      setSolvingId(null);
    }
  };

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-3 sm:p-4">
      <div className="bg-[#121418] border border-zinc-800 rounded-2xl w-full max-w-5xl max-h-[90vh] flex flex-col overflow-hidden shadow-2xl">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-zinc-800 flex items-center justify-between bg-[#0e1014]">
          <div className="flex items-center gap-2.5">
            <ShieldAlert className="w-4 h-4 text-rose-400" />
            <h2 className="font-semibold text-sm text-zinc-100">
              Leak Finder — EV Kaybı &amp; Blunder Analizi (%0 Rake)
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-zinc-800 text-zinc-400 hover:text-white cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 overflow-y-auto flex-1 flex flex-col gap-4 text-xs">
          {error && (
            <div className="px-3 py-2 rounded-lg bg-rose-950/60 border border-rose-800/60 text-rose-200">
              {error}
            </div>
          )}

          {/* Threshold & Solver Status Bar */}
          <div className="rounded-xl bg-[#181b20] border border-zinc-800 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex items-center gap-2 text-zinc-300 flex-wrap">
              <span className="px-2 py-0.5 rounded bg-rose-950/70 border border-rose-800/60 text-rose-300 font-semibold">
                BLUNDER: v6.1 GTO &lt; %10
              </span>
              <span className="px-2 py-0.5 rounded bg-amber-950/70 border border-amber-800/60 text-amber-300 font-semibold">
                HATA: v6.1 GTO &lt; %22
              </span>
              <span className="text-zinc-500">· Rake: %0</span>
            </div>
            <div className="flex items-center gap-1.5 text-zinc-400">
              <Cpu className="w-3.5 h-3.5 text-emerald-400" />
              {solverStatus?.texassolver_installed ? (
                <span className="text-emerald-300 font-medium">TexasSolver CLI Aktif</span>
              ) : (
                <span>Derin Analiz: C++20 High-Precision DCFR (TexasSolver opsiyonel)</span>
              )}
            </div>
          </div>

          {/* 4 Summary Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3">
              <div className="text-[10px] uppercase text-zinc-500">Blunder Sayısı</div>
              <div className="text-xl font-bold text-rose-400 tabular-nums mt-0.5">
                {data?.stats.blunder_count ?? 0}
              </div>
            </div>
            <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3">
              <div className="text-[10px] uppercase text-zinc-500">Hata (Mistake)</div>
              <div className="text-xl font-bold text-amber-300 tabular-nums mt-0.5">
                {data?.stats.mistake_count ?? 0}
              </div>
            </div>
            <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3">
              <div className="text-[10px] uppercase text-zinc-500">Toplam EV Kaybı</div>
              <div className="text-xl font-bold text-zinc-100 tabular-nums mt-0.5">
                -{data?.stats.total_ev_lost_bb ?? 0} BB
              </div>
            </div>
            <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3">
              <div className="text-[10px] uppercase text-zinc-500">En Maliyetli Sokak</div>
              <div className="text-xl font-bold text-zinc-100 mt-0.5">
                {data && data.by_street.length > 0
                  ? `${STREET_LABELS[data.by_street[0].street] || data.by_street[0].street} (-${data.by_street[0].ev_loss_bb} BB)`
                  : '—'}
              </div>
            </div>
          </div>

          {/* Street & Position Breakdown */}
          {data && (data.by_street.length > 0 || data.by_position.length > 0) && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3 flex flex-col gap-2">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                  Sokaklara Göre EV Kaybı
                </div>
                <div className="flex flex-wrap gap-2">
                  {data.by_street.map((s) => (
                    <span
                      key={s.street}
                      className="px-2.5 py-1 rounded-lg bg-[#101216] border border-zinc-800 text-[11px] text-zinc-200 tabular-nums"
                    >
                      {STREET_LABELS[s.street] || s.street}:{' '}
                      <strong className="text-rose-300">-{s.ev_loss_bb} BB</strong> ({s.count})
                    </span>
                  ))}
                </div>
              </div>
              <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3 flex flex-col gap-2">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                  Pozisyonlara Göre EV Kaybı
                </div>
                <div className="flex flex-wrap gap-2">
                  {data.by_position.map((p) => (
                    <span
                      key={p.position}
                      className="px-2.5 py-1 rounded-lg bg-[#101216] border border-zinc-800 text-[11px] text-zinc-200 tabular-nums"
                    >
                      {p.position}: <strong className="text-rose-300">-{p.ev_loss_bb} BB</strong> ({p.count})
                    </span>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* Filters + Clear */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {(
                [
                  { k: 'all', l: 'Tümü' },
                  { k: 'blunder', l: 'Sadece Blunder' },
                  { k: 'mistake', l: 'Sadece Hata' },
                ] as const
              ).map((f) => (
                <button
                  key={f.k}
                  type="button"
                  onClick={() => setSeverityFilter(f.k)}
                  className={`px-2.5 py-1 rounded-md border text-[11px] font-medium cursor-pointer transition ${
                    severityFilter === f.k
                      ? 'bg-zinc-200 border-zinc-200 text-zinc-950'
                      : 'bg-[#181b20] border-zinc-800 text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {f.l}
                </button>
              ))}
              <span className="text-zinc-700 mx-1">|</span>
              {(['all', 'preflop', 'flop', 'turn', 'river'] as const).map((st) => (
                <button
                  key={st}
                  type="button"
                  onClick={() => setStreetFilter(st)}
                  className={`px-2.5 py-1 rounded-md border text-[11px] font-medium cursor-pointer transition ${
                    streetFilter === st
                      ? 'bg-zinc-200 border-zinc-200 text-zinc-950'
                      : 'bg-[#181b20] border-zinc-800 text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {st === 'all' ? 'Tüm Sokaklar' : STREET_LABELS[st]}
                </button>
              ))}
            </div>

            {data && data.leaks.length > 0 && (
              <button
                type="button"
                onClick={() => api.clearLeaks().then(() => refresh())}
                className="px-2.5 py-1 rounded-md bg-[#181b20] hover:bg-rose-950/60 border border-zinc-800 text-[11px] text-zinc-400 hover:text-rose-200 cursor-pointer"
              >
                Tümünü Temizle
              </button>
            )}
          </div>

          {/* Leak List */}
          {!data || data.leaks.length === 0 ? (
            <div className="rounded-xl bg-[#101216] border border-zinc-800 py-14 px-4 text-center text-zinc-500 leading-relaxed">
              Henüz kayıtlı Blunder veya Hata yok. Botlara karşı oynadığında EV kaybı{' '}
              <strong className="text-zinc-300">≥ 1.0 BB</strong> olan kararların otomatik olarak burada
              birikir; Postflop blunder&apos;larını tek tıkla derin solver ile analiz edebilirsin.
            </div>
          ) : (
            <div className="flex flex-col gap-2.5">
              {data.leaks.map((lk) => {
                const isPostflop = lk.board && lk.board.length >= 3;
                const isSolving = solvingId === lk.id;
                const isExpanded = expandedId === lk.id;
                const effBb = Math.round((lk.eff_stack / Math.max(1, lk.big_blind)) * 10) / 10;
                const potBb = Math.round((lk.pot / Math.max(1, lk.big_blind)) * 10) / 10;
                const callBb = Math.round((lk.to_call / Math.max(1, lk.big_blind)) * 10) / 10;
                return (
                  <div
                    key={lk.id}
                    className={`rounded-xl bg-[#181b20] border transition p-3.5 flex flex-col gap-2.5 ${
                      isExpanded ? 'border-zinc-600' : 'border-zinc-800 hover:border-zinc-700'
                    }`}
                  >
                    <div
                      role="button"
                      tabIndex={0}
                      onClick={() => setExpandedId(isExpanded ? null : lk.id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          setExpandedId(isExpanded ? null : lk.id);
                        }
                      }}
                      className="flex flex-wrap items-center justify-between gap-3 cursor-pointer select-none"
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <div className="flex items-center gap-1 shrink-0">
                          {lk.hero_cards.map((c, i) => (
                            <PlayingCard key={`${c}-${i}`} card={c} fourColor={fourColor} size="xs" />
                          ))}
                        </div>
                        <div className="min-w-0">
                          <div className="flex items-center gap-2 flex-wrap">
                            <span
                              className={`text-[10px] font-bold uppercase px-2 py-0.5 rounded border ${
                                lk.severity === 'blunder'
                                  ? 'bg-rose-950/80 border-rose-700/70 text-rose-300'
                                  : 'bg-amber-950/80 border-amber-700/70 text-amber-300'
                              }`}
                            >
                              {lk.severity === 'blunder' ? 'BLUNDER' : 'HATA'} · -{lk.ev_loss_bb} BB
                            </span>
                            <span className="font-semibold text-zinc-100">
                              El #{lk.hand_number} · {lk.hero_pos} · {STREET_LABELS[lk.street] || lk.street}
                            </span>
                            <span className="text-zinc-500 text-[11px] tabular-nums">
                              Pot {lk.pot} ({potBb} BB)
                            </span>
                          </div>
                          <div className="text-[11px] text-zinc-400 mt-1 flex items-center gap-2 flex-wrap">
                            <span>
                              Sen: <strong className="text-rose-300 uppercase">{lk.user_action}</strong> (v6.1 GTO %
                              {lk.gto_probs?.[lk.user_action] ?? 0})
                            </span>
                            <span>→</span>
                            <span>
                              v6.1 Öneri: <strong className="text-emerald-400 uppercase">{lk.best_action}</strong> (%
                              {lk.gto_probs?.[lk.best_action] ?? 0})
                            </span>
                            {isPostflop && (
                              <span className="font-mono text-[10px] text-zinc-300 bg-[#101216] px-1.5 py-0.5 rounded border border-zinc-800">
                                {lk.board.join(' ')}
                              </span>
                            )}
                          </div>
                        </div>
                      </div>

                      <div
                        className="flex items-center gap-1.5 shrink-0"
                        onClick={(e) => e.stopPropagation()}
                      >
                        {isPostflop && (
                          <button
                            type="button"
                            disabled={isSolving}
                            onClick={() => handleDeepSolve(lk)}
                            className="px-3 py-1.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-[11px] flex items-center gap-1.5 cursor-pointer disabled:opacity-50 transition"
                          >
                            <Sparkles className="w-3.5 h-3.5" />
                            {isSolving
                              ? 'Çözülüyor...'
                              : solverStatus?.texassolver_installed
                              ? 'TexasSolver Analiz'
                              : 'Derin Solver Analiz'}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => setExpandedId(isExpanded ? null : lk.id)}
                          title="Konumu Görselleştir"
                          className="p-1.5 rounded-lg text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800 cursor-pointer"
                        >
                          {isExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                        </button>
                        <button
                          type="button"
                          onClick={() => api.deleteLeak(lk.id).then(() => refresh())}
                          title="Sil"
                          className="p-1.5 rounded-lg text-zinc-500 hover:text-rose-300 hover:bg-zinc-800 cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>

                    {/* Visual Mini Poker Table Snapshot (Expands on Click) */}
                    {isExpanded && (
                      <div className="rounded-xl bg-[#101216] border border-zinc-800 p-4 flex flex-col gap-3">
                        <div className="relative mx-auto w-full max-w-[440px] h-[186px] flex items-center justify-center">
                          {/* Oval Table Felt */}
                          <div className="w-[82%] h-[76%] rounded-full bg-[#151a18] border-2 border-zinc-700/80 shadow-inner flex flex-col items-center justify-center gap-1.5 px-4">
                            <div className="flex items-center gap-1.5 text-[10px] font-semibold text-zinc-400 tabular-nums">
                              <span className="px-2 py-0.5 rounded bg-[#0c0e12] border border-zinc-800 text-amber-300">
                                POT {lk.pot} ({potBb} BB)
                              </span>
                              {lk.to_call > 0 && (
                                <span className="px-2 py-0.5 rounded bg-rose-950/60 border border-rose-800/60 text-rose-300">
                                  CALL {callBb} BB
                                </span>
                              )}
                            </div>

                            {/* Board Cards */}
                            {isPostflop ? (
                              <div className="flex items-center gap-1 mt-0.5">
                                {lk.board.map((c, idx) => (
                                  <PlayingCard key={`b-${c}-${idx}`} card={c} fourColor={fourColor} size="xs" />
                                ))}
                              </div>
                            ) : (
                              <span className="text-[10px] uppercase tracking-widest text-zinc-500 font-semibold">
                                Preflop Konumu
                              </span>
                            )}

                            <div className="text-[10px] text-zinc-500 flex items-center gap-2">
                              <span>{lk.hero_is_ip ? 'IP (Pozisyonda)' : 'OOP (Pozisyon Dışı)'}</span>
                              <span>·</span>
                              <span>Eff. Stack: {effBb} BB</span>
                              <span>·</span>
                              <span>Equity %{lk.equity_pct}</span>
                            </div>
                          </div>

                          {/* 6-Max Seats Around Table */}
                          {SIX_MAX_SEATS.map((seat) => {
                            const isHero = seat.pos === lk.hero_pos;
                            const isVillain = lk.villain_pos === seat.pos && !isHero;
                            return (
                              <div
                                key={seat.pos}
                                style={{ left: seat.x, top: seat.y }}
                                className="absolute -translate-x-1/2 -translate-y-1/2 flex flex-col items-center"
                              >
                                <div
                                  className={`px-2 py-0.5 rounded-full text-[10px] font-bold border flex items-center gap-1 shadow ${
                                    isHero
                                      ? 'bg-emerald-950 border-emerald-500 text-emerald-300'
                                      : isVillain
                                        ? 'bg-rose-950 border-rose-600 text-rose-300'
                                        : 'bg-[#181b20] border-zinc-800 text-zinc-500'
                                  }`}
                                >
                                  <span>{seat.pos}</span>
                                  {seat.pos === 'BTN' && (
                                    <span className="w-3.5 h-3.5 rounded-full bg-zinc-200 text-zinc-950 text-[8px] font-black inline-flex items-center justify-center">
                                      D
                                    </span>
                                  )}
                                </div>
                                {isHero && (
                                  <div className="flex items-center gap-0.5 mt-0.5">
                                    {lk.hero_cards.map((c, idx) => (
                                      <span
                                        key={`hc-${idx}`}
                                        className="px-1 py-0.2 rounded bg-zinc-900 border border-emerald-700/70 text-[9px] font-mono font-bold text-zinc-100"
                                      >
                                        {c}
                                      </span>
                                    ))}
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>

                        {/* v6.1 GTO Frequency Breakdown Bar */}
                        <div className="flex flex-col gap-1">
                          <div className="flex items-center justify-between text-[10px] text-zinc-400">
                            <span>v6.1 GTO Frekans Dağılımı</span>
                            <span className="tabular-nums">
                              Raise %{lk.gto_probs.raise} · Call %{lk.gto_probs.call} · Fold %{lk.gto_probs.fold}
                            </span>
                          </div>
                          <div className="h-2 rounded-full overflow-hidden bg-zinc-900 flex">
                            <div
                              style={{ width: `${lk.gto_probs.raise}%` }}
                              className="bg-rose-500/80 h-full"
                              title={`Raise %${lk.gto_probs.raise}`}
                            />
                            <div
                              style={{ width: `${lk.gto_probs.call}%` }}
                              className="bg-emerald-500/80 h-full"
                              title={`Call/Check %${lk.gto_probs.call}`}
                            />
                            <div
                              style={{ width: `${lk.gto_probs.fold}%` }}
                              className="bg-sky-600/80 h-full"
                              title={`Fold %${lk.gto_probs.fold}`}
                            />
                          </div>
                        </div>

                        {/* Action Sequence up to Blunder */}
                        {lk.action_timeline && lk.action_timeline.length > 0 && (
                          <div className="flex flex-col gap-1 border-t border-zinc-800/80 pt-2">
                            <div className="text-[10px] uppercase tracking-wider text-zinc-500 font-semibold">
                              Bu Karara Kadar Olan Aksiyonlar
                            </div>
                            <div className="flex flex-wrap gap-1.5">
                              {lk.action_timeline.map((step, idx) => (
                                <span
                                  key={idx}
                                  className="px-2 py-0.5 rounded bg-[#181b20] border border-zinc-800 text-[10px] text-zinc-300"
                                >
                                  {step}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Cached Deep Solver Analysis Result */}
                    {lk.deep_analysis && (
                      <div className="rounded-lg bg-[#101216] border border-zinc-800 p-3 flex flex-col gap-2">
                        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                          <span className="font-semibold text-emerald-300 flex items-center gap-1.5">
                            <AlertTriangle className="w-3.5 h-3.5" />
                            {lk.deep_analysis.engine}
                          </span>
                          <span className="text-zinc-500 font-mono text-[10px]">
                            Exploitability %{lk.deep_analysis.exploitability_pct} pot · {lk.deep_analysis.elapsed_ms}ms
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-2 tabular-nums text-[11px]">
                          <span className="px-2 py-1 rounded bg-[#181b20] border border-zinc-800 text-rose-300">
                            Raise: <strong>%{lk.deep_analysis.probs.raise}</strong>
                            {lk.deep_analysis.evs ? ` (EV ${lk.deep_analysis.evs.raise})` : ''}
                          </span>
                          <span className="px-2 py-1 rounded bg-[#181b20] border border-zinc-800 text-emerald-300">
                            Check/Call: <strong>%{lk.deep_analysis.probs.call}</strong>
                            {lk.deep_analysis.evs ? ` (EV ${lk.deep_analysis.evs.call})` : ''}
                          </span>
                          <span className="px-2 py-1 rounded bg-[#181b20] border border-zinc-800 text-sky-300">
                            Fold: <strong>%{lk.deep_analysis.probs.fold}</strong>
                            {lk.deep_analysis.evs ? ` (EV ${lk.deep_analysis.evs.fold})` : ''}
                          </span>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
