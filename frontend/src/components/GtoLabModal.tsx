import React, { useEffect, useState } from 'react';
import { Award, CheckCircle2, Cpu, Play, ShieldCheck, TrendingUp, X } from 'lucide-react';
import { api } from '../api/client';
import type { BenchmarkStatus, MccfrStatus } from '../types/poker';

interface GtoLabModalProps {
  open: boolean;
  onClose: () => void;
  onBlueprintUpdated: () => void;
}

export const GtoLabModal: React.FC<GtoLabModalProps> = ({
  open,
  onClose,
  onBlueprintUpdated,
}) => {
  const [tab, setTab] = useState<'train' | 'benchmark'>('train');
  const [status, setStatus] = useState<MccfrStatus | null>(null);
  const [benchStatus, setBenchStatus] = useState<BenchmarkStatus | null>(null);
  const [iters, setIters] = useState(2000000);
  const [pairs, setPairs] = useState(500);
  const [error, setError] = useState('');

  const refreshAll = () => {
    api
      .getTrainingStatus()
      .then((s) => {
        setStatus(s);
        if (!s.running && s.done > 0) {
          onBlueprintUpdated();
        }
      })
      .catch(() => {});

    api
      .getBenchmarkStatus()
      .then((b) => {
        setBenchStatus(b);
        if (!b.running && b.latest) {
          onBlueprintUpdated();
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    if (!open) return;
    refreshAll();
  }, [open]);

  useEffect(() => {
    if (!open || (!status?.running && !benchStatus?.running)) return;
    const id = setInterval(refreshAll, 1500);
    return () => clearInterval(id);
  }, [open, status?.running, benchStatus?.running]);

  if (!open) return null;

  const startTrain = async () => {
    setError('');
    try {
      await api.startTraining(iters);
      refreshAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Eğitim başlatılamadı');
    }
  };

  const startBenchmark = async () => {
    setError('');
    try {
      await api.startBenchmark(pairs);
      refreshAll();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Benchmark başlatılamadı');
    }
  };

  const pct =
    status && status.target > 0 ? Math.min(100, Math.round((status.done / status.target) * 100)) : 0;

  const latest = benchStatus?.latest;

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="bg-slate-900 border border-slate-700 rounded-3xl w-full max-w-3xl max-h-[88vh] flex flex-col overflow-hidden shadow-2xl">
        {/* Header */}
        <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <Cpu className="w-5 h-5 text-emerald-400" />
            <h2 className="font-bold text-base text-white">GTO Lab — MCCFR+ Eğitim & Poker Elo Arenası</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Tabs */}
        <div className="grid grid-cols-2 border-b border-slate-800 bg-slate-950/60">
          <button
            type="button"
            onClick={() => setTab('train')}
            className={`py-2.5 px-4 text-xs font-bold flex items-center justify-center gap-2 cursor-pointer ${
              tab === 'train'
                ? 'text-emerald-300 border-b-2 border-emerald-400 bg-slate-900/80'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Cpu className="w-4 h-4" />
            Eğitim (MCCFR+)
          </button>
          <button
            type="button"
            onClick={() => setTab('benchmark')}
            className={`py-2.5 px-4 text-xs font-bold flex items-center justify-center gap-2 cursor-pointer ${
              tab === 'benchmark'
                ? 'text-amber-300 border-b-2 border-amber-400 bg-slate-900/80'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Award className="w-4 h-4" />
            Benchmark & Poker Elo {latest ? `(${latest.elo})` : ''}
          </button>
        </div>

        <div className="p-5 overflow-y-auto flex-1 flex flex-col gap-4 text-xs">
          {error && (
            <div className="px-3 py-2 rounded-xl bg-rose-950/70 border border-rose-500/40 text-rose-200">
              {error}
            </div>
          )}

          {tab === 'train' ? (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2 bg-emerald-950/30 border border-emerald-500/25 rounded-2xl p-3.5">
                <div className="flex items-center gap-2 text-emerald-200 font-semibold">
                  <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
                  {status?.cpp_available
                    ? 'C++20 OpenMP Motor + Canlı DCFR Subgame Solver Aktif (Kayıpsız Binary Checkpoint)'
                    : status?.has_checkpoint
                      ? 'Tam Checkpoint Kalıcı (Regret & Strateji toplamları kayıpsız diske yazılır)'
                      : 'Blueprint diske kalıcı kaydedilir'}
                </div>
                <span className="text-[11px] text-slate-400">
                  {status?.cpu_workers ?? 14} CPU çekirdeği paralel
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="bg-slate-950/80 border border-slate-800 rounded-2xl p-3">
                  <div className="text-[11px] text-slate-400">Eğitilmiş El</div>
                  <div className="text-lg font-black text-emerald-400 tabular-nums mt-0.5">
                    {status?.total_iterations?.toLocaleString('tr-TR') ?? '0'}
                  </div>
                </div>
                <div className="bg-slate-950/80 border border-slate-800 rounded-2xl p-3">
                  <div className="text-[11px] text-slate-400">Karar Düğümü</div>
                  <div className="text-lg font-black text-sky-400 tabular-nums mt-0.5">
                    {status?.infosets?.toLocaleString('tr-TR') ?? '0'}
                  </div>
                </div>
                <div className="bg-slate-950/80 border border-slate-800 rounded-2xl p-3">
                  <div className="text-[11px] text-slate-400">Ort. Regret (↓0)</div>
                  <div className="text-lg font-black text-amber-300 tabular-nums mt-0.5">
                    {status?.avg_regret?.toFixed(4) ?? '0.0000'}
                  </div>
                </div>
                <div className="bg-slate-950/80 border border-slate-800 rounded-2xl p-3">
                  <div className="text-[11px] text-slate-400">Strateji Delta</div>
                  <div className="text-lg font-black text-slate-200 tabular-nums mt-0.5">
                    {status?.strategy_delta?.toFixed(4) ?? '0.0000'}
                  </div>
                </div>
              </div>

              <div className="bg-slate-950/70 border border-slate-800 rounded-2xl p-4 flex flex-col gap-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <label className="font-semibold text-slate-300">Çok Çekirdekli Ek Eğitim:</label>
                  <select
                    value={iters}
                    disabled={status?.running}
                    onChange={(e) => setIters(Number(e.target.value))}
                    className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-1.5 text-white"
                  >
                    <option value={500000}>+500,000 el (~3 sn · C++)</option>
                    <option value={2000000}>+2,000,000 el (~10 sn · C++)</option>
                    <option value={5000000}>+5,000,000 el (~25 sn · C++)</option>
                    <option value={10000000}>+10,000,000 el (~50 sn · C++)</option>
                  </select>
                </div>

                {status?.running && (
                  <div className="flex flex-col gap-1.5">
                    <div className="w-full h-2.5 bg-slate-800 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-gradient-to-r from-emerald-500 to-teal-400 transition-all"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <div className="text-[11px] text-emerald-300 text-right">{pct}%</div>
                  </div>
                )}

                <div className="text-slate-400">{status?.message}</div>

                <button
                  type="button"
                  disabled={status?.running}
                  onClick={startTrain}
                  className="w-full py-2.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold flex items-center justify-center gap-2 cursor-pointer disabled:opacity-50"
                >
                  <Play className="w-4 h-4" />
                  {status?.running ? 'Eğitim Devam Ediyor...' : 'Çok Çekirdekli MCCFR+ Eğitimi Başlat'}
                </button>
              </div>

              {status?.training_history && status.training_history.length > 0 && (
                <div className="bg-slate-950/70 border border-slate-800 rounded-2xl p-3.5 flex flex-col gap-2">
                  <div className="font-bold text-slate-300">Yakınsama Geçmişi</div>
                  <div className="flex flex-col gap-1.5 max-h-36 overflow-y-auto">
                    {[...status.training_history].reverse().slice(0, 8).map((h, i) => (
                      <div
                        key={i}
                        className="flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-slate-900/80 text-[11px]"
                      >
                        <span className="font-semibold text-emerald-300">
                          {h.total_iterations.toLocaleString('tr-TR')} el
                        </span>
                        <span className="text-slate-400">{h.infosets.toLocaleString('tr-TR')} infoset</span>
                        <span className="text-amber-300 tabular-nums">Regret: {h.avg_regret}</span>
                        <span className="text-slate-400 tabular-nums">Δ: {h.strategy_delta}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          ) : (
            <>
              <p className="text-slate-300 leading-relaxed">
                <strong>Duplicate Dealing (Ayna Dağıtım):</strong> Şansı sıfırlamak için aynı kartlar önce
                GTO Pro’ya, sonra koltuklar değiştirilerek rakibe dağıtılır. Elde edilen{' '}
                <span className="text-emerald-300">BB/100</span> skorlarından satrançtaki gibi{' '}
                <span className="text-amber-300">Poker Elo</span> puanı hesaplanır.
              </p>

              {/* Run Controls */}
              <div className="bg-slate-950/70 border border-slate-800 rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <span className="font-semibold text-slate-300">Test Boyutu:</span>
                  <select
                    value={pairs}
                    disabled={benchStatus?.running}
                    onChange={(e) => setPairs(Number(e.target.value))}
                    className="bg-slate-900 border border-slate-700 rounded-xl px-3 py-1.5 text-white"
                  >
                    <option value={250}>Hızlı — 250 Çift/Rakip (2,500 el · Sabit Seed)</option>
                    <option value={500}>Standart — 500 Çift/Rakip (5,000 el · Sabit Seed)</option>
                    <option value={1000}>Hassas — 1,000 Çift/Rakip (10,000 el · Sabit Seed)</option>
                    <option value={2000}>Pro — 2,000 Çift/Rakip (20,000 el · Sabit Seed)</option>
                  </select>
                </div>

                <button
                  type="button"
                  disabled={benchStatus?.running}
                  onClick={startBenchmark}
                  className="px-4 py-2 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold flex items-center gap-2 cursor-pointer disabled:opacity-50"
                >
                  <TrendingUp className="w-4 h-4" />
                  {benchStatus?.running ? 'Maçlar Oynanıyor...' : 'Elo Benchmark Başlat'}
                </button>

                <div className="w-full text-[11px] text-slate-400">{benchStatus?.message}</div>
              </div>

              {latest && (
                <>
                  {/* Main Elo Hero Card */}
                  <div className="rounded-2xl bg-gradient-to-br from-amber-950/45 via-slate-950 to-emerald-950/35 border border-amber-500/40 p-4 flex flex-wrap items-center justify-between gap-4">
                    <div>
                      <div className="text-[11px] uppercase tracking-wider text-amber-300 font-bold">
                        Mevcut Poker Elo Puanı
                      </div>
                      <div className="flex items-baseline gap-3 mt-1">
                        <span className="text-4xl font-black text-white tabular-nums">{latest.elo}</span>
                        <span className="px-2.5 py-0.5 rounded-full bg-amber-500/20 border border-amber-400/40 text-amber-300 font-bold">
                          {latest.tier_tr}
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-400 mt-1">
                        {latest.blueprint_iterations.toLocaleString('tr-TR')} MCCFR eli ·{' '}
                        {latest.total_hands.toLocaleString('tr-TR')} duplicate el test edildi
                      </div>
                    </div>

                    <div className="flex gap-4">
                      <div className="text-right">
                        <div className="text-[11px] text-slate-400">Ortalama Kazanç</div>
                        <div className="text-xl font-black text-emerald-400 tabular-nums">
                          {latest.overall_bb_per_100 >= 0 ? '+' : ''}
                          {latest.overall_bb_per_100} BB/100
                        </div>
                        <div className="text-[11px] text-slate-400 tabular-nums">
                          {latest.overall_mbb_per_hand >= 0 ? '+' : ''}
                          {latest.overall_mbb_per_hand} mbb/h
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Opponent Table */}
                  <div className="bg-slate-950/80 border border-slate-800 rounded-2xl overflow-hidden">
                    <div className="px-3.5 py-2.5 bg-slate-900/80 border-b border-slate-800 font-bold text-slate-300 flex justify-between">
                      <span>Referans Rakip Havuzu Sonuçları</span>
                      <span className="text-[11px] text-slate-400 font-normal">± %95 Güven Aralığı</span>
                    </div>
                    <div className="divide-y divide-slate-800/80">
                      {latest.matches.map((m) => (
                        <div
                          key={m.opponent_key}
                          className="px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2"
                        >
                          <div>
                            <span className="font-bold text-white">{m.opponent_name}</span>
                            <span className="ml-2 text-[11px] text-slate-400">
                              (Elo {m.anchor_elo}) · {m.hands} el
                            </span>
                          </div>
                          <div className="flex items-center gap-3">
                            <span
                              className={`font-bold tabular-nums ${
                                m.bb_per_100 >= 0 ? 'text-emerald-400' : 'text-rose-400'
                              }`}
                            >
                              {m.bb_per_100 >= 0 ? '+' : ''}
                              {m.bb_per_100} ± {m.ci95_bb_per_100} BB/100
                            </span>
                            <span
                              className={`px-2 py-0.5 rounded-full text-[10px] font-bold inline-flex items-center gap-1 ${
                                m.verdict_tr === 'Net Galibiyet'
                                  ? 'bg-emerald-500/20 text-emerald-300'
                                  : m.verdict_tr === 'Üstün'
                                  ? 'bg-sky-500/20 text-sky-300'
                                  : 'bg-slate-800 text-slate-300'
                              }`}
                            >
                              {m.verdict_tr === 'Net Galibiyet' && <CheckCircle2 className="w-3 h-3" />}
                              {m.verdict_tr}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </>
              )}

              {/* Historical Elo Progression */}
              {benchStatus?.history && benchStatus.history.length > 1 && (
                <div className="bg-slate-950/70 border border-slate-800 rounded-2xl p-3.5 flex flex-col gap-2">
                  <div className="font-bold text-slate-300">Elo Gelişim Geçmişi</div>
                  <div className="flex flex-col gap-1.5 max-h-32 overflow-y-auto">
                    {benchStatus.history.map((run) => (
                      <div
                        key={run.run_id}
                        className="flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-slate-900/80 text-[11px]"
                      >
                        <span className="font-black text-amber-300">Elo {run.elo} ({run.tier_tr})</span>
                        <span className="text-slate-300">
                          {run.blueprint_iterations.toLocaleString('tr-TR')} MCCFR eli
                        </span>
                        <span className="text-emerald-400 font-semibold tabular-nums">
                          {run.overall_bb_per_100 >= 0 ? '+' : ''}
                          {run.overall_bb_per_100} BB/100
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
