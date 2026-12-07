import React, { useEffect, useState } from 'react';
import { Award, CheckCircle2, TrendingUp, X } from 'lucide-react';
import { api } from '../api/client';
import type { BenchmarkResult, BenchmarkStatus } from '../types/poker';

interface GtoLabModalProps {
  open: boolean;
  onClose: () => void;
  onBlueprintUpdated: () => void;
}

function formatCompactHands(n: number): string {
  if (!n || n <= 0) return '0';
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2)}B`;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1).replace(/\.0$/, '')}M`;
  if (n >= 1_000) return `${Math.round(n / 1_000)}K`;
  return String(n);
}

export const GtoLabModal: React.FC<GtoLabModalProps> = ({
  open,
  onClose,
  onBlueprintUpdated,
}) => {
  const [benchStatus, setBenchStatus] = useState<BenchmarkStatus | null>(null);
  const [deals6Max, setDeals6Max] = useState(200);
  const [error, setError] = useState('');

  const refreshBenchmark = () => {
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
    refreshBenchmark();
  }, [open]);

  useEffect(() => {
    if (!open || !benchStatus?.running) return;
    const id = setInterval(refreshBenchmark, 1500);
    return () => clearInterval(id);
  }, [open, benchStatus?.running]);

  if (!open) return null;

  const startBenchmark = async () => {
    setError('');
    try {
      await api.startBenchmark(deals6Max, '6max_v6');
      refreshBenchmark();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Benchmark başlatılamadı');
    }
  };

  const allHistory: BenchmarkResult[] = benchStatus?.history ?? [];
  const history6Max = allHistory.filter((r) => r.mode === '6max_v6');
  const latest = history6Max[0] ?? null;

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="bg-[#14161a] border border-zinc-800 rounded-2xl w-full max-w-3xl max-h-[88vh] flex flex-col overflow-hidden shadow-2xl">
        {/* Header */}
        <div className="px-6 py-4 border-b border-zinc-800 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <Award className="w-5 h-5 text-amber-400" />
            <h2 className="font-semibold text-base text-zinc-100">
              Benchmark &amp; Poker Elo Arenası
              {latest && <span className="ml-2 text-amber-300 font-bold">({latest.elo})</span>}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-zinc-800 text-zinc-400 hover:text-zinc-100 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Body */}
        <div className="p-5 overflow-y-auto flex flex-col gap-4 text-xs">
          {error && (
            <div className="p-3 rounded-xl bg-rose-950/60 border border-rose-800/70 text-rose-200">
              {error}
            </div>
          )}

          <p className="text-zinc-400 leading-relaxed">
            <strong className="text-emerald-300">6-Max v6.1 Ayna Rotasyonu (Zero-Sum Duplicate):</strong>{' '}
            Aynı deste 6 koltuğa sırayla döndürülür; <strong className="text-zinc-200">HoldemGTO v6.1</strong>{' '}
            her pozisyonda (<code className="text-zinc-300">UTG→BB</code>) 5 referans rakibe karşı test
            edilir. Gece eğitimi sonrası yeni <code className="text-zinc-300">v6.1</code> checkpoint&apos;i
            otomatik yüklenir.
          </p>

          {/* Run Controls */}
          <div className="bg-[#101216] border border-zinc-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <span className="font-semibold text-zinc-300">Test Boyutu:</span>
              <select
                value={deals6Max}
                disabled={benchStatus?.running}
                onChange={(e) => setDeals6Max(Number(e.target.value))}
                className="bg-[#181b20] border border-zinc-700 rounded-lg px-3 py-1.5 text-zinc-100"
              >
                <option value={100}>Hızlı — 100 Dağıtım/Masa (3,000 duplicate el · ~16sn)</option>
                <option value={200}>Standart — 200 Dağıtım/Masa (6,000 duplicate el · ~32sn)</option>
                <option value={400}>Hassas — 400 Dağıtım/Masa (12,000 duplicate el · ~1dk)</option>
                <option value={800}>Pro — 800 Dağıtım/Masa (24,000 duplicate el · ~2dk)</option>
              </select>
            </div>

            <button
              type="button"
              disabled={benchStatus?.running}
              onClick={startBenchmark}
              className="px-4 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-zinc-950 font-semibold flex items-center gap-2 cursor-pointer disabled:opacity-50"
            >
              <TrendingUp className="w-4 h-4" />
              {benchStatus?.running ? 'Maçlar Oynanıyor...' : '6-Max v6.1 Benchmark Başlat'}
            </button>

            {benchStatus?.message && (
              <div className="w-full text-[11px] text-zinc-400">{benchStatus.message}</div>
            )}
          </div>

          {!latest && (
            <div className="rounded-xl bg-[#101216] border border-zinc-800 p-6 text-center text-zinc-400">
              Henüz 6-Max v6.1 benchmark kaydı yok. Yukarıdaki butona basarak ilk ölçümü başlatabilirsin.
            </div>
          )}

          {latest && (
            <>
              {/* Main Elo Card */}
              <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-4 flex flex-wrap items-center justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-[10px] uppercase tracking-wider text-amber-400 font-semibold">
                      {latest.engine_label || 'HoldemGTO v6.1 (6-Max)'}
                    </span>
                    <span className="px-2 py-0.5 rounded bg-zinc-800 text-zinc-300 text-[10px] font-medium">
                      {formatCompactHands(latest.blueprint_iterations)} eğitim eli · {latest.infosets.toLocaleString('tr-TR')} infoset
                    </span>
                  </div>
                  <div className="flex items-baseline gap-3 mt-1">
                    <span className="text-4xl font-bold text-zinc-100 tabular-nums">{latest.elo}</span>
                    <span className="px-2.5 py-0.5 rounded-full bg-amber-950/60 border border-amber-700/60 text-amber-300 font-semibold">
                      {latest.tier_tr}
                    </span>
                  </div>
                  <div className="text-[11px] text-zinc-500 mt-1">
                    {latest.total_hands.toLocaleString('tr-TR')} duplicate el test edildi · {latest.elapsed_seconds}s
                  </div>
                </div>

                <div className="text-right">
                  <div className="text-[11px] text-zinc-500">Ortalama Kazanç</div>
                  <div
                    className={`text-xl font-bold tabular-nums ${
                      latest.overall_bb_per_100 >= 0 ? 'text-emerald-400' : 'text-rose-400'
                    }`}
                  >
                    {latest.overall_bb_per_100 >= 0 ? '+' : ''}
                    {latest.overall_bb_per_100} BB/100
                  </div>
                  <div className="text-[11px] text-zinc-500 tabular-nums">
                    {latest.overall_mbb_per_hand >= 0 ? '+' : ''}
                    {latest.overall_mbb_per_hand} mbb/h
                  </div>
                </div>
              </div>

              {/* Opponent Pool Table */}
              <div className="bg-[#101216] border border-zinc-800 rounded-xl overflow-hidden">
                <div className="px-3.5 py-2.5 bg-[#181b20] border-b border-zinc-800 font-semibold text-zinc-300 flex justify-between">
                  <span>Referans Rakip Havuzu Sonuçları</span>
                  <span className="text-[11px] text-zinc-500 font-normal">± %95 Güven Aralığı</span>
                </div>
                <div className="divide-y divide-zinc-800/80">
                  {latest.matches.map((m) => (
                    <div
                      key={m.opponent_key}
                      className="px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2"
                    >
                      <div>
                        <span className="font-semibold text-zinc-100">{m.opponent_name}</span>
                        <span className="ml-2 text-[11px] text-zinc-500">
                          (Elo {m.anchor_elo}) · {m.hands} el
                        </span>
                      </div>
                      <div className="flex items-center gap-3">
                        <span
                          className={`font-semibold tabular-nums ${
                            m.bb_per_100 >= 0 ? 'text-emerald-400' : 'text-rose-400'
                          }`}
                        >
                          {m.bb_per_100 >= 0 ? '+' : ''}
                          {m.bb_per_100} ± {m.ci95_bb_per_100} BB/100
                        </span>
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] font-semibold inline-flex items-center gap-1 ${
                            m.verdict_tr === 'Net Galibiyet'
                              ? 'bg-emerald-950/70 border border-emerald-800/60 text-emerald-300'
                              : m.verdict_tr === 'Üstün'
                                ? 'bg-sky-950/70 border border-sky-800/60 text-sky-300'
                                : 'bg-zinc-800 text-zinc-300'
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
          {history6Max.length > 1 && (
            <div className="bg-[#101216] border border-zinc-800 rounded-xl p-3.5 flex flex-col gap-2">
              <div className="font-semibold text-zinc-300">Elo Gelişim Geçmişi (6-Max v6.1)</div>
              <div className="flex flex-col gap-1.5 max-h-36 overflow-y-auto">
                {history6Max.map((run) => (
                  <div
                    key={run.run_id}
                    className="flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-[#181b20] border border-zinc-800/70 text-[11px]"
                  >
                    <span className="font-bold text-amber-300">
                      Elo {run.elo} ({run.tier_tr})
                    </span>
                    <span className="text-zinc-400">
                      {formatCompactHands(run.blueprint_iterations)} eğitim · {run.total_hands.toLocaleString('tr-TR')} el
                    </span>
                    <span
                      className={`font-semibold tabular-nums ${
                        run.overall_bb_per_100 >= 0 ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {run.overall_bb_per_100 >= 0 ? '+' : ''}
                      {run.overall_bb_per_100} BB/100
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
