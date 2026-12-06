import React, { useCallback, useEffect, useState } from 'react';
import { BookOpen, CheckCircle2, Grid3X3, RefreshCw, Target, X, XCircle } from 'lucide-react';
import { api } from '../api/client';
import type { StudyChartData, StudyDrillQuestion, StudySpotSummary } from '../types/poker';
import { PlayingCard } from './PlayingCard';

interface StudyModalProps {
  open: boolean;
  fourColor: boolean;
  onClose: () => void;
}

const RANKS = ['A', 'K', 'Q', 'J', 'T', '9', '8', '7', '6', '5', '4', '3', '2'];

function cellKey(r: number, c: number): string {
  if (r === c) return RANKS[r] + RANKS[c];
  if (r < c) return RANKS[r] + RANKS[c] + 's';
  return RANKS[c] + RANKS[r] + 'o';
}

function cellBackground(p: { raise: number; call: number; fold: number }): React.CSSProperties {
  const r = p.raise;
  const c = p.call;
  if (r >= 99) return { background: '#195338' };
  if (c >= 99) return { background: '#1e3a5f' };
  if (r === 0 && c === 0) return { background: '#16191f' };
  // Proportional horizontal gradient: Raise (green) | Call (blue) | Fold (dark)
  const rEnd = r;
  const cEnd = r + c;
  return {
    background: `linear-gradient(90deg, #195338 0% ${rEnd}%, #1e3a5f ${rEnd}% ${cEnd}%, #16191f ${cEnd}% 100%)`,
  };
}

export const StudyModal: React.FC<StudyModalProps> = ({ open, fourColor, onClose }) => {
  const [tab, setTab] = useState<'charts' | 'drill'>('charts');
  const [spots, setSpots] = useState<StudySpotSummary[]>([]);
  const [selectedSpotId, setSelectedSpotId] = useState<string>('bb_vs_btn');
  const [chartData, setChartData] = useState<StudyChartData | null>(null);
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);

  // Drill state
  const [drillTarget, setDrillTarget] = useState<string>('bb_vs_btn');
  const [question, setQuestion] = useState<StudyDrillQuestion | null>(null);
  const [loadingDrill, setLoadingDrill] = useState(false);
  const [userPick, setUserPick] = useState<'raise' | 'call' | 'fold' | null>(null);
  const [stats, setStats] = useState({ total: 0, correct: 0, streak: 0 });
  const [error, setError] = useState('');

  useEffect(() => {
    if (!open) return;
    api
      .getStudySpots()
      .then((res) => setSpots(res.spots))
      .catch(() => setError('Study tabloları yüklenemedi'));
  }, [open]);

  useEffect(() => {
    if (!open || !selectedSpotId) return;
    api
      .getStudyChart(selectedSpotId)
      .then((d) => setChartData(d))
      .catch(() => {});
  }, [open, selectedSpotId]);

  const loadNextDrill = useCallback(
    async (targetId: string) => {
      setLoadingDrill(true);
      setUserPick(null);
      setError('');
      try {
        const q =
          targetId === 'cpp_river_dcfr'
            ? await api.getRiverDrill()
            : await api.getPreflopDrill(targetId);
        setQuestion(q);
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Drill yüklenemedi');
      } finally {
        setLoadingDrill(false);
      }
    },
    []
  );

  useEffect(() => {
    if (open && tab === 'drill') {
      loadNextDrill(drillTarget);
    }
  }, [open, tab, drillTarget, loadNextDrill]);

  const submitAnswer = useCallback(
    (choice: 'raise' | 'call' | 'fold') => {
      if (!question || userPick !== null) return;
      setUserPick(choice);
      const chosenProb = question.probs[choice];
      const isOk = choice === question.best_action || chosenProb >= 35;
      setStats((prev) => ({
        total: prev.total + 1,
        correct: prev.correct + (isOk ? 1 : 0),
        streak: isOk ? prev.streak + 1 : 0,
      }));
    },
    [question, userPick]
  );

  // Keyboard shortcuts in Drill tab
  useEffect(() => {
    if (!open || tab !== 'drill') return;
    const onKey = (e: KeyboardEvent) => {
      const k = e.key.toLowerCase();
      if (userPick !== null) {
        if (k === ' ' || k === 'enter') {
          e.preventDefault();
          loadNextDrill(drillTarget);
        }
        return;
      }
      if (!question) return;
      if (k === 'f' && !(question.mode === 'river' && !question.facing_bet)) {
        e.preventDefault();
        submitAnswer('fold');
      } else if (k === 'c' && question.can_call) {
        e.preventDefault();
        submitAnswer('call');
      } else if (k === 'r') {
        e.preventDefault();
        submitAnswer('raise');
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, tab, userPick, question, drillTarget, loadNextDrill, submitAnswer]);

  if (!open) return null;

  const categories = Array.from(new Set(spots.map((s) => s.category_label)));
  const activeHoverKey = hoveredKey || 'AA';
  const activeHoverProbs = chartData?.chart[activeHoverKey];

  const accuracyPct = stats.total > 0 ? Math.round((stats.correct / stats.total) * 100) : 0;
  const pickVerdict = (() => {
    if (!question || !userPick) return null;
    const p = question.probs[userPick];
    if (userPick === question.best_action) return { ok: true, label: `Doğru · GTO %${p}` };
    if (p >= 35) return { ok: true, label: `Kabul Edilebilir (Karma) · GTO %${p}` };
    return {
      ok: false,
      label: `Hata · Seçimin %${p}, En iyi: ${question.best_action.toUpperCase()} (%${question.probs[question.best_action]})`,
    };
  })();

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="bg-[#14161a] border border-zinc-800 rounded-2xl w-full max-w-5xl max-h-[90vh] flex flex-col overflow-hidden shadow-2xl">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-zinc-800 flex items-center justify-between bg-[#101216]">
          <div className="flex items-center gap-2.5">
            <BookOpen className="w-4 h-4 text-zinc-300" />
            <h2 className="font-semibold text-sm text-zinc-100">
              Study — 100 BB GTO Tabloları &amp; Konum Drill&apos;i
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

        {/* 2 Clean Tabs */}
        <div className="grid grid-cols-2 border-b border-zinc-800 bg-[#101216] shrink-0">
          <button
            type="button"
            onClick={() => setTab('charts')}
            className={`py-2.5 px-4 text-xs font-semibold flex items-center justify-center gap-2 cursor-pointer transition ${
              tab === 'charts'
                ? 'text-zinc-100 border-b-2 border-zinc-200 bg-[#14161a]'
                : 'text-zinc-500 hover:text-zinc-300'
            }`}
          >
            <Grid3X3 className="w-3.5 h-3.5" />
            GTO Tabloları (13×13)
          </button>
          <button
            type="button"
            onClick={() => setTab('drill')}
            className={`py-2.5 px-4 text-xs font-semibold flex items-center justify-center gap-2 cursor-pointer transition ${
              tab === 'drill'
                ? 'text-zinc-100 border-b-2 border-zinc-200 bg-[#14161a]'
                : 'text-zinc-500 hover:text-zinc-300'
            }`}
          >
            <Target className="w-3.5 h-3.5" />
            Konum Drill&apos;i (Antrenman)
          </button>
        </div>

        <div className="p-5 overflow-y-auto flex-1 text-xs">
          {error && (
            <div className="mb-4 px-3 py-2 rounded-lg bg-rose-950/60 border border-rose-800/60 text-rose-200">
              {error}
            </div>
          )}

          {/* ================= TAB 1: 13x13 GTO CHARTS ================= */}
          {tab === 'charts' && (
            <div className="grid grid-cols-1 lg:grid-cols-[240px_1fr] gap-5 items-start">
              {/* Left Spot Selector */}
              <div className="flex flex-col gap-3 max-h-[68vh] overflow-y-auto pr-1">
                {categories.map((cat) => (
                  <div key={cat} className="flex flex-col gap-1">
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500 px-1">
                      {cat}
                    </div>
                    {spots
                      .filter((s) => s.category_label === cat)
                      .map((s) => (
                        <button
                          key={s.id}
                          type="button"
                          onClick={() => setSelectedSpotId(s.id)}
                          className={`text-left px-3 py-2 rounded-lg border transition cursor-pointer ${
                            selectedSpotId === s.id
                              ? 'bg-[#1c2028] border-zinc-400 text-zinc-100 font-semibold'
                              : 'bg-[#101216] border-zinc-800/80 text-zinc-400 hover:text-zinc-200 hover:border-zinc-700'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate">{s.title}</span>
                            <span className="text-[10px] text-zinc-500 tabular-nums shrink-0">
                              %{Math.round(s.summary.raise_pct + s.summary.call_pct)}
                            </span>
                          </div>
                        </button>
                      ))}
                  </div>
                ))}
              </div>

              {/* Right 13x13 Interactive Matrix */}
              {chartData && (
                <div className="flex flex-col gap-3.5">
                  <div className="rounded-xl bg-[#101216] border border-zinc-800 p-3.5 flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <div className="font-semibold text-sm text-zinc-100">{chartData.title}</div>
                      <div className="text-[11px] text-zinc-400 mt-0.5">{chartData.action_context}</div>
                    </div>
                    <div className="flex items-center gap-3 text-[11px] tabular-nums">
                      <span className="flex items-center gap-1.5 text-zinc-200">
                        <span className="w-2.5 h-2.5 rounded-sm bg-[#195338]" />
                        Raise %{chartData.summary.raise_pct}
                      </span>
                      {chartData.can_call && (
                        <span className="flex items-center gap-1.5 text-zinc-200">
                          <span className="w-2.5 h-2.5 rounded-sm bg-[#1e3a5f]" />
                          Call %{chartData.summary.call_pct}
                        </span>
                      )}
                      <span className="flex items-center gap-1.5 text-zinc-400">
                        <span className="w-2.5 h-2.5 rounded-sm bg-[#16191f] border border-zinc-700" />
                        Fold %{chartData.summary.fold_pct}
                      </span>
                    </div>
                  </div>

                  {/* 13x13 Grid */}
                  <div className="grid grid-cols-13 gap-[3px] select-none bg-[#0c0e12] p-2 rounded-xl border border-zinc-800">
                    {RANKS.map((_, r) =>
                      RANKS.map((__, c) => {
                        const key = cellKey(r, c);
                        const probs = chartData.chart[key] || { raise: 0, call: 0, fold: 100 };
                        const isHovered = hoveredKey === key;
                        return (
                          <button
                            key={key}
                            type="button"
                            onMouseEnter={() => setHoveredKey(key)}
                            onClick={() => setHoveredKey(key)}
                            style={cellBackground(probs)}
                            className={`aspect-square rounded-[4px] flex items-center justify-center text-[10px] sm:text-[11px] font-medium transition cursor-pointer border ${
                              isHovered
                                ? 'border-white text-white scale-105 z-10'
                                : probs.fold < 100
                                ? 'border-white/10 text-zinc-100'
                                : 'border-zinc-800/70 text-zinc-500'
                            }`}
                          >
                            {key}
                          </button>
                        );
                      })
                    )}
                  </div>

                  {/* Inspected Hand + Tip + Direct Drill Shortcut */}
                  <div className="rounded-xl bg-[#101216] border border-zinc-800 p-3.5 flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-3">
                      <span className="px-2.5 py-1 rounded-md bg-zinc-800 text-zinc-100 font-bold text-sm">
                        {activeHoverKey}
                      </span>
                      {activeHoverProbs && (
                        <div className="flex items-center gap-3 text-xs tabular-nums">
                          <span className="text-emerald-400 font-semibold">Raise %{activeHoverProbs.raise}</span>
                          {chartData.can_call && (
                            <span className="text-blue-300 font-semibold">Call %{activeHoverProbs.call}</span>
                          )}
                          <span className="text-zinc-400">Fold %{activeHoverProbs.fold}</span>
                        </div>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setDrillTarget(chartData.id);
                        setTab('drill');
                      }}
                      className="px-3.5 py-1.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-xs cursor-pointer transition"
                    >
                      Bu Konumu Drill Yap →
                    </button>
                  </div>

                  <p className="text-[11px] text-zinc-400 leading-relaxed px-1">{chartData.tip_tr}</p>
                </div>
              )}
            </div>
          )}

          {/* ================= TAB 2: INTERACTIVE DRILL ================= */}
          {tab === 'drill' && (
            <div className="flex flex-col gap-4 max-w-2xl mx-auto">
              {/* Top Controls + Score */}
              <div className="rounded-xl bg-[#101216] border border-zinc-800 p-3.5 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2 flex-1 min-w-[220px]">
                  <span className="text-zinc-400 font-medium shrink-0">Konum:</span>
                  <select
                    value={drillTarget}
                    onChange={(e) => {
                      setDrillTarget(e.target.value);
                      setStats({ total: 0, correct: 0, streak: 0 });
                    }}
                    className="flex-1 bg-[#14161a] border border-zinc-700 rounded-lg px-2.5 py-1.5 text-xs text-zinc-100"
                  >
                    <optgroup label="Canlı C++20 DCFR Solver">
                      <option value="cpp_river_dcfr">River Blöf Yakalama &amp; Value (C++20 DCFR)</option>
                    </optgroup>
                    {categories.map((cat) => (
                      <optgroup key={cat} label={cat}>
                        {spots
                          .filter((s) => s.category_label === cat)
                          .map((s) => (
                            <option key={s.id} value={s.id}>
                              {s.title}
                            </option>
                          ))}
                      </optgroup>
                    ))}
                  </select>
                </div>

                <div className="flex items-center gap-3 text-xs tabular-nums">
                  <span className="text-zinc-400">
                    Doğruluk: <strong className="text-zinc-100">%{accuracyPct}</strong> ({stats.correct}/{stats.total})
                  </span>
                  <span className="text-zinc-400">
                    Seri: <strong className="text-emerald-400">{stats.streak}</strong>
                  </span>
                </div>
              </div>

              {/* Drill Card */}
              <div className="rounded-2xl bg-[#101216] border border-zinc-800 p-6 flex flex-col items-center gap-5">
                {loadingDrill || !question ? (
                  <div className="py-12 text-zinc-500">El hazırlanıyor...</div>
                ) : (
                  <>
                    <div className="text-center">
                      <div className="inline-flex items-center gap-2 px-2.5 py-0.5 rounded-md bg-zinc-800 text-zinc-200 text-[11px] font-semibold mb-1.5">
                        {question.hero_pos}
                        {question.villain_pos ? ` vs ${question.villain_pos}` : ''}
                        {question.mode === 'river' && question.pot ? ` · Pot ${question.pot}` : ''}
                      </div>
                      <div className="text-sm font-semibold text-zinc-100">{question.title}</div>
                      <div className="text-xs text-zinc-400 mt-0.5">{question.action_context}</div>
                    </div>

                    {/* Board on River Drill */}
                    {question.mode === 'river' && question.board && (
                      <div className="flex items-center justify-center gap-2 bg-[#112a1f] border border-zinc-800 rounded-xl px-4 py-3">
                        {question.board.map((c, i) => (
                          <PlayingCard key={`${c}-${i}`} card={c} fourColor={fourColor} size="md" />
                        ))}
                      </div>
                    )}

                    {/* Hero Cards */}
                    <div className="flex flex-col items-center gap-2">
                      <div className="flex items-center justify-center gap-2.5">
                        {question.hero_cards.map((c, i) => (
                          <PlayingCard key={`${c}-${i}`} card={c} fourColor={fourColor} size="lg" />
                        ))}
                      </div>
                      <span className="text-xs font-semibold text-zinc-300">
                        {question.hand_key || question.hand_detail}
                      </span>
                    </div>

                    {/* Action Buttons */}
                    {userPick === null ? (
                      <div
                        className={`grid gap-2.5 w-full max-w-md ${
                          question.can_call && !(question.mode === 'river' && !question.facing_bet)
                            ? 'grid-cols-3'
                            : 'grid-cols-2'
                        }`}
                      >
                        {!(question.mode === 'river' && !question.facing_bet) && (
                          <button
                            type="button"
                            onClick={() => submitAnswer('fold')}
                            className="py-2.5 px-4 rounded-lg bg-[#1c1f26] hover:bg-rose-950/70 hover:border-rose-800/70 border border-zinc-800 text-zinc-200 font-semibold text-sm cursor-pointer transition"
                          >
                            Fold <span className="text-xs text-zinc-500 font-normal">(F)</span>
                          </button>
                        )}
                        {question.can_call && (
                          <button
                            type="button"
                            onClick={() => submitAnswer('call')}
                            className="py-2.5 px-4 rounded-lg bg-[#1e3a5f] hover:bg-[#254978] border border-blue-800/60 text-zinc-100 font-semibold text-sm cursor-pointer transition"
                          >
                            {question.mode === 'river' && !question.facing_bet
                              ? 'Check'
                              : question.to_call
                              ? `Call ${question.to_call}`
                              : 'Call'}{' '}
                            <span className="text-xs text-blue-200/70 font-normal">(C)</span>
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => submitAnswer('raise')}
                          className="py-2.5 px-4 rounded-lg bg-[#195338] hover:bg-[#1f6645] border border-emerald-700/60 text-white font-semibold text-sm cursor-pointer transition"
                        >
                          {question.mode === 'river' && !question.facing_bet
                            ? 'Bet'
                            : question.villain_pos
                            ? '3-Bet / Raise'
                            : 'Raise (Aç)'}{' '}
                          <span className="text-xs text-emerald-200/75 font-normal">(R)</span>
                        </button>
                      </div>
                    ) : (
                      /* Grading Feedback */
                      <div className="w-full max-w-md flex flex-col gap-3">
                        {pickVerdict && (
                          <div
                            className={`rounded-xl px-4 py-3 border flex items-center gap-2.5 font-semibold text-xs ${
                              pickVerdict.ok
                                ? 'bg-emerald-950/40 border-emerald-800/60 text-emerald-300'
                                : 'bg-rose-950/40 border-rose-800/60 text-rose-200'
                            }`}
                          >
                            {pickVerdict.ok ? (
                              <CheckCircle2 className="w-4 h-4 shrink-0" />
                            ) : (
                              <XCircle className="w-4 h-4 shrink-0" />
                            )}
                            <span>{pickVerdict.label}</span>
                          </div>
                        )}

                        <div className="grid grid-cols-3 gap-2 text-center tabular-nums">
                          <div className="rounded-lg bg-[#14161a] border border-zinc-800 p-2">
                            <div className="text-[10px] text-zinc-500">Raise</div>
                            <div className="text-sm font-bold text-zinc-100">%{question.probs.raise}</div>
                            {question.evs && (
                              <div className="text-[10px] text-zinc-400">EV {question.evs.raise}</div>
                            )}
                          </div>
                          <div className="rounded-lg bg-[#14161a] border border-zinc-800 p-2">
                            <div className="text-[10px] text-zinc-500">
                              {question.mode === 'river' && !question.facing_bet ? 'Check' : 'Call'}
                            </div>
                            <div className="text-sm font-bold text-zinc-100">%{question.probs.call}</div>
                            {question.evs && (
                              <div className="text-[10px] text-zinc-400">EV {question.evs.call}</div>
                            )}
                          </div>
                          <div className="rounded-lg bg-[#14161a] border border-zinc-800 p-2">
                            <div className="text-[10px] text-zinc-500">Fold</div>
                            <div className="text-sm font-bold text-zinc-100">%{question.probs.fold}</div>
                            {question.evs && (
                              <div className="text-[10px] text-zinc-400">EV {question.evs.fold}</div>
                            )}
                          </div>
                        </div>

                        {question.mode === 'river' && question.exploitability_pct !== undefined && (
                          <div className="text-center text-[11px] text-zinc-500 font-mono">
                            C++20 DCFR Solver · Exploitability %{question.exploitability_pct} pot ·{' '}
                            {question.active_combos} kombo · {question.elapsed_ms}ms
                          </div>
                        )}

                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => loadNextDrill(drillTarget)}
                            className="flex-1 py-2.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-xs flex items-center justify-center gap-1.5 cursor-pointer transition"
                          >
                            <RefreshCw className="w-3.5 h-3.5" />
                            Sonraki El (Space)
                          </button>
                          {question.mode === 'preflop' && question.hand_key && (
                            <button
                              type="button"
                              onClick={() => {
                                setSelectedSpotId(question.spot_id);
                                setHoveredKey(question.hand_key || null);
                                setTab('charts');
                              }}
                              className="px-3.5 py-2.5 rounded-lg bg-[#1c1f26] hover:bg-zinc-800 border border-zinc-700 text-zinc-200 font-medium text-xs cursor-pointer transition"
                            >
                              Tabloda Gör
                            </button>
                          )}
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
