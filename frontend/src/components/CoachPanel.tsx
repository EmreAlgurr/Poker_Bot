import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Brain,
  Calculator,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Compass,
  Eye,
  HelpCircle,
  Layers,
  MessageSquare,
  RefreshCw,
  Send,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { api } from '../api/client';
import type { ActionEvent, ChatMessage, CoachAdvice, HandAnalysis, OllamaStatus } from '../types/poker';

interface CoachPanelProps {
  gameId: string;
  handNumber: number;
  advice: CoachAdvice | null;
  analysis: HandAnalysis | null;
  actionLog: ActionEvent[];
  loadingAdvice: boolean;
  phase: string;
}

const ACTION_PILL_STYLE: Record<string, string> = {
  fold: 'bg-slate-800 text-slate-300',
  check: 'bg-sky-900/70 text-sky-200',
  call: 'bg-sky-600/80 text-white',
  bet: 'bg-amber-600/85 text-white',
  raise: 'bg-orange-600/85 text-white',
  all_in: 'bg-rose-600 text-white font-bold',
  sb: 'bg-slate-800 text-slate-400',
  bb: 'bg-slate-800 text-slate-400',
};

const STREET_TITLES: Record<string, string> = {
  preflop: 'PREFLOP',
  flop: 'FLOP',
  turn: 'TURN',
  river: 'RIVER',
  showdown: 'SHOWDOWN',
};

export const CoachPanel: React.FC<CoachPanelProps> = ({
  gameId,
  handNumber,
  advice,
  analysis,
  actionLog,
  loadingAdvice,
  phase,
}) => {
  const [tab, setTab] = useState<'coach' | 'chat' | 'flow' | 'xray'>('coach');
  const [expandedBot, setExpandedBot] = useState<number | null>(0);
  const [showGlossary, setShowGlossary] = useState(false);
  const flowEndRef = useRef<HTMLDivElement | null>(null);

  const [ollama, setOllama] = useState<OllamaStatus | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [checkingOllama, setCheckingOllama] = useState(false);
  const [chatMsgs, setChatMsgs] = useState<ChatMessage[]>([]);
  const [chatInput, setChatInput] = useState('');
  const [sendingChat, setSendingChat] = useState(false);
  const [chatError, setChatError] = useState('');
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  const fetchOllamaStatus = useCallback(() => {
    setCheckingOllama(true);
    api
      .getOllamaStatus()
      .then((st) => {
        setOllama(st);
        if (st.models.length > 0) {
          setSelectedModel((prev) => (prev && st.models.includes(prev) ? prev : st.recommended_model));
        }
      })
      .catch(() => {})
      .finally(() => setCheckingOllama(false));
  }, []);

  useEffect(() => {
    if (tab === 'chat' && !ollama) {
      fetchOllamaStatus();
    }
  }, [tab, ollama, fetchOllamaStatus]);

  useEffect(() => {
    if (tab === 'chat') {
      chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [tab, chatMsgs.length, sendingChat]);

  const sendChat = async (text?: string) => {
    const prompt = (text ?? chatInput).trim();
    if (!prompt || sendingChat) return;
    setChatError('');
    const prevHistory = chatMsgs;
    setChatMsgs([...prevHistory, { role: 'user', content: prompt }, { role: 'assistant', content: '' }]);
    if (!text) setChatInput('');
    setSendingChat(true);
    try {
      await api.streamChatWithCoach(
        gameId,
        prompt,
        prevHistory,
        selectedModel || undefined,
        (chunk) => {
          setChatMsgs((cur) => {
            const copy = [...cur];
            const lastIdx = copy.length - 1;
            if (lastIdx >= 0 && copy[lastIdx].role === 'assistant') {
              copy[lastIdx] = { ...copy[lastIdx], content: copy[lastIdx].content + chunk };
            }
            return copy;
          });
        }
      );
    } catch (e) {
      setChatError(e instanceof Error ? e.message : 'Ollama yanıt veremedi');
      setChatMsgs((cur) =>
        cur.length > 0 && cur[cur.length - 1].role === 'assistant' && cur[cur.length - 1].content === ''
          ? cur.slice(0, -1)
          : cur
      );
    } finally {
      setSendingChat(false);
    }
  };

  useEffect(() => {
    if (phase === 'showdown' && analysis) {
      setTab((prev) => (prev === 'chat' ? prev : 'xray'));
    } else if (phase === 'preflop') {
      setTab((prev) => (prev === 'xray' ? 'coach' : prev));
    }
  }, [phase, analysis]);

  useEffect(() => {
    if (tab === 'flow') {
      flowEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [tab, actionLog.length]);

  const groupedEvents: { street: string; items: ActionEvent[] }[] = [];
  actionLog.forEach((ev) => {
    if (ev.kind === 'new_hand') return;
    const st = ev.street || 'preflop';
    const lastGroup = groupedEvents[groupedEvents.length - 1];
    if (!lastGroup || lastGroup.street !== st) {
      groupedEvents.push({ street: st, items: [ev] });
    } else {
      lastGroup.items.push(ev);
    }
  });

  const quickPrompts =
    phase === 'showdown'
      ? [
          'Bu elde nerede iyi oynadım veya hata yaptım?',
          'Bot neden o şekilde oynadı?',
          'Bu eli tekrar oynasam farklı ne yapabilirdim?',
        ]
      : [
          'Neden bu hamle en iyi seçenek?',
          'Saf EV ile Bot GTO kararı neden farklı?',
          'Sonraki sokaklarda (Turn/River) planım ne olmalı?',
          'Burada blöf yapmak mantıklı mı?',
        ];

  return (
    <aside className="w-full lg:w-[390px] xl:w-[420px] bg-slate-900/95 border border-slate-800 rounded-2xl flex flex-col overflow-hidden shadow-2xl max-h-[84vh]">
      {/* 4 Clean Tabs */}
      <div className="grid grid-cols-4 border-b border-slate-800 bg-slate-950/70 shrink-0">
        <button
          type="button"
          onClick={() => setTab('coach')}
          className={`py-2.5 px-1.5 text-[11px] font-bold flex items-center justify-center gap-1 transition cursor-pointer ${
            tab === 'coach'
              ? 'text-emerald-300 border-b-2 border-emerald-400 bg-slate-900/80'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          <Compass className="w-3.5 h-3.5" />
          Koç
        </button>
        <button
          type="button"
          onClick={() => setTab('chat')}
          className={`py-2.5 px-1.5 text-[11px] font-bold flex items-center justify-center gap-1 transition cursor-pointer ${
            tab === 'chat'
              ? 'text-violet-300 border-b-2 border-violet-400 bg-slate-900/80'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          <MessageSquare className="w-3.5 h-3.5" />
          Sohbet
        </button>
        <button
          type="button"
          onClick={() => setTab('flow')}
          className={`py-2.5 px-1.5 text-[11px] font-bold flex items-center justify-center gap-1 transition cursor-pointer ${
            tab === 'flow'
              ? 'text-sky-300 border-b-2 border-sky-400 bg-slate-900/80'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          <Activity className="w-3.5 h-3.5" />
          Akış ({actionLog.filter((e) => e.kind === 'action' || e.kind === 'post_blind').length})
        </button>
        <button
          type="button"
          onClick={() => setTab('xray')}
          className={`py-2.5 px-1.5 text-[11px] font-bold flex items-center justify-center gap-1 transition cursor-pointer ${
            tab === 'xray'
              ? 'text-amber-300 border-b-2 border-amber-400 bg-slate-900/80'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          <Eye className="w-3.5 h-3.5" />
          Analiz {analysis ? <span className="w-1.5 h-1.5 rounded-full bg-amber-400" /> : null}
        </button>
      </div>

      <div className="p-4 overflow-y-auto flex-1 flex flex-col gap-3.5 text-xs">
        {/* ================= TAB 1: KOÇ & ÖĞRETİCİ MATEMATİK ================= */}
        {tab === 'coach' && (
          <>
            {loadingAdvice ? (
              <div className="text-slate-400 py-10 text-center">
                Out, matematiksel EV ve GTO stratejisi hesaplanıyor...
              </div>
            ) : advice && advice.available ? (
              <>
                {/* 1. Pure Math EV vs Bot GTO Output Comparison */}
                <div className="rounded-2xl bg-slate-950/90 border border-slate-800 p-3 flex flex-col gap-2.5">
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-white">{advice.hand_label}</span>
                    {advice.math_vs_bot_comparison && (
                      <span
                        className={`text-[10px] px-2 py-0.5 rounded-full font-bold ${
                          advice.math_vs_bot_comparison.aligned
                            ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                            : 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                        }`}
                      >
                        {advice.math_vs_bot_comparison.aligned ? 'Aynı Fikirde ✓' : 'GTO Farklılaşıyor'}
                      </span>
                    )}
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <div className="rounded-xl bg-sky-950/35 border border-sky-500/30 p-2.5">
                      <div className="text-[10px] font-bold uppercase text-sky-300 flex items-center gap-1">
                        <Calculator className="w-3 h-3" />
                        Saf Matematik EV
                      </div>
                      <div className="text-xs font-black text-white mt-1 leading-snug">
                        {advice.math_vs_bot_comparison?.math_pick || advice.ev_verdict}
                      </div>
                    </div>
                    <div className="rounded-xl bg-emerald-950/40 border border-emerald-500/40 p-2.5">
                      <div className="text-[10px] font-bold uppercase text-emerald-300 flex items-center gap-1">
                        <Sparkles className="w-3 h-3" />
                        Bot GTO Çıktısı
                      </div>
                      <div className="text-xs font-black text-white mt-1 leading-snug">
                        {advice.math_vs_bot_comparison?.bot_pick || advice.headline_action}
                      </div>
                    </div>
                  </div>

                  {advice.math_vs_bot_comparison && (
                    <p className="text-[11px] text-slate-400 leading-relaxed">
                      {advice.math_vs_bot_comparison.explanation_tr}
                    </p>
                  )}

                  {/* Always-visible 3-metric quick strip */}
                  <div className="grid grid-cols-3 gap-1.5 pt-1 border-t border-slate-800/80">
                    <div className="rounded-lg bg-slate-900/90 px-2 py-1.5 text-center">
                      <div className="text-[9px] uppercase text-slate-400 font-semibold">Kazanma Şansı</div>
                      <div className="text-xs font-black text-emerald-300 tabular-nums">
                        %{advice.equity_pct ?? 0}
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-900/90 px-2 py-1.5 text-center">
                      <div className="text-[9px] uppercase text-slate-400 font-semibold">Pot Oranı</div>
                      <div className="text-xs font-black text-sky-300 tabular-nums">
                        {advice.call_chips && advice.call_chips > 0 ? `%${advice.pot_odds_pct ?? 0}` : 'Ücretsiz'}
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-900/90 px-2 py-1.5 text-center">
                      <div className="text-[9px] uppercase text-slate-400 font-semibold">Out Sayısı</div>
                      <div className="text-xs font-black text-amber-300 tabular-nums">
                        {advice.outs_analysis?.total_outs
                          ? `${advice.outs_analysis.total_outs} Out`
                          : advice.street === 'preflop'
                          ? 'Preflop'
                          : '0 Out'}
                      </div>
                    </div>
                  </div>
                </div>

                {!advice.math_ev_breakdown && (
                  <div className="rounded-xl bg-amber-950/50 border border-amber-500/40 p-3 text-[11px] text-amber-200">
                    Backend eski sürümde çalışıyor görünüyor; tam EV ve Out analizini görmek için sunucuyu yeniden başlatın.
                  </div>
                )}

                {/* 2. Exact Out Counter & Improvement Odds */}
                {advice.outs_analysis && (
                  <div className="rounded-2xl bg-slate-950/75 border border-slate-800 p-3 flex flex-col gap-2">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-bold uppercase tracking-wider text-amber-300">
                        Out & Gelişme İhtimali
                      </span>
                      {advice.outs_analysis.total_outs > 0 && (
                        <span className="px-2 py-0.5 rounded-full bg-amber-500/20 border border-amber-400/40 text-amber-200 font-black">
                          {advice.outs_analysis.total_outs} Out
                        </span>
                      )}
                    </div>

                    {advice.outs_analysis.total_outs > 0 ? (
                      <>
                        <div className="grid grid-cols-2 gap-2">
                          <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-2">
                            <div className="text-[10px] text-slate-400">Sonraki Kartta</div>
                            <div className="text-sm font-black text-white tabular-nums">
                              %{advice.outs_analysis.next_card_pct}
                            </div>
                          </div>
                          <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-2">
                            <div className="text-[10px] text-slate-400">River&apos;a Kadar</div>
                            <div className="text-sm font-black text-emerald-300 tabular-nums">
                              %{advice.outs_analysis.by_river_pct}
                            </div>
                          </div>
                        </div>

                        <div className="rounded-xl bg-amber-950/30 border border-amber-500/25 px-2.5 py-2 text-[11px] font-semibold text-amber-200">
                          {advice.outs_analysis.rule_4_2_note}
                        </div>

                        <div className="flex flex-col gap-1.5">
                          {advice.outs_analysis.categories.map((cat) => (
                            <div
                              key={cat.category_id}
                              className="flex items-center justify-between gap-2 bg-slate-900/70 rounded-lg px-2.5 py-1.5"
                            >
                              <div className="min-w-0">
                                <span className="font-semibold text-slate-200">{cat.name}</span>
                                <span className="ml-2 text-[10px] text-slate-400 font-mono">
                                  {cat.cards.slice(0, 6).join(' ')}
                                  {cat.cards.length > 6 ? ` +${cat.cards.length - 6}` : ''}
                                </span>
                              </div>
                              <span className="text-[11px] text-amber-300 font-bold shrink-0">
                                {cat.count} out
                              </span>
                            </div>
                          ))}
                        </div>
                      </>
                    ) : (
                      <div className="flex flex-col gap-1.5">
                        <p className="text-[11px] text-slate-300 leading-relaxed">
                          {advice.outs_analysis.summary_tr}
                        </p>
                        {advice.outs_analysis.rule_4_2_note && (
                          <p className="text-[10px] text-slate-400">{advice.outs_analysis.rule_4_2_note}</p>
                        )}
                      </div>
                    )}
                  </div>
                )}

                {/* 3. Pure Mathematical EV & Bet Sizing Table */}
                {advice.math_ev_breakdown && (
                  <div className="rounded-2xl bg-slate-950/75 border border-slate-800 p-3 flex flex-col gap-2.5">
                    <div className="text-[11px] font-bold uppercase tracking-wider text-sky-300 flex items-center gap-1.5">
                      <Calculator className="w-3.5 h-3.5" />
                      Matematiksel EV & Pot Artırma Boyutları
                    </div>

                    <div className="flex flex-col gap-1.5">
                      {advice.math_ev_breakdown.fold_ev !== null && (
                        <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-2 flex items-center justify-between">
                          <span className="font-semibold text-slate-300">Fold</span>
                          <span className="font-bold text-slate-400 tabular-nums">0.0 çip (Kaybı durdurur)</span>
                        </div>
                      )}

                      <div className="rounded-xl bg-slate-900/70 border border-slate-800 p-2.5 flex flex-col gap-1">
                        <div className="flex items-center justify-between">
                          <span className="font-bold text-slate-100">
                            {advice.math_ev_breakdown.check_call_label}
                          </span>
                          <span
                            className={`font-black tabular-nums ${
                              advice.math_ev_breakdown.check_call_ev >= 0 ? 'text-emerald-400' : 'text-rose-400'
                            }`}
                          >
                            {advice.math_ev_breakdown.check_call_ev >= 0 ? '+' : ''}
                            {advice.math_ev_breakdown.check_call_ev} çip
                          </span>
                        </div>
                        <div className="text-[10px] text-slate-400 font-mono">
                          {advice.math_ev_breakdown.check_call_formula}
                        </div>
                      </div>

                      {advice.math_ev_breakdown.sizing_options.map((opt) => (
                        <div
                          key={opt.amount_chips}
                          className="rounded-xl bg-slate-900/70 border border-slate-800 p-2.5 flex flex-col gap-1"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-bold text-emerald-200">
                              {opt.label} → {opt.amount_chips} çip
                            </span>
                            <span
                              className={`font-black tabular-nums ${
                                opt.ev_chips >= 0 ? 'text-emerald-400' : 'text-rose-400'
                              }`}
                            >
                              {opt.ev_chips >= 0 ? '+' : ''}
                              {opt.ev_chips} çip
                            </span>
                          </div>
                          <div className="text-[10px] text-slate-400 font-mono">{opt.formula_tr}</div>
                          <div className="text-[11px] text-slate-300">{opt.when_to_use_tr}</div>
                        </div>
                      ))}
                    </div>

                    <p className="text-[11px] text-sky-200/90 bg-sky-950/30 border border-sky-500/20 rounded-xl p-2">
                      {advice.math_ev_breakdown.sizing_guide_tr}
                    </p>
                  </div>
                )}

                {/* 4. What Else Does the Bot Look At? */}
                {advice.bot_strategy_factors && advice.bot_strategy_factors.length > 0 && (
                  <div className="rounded-2xl bg-slate-950/75 border border-slate-800 p-3 flex flex-col gap-2">
                    <div className="text-[11px] font-bold uppercase tracking-wider text-emerald-300 flex items-center gap-1.5">
                      <Layers className="w-3.5 h-3.5" />
                      Bot Saf Matematik Dışında Nelere Bakıyor?
                    </div>
                    <div className="flex flex-col gap-2">
                      {advice.bot_strategy_factors.map((fac) => (
                        <div
                          key={fac.key}
                          className="rounded-xl bg-slate-900/70 border border-slate-800 p-2.5 flex flex-col gap-1"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-bold text-slate-100">{fac.title}</span>
                            <span className="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-emerald-300 font-semibold shrink-0">
                              {fac.badge}
                            </span>
                          </div>
                          <p className="text-[11px] text-slate-400 leading-relaxed">{fac.explanation}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* 5. Collapsible GTO Action Distribution & Glossary */}
                <div className="rounded-2xl bg-slate-950/70 border border-slate-800 overflow-hidden">
                  <button
                    type="button"
                    onClick={() => setShowGlossary((v) => !v)}
                    className="w-full px-3.5 py-2.5 flex items-center justify-between text-left hover:bg-slate-900/70 cursor-pointer"
                  >
                    <span className="font-bold text-slate-200 flex items-center gap-1.5">
                      <HelpCircle className="w-3.5 h-3.5 text-slate-400" />
                      GTO Dağılımı, Karar Adımları & Terimler
                    </span>
                    {showGlossary ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                  </button>

                  {showGlossary && (
                    <div className="px-3.5 pb-3.5 pt-2 border-t border-slate-800 flex flex-col gap-3">
                      {advice.decision_steps && (
                        <div className="flex flex-col gap-1.5">
                          {advice.decision_steps.map((st) => (
                            <div key={st.step} className="text-[11px] text-slate-400 leading-relaxed">
                              <strong className="text-slate-200">
                                {st.step}. {st.title}:{' '}
                              </strong>
                              {st.detail}
                            </div>
                          ))}
                        </div>
                      )}

                      {advice.action_reasons && (
                        <div className="flex flex-col gap-1.5">
                          {advice.action_reasons.map((item) => (
                            <div
                              key={item.key}
                              className={`rounded-lg p-2 border bg-slate-900/70 border-slate-800 ${
                                item.disabled ? 'opacity-50' : ''
                              }`}
                            >
                              <div className="flex justify-between font-bold text-slate-200 mb-0.5">
                                <span className="flex items-center gap-1">
                                  {item.verdict === 'En İyi' && (
                                    <CheckCircle2 className="w-3 h-3 text-emerald-400" />
                                  )}
                                  {item.label}
                                </span>
                                <span>
                                  {item.verdict} (%{item.pct.toFixed(0)})
                                </span>
                              </div>
                              <p className="text-[11px] text-slate-400">{item.why}</p>
                            </div>
                          ))}
                        </div>
                      )}

                      {advice.metrics_explained && (
                        <div className="flex flex-col gap-1.5 text-[11px] text-slate-400">
                          <div>
                            <strong className="text-emerald-300">{advice.metrics_explained.equity.title}: </strong>
                            {advice.metrics_explained.equity.explanation}
                          </div>
                          <div>
                            <strong className="text-sky-300">{advice.metrics_explained.pot_odds.title}: </strong>
                            {advice.metrics_explained.pot_odds.explanation}
                          </div>
                          <div>
                            <strong className="text-amber-300">{advice.metrics_explained.spr.title}: </strong>
                            {advice.metrics_explained.spr.explanation}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </>
            ) : (
              <div className="text-slate-400 py-10 text-center leading-relaxed">
                Sıra size geldiğinde burada hem <strong>Saf Matematiksel EV (Out + Pot Boyutu)</strong> hesabını hem de{' '}
                <strong>Botun GTO Stratejisini</strong> karşılaştırmalı görebilirsiniz.
              </div>
            )}
          </>
        )}

        {/* ================= TAB 2: YEREL OLLAMA SOHBET ================= */}
        {tab === 'chat' && (
          <div className="flex flex-col gap-3 h-full min-h-[380px]">
            <div className="rounded-xl bg-slate-950/80 border border-slate-800 p-2.5 flex items-center justify-between gap-2">
              {ollama?.online && ollama.models.length > 0 ? (
                <>
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className="w-2 h-2 rounded-full bg-emerald-400 shrink-0" />
                    <span className="text-[11px] font-bold text-emerald-300 shrink-0">Ollama Hazır</span>
                    <select
                      value={selectedModel}
                      onChange={(e) => setSelectedModel(e.target.value)}
                      className="bg-slate-900 border border-slate-700 rounded-lg px-2 py-0.5 text-[11px] text-white max-w-[140px] truncate"
                    >
                      {ollama.models.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    {chatMsgs.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setChatMsgs([])}
                        className="p-1 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white cursor-pointer"
                        title="Sohbeti Temizle"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={fetchOllamaStatus}
                      className="p-1 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white cursor-pointer"
                      title="Durumu Yenile"
                    >
                      <RefreshCw className={`w-3.5 h-3.5 ${checkingOllama ? 'animate-spin' : ''}`} />
                    </button>
                  </div>
                </>
              ) : (
                <div className="w-full flex items-center justify-between gap-2">
                  <span className="text-[11px] text-amber-300 font-semibold">
                    {checkingOllama ? 'Ollama kontrol ediliyor...' : 'Yerel Ollama Bağlı Değil'}
                  </span>
                  <button
                    type="button"
                    onClick={fetchOllamaStatus}
                    className="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px] text-white flex items-center gap-1 cursor-pointer"
                  >
                    <RefreshCw className={`w-3 h-3 ${checkingOllama ? 'animate-spin' : ''}`} />
                    Kontrol Et
                  </button>
                </div>
              )}
            </div>

            {!ollama?.online || ollama.models.length === 0 ? (
              <div className="rounded-2xl bg-slate-950/75 border border-slate-800 p-4 flex flex-col gap-2.5 text-[11px] text-slate-300">
                <div className="font-bold text-white text-xs">
                  RTX 4060 Üzerinde %100 Ücretsiz Yerel AI Koç Kurulumu
                </div>
                <p className="text-slate-400 leading-relaxed">
                  İnternetsiz ve kotasız sohbet için PowerShell&apos;de şu 2 komutu bir kez çalıştırman yeterli:
                </p>
                <div className="bg-slate-900 border border-slate-800 rounded-xl p-2.5 font-mono text-[11px] text-emerald-300 select-all">
                  winget install Ollama.Ollama
                </div>
                <div className="bg-slate-900 border border-slate-800 rounded-xl p-2.5 font-mono text-[11px] text-sky-300 select-all">
                  ollama pull qwen2.5:7b
                </div>
                <p className="text-[10px] text-slate-400">
                  Kurulum bitip model indikten sonra yukarıdaki <strong>Kontrol Et</strong> butonuna bas. AI koçu mevcut
                  elinin gerçek Equity, Out, EV ve MCCFR verilerini otomatik görerek yanıt verir.
                </p>
              </div>
            ) : (
              <>
                <div className="flex flex-wrap gap-1.5">
                  {quickPrompts.map((q) => (
                    <button
                      key={q}
                      type="button"
                      disabled={sendingChat}
                      onClick={() => sendChat(q)}
                      className="px-2.5 py-1 rounded-full bg-violet-950/50 hover:bg-violet-900/60 border border-violet-500/30 text-[10px] text-violet-200 transition cursor-pointer disabled:opacity-40 text-left"
                    >
                      {q}
                    </button>
                  ))}
                </div>

                <div className="flex-1 overflow-y-auto flex flex-col gap-2.5 pr-1 min-h-[200px]">
                  {chatMsgs.length === 0 ? (
                    <div className="text-center text-slate-400 py-8 px-3 leading-relaxed">
                      El #{handNumber} ({phase.toUpperCase()}) hakkında aklına takılan her şeyi sorabilirsin. Koç, gerçek
                      kartlarını, out sayını ve EV hesaplarını bilerek yanıt verir.
                    </div>
                  ) : (
                    chatMsgs.map((m, idx) => (
                      <div
                        key={idx}
                        className={`rounded-2xl px-3 py-2 text-[11px] leading-relaxed whitespace-pre-wrap ${
                          m.role === 'user'
                            ? 'bg-emerald-600/25 border border-emerald-500/35 text-emerald-50 self-end max-w-[88%]'
                            : 'bg-slate-950/90 border border-slate-800 text-slate-200 self-start max-w-[95%]'
                        }`}
                      >
                        {m.content || (
                          <span className="text-violet-300 animate-pulse">AI Koç yazıyor...</span>
                        )}
                      </div>
                    ))
                  )}
                  <div ref={chatEndRef} />
                </div>

                {chatError && (
                  <div className="px-2.5 py-1.5 rounded-lg bg-rose-950/70 border border-rose-500/40 text-[11px] text-rose-200">
                    {chatError}
                  </div>
                )}

                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    sendChat();
                  }}
                  className="flex items-center gap-2 pt-1 border-t border-slate-800"
                >
                  <input
                    type="text"
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    disabled={sendingChat}
                    placeholder="El hakkında bir soru sor..."
                    className="flex-1 bg-slate-950 border border-slate-700 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-violet-400"
                  />
                  <button
                    type="submit"
                    disabled={sendingChat || !chatInput.trim()}
                    className="p-2 rounded-xl bg-violet-500 hover:bg-violet-400 text-slate-950 font-bold cursor-pointer disabled:opacity-40"
                    title="Gönder"
                  >
                    <Send className="w-4 h-4" />
                  </button>
                </form>
              </>
            )}
          </div>
        )}

        {/* ================= TAB 3: MASA AKIŞI ================= */}
        {tab === 'flow' && (
          <>
            {groupedEvents.length === 0 ? (
              <div className="text-slate-400 py-10 text-center">Bu elde henüz aksiyon yok.</div>
            ) : (
              <div className="flex flex-col gap-3">
                {groupedEvents.map((grp, gIdx) => (
                  <div key={`${grp.street}-${gIdx}`} className="flex flex-col gap-1.5">
                    <div className="sticky top-0 bg-slate-900/95 py-1 text-[10px] font-black tracking-wider uppercase text-emerald-400 border-b border-slate-800">
                      {STREET_TITLES[grp.street] || grp.street}
                    </div>
                    {grp.items.map((ev, eIdx) => {
                      if (ev.kind === 'deal_street' || ev.kind === 'showdown' || ev.kind === 'pot_award') {
                        return (
                          <div
                            key={`${ev.seq}-${eIdx}`}
                            className="px-2.5 py-1.5 rounded-lg bg-slate-950/90 border border-slate-800 text-[11px] text-amber-200 font-medium"
                          >
                            {ev.description}
                          </div>
                        );
                      }
                      const actKey = ev.action || '';
                      return (
                        <div
                          key={`${ev.seq}-${eIdx}`}
                          className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-slate-950/60 border border-slate-800/70"
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <span className="font-semibold text-slate-100 truncate">{ev.player_name}</span>
                            <span
                              className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${
                                ACTION_PILL_STYLE[actKey] || 'bg-slate-800 text-slate-200'
                              }`}
                            >
                              {actKey === 'all_in'
                                ? `ALL-IN ${ev.to_amount || ev.amount}`
                                : ev.to_amount > 0 && actKey !== 'fold'
                                ? `${actKey} ${ev.to_amount}`
                                : actKey}
                            </span>
                          </div>
                          <span className="text-[10px] text-slate-400 tabular-nums shrink-0">
                            Pot: {ev.pot_after}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                ))}
                <div ref={flowEndRef} />
              </div>
            )}
          </>
        )}

        {/* ================= TAB 3: ANALİZ ================= */}
        {tab === 'xray' && (
          <>
            {analysis ? (
              <>
                <div className="flex items-center justify-between bg-slate-950/80 border border-slate-800 rounded-xl p-3">
                  <span className="font-bold text-slate-200">El #{analysis.hand_number} Özeti</span>
                  <span
                    className={`font-black text-sm tabular-nums ${
                      analysis.hero_net > 0
                        ? 'text-emerald-400'
                        : analysis.hero_net < 0
                        ? 'text-rose-400'
                        : 'text-slate-300'
                    }`}
                  >
                    {analysis.hero_net > 0 ? `+${analysis.hero_net}` : analysis.hero_net} çip
                  </span>
                </div>

                {analysis.hero_decisions.length > 0 && (
                  <div className="flex flex-col gap-1.5">
                    <div className="text-[11px] font-bold text-slate-300 uppercase tracking-wider">
                      Senin Kararların
                    </div>
                    {analysis.hero_decisions.map((d, i) => (
                      <div
                        key={i}
                        className="bg-slate-950/70 border border-slate-800 rounded-xl p-2.5 flex flex-col gap-1"
                      >
                        <div className="flex items-center justify-between">
                          <span className="font-bold text-slate-200 uppercase">
                            {d.street} · {d.action} {d.amount > 0 ? d.amount : ''}
                          </span>
                          <span
                            className={`text-[10px] px-2 py-0.5 rounded-full font-bold ${
                              d.grade.startsWith('+EV')
                                ? 'bg-emerald-500/20 text-emerald-300'
                                : d.grade.startsWith('-EV')
                                ? 'bg-rose-500/20 text-rose-300'
                                : 'bg-slate-800 text-slate-300'
                            }`}
                          >
                            {d.grade}
                          </span>
                        </div>
                        <p className="text-[11px] text-slate-400">{d.note}</p>
                      </div>
                    ))}
                  </div>
                )}

                <div className="flex flex-col gap-2">
                  <div className="text-[11px] font-bold text-amber-300 uppercase tracking-wider flex items-center gap-1.5">
                    <Brain className="w-3.5 h-3.5" />
                    Botların Karar Röntgeni ({analysis.bot_thoughts.length} hamle)
                  </div>
                  {analysis.bot_thoughts.map((bt, idx) => {
                    const open = expandedBot === idx;
                    return (
                      <div key={idx} className="bg-slate-950/80 border border-slate-800 rounded-xl overflow-hidden">
                        <button
                          type="button"
                          onClick={() => setExpandedBot(open ? null : idx)}
                          className="w-full p-2.5 flex items-center justify-between text-left hover:bg-slate-900/70 cursor-pointer"
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <span className="font-bold text-slate-100 truncate">{bt.player_name}</span>
                            {bt.hole_cards && bt.hole_cards.length === 2 && (
                              <span className="px-1.5 py-0.5 rounded bg-slate-800 text-amber-300 font-mono text-[10px]">
                                {bt.hole_cards.join(' ')}
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-1.5 shrink-0">
                            <span className="text-[10px] uppercase font-bold text-emerald-300">
                              {bt.street} · {bt.chosen_action}
                            </span>
                            {open ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                          </div>
                        </button>
                        {open && (
                          <div className="px-3 pb-3 pt-1 border-t border-slate-800/80 flex flex-col gap-1.5 text-[11px] text-slate-300">
                            <div>
                              <span className="text-slate-400">El:</span> {bt.hand_category} ·{' '}
                              <span className="text-emerald-300 font-semibold">Equity %{bt.equity_pct}</span> ·{' '}
                              Pot Odds %{bt.pot_odds_pct}
                            </div>
                            <div className="text-slate-400">
                              MCCFR: Raise %{bt.mccfr_probs?.raise ?? 0} / Call %{bt.mccfr_probs?.call ?? 0} / Fold %{bt.mccfr_probs?.fold ?? 0}
                            </div>
                            <div className="text-amber-300/90">{bt.exploit_note}</div>
                            <div className="text-slate-200 bg-slate-900/80 rounded-lg p-2">{bt.decision_reason}</div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </>
            ) : (
              <div className="text-slate-400 py-10 text-center leading-relaxed">
                El tamamlandığında botların kapalı kartları ve her hamleyi neden seçtikleri burada açılır.
              </div>
            )}
          </>
        )}
      </div>
    </aside>
  );
};
