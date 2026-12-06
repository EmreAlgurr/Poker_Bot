import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Compass,
  MessageSquare,
  RefreshCw,
  Send,
  Trash2,
} from 'lucide-react';
import { api } from '../api/client';
import type { ChatMessage, CoachAdvice, OllamaStatus } from '../types/poker';

interface CoachPanelProps {
  gameId: string;
  handNumber: number;
  advice: CoachAdvice | null;
  loadingAdvice: boolean;
  phase: string;
}

export const CoachPanel: React.FC<CoachPanelProps> = ({
  gameId,
  handNumber,
  advice,
  loadingAdvice,
  phase,
}) => {
  const [tab, setTab] = useState<'coach' | 'chat'>('coach');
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

  const subgameFactor = advice?.bot_strategy_factors?.find((f) => f.key === 'cpp_subgame');

  return (
    <aside className="w-full lg:w-[370px] xl:w-[395px] bg-[#14161a] border border-zinc-800 rounded-xl flex flex-col overflow-hidden max-h-[84vh]">
      {/* 2 Clean Tabs: Koç & Sohbet */}
      <div className="grid grid-cols-2 border-b border-zinc-800 bg-[#101216] shrink-0">
        <button
          type="button"
          onClick={() => setTab('coach')}
          className={`py-2.5 px-3 text-xs font-semibold flex items-center justify-center gap-1.5 transition cursor-pointer ${
            tab === 'coach'
              ? 'text-zinc-100 border-b-2 border-zinc-200 bg-[#14161a]'
              : 'text-zinc-500 hover:text-zinc-300'
          }`}
        >
          <Compass className="w-3.5 h-3.5" />
          Koç
        </button>
        <button
          type="button"
          onClick={() => setTab('chat')}
          className={`py-2.5 px-3 text-xs font-semibold flex items-center justify-center gap-1.5 transition cursor-pointer ${
            tab === 'chat'
              ? 'text-zinc-100 border-b-2 border-zinc-200 bg-[#14161a]'
              : 'text-zinc-500 hover:text-zinc-300'
          }`}
        >
          <MessageSquare className="w-3.5 h-3.5" />
          Sohbet
        </button>
      </div>

      <div className="p-4 overflow-y-auto flex-1 flex flex-col gap-3.5 text-xs">
        {/* ================= TAB 1: KOÇ ================= */}
        {tab === 'coach' && (
          <>
            {loadingAdvice ? (
              <div className="text-zinc-500 py-12 text-center">
                Strateji ve olasılıklar hesaplanıyor...
              </div>
            ) : advice && advice.available ? (
              <>
                {/* Main Decision Card */}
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

                  {advice.math_vs_bot_comparison && (
                    <p className="text-[11px] text-zinc-400 leading-relaxed">
                      {advice.math_vs_bot_comparison.explanation_tr}
                    </p>
                  )}

                  {/* 3 Clean Metrics */}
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

                  {/* Compact GTO Frequency Strip */}
                  {advice.gto_probs && (
                    <div className="flex flex-col gap-1.5 pt-2 border-t border-zinc-800">
                      <div className="flex items-center justify-between text-[10px] text-zinc-500">
                        <span>GTO Dağılımı</span>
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

                {/* Out & Improvement Odds Card */}
                {advice.outs_analysis && (
                  <div className="rounded-xl bg-[#191c22] border border-zinc-800 p-3.5 flex flex-col gap-2.5">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-wide text-zinc-300">
                        Out &amp; Gelişme İhtimali
                      </span>
                      {advice.outs_analysis.total_outs > 0 && (
                        <span className="px-2 py-0.5 rounded-md bg-zinc-800 text-zinc-200 font-semibold text-[11px]">
                          {advice.outs_analysis.total_outs} Out
                        </span>
                      )}
                    </div>

                    {advice.outs_analysis.total_outs > 0 ? (
                      <>
                        <div className="grid grid-cols-2 gap-2">
                          <div className="rounded-lg bg-[#121418] border border-zinc-800 p-2">
                            <div className="text-[10px] text-zinc-500">Sonraki Kartta</div>
                            <div className="text-sm font-bold text-zinc-100 tabular-nums mt-0.5">
                              %{advice.outs_analysis.next_card_pct}
                            </div>
                          </div>
                          <div className="rounded-lg bg-[#121418] border border-zinc-800 p-2">
                            <div className="text-[10px] text-zinc-500">River&apos;a Kadar</div>
                            <div className="text-sm font-bold text-emerald-400 tabular-nums mt-0.5">
                              %{advice.outs_analysis.by_river_pct}
                            </div>
                          </div>
                        </div>

                        <div className="rounded-lg bg-[#121418] border border-zinc-800 px-2.5 py-2 text-[11px] text-zinc-300">
                          {advice.outs_analysis.rule_4_2_note}
                        </div>

                        <div className="flex flex-col gap-1.5">
                          {advice.outs_analysis.categories.map((cat) => (
                            <div
                              key={cat.category_id}
                              className="flex items-center justify-between gap-2 bg-[#121418] border border-zinc-800/70 rounded-lg px-2.5 py-1.5"
                            >
                              <div className="min-w-0">
                                <span className="font-medium text-zinc-200">{cat.name}</span>
                                <span className="ml-2 text-[10px] text-zinc-500 font-mono">
                                  {cat.cards.slice(0, 6).join(' ')}
                                  {cat.cards.length > 6 ? ` +${cat.cards.length - 6}` : ''}
                                </span>
                              </div>
                              <span className="text-[11px] text-zinc-300 font-semibold shrink-0">
                                {cat.count} out
                              </span>
                            </div>
                          ))}
                        </div>
                      </>
                    ) : (
                      <div className="flex flex-col gap-1.5">
                        <p className="text-[11px] text-zinc-300 leading-relaxed">
                          {advice.outs_analysis.summary_tr}
                        </p>
                        {advice.outs_analysis.rule_4_2_note && (
                          <p className="text-[10px] text-zinc-500">{advice.outs_analysis.rule_4_2_note}</p>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </>
            ) : (
              <div className="text-zinc-500 py-12 text-center leading-relaxed">
                Sıra sana geldiğinde elin matematiği, out sayısı ve GTO önerisi burada görünür.
              </div>
            )}
          </>
        )}

        {/* ================= TAB 2: OLLAMA AI SOHBET KOÇU ================= */}
        {tab === 'chat' && (
          <div className="flex flex-col gap-3 flex-1 min-h-0">
            <div className="rounded-lg bg-[#191c22] border border-zinc-800 p-2.5 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className={`w-2 h-2 rounded-full shrink-0 ${
                    ollama?.online ? 'bg-emerald-500' : 'bg-rose-500'
                  }`}
                />
                <span className="text-[11px] font-medium text-zinc-200 truncate">
                  {ollama?.online ? 'Ollama Hazır' : 'Ollama Kapalı'}
                </span>
                {ollama?.online && ollama.models.length > 0 && (
                  <select
                    value={selectedModel}
                    onChange={(e) => setSelectedModel(e.target.value)}
                    className="bg-[#121418] border border-zinc-700 rounded-md px-2 py-0.5 text-[10px] text-zinc-200 max-w-[140px]"
                  >
                    {ollama.models.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                )}
              </div>
              <div className="flex items-center gap-1 shrink-0">
                {chatMsgs.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      setChatMsgs([]);
                      setChatError('');
                    }}
                    title="Sohbeti temizle"
                    className="p-1 rounded-md text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800 cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                )}
                <button
                  type="button"
                  onClick={fetchOllamaStatus}
                  disabled={checkingOllama}
                  title="Bağlantıyı yenile"
                  className="p-1 rounded-md text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800 cursor-pointer disabled:opacity-50"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${checkingOllama ? 'animate-spin' : ''}`} />
                </button>
              </div>
            </div>

            {ollama && !ollama.online && (
              <div className="rounded-lg bg-[#191c22] border border-zinc-800 p-3 flex flex-col gap-2 text-[11px]">
                <div className="font-semibold text-zinc-200">Ücretsiz Yerel AI Koç Kurulumu</div>
                <p className="text-zinc-400 leading-relaxed">
                  Elini tartışabilmek için bilgisayarında yerel Ollama servisinin açık olması gerekir:
                </p>
                <div className="rounded-md bg-[#101216] border border-zinc-800 p-2 font-mono text-[10px] text-zinc-300 space-y-1">
                  <div>1. winget install Ollama.Ollama</div>
                  <div>2. ollama pull qwen2.5:7b</div>
                </div>
              </div>
            )}

            {ollama?.online && ollama.models.length === 0 && (
              <div className="rounded-lg bg-[#191c22] border border-zinc-800 p-3 text-[11px] text-zinc-300">
                Ollama açık ancak kurulu model yok. Terminalde{' '}
                <code className="font-mono text-zinc-100">ollama pull qwen2.5:7b</code> çalıştırıp yenile.
              </div>
            )}

            {ollama?.online && ollama.models.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {quickPrompts.map((qp) => (
                  <button
                    key={qp}
                    type="button"
                    disabled={sendingChat}
                    onClick={() => sendChat(qp)}
                    className="text-[10px] px-2.5 py-1 rounded-md bg-[#191c22] border border-zinc-800 text-zinc-300 hover:border-zinc-600 hover:text-white transition cursor-pointer disabled:opacity-50 text-left"
                  >
                    {qp}
                  </button>
                ))}
              </div>
            )}

            <div className="flex-1 overflow-y-auto flex flex-col gap-2.5 min-h-[220px] pr-1">
              {chatMsgs.length === 0 ? (
                <div className="text-zinc-500 text-center py-8 px-2 leading-relaxed text-[11px]">
                  El #{handNumber} hakkında dilediğini sor. Koç elindeki kartları, masayı, equity ve C++ DCFR
                  solver verilerini bilerek yanıtlar.
                </div>
              ) : (
                chatMsgs.map((m, idx) => (
                  <div
                    key={idx}
                    className={`rounded-xl px-3 py-2 text-[11px] leading-relaxed whitespace-pre-wrap ${
                      m.role === 'user'
                        ? 'bg-zinc-800 text-zinc-100 self-end max-w-[88%]'
                        : 'bg-[#191c22] border border-zinc-800 text-zinc-200 self-start max-w-[95%]'
                    }`}
                  >
                    {m.content || (sendingChat && idx === chatMsgs.length - 1 ? 'Yanıt yazılıyor...' : '')}
                  </div>
                ))
              )}
              {chatError && (
                <div className="rounded-lg bg-rose-950/50 border border-rose-800/50 px-3 py-2 text-[11px] text-rose-200">
                  {chatError}
                </div>
              )}
              <div ref={chatEndRef} />
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendChat();
              }}
              className="flex items-center gap-2 pt-2 border-t border-zinc-800 shrink-0"
            >
              <input
                type="text"
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                disabled={sendingChat || !ollama?.online || ollama.models.length === 0}
                placeholder="El hakkında bir soru sor..."
                className="flex-1 bg-[#101216] border border-zinc-800 rounded-lg px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-zinc-600 disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={sendingChat || !chatInput.trim() || !ollama?.online || ollama.models.length === 0}
                className="p-2 rounded-lg bg-zinc-200 hover:bg-white text-zinc-950 transition cursor-pointer disabled:opacity-40"
              >
                <Send className="w-4 h-4" />
              </button>
            </form>
          </div>
        )}
      </div>
    </aside>
  );
};
