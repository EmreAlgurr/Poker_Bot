import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ArrowLeft,
  Compass,
  Cpu,
  History,
  Palette,
  Settings,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  ActionEvent,
  CoachAdvice,
  GameResponse,
  GameState,
  HandAnalysis,
  HudStat,
  PlaybackSpeed,
  StreetPhase,
} from '../types/poker';
import { sound } from '../utils/sound';
import { ActionBar } from './ActionBar';
import { CoachPanel } from './CoachPanel';
import { PlayerSeat } from './PlayerSeat';
import { PlayingCard } from './PlayingCard';

interface PokerTableProps {
  initialData: GameResponse;
  fourColor: boolean;
  soundOn: boolean;
  onToggleFourColor: () => void;
  onToggleSound: () => void;
  onBackToLobby: () => void;
  onOpenHistory: () => void;
  onOpenGtoLab: () => void;
}

const STREETS: { key: StreetPhase; label: string }[] = [
  { key: 'preflop', label: 'Preflop' },
  { key: 'flop', label: 'Flop' },
  { key: 'turn', label: 'Turn' },
  { key: 'river', label: 'River' },
];

export const PokerTable: React.FC<PokerTableProps> = ({
  initialData,
  fourColor,
  soundOn,
  onToggleFourColor,
  onToggleSound,
  onBackToLobby,
  onOpenHistory,
  onOpenGtoLab,
}) => {
  const [gameId] = useState(initialData.game_id);
  const [gameState, setGameState] = useState<GameState>(initialData.state);
  const [hudStats, setHudStats] = useState<Record<number, HudStat>>(initialData.hud_stats);
  const [handAnalysis, setHandAnalysis] = useState<HandAnalysis | null>(initialData.hand_analysis);

  const [speed, setSpeed] = useState<PlaybackSpeed>('normal');
  const [showCoach, setShowCoach] = useState(true);
  const [showHud, setShowHud] = useState(false); // Default off for clean seat cards
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [coachAdvice, setCoachAdvice] = useState<CoachAdvice | null>(null);
  const [loadingCoach, setLoadingCoach] = useState(false);

  const [isPlaying, setIsPlaying] = useState(false);
  const [busyApi, setBusyApi] = useState(false);
  const [eventBanner, setEventBanner] = useState<string>('');
  const [latestActorSeat, setLatestActorSeat] = useState<number | null>(null);
  const [actionLog, setActionLog] = useState<ActionEvent[]>([]);
  const [errorMsg, setErrorMsg] = useState<string>('');

  const playbackAbortRef = useRef(0);
  const latestResponseRef = useRef<GameResponse>(initialData);

  const playEventSound = (ev: ActionEvent) => {
    if (ev.kind === 'deal_street' || ev.kind === 'new_hand') {
      sound.playCardDeal();
    } else if (ev.kind === 'pot_award') {
      sound.playWinChime();
    } else if (ev.kind === 'action') {
      if (ev.action === 'fold') sound.playFoldSwoosh();
      else if (ev.action === 'check') sound.playCheckTap();
      else if (ev.action === 'all_in') sound.playAllInImpact();
      else sound.playChipBet();
    }
  };

  const skipPlayback = useCallback(() => {
    playbackAbortRef.current++;
    const res = latestResponseRef.current;
    setGameState(res.state);
    setHudStats(res.hud_stats);
    setHandAnalysis(res.hand_analysis);
    setIsPlaying(false);
  }, []);

  const applyServerResponse = useCallback(
    async (res: GameResponse, currentSpeed: PlaybackSpeed) => {
      latestResponseRef.current = res;
      const token = ++playbackAbortRef.current;
      const evs = res.events || [];
      setActionLog((prev) => {
        const hasNewHand = evs.some((e) => e.kind === 'new_hand');
        const base = hasNewHand ? [] : prev;
        return [...base, ...evs];
      });

      if (currentSpeed === 'instant' || evs.length <= 1) {
        setGameState(res.state);
        setHudStats(res.hud_stats);
        setHandAnalysis(res.hand_analysis);
        setIsPlaying(false);
        const lastAction = [...evs].reverse().find((e) => e.kind === 'action' || e.kind === 'pot_award');
        if (lastAction) {
          setEventBanner(lastAction.description);
          setLatestActorSeat(lastAction.seat);
          playEventSound(lastAction);
        } else if (evs.length > 0) {
          setEventBanner(evs[evs.length - 1].description);
        }
        return;
      }

      setIsPlaying(true);
      const actionDelay =
        currentSpeed === 'slow' ? 950 : currentSpeed === 'normal' ? 620 : 240;
      const dealDelay =
        currentSpeed === 'slow' ? 1050 : currentSpeed === 'normal' ? 750 : 300;

      for (let i = 0; i < evs.length; i++) {
        if (playbackAbortRef.current !== token) return;
        const ev = evs[i];
        setEventBanner(ev.description);
        playEventSound(ev);

        if (ev.kind === 'new_hand') {
          setLatestActorSeat(null);
          setGameState((prev) => ({
            ...prev,
            phase: 'preflop',
            board: [],
            pot: 0,
            winners: [],
            pots: [],
            seats: prev.seats.map((s) => ({
              ...s,
              street_bet: 0,
              last_action: null,
              last_action_amount: 0,
              folded: false,
              all_in: false,
              is_turn: false,
            })),
          }));
        } else if (ev.kind === 'post_blind') {
          setLatestActorSeat(ev.seat);
          setGameState((prev) => ({
            ...prev,
            pot: ev.pot_after ?? prev.pot,
            seats: prev.seats.map((s) =>
              s.seat_idx === ev.seat
                ? {
                    ...s,
                    chips: ev.stack_after ?? s.chips,
                    street_bet: ev.to_amount ?? s.street_bet,
                    last_action: ev.action,
                    last_action_amount: ev.amount,
                  }
                : s
            ),
          }));
        } else if (ev.kind === 'deal_street') {
          setLatestActorSeat(null);
          setGameState((prev) => ({
            ...prev,
            phase: (ev.street as StreetPhase) || prev.phase,
            board: ev.board && ev.board.length > 0 ? ev.board : prev.board,
            seats: prev.seats.map((s) => ({
              ...s,
              street_bet: 0,
              last_action: s.folded || s.all_in ? s.last_action : null,
              last_action_amount: s.folded || s.all_in ? s.last_action_amount : 0,
              is_turn: false,
            })),
          }));
        } else if (ev.kind === 'action') {
          setLatestActorSeat(ev.seat);
          setGameState((prev) => ({
            ...prev,
            board: ev.board && ev.board.length >= prev.board.length ? ev.board : prev.board,
            pot: ev.pot_after ?? prev.pot,
            seats: prev.seats.map((s) => {
              if (ev.seat === s.seat_idx) {
                return {
                  ...s,
                  chips: ev.stack_after ?? s.chips,
                  street_bet: ev.to_amount ?? s.street_bet,
                  last_action: ev.action,
                  last_action_amount: ev.amount,
                  folded: ev.action === 'fold' ? true : s.folded,
                  all_in: ev.action === 'all_in' ? true : s.all_in,
                  is_turn: true,
                };
              }
              return { ...s, is_turn: false };
            }),
          }));
        } else if (ev.kind === 'pot_award') {
          setLatestActorSeat(ev.seat);
        }

        const waitMs = ev.kind === 'deal_street' ? dealDelay : ev.kind === 'new_hand' ? 220 : actionDelay;
        await new Promise((resolve) => setTimeout(resolve, waitMs));
      }

      if (playbackAbortRef.current !== token) return;
      setGameState(res.state);
      setHudStats(res.hud_stats);
      setHandAnalysis(res.hand_analysis);
      setIsPlaying(false);
    },
    []
  );

  // Initial hand playback
  useEffect(() => {
    if (initialData.events && initialData.events.length > 0) {
      applyServerResponse(initialData, 'fast');
    }
    return () => {
      playbackAbortRef.current++;
    };
  }, [initialData, applyServerResponse]);

  // Fetch live coach when it's hero's turn and playback finished
  useEffect(() => {
    if (!showCoach || isPlaying || gameState.current_actor !== 0 || gameState.phase === 'showdown') {
      if (gameState.phase === 'showdown') setCoachAdvice(null);
      return;
    }
    let cancelled = false;
    setLoadingCoach(true);
    api
      .getCoach(gameId)
      .then((adv) => {
        if (!cancelled) setCoachAdvice(adv);
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setLoadingCoach(false);
      });
    return () => {
      cancelled = true;
    };
  }, [gameId, showCoach, isPlaying, gameState.current_actor, gameState.phase, gameState.pot, gameState.current_bet]);

  const handleAction = async (action: string, amount = 0) => {
    setErrorMsg('');
    setBusyApi(true);
    try {
      const res = await api.submitAction(gameId, action, amount);
      await applyServerResponse(res, speed);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Hamle gönderilemedi');
    } finally {
      setBusyApi(false);
    }
  };

  const handleNextHand = async () => {
    setErrorMsg('');
    setBusyApi(true);
    try {
      const res = await api.nextHand(gameId);
      await applyServerResponse(res, speed);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Yeni el başlatılamadı');
    } finally {
      setBusyApi(false);
    }
  };

  const handleRebuy = async () => {
    setErrorMsg('');
    setBusyApi(true);
    try {
      await api.rebuy(gameId);
      const res = await api.nextHand(gameId);
      await applyServerResponse(res, speed);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Rebuy başarısız');
    } finally {
      setBusyApi(false);
    }
  };

  const winnerMap = new Map<number, number>();
  gameState.winners.forEach((w) => {
    winnerMap.set(w.seat, (winnerMap.get(w.seat) || 0) + w.amount);
  });

  const heroSeat = gameState.seats[0];
  const isHeadsUp = gameState.mode === 'heads_up';
  const waitingSeat = gameState.current_actor !== null ? gameState.seats[gameState.current_actor] : null;
  const callToHero = !isPlaying && gameState.legal_actions ? gameState.legal_actions.call_amount : 0;

  const renderSeat = (seatIdx: number, compact = false) => {
    const s = gameState.seats[seatIdx];
    if (!s) return null;
    const winAmt = winnerMap.get(seatIdx);
    return (
      <PlayerSeat
        key={seatIdx}
        seat={s}
        hud={hudStats[seatIdx]}
        showHud={showHud}
        fourColor={fourColor}
        isWinner={Boolean(winAmt && winAmt > 0)}
        isLatestActor={latestActorSeat === seatIdx}
        winAmount={winAmt}
        compact={compact}
      />
    );
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Minimal Clean Top Bar */}
      <header className="px-4 py-2.5 bg-slate-900/95 border-b border-slate-800/90 flex flex-wrap items-center justify-between gap-3 relative z-30">
        <div className="flex items-center gap-3 flex-wrap">
          <button
            type="button"
            onClick={onBackToLobby}
            className="px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-200 flex items-center gap-1.5 cursor-pointer"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Lobi
          </button>

          <div className="text-xs flex items-center gap-2">
            <span className="font-bold text-white">El #{gameState.hand_number}</span>
            <span className="text-slate-600">·</span>
            <span className="text-slate-400">
              Blind {gameState.small_blind}/{gameState.big_blind}
            </span>
          </div>

          {/* Street Progress Pill */}
          <div className="hidden sm:flex items-center bg-slate-950 border border-slate-800 rounded-xl p-0.5 text-[11px]">
            {STREETS.map((st) => {
              const active = gameState.phase === st.key;
              return (
                <span
                  key={st.key}
                  className={`px-2.5 py-1 rounded-lg font-semibold transition ${
                    active
                      ? 'bg-emerald-500/20 text-emerald-300'
                      : 'text-slate-500'
                  }`}
                >
                  {st.label}
                </span>
              );
            })}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onOpenHistory}
            className="px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-slate-200 flex items-center gap-1.5 cursor-pointer"
          >
            <History className="w-3.5 h-3.5 text-amber-400" />
            Geçmiş
          </button>

          <button
            type="button"
            onClick={() => setShowCoach((v) => !v)}
            className={`px-3 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 border cursor-pointer ${
              showCoach
                ? 'bg-emerald-500/20 border-emerald-500/40 text-emerald-300'
                : 'bg-slate-800 border-slate-700 text-slate-300'
            }`}
          >
            <Compass className="w-3.5 h-3.5" />
            Koç & Akış
          </button>

          {/* Settings Popover */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setSettingsOpen((o) => !o)}
              className={`p-2 rounded-xl border cursor-pointer transition ${
                settingsOpen
                  ? 'bg-slate-700 border-slate-600 text-white'
                  : 'bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-200'
              }`}
              title="Masa Ayarları"
            >
              <Settings className="w-4 h-4" />
            </button>

            {settingsOpen && (
              <div className="absolute right-0 mt-2 w-64 rounded-2xl bg-slate-900 border border-slate-700 shadow-2xl p-3.5 flex flex-col gap-3 z-50 text-xs">
                <div>
                  <div className="text-[11px] font-bold text-slate-400 mb-1.5">Hamle Animasyon Hızı</div>
                  <div className="grid grid-cols-4 gap-1 bg-slate-950 p-1 rounded-xl border border-slate-800">
                    {(
                      [
                        { k: 'slow', l: 'Yavaş' },
                        { k: 'normal', l: 'Normal' },
                        { k: 'fast', l: 'Hızlı' },
                        { k: 'instant', l: 'Anında' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.k}
                        type="button"
                        onClick={() => setSpeed(opt.k)}
                        className={`py-1 rounded-lg font-semibold cursor-pointer ${
                          speed === opt.k ? 'bg-emerald-500 text-slate-950' : 'text-slate-400 hover:text-white'
                        }`}
                      >
                        {opt.l}
                      </button>
                    ))}
                  </div>
                </div>

                <label className="flex items-center justify-between cursor-pointer py-1">
                  <span className="text-slate-200 font-medium">Koltuklarda HUD (VPIP/PFR)</span>
                  <input
                    type="checkbox"
                    checked={showHud}
                    onChange={() => setShowHud((v) => !v)}
                    className="accent-emerald-500 w-4 h-4 cursor-pointer"
                  />
                </label>

                <button
                  type="button"
                  onClick={onToggleFourColor}
                  className="flex items-center justify-between py-1 text-slate-200 hover:text-white cursor-pointer"
                >
                  <span className="flex items-center gap-2 font-medium">
                    <Palette className="w-3.5 h-3.5 text-sky-400" />
                    4-Renkli Deste
                  </span>
                  <span className={fourColor ? 'text-emerald-400 font-bold' : 'text-slate-500'}>
                    {fourColor ? 'Açık' : 'Kapalı'}
                  </span>
                </button>

                <button
                  type="button"
                  onClick={onToggleSound}
                  className="flex items-center justify-between py-1 text-slate-200 hover:text-white cursor-pointer"
                >
                  <span className="flex items-center gap-2 font-medium">
                    {soundOn ? (
                      <Volume2 className="w-3.5 h-3.5 text-emerald-400" />
                    ) : (
                      <VolumeX className="w-3.5 h-3.5 text-slate-500" />
                    )}
                    Ses Efektleri
                  </span>
                  <span className={soundOn ? 'text-emerald-400 font-bold' : 'text-slate-500'}>
                    {soundOn ? 'Açık' : 'Kapalı'}
                  </span>
                </button>

                <button
                  type="button"
                  onClick={() => {
                    setSettingsOpen(false);
                    onOpenGtoLab();
                  }}
                  className="w-full py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-emerald-300 font-semibold flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <Cpu className="w-3.5 h-3.5" />
                  GTO Lab (MCCFR Eğitimi)
                </button>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 p-3 md:p-5 flex flex-col lg:flex-row gap-4 items-stretch justify-center max-w-[1440px] w-full mx-auto">
        {/* Table Column */}
        <div className="flex-1 flex flex-col justify-between gap-3 min-w-0">
          <div className="relative flex-1 rounded-[36px] bg-gradient-to-b from-slate-900/90 to-slate-950 border border-slate-800/90 p-4 md:p-6 flex flex-col justify-between shadow-2xl min-h-[540px]">
            {/* Top Seats */}
            {isHeadsUp ? (
              <div className="flex justify-center z-10">{renderSeat(1)}</div>
            ) : (
              <div className="grid grid-cols-3 gap-2 items-start justify-items-center z-10">
                {renderSeat(2, true)}
                {renderSeat(3, true)}
                {renderSeat(4, true)}
              </div>
            )}

            {/* Middle Row */}
            <div className="my-2 flex items-center justify-between gap-3 z-10">
              {!isHeadsUp && <div className="hidden sm:flex">{renderSeat(1, true)}</div>}

              {/* Felt Oval Center */}
              <div className="flex-1 mx-auto max-w-2xl rounded-[100px] bg-[radial-gradient(ellipse_at_center,_#0f5132_0%,_#063722_72%,_#032215_100%)] border-[8px] border-amber-950/90 ring-1 ring-amber-500/25 shadow-[inset_0_0_50px_rgba(0,0,0,0.65)] py-6 px-5 flex flex-col items-center justify-center gap-3">
                {/* Pot + Call Prompt */}
                <div className="flex flex-wrap items-center justify-center gap-2">
                  <div className="px-4 py-1 rounded-full bg-slate-950/85 border border-amber-400/50 text-amber-300 text-sm font-black tabular-nums shadow">
                    POT: {gameState.pot.toLocaleString('tr-TR')}
                  </div>
                  {callToHero > 0 && (
                    <div className="px-3 py-1 rounded-full bg-sky-950/90 border border-sky-400/50 text-sky-200 text-xs font-bold tabular-nums">
                      Görmek için: {callToHero}
                    </div>
                  )}
                  {gameState.pots &&
                    gameState.pots.length > 1 &&
                    gameState.pots.map((p, i) => (
                      <span
                        key={i}
                        className="px-2.5 py-0.5 rounded-full bg-slate-900/85 border border-slate-700 text-[11px] text-slate-300"
                      >
                        {p.label}: {p.amount}
                      </span>
                    ))}
                </div>

                {/* Community Cards */}
                <div className="flex items-center justify-center gap-2.5 min-h-[84px]">
                  {[0, 1, 2, 3, 4].map((idx) => {
                    const c = gameState.board[idx];
                    return c ? (
                      <PlayingCard key={`${c}-${idx}`} card={c} fourColor={fourColor} size="md" />
                    ) : (
                      <div
                        key={idx}
                        className="w-14 h-20 rounded-lg border border-emerald-300/15 bg-emerald-950/35"
                      />
                    );
                  })}
                </div>

                {/* Crisp Live Action Callout */}
                <div className="px-4 py-1.5 rounded-full bg-slate-950/70 border border-emerald-500/25 text-xs font-semibold text-white text-center shadow-sm">
                  {eventBanner || `Aşama: ${gameState.phase.toUpperCase()}`}
                </div>
              </div>

              {!isHeadsUp && <div className="hidden sm:flex">{renderSeat(5, true)}</div>}
            </div>

            {/* Mobile fallback for side seats in 6-max */}
            {!isHeadsUp && (
              <div className="flex sm:hidden justify-between gap-2 my-1">
                {renderSeat(1, true)}
                {renderSeat(5, true)}
              </div>
            )}

            {/* Bottom Seat (Hero) */}
            <div className="flex justify-center z-10">{renderSeat(0)}</div>
          </div>

          {errorMsg && (
            <div className="px-4 py-2 rounded-xl bg-rose-950/80 border border-rose-500/50 text-rose-200 text-xs text-center">
              {errorMsg}
            </div>
          )}

          {/* Action Bar */}
          <ActionBar
            legal={isPlaying ? null : gameState.legal_actions}
            pot={gameState.pot}
            bigBlind={gameState.big_blind}
            phase={isPlaying ? 'playing' : gameState.phase}
            heroChips={heroSeat?.chips ?? 0}
            disabled={busyApi}
            isPlaying={isPlaying}
            waitingActorName={waitingSeat && !waitingSeat.is_human ? waitingSeat.name : undefined}
            suggestedBet={coachAdvice?.suggested_bet_chips || 0}
            onSkipPlayback={skipPlayback}
            onAction={handleAction}
            onNextHand={handleNextHand}
            onRebuy={handleRebuy}
          />
        </div>

        {/* Right Sidebar: Koç | Sohbet | Akış | Analiz */}
        {showCoach && (
          <CoachPanel
            gameId={gameId}
            handNumber={gameState.hand_number}
            advice={coachAdvice}
            analysis={handAnalysis}
            actionLog={actionLog}
            loadingAdvice={loadingCoach}
            phase={gameState.phase}
          />
        )}
      </main>
    </div>
  );
};
