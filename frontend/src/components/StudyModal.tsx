import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Gamepad2,
  Grid3X3,
  ListChecks,
  Play,
  RefreshCw,
  RotateCcw,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  CurriculumModule,
  SavedMistake,
  StudyChartData,
  StudyDrillQuestion,
  StudyHandState,
  StudyMistakesResponse,
  StudySpotSummary,
} from '../types/poker';
import { PlayingCard } from './PlayingCard';

interface StudyModalProps {
  open: boolean;
  fourColor: boolean;
  onClose: () => void;
}

type SeatPos = 'UTG' | 'HJ' | 'CO' | 'BTN' | 'SB' | 'BB';
type StartSpot = 'preflop' | 'flop' | 'turn' | 'river';

interface ModuleProgress {
  total: number;
  correct: number;
}

const PROGRESS_KEY = 'holdemgto_study_progress_v1';
const RANKS = ['A', 'K', 'Q', 'J', 'T', '9', '8', '7', '6', '5', '4', '3', '2'];

// 6-Max visual oval coordinates (matching GTO Wizard's clean layout)
const SEAT_LAYOUT: { pos: SeatPos; style: React.CSSProperties; hasDealer?: boolean }[] = [
  { pos: 'CO', style: { top: '-18px', left: '34%', transform: 'translateX(-50%)' } },
  { pos: 'BTN', style: { top: '-18px', left: '66%', transform: 'translateX(-50%)' }, hasDealer: true },
  { pos: 'SB', style: { top: '50%', right: '-22px', transform: 'translateY(-50%)' } },
  { pos: 'BB', style: { bottom: '-18px', left: '66%', transform: 'translateX(-50%)' } },
  { pos: 'UTG', style: { bottom: '-18px', left: '34%', transform: 'translateX(-50%)' } },
  { pos: 'HJ', style: { top: '50%', left: '-22px', transform: 'translateY(-50%)' } },
];

function cellKey(r: number, c: number): string {
  if (r === c) return RANKS[r] + RANKS[c];
  if (r < c) return RANKS[r] + RANKS[c] + 's';
  return RANKS[c] + RANKS[r] + 'o';
}

function cellBackground(p: { raise: number; call: number; fold: number }): React.CSSProperties {
  const r = p.raise;
  const c = p.call;
  // Universal GTO Wizard / Solver palette: Red = Raise, Green = Call, Steel Blue = Fold
  if (r >= 99) return { background: '#b83232' };
  if (c >= 99) return { background: '#277a4b' };
  if (r === 0 && c === 0) return { background: '#264264' };
  const cEnd = r + c;
  return {
    background: `linear-gradient(90deg, #b83232 0% ${r}%, #277a4b ${r}% ${cEnd}%, #264264 ${cEnd}% 100%)`,
  };
}

function loadProgress(): Record<string, ModuleProgress> {
  try {
    const raw = localStorage.getItem(PROGRESS_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

export const StudyModal: React.FC<StudyModalProps> = ({ open, fourColor, onClose }) => {
  const [tab, setTab] = useState<'curriculum' | 'practice' | 'charts' | 'mistakes'>('curriculum');
  const [curriculum, setCurriculum] = useState<CurriculumModule[]>([]);
  const [expandedModId, setExpandedModId] = useState<string | null>(null);
  const [spots, setSpots] = useState<StudySpotSummary[]>([]);
  const [, setProgress] = useState<Record<string, ModuleProgress>>(loadProgress);

  // Saved mistakes & persistent study memory
  const [mistakesData, setMistakesData] = useState<StudyMistakesResponse | null>(null);
  const [mistakeFilter, setMistakeFilter] = useState<'unresolved' | 'all' | 'game' | 'drill'>('unresolved');
  const [reviewQueue, setReviewQueue] = useState<SavedMistake[]>([]);
  const [reviewIdx, setReviewIdx] = useState(0);

  // Charts state
  const [selectedSpotId, setSelectedSpotId] = useState<string>('bb_vs_btn');
  const [chartData, setChartData] = useState<StudyChartData | null>(null);
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);

  // Visual Practice Setup state
  const [heroSeat, setHeroSeat] = useState<SeatPos>('BB');
  const [villainSeat, setVillainSeat] = useState<SeatPos | null>('BTN');
  const [playersMode, setPlayersMode] = useState<'2way' | '3way'>('2way');
  const [pickRole, setPickRole] = useState<'hero' | 'villain'>('hero');
  const [startSpot, setStartSpot] = useState<StartSpot>('preflop');
  const [actionType, setActionType] = useState<string>('vs_open');
  const [liveChart, setLiveChart] = useState<StudyChartData | null>(null);
  const [showLiveChartInHand, setShowLiveChartInHand] = useState<boolean>(true);

  // Active Full-Hand Study state (Preflop -> Flop -> Turn -> River -> Showdown)
  const [handState, setHandState] = useState<StudyHandState | null>(null);
  const [handBusy, setHandBusy] = useState(false);

  // Active Drill Session state
  const [activeDrillSource, setActiveDrillSource] = useState<
    | { kind: 'module'; moduleId: string; title: string }
    | { kind: 'visual'; title: string }
    | { kind: 'review'; title: string }
    | null
  >(null);
  const [question, setQuestion] = useState<StudyDrillQuestion | null>(null);
  const [loadingDrill, setLoadingDrill] = useState(false);
  const [userPick, setUserPick] = useState<'raise' | 'call' | 'fold' | null>(null);
  const [sessionStats, setSessionStats] = useState({ total: 0, correct: 0, streak: 0 });
  const [error, setError] = useState('');

  const refreshMistakes = useCallback(
    (flt: 'unresolved' | 'all' | 'game' | 'drill' = mistakeFilter) => {
      api
        .getStudyMistakes(flt)
        .then((res) => setMistakesData(res))
        .catch(() => {});
    },
    [mistakeFilter]
  );

  useEffect(() => {
    if (!open) return;
    api
      .getStudyCurriculum()
      .then((res) => setCurriculum(res.modules))
      .catch(() => setError('Müfredat yüklenemedi'));
    api
      .getStudySpots()
      .then((res) => setSpots(res.spots))
      .catch(() => {});
    refreshMistakes(mistakeFilter);
  }, [open, mistakeFilter, refreshMistakes]);

  useEffect(() => {
    if (!open || !selectedSpotId) return;
    api
      .getStudyChart(selectedSpotId)
      .then((d) => setChartData(d))
      .catch(() => {});
  }, [open, selectedSpotId]);

  // Live 13x13 chart synced to Visual Table setup OR active Study hand spot (including 3-Way!)
  useEffect(() => {
    if (!open) return;
    if (handState) {
      const sid = handState.spot_id;
      if (sid && !sid.startsWith('study_') && !sid.startsWith('mod_') && !sid.startsWith('postflop_')) {
        api
          .getStudyChart(sid)
          .then((d) => setLiveChart(d))
          .catch(() => {
            api
              .resolveStudyChart(
                handState.hero_pos,
                handState.villain_positions[0] || null,
                'vs_open',
                handState.players_mode
              )
              .then((d) => setLiveChart(d))
              .catch(() => {});
          });
      } else {
        api
          .resolveStudyChart(
            handState.hero_pos,
            handState.villain_positions[0] || null,
            handState.villain_positions.length === 0 ? 'rfi' : 'vs_open',
            handState.players_mode
          )
          .then((d) => setLiveChart(d))
          .catch(() => {});
      }
      return;
    }

    const effAction = startSpot === 'preflop' ? actionType : actionType === '3bp' ? 'vs_3bet' : 'vs_open';
    api
      .resolveStudyChart(heroSeat, effAction === 'rfi' && playersMode === '2way' ? null : villainSeat, effAction, playersMode)
      .then((d) => setLiveChart(d))
      .catch(() => {});
  }, [open, heroSeat, villainSeat, startSpot, actionType, playersMode, handState]);

  const saveModuleResult = useCallback((modId: string, isOk: boolean) => {
    setProgress((prev) => {
      const cur = prev[modId] || { total: 0, correct: 0 };
      const next = {
        ...prev,
        [modId]: { total: cur.total + 1, correct: cur.correct + (isOk ? 1 : 0) },
      };
      try {
        localStorage.setItem(PROGRESS_KEY, JSON.stringify(next));
      } catch {
        // ignore storage quota
      }
      return next;
    });
  }, []);

  const mistakeToQuestion = (m: SavedMistake): StudyDrillQuestion => ({
    mode: m.mode,
    spot_id: m.spot_id,
    module_id: m.module_id || undefined,
    title: m.title,
    hero_pos: m.hero_pos,
    villain_pos: m.villain_pos,
    action_context: m.action_context,
    can_call: m.can_call,
    facing_bet: m.facing_bet,
    hand_key: m.hand_key || undefined,
    hand_detail: m.hand_detail || undefined,
    hero_cards: m.hero_cards,
    board: m.board,
    pot: m.pot || undefined,
    to_call: m.to_call || undefined,
    probs: m.probs,
    best_action: m.best_action,
    evs: m.evs || undefined,
    review_mistake_id: m.id,
  });

  const fetchNextQuestion = useCallback(
    async (
      src:
        | { kind: 'module'; moduleId: string; title: string }
        | { kind: 'visual'; title: string }
        | { kind: 'review'; title: string }
    ) => {
      if (src.kind === 'review') {
        const nextIdx = reviewIdx + 1;
        if (nextIdx >= reviewQueue.length) {
          setActiveDrillSource(null);
          setQuestion(null);
          setUserPick(null);
          setTab('mistakes');
          refreshMistakes();
          return;
        }
        setReviewIdx(nextIdx);
        setUserPick(null);
        setQuestion(mistakeToQuestion(reviewQueue[nextIdx]));
        return;
      }

      setLoadingDrill(true);
      setUserPick(null);
      setQuestion(null);
      setError('');
      try {
        const st =
          src.kind === 'module'
            ? await api.startStudyHand({
                module_id: src.moduleId,
                players_mode: playersMode,
              })
            : await api.startStudyHand({
                hero_pos: heroSeat,
                villain_pos: actionType === 'rfi' && playersMode === '2way' ? null : villainSeat,
                starting_spot: startSpot,
                action_type: actionType,
                players_mode: playersMode,
              });
        setHandState(st);
      } catch (e) {
        setError(e instanceof Error ? e.message : 'El oluşturulamadı');
      } finally {
        setLoadingDrill(false);
      }
    },
    [heroSeat, villainSeat, startSpot, actionType, playersMode, reviewIdx, reviewQueue, refreshMistakes]
  );

  const submitFullHandAction = useCallback(
    async (action: 'fold' | 'check' | 'call' | 'bet' | 'raise' | 'all_in', amount = 0) => {
      if (!handState || handState.is_finished || handBusy) return;
      setHandBusy(true);
      setError('');
      try {
        const res = await api.submitStudyHandAction(handState.study_id, action, amount);
        setHandState(res.state);
        const isOk = res.grade.is_correct;
        setSessionStats((prev) => ({
          total: prev.total + 1,
          correct: prev.correct + (isOk ? 1 : 0),
          streak: isOk ? prev.streak + 1 : 0,
        }));
        if (activeDrillSource?.kind === 'module') {
          saveModuleResult(activeDrillSource.moduleId, isOk);
        }
        refreshMistakes();
      } catch (e) {
        setError(e instanceof Error ? e.message : 'Hamle gönderilemedi');
      } finally {
        setHandBusy(false);
      }
    },
    [handState, handBusy, activeDrillSource, saveModuleResult, refreshMistakes]
  );

  const startMistakeReview = (items: SavedMistake[]) => {
    if (items.length === 0) return;
    setHandState(null);
    setReviewQueue(items);
    setReviewIdx(0);
    setSessionStats({ total: 0, correct: 0, streak: 0 });
    setUserPick(null);
    setActiveDrillSource({
      kind: 'review',
      title: `Hata Tekrarı (${items.length} el)`,
    });
    setQuestion(mistakeToQuestion(items[0]));
    setTab('practice');
  };

  const startModuleDrill = (mod: CurriculumModule) => {
    const src = { kind: 'module' as const, moduleId: mod.id, title: `#${mod.num} ${mod.title}` };
    setActiveDrillSource(src);
    setSessionStats({ total: 0, correct: 0, streak: 0 });
    setTab('practice');
    fetchNextQuestion(src);
  };

  const startVisualDrill = () => {
    const label =
      startSpot === 'preflop'
        ? `${heroSeat}${actionType !== 'rfi' && villainSeat ? ` vs ${villainSeat}` : ''} · ${actionType.replace('_', ' ').toUpperCase()}`
        : `${heroSeat} vs ${villainSeat || 'BB'} · ${actionType.toUpperCase()} (${startSpot.toUpperCase()})`;
    const src = { kind: 'visual' as const, title: label };
    setActiveDrillSource(src);
    setSessionStats({ total: 0, correct: 0, streak: 0 });
    fetchNextQuestion(src);
  };

  const submitAnswer = useCallback(
    (choice: 'raise' | 'call' | 'fold') => {
      if (!question || userPick !== null) return;
      setUserPick(choice);
      const chosenProb = question.probs[choice];
      const isOk = choice === question.best_action || chosenProb >= 35;
      setSessionStats((prev) => ({
        total: prev.total + 1,
        correct: prev.correct + (isOk ? 1 : 0),
        streak: isOk ? prev.streak + 1 : 0,
      }));
      if (activeDrillSource?.kind === 'module') {
        saveModuleResult(activeDrillSource.moduleId, isOk);
      }
      // Persist every attempt & mistake to backend disk store
      api
        .recordStudyAttempt({
          spot_id: question.spot_id,
          title: question.title,
          mode: question.mode,
          hero_pos: question.hero_pos,
          villain_pos: question.villain_pos,
          user_action: choice,
          best_action: question.best_action,
          probs: question.probs,
          is_correct: isOk,
          hero_cards: question.hero_cards,
          board: question.board || [],
          hand_key: question.hand_key || null,
          hand_detail: question.hand_detail || null,
          pot: question.pot || null,
          to_call: question.to_call || null,
          facing_bet: question.facing_bet ?? null,
          can_call: question.can_call,
          action_context: question.action_context,
          evs: question.evs || null,
          module_id: activeDrillSource?.kind === 'module' ? activeDrillSource.moduleId : null,
          review_mistake_id: question.review_mistake_id || null,
        })
        .then(() => refreshMistakes())
        .catch(() => {});
    },
    [question, userPick, activeDrillSource, saveModuleResult, refreshMistakes]
  );

  // Keyboard shortcuts during active drill / full-hand study
  useEffect(() => {
    if (!open || tab !== 'practice' || !activeDrillSource) return;
    const onKey = (e: KeyboardEvent) => {
      const k = e.key.toLowerCase();
      if (handState && activeDrillSource.kind !== 'review') {
        if (handState.is_finished) {
          if (k === ' ' || k === 'enter') {
            e.preventDefault();
            fetchNextQuestion(activeDrillSource);
          }
          return;
        }
        const leg = handState.legal_actions;
        if (!leg || handBusy) return;
        if (k === 'f' && leg.can_fold) {
          e.preventDefault();
          submitFullHandAction('fold');
        } else if (k === 'c') {
          e.preventDefault();
          if (leg.can_check) submitFullHandAction('check');
          else if (leg.call_amount > 0) submitFullHandAction('call');
        } else if (k === 'r' && (leg.can_bet || leg.can_raise)) {
          e.preventDefault();
          submitFullHandAction(leg.can_bet ? 'bet' : 'raise', handState.suggested_bet || leg.min_raise_to);
        }
        return;
      }

      if (userPick !== null) {
        if (k === ' ' || k === 'enter') {
          e.preventDefault();
          fetchNextQuestion(activeDrillSource);
        }
        return;
      }
      if (!question) return;
      const canFold = !(question.mode !== 'preflop' && !question.facing_bet);
      if (k === 'f' && canFold) {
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
  }, [
    open,
    tab,
    activeDrillSource,
    handState,
    handBusy,
    submitFullHandAction,
    userPick,
    question,
    fetchNextQuestion,
    submitAnswer,
  ]);

  const handleSeatClick = (pos: SeatPos) => {
    if (pickRole === 'hero' || (startSpot === 'preflop' && actionType === 'rfi')) {
      setHeroSeat(pos);
      if (villainSeat === pos) {
        setVillainSeat(pos === 'BTN' ? 'BB' : 'BTN');
      }
    } else {
      if (pos !== heroSeat) setVillainSeat(pos);
    }
  };

  if (!open) return null;

  const sections = ['Preflop', 'Postflop SRP', 'Postflop 3BP'];
  const categories = Array.from(new Set(spots.map((s) => s.category_label)));
  const activeHoverKey = hoveredKey || 'AA';
  const activeHoverProbs = chartData?.chart[activeHoverKey];
  const accuracyPct =
    sessionStats.total > 0 ? Math.round((sessionStats.correct / sessionStats.total) * 100) : 0;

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

  // Compute 2nd villain preview seat when 3-Way Multiway is selected on visual table
  const secondVillainSeat: SeatPos | null = (() => {
    if (playersMode !== '3way') return null;
    const order: SeatPos[] = ['CO', 'BTN', 'SB', 'BB', 'HJ', 'UTG'];
    return order.find((p) => p !== heroSeat && p !== villainSeat) || null;
  })();

  const renderCompactMatrix = (
    chart: StudyChartData | null,
    highlightHandKey?: string | null
  ) => {
    if (!chart) {
      return (
        <div className="rounded-xl bg-[#101216] border border-zinc-800 p-4 text-center text-zinc-500">
          Tablo yükleniyor...
        </div>
      );
    }
    return (
      <div className="rounded-xl bg-[#101216] border border-zinc-800 p-3 flex flex-col gap-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="font-semibold text-xs text-zinc-100 truncate">{chart.title}</div>
            <div className="flex items-center gap-2.5 text-[10px] tabular-nums mt-0.5">
              <span className="text-rose-400 font-medium">R %{chart.summary.raise_pct}</span>
              {chart.can_call && <span className="text-emerald-400 font-medium">C %{chart.summary.call_pct}</span>}
              <span className="text-sky-300/80">F %{chart.summary.fold_pct}</span>
            </div>
          </div>
          {highlightHandKey && chart.chart[highlightHandKey] && (
            <span className="px-2 py-0.5 rounded bg-zinc-800 border border-zinc-600 text-[11px] font-bold text-white shrink-0">
              {highlightHandKey}
            </span>
          )}
        </div>

        <div className="grid grid-cols-13 gap-[2px] select-none bg-[#0c0e12] p-1.5 rounded-lg border border-zinc-800">
          {RANKS.map((_, r) =>
            RANKS.map((__, c) => {
              const key = cellKey(r, c);
              const probs = chart.chart[key] || { raise: 0, call: 0, fold: 100 };
              const isHi = highlightHandKey === key;
              return (
                <div
                  key={key}
                  title={`${key}: Raise %${probs.raise} · Call %${probs.call} · Fold %${probs.fold}`}
                  style={cellBackground(probs)}
                  className={`aspect-square rounded-[3px] flex items-center justify-center text-[8px] sm:text-[9px] font-medium border ${
                    isHi
                      ? 'border-white ring-1 ring-white text-white font-bold z-10 scale-110'
                      : probs.fold < 100
                      ? 'border-black/25 text-white'
                      : 'border-black/25 text-sky-100/75'
                  }`}
                >
                  {key}
                </div>
              );
            })
          )}
        </div>
        <div className="text-[10px] text-zinc-500 leading-relaxed">{chart.tip_tr}</div>
      </div>
    );
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-3 sm:p-4">
      <div className="bg-[#121418] border border-zinc-800 rounded-2xl w-full max-w-5xl max-h-[92vh] flex flex-col overflow-hidden shadow-2xl">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-zinc-800 flex items-center justify-between bg-[#0e1014]">
          <div className="flex items-center gap-2.5">
            <BookOpen className="w-4 h-4 text-zinc-300" />
            <h2 className="font-semibold text-sm text-zinc-100">
              Study — 6-Max 100 BB Müfredat, Görsel Masa &amp; GTO Tabloları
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

        {/* 4 Clean Tabs */}
        <div className="grid grid-cols-4 border-b border-zinc-800 bg-[#0e1014] shrink-0">
          <button
            type="button"
            onClick={() => setTab('curriculum')}
            className={`py-2.5 px-2 text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer transition ${
              tab === 'curriculum'
                ? 'text-zinc-100 border-b-2 border-zinc-200 bg-[#121418]'
                : 'text-zinc-500 hover:text-zinc-300'
            }`}
          >
            <ListChecks className="w-3.5 h-3.5" />
            <span className="truncate">Müfredat (18)</span>
          </button>
          <button
            type="button"
            onClick={() => setTab('practice')}
            className={`py-2.5 px-2 text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer transition ${
              tab === 'practice'
                ? 'text-zinc-100 border-b-2 border-zinc-200 bg-[#121418]'
                : 'text-zinc-500 hover:text-zinc-300'
            }`}
          >
            <Gamepad2 className="w-3.5 h-3.5" />
            <span className="truncate">Görsel Masa</span>
          </button>
          <button
            type="button"
            onClick={() => setTab('charts')}
            className={`py-2.5 px-2 text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer transition ${
              tab === 'charts'
                ? 'text-zinc-100 border-b-2 border-zinc-200 bg-[#121418]'
                : 'text-zinc-500 hover:text-zinc-300'
            }`}
          >
            <Grid3X3 className="w-3.5 h-3.5" />
            <span className="truncate">Tablolar ({spots.length || 39})</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setTab('mistakes');
              refreshMistakes();
            }}
            className={`py-2.5 px-2 text-xs font-semibold flex items-center justify-center gap-1.5 cursor-pointer transition ${
              tab === 'mistakes'
                ? 'text-zinc-100 border-b-2 border-zinc-200 bg-[#121418]'
                : 'text-zinc-500 hover:text-zinc-300'
            }`}
          >
            <AlertTriangle className="w-3.5 h-3.5" />
            <span className="truncate">
              Hatalarım
              {mistakesData && mistakesData.stats.unresolved_count > 0
                ? ` (${mistakesData.stats.unresolved_count})`
                : ''}
            </span>
          </button>
        </div>

        <div className="p-5 overflow-y-auto flex-1 text-xs">
          {error && (
            <div className="mb-4 px-3 py-2 rounded-lg bg-rose-950/60 border border-rose-800/60 text-rose-200">
              {error}
            </div>
          )}

          {/* ================= TAB 1: 18-MODULE CURRICULUM ================= */}
          {tab === 'curriculum' && (
            <div className="flex flex-col gap-5 max-w-3xl mx-auto">
              {/* Prominent 2-Way / 3-Way Selector right at top of Curriculum */}
              <div className="rounded-xl bg-[#181b20] border border-zinc-800 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs text-zinc-300 font-medium">Antrenman Masa Tipi:</span>
                <div className="inline-flex bg-[#0e1014] border border-zinc-800 rounded-lg p-1 gap-1">
                  <button
                    type="button"
                    onClick={() => setPlayersMode('2way')}
                    className={`px-3 py-1 rounded-md text-xs font-semibold transition cursor-pointer ${
                      playersMode === '2way' ? 'bg-zinc-200 text-zinc-950' : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    1v1 (2-Way)
                  </button>
                  <button
                    type="button"
                    onClick={() => setPlayersMode('3way')}
                    className={`px-3 py-1 rounded-md text-xs font-semibold transition cursor-pointer ${
                      playersMode === '3way' ? 'bg-zinc-200 text-zinc-950' : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    Çoklu Pot (3-Way)
                  </button>
                </div>
              </div>

              {sections.map((sec) => {
                const mods = curriculum.filter((m) => m.section === sec);
                if (mods.length === 0) return null;
                return (
                  <div key={sec} className="flex flex-col gap-2">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500 px-1">
                      {sec}
                    </div>
                    <div className="flex flex-col gap-2">
                      {mods.map((m) => {
                        const isExpanded = expandedModId === m.id;
                        const subSpots = m.spot_ids
                          .map((sid) => spots.find((s) => s.id === sid))
                          .filter((x): x is StudySpotSummary => Boolean(x));
                        return (
                          <div
                            key={m.id}
                            className="rounded-xl bg-[#181b20] border border-zinc-800/90 overflow-hidden transition"
                          >
                            <div className="px-4 py-3 flex items-center justify-between gap-3 hover:bg-[#1d2027] transition">
                              <button
                                type="button"
                                onClick={() =>
                                  subSpots.length > 0
                                    ? setExpandedModId(isExpanded ? null : m.id)
                                    : startModuleDrill(m)
                                }
                                className="flex-1 text-left min-w-0 cursor-pointer"
                              >
                                <div className="flex items-center gap-2">
                                  <span className="text-[11px] font-mono text-zinc-500">#{m.num}</span>
                                  <span className="font-semibold text-sm text-zinc-100 truncate">
                                    {m.title}
                                  </span>
                                </div>
                                <p className="text-[11px] text-zinc-400 mt-0.5 truncate">{m.subtitle}</p>
                              </button>

                              <div className="flex items-center gap-2 shrink-0">
                                {m.kind === 'preflop' && m.spot_ids.length > 0 && (
                                  <button
                                    type="button"
                                    title="13×13 GTO Tablosunu Gör"
                                    onClick={() => {
                                      setSelectedSpotId(m.spot_ids[0]);
                                      setTab('charts');
                                    }}
                                    className="p-2 rounded-lg bg-[#101216] hover:bg-zinc-800 border border-zinc-800 text-zinc-300 hover:text-white cursor-pointer transition"
                                  >
                                    <Grid3X3 className="w-4 h-4" />
                                  </button>
                                )}
                                <button
                                  type="button"
                                  onClick={() => startModuleDrill(m)}
                                  className="px-3 py-1.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-xs flex items-center gap-1.5 cursor-pointer transition"
                                >
                                  <Gamepad2 className="w-3.5 h-3.5" />
                                  Çalış
                                </button>
                                {subSpots.length > 0 && (
                                  <button
                                    type="button"
                                    onClick={() => setExpandedModId(isExpanded ? null : m.id)}
                                    className="p-1.5 rounded-lg text-zinc-400 hover:text-white hover:bg-zinc-800 cursor-pointer"
                                    title="Alt spotları aç"
                                  >
                                    {isExpanded ? (
                                      <ChevronUp className="w-4 h-4" />
                                    ) : (
                                      <ChevronDown className="w-4 h-4" />
                                    )}
                                  </button>
                                )}
                              </div>
                            </div>

                            {isExpanded && subSpots.length > 0 && (
                              <div className="px-4 py-2.5 bg-[#121418] border-t border-zinc-800/80 flex flex-wrap gap-2">
                                {subSpots.map((sp) => (
                                  <div
                                    key={sp.id}
                                    className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#181b20] border border-zinc-800 text-[11px]"
                                  >
                                    <span className="text-zinc-200 font-medium">{sp.title}</span>
                                    <button
                                      type="button"
                                      onClick={() => {
                                        setSelectedSpotId(sp.id);
                                        setTab('charts');
                                      }}
                                      className="px-1.5 py-0.5 rounded bg-[#101216] hover:bg-zinc-700 text-zinc-300 text-[10px] cursor-pointer"
                                    >
                                      Tablo
                                    </button>
                                    <button
                                      type="button"
                                      onClick={() => {
                                        setHeroSeat(sp.hero_pos as SeatPos);
                                        if (sp.villain_pos && ['UTG', 'HJ', 'CO', 'BTN', 'SB', 'BB'].includes(sp.villain_pos)) {
                                          setVillainSeat(sp.villain_pos as SeatPos);
                                        }
                                        setStartSpot('preflop');
                                        const act =
                                          sp.category === 'rfi'
                                            ? 'rfi'
                                            : sp.category.includes('3bet')
                                            ? 'vs_3bet'
                                            : sp.category === 'facing_4bet'
                                            ? 'vs_4bet'
                                            : 'vs_open';
                                        setActionType(act);
                                        const src = {
                                          kind: 'visual' as const,
                                          title: `${sp.title} (${playersMode === '3way' ? '3-Way' : '2-Way'})`,
                                        };
                                        setActiveDrillSource(src);
                                        setSessionStats({ total: 0, correct: 0, streak: 0 });
                                        setTab('practice');
                                        setLoadingDrill(true);
                                        setHandState(null);
                                        api
                                          .startStudyHand({
                                            hero_pos: sp.hero_pos,
                                            villain_pos: sp.villain_pos,
                                            starting_spot: 'preflop',
                                            action_type: act,
                                            players_mode: playersMode,
                                          })
                                          .then((st) => setHandState(st))
                                          .catch((e) => setError(e instanceof Error ? e.message : 'El kurulamadı'))
                                          .finally(() => setLoadingDrill(false));
                                      }}
                                      className="px-1.5 py-0.5 rounded bg-zinc-200 hover:bg-white text-zinc-950 font-semibold text-[10px] cursor-pointer"
                                    >
                                      Çalış
                                    </button>
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* ================= TAB 2: VISUAL 6-MAX TABLE PICKER + LIVE 13x13 CHART ================= */}
          {tab === 'practice' && !activeDrillSource && (
            <div className="grid grid-cols-1 lg:grid-cols-[1fr_340px] gap-6 items-start">
              <div className="flex flex-col items-center gap-5 py-1">
                {/* Top prominent Role + 2-Way / 3-Way selector */}
                <div className="flex flex-wrap items-center justify-center gap-2 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setPickRole('hero')}
                    className={`px-2.5 py-1 rounded-md border font-medium cursor-pointer transition ${
                      pickRole === 'hero'
                        ? 'bg-emerald-950/60 border-emerald-500/60 text-emerald-300'
                        : 'bg-[#181b20] border-zinc-800 text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    HERO ({heroSeat})
                  </button>
                  {!(startSpot === 'preflop' && actionType === 'rfi' && playersMode === '2way') && (
                    <button
                      type="button"
                      onClick={() => setPickRole('villain')}
                      className={`px-2.5 py-1 rounded-md border font-medium cursor-pointer transition ${
                        pickRole === 'villain'
                          ? 'bg-amber-950/60 border-amber-500/60 text-amber-300'
                          : 'bg-[#181b20] border-zinc-800 text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      RAKİP ({villainSeat || 'Seç'})
                    </button>
                  )}
                  <span className="text-zinc-700">|</span>
                  <div className="inline-flex bg-[#0e1014] border border-zinc-800 rounded-md p-0.5 gap-0.5">
                    <button
                      type="button"
                      onClick={() => setPlayersMode('2way')}
                      className={`px-2.5 py-1 rounded text-[11px] font-semibold transition cursor-pointer ${
                        playersMode === '2way' ? 'bg-zinc-200 text-zinc-950' : 'text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      1v1 (2-Way)
                    </button>
                    <button
                      type="button"
                      onClick={() => setPlayersMode('3way')}
                      className={`px-2.5 py-1 rounded text-[11px] font-semibold transition cursor-pointer ${
                        playersMode === '3way' ? 'bg-zinc-200 text-zinc-950' : 'text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      Çoklu Pot (3-Way)
                    </button>
                  </div>
                </div>

                {/* Visual 6-Max Oval Table (GTO Wizard style) */}
                <div className="relative w-full max-w-[440px] h-[210px] my-4 rounded-[105px] border-2 border-zinc-700/80 bg-[#15181e] flex items-center justify-center">
                  {/* Center 5 placeholder cards */}
                  <div className="flex items-center gap-1.5">
                    {[0, 1, 2, 3, 4].map((i) => (
                      <div
                        key={i}
                        className="w-9 h-13 rounded-md bg-[#1e222b] border border-zinc-700/80 flex items-center justify-center text-zinc-600 font-bold text-xs select-none"
                      >
                        {startSpot === 'flop' && i < 3
                          ? 'F'
                          : startSpot === 'turn' && i < 4
                          ? i < 3
                            ? 'F'
                            : 'T'
                          : startSpot === 'river'
                          ? i < 3
                            ? 'F'
                            : i === 3
                            ? 'T'
                            : 'R'
                          : '·'}
                      </div>
                    ))}
                  </div>

                  {/* 6 Interactive Seats */}
                  {SEAT_LAYOUT.map(({ pos, style, hasDealer }) => {
                    const isHero = heroSeat === pos;
                    const showVillains = !(startSpot === 'preflop' && actionType === 'rfi' && playersMode === '2way');
                    const isVillain1 = showVillains && villainSeat === pos;
                    const isVillain2 = showVillains && secondVillainSeat === pos;
                    const isVillain = isVillain1 || isVillain2;
                    return (
                      <button
                        key={pos}
                        type="button"
                        onClick={() => handleSeatClick(pos)}
                        style={style}
                        className={`absolute w-14 h-14 rounded-full flex items-center justify-center text-xs font-bold transition cursor-pointer border-2 ${
                          isHero
                            ? 'bg-[#172822] border-emerald-400 text-white shadow-lg'
                            : isVillain
                            ? 'bg-[#282017] border-amber-400 text-amber-200'
                            : 'bg-[#181b20] border-zinc-700 text-zinc-300 hover:border-zinc-500 hover:text-white'
                        }`}
                      >
                        {isHero && (
                          <span className="absolute -top-2.5 px-1.5 py-0.5 rounded bg-emerald-500 text-zinc-950 text-[9px] font-black tracking-wide">
                            HERO
                          </span>
                        )}
                        {isVillain1 && !isHero && (
                          <span className="absolute -top-2.5 px-1.5 py-0.5 rounded bg-amber-400 text-zinc-950 text-[9px] font-black tracking-wide">
                            {playersMode === '3way' ? 'RAKİP 1' : 'RAKİP'}
                          </span>
                        )}
                        {isVillain2 && !isHero && (
                          <span className="absolute -top-2.5 px-1.5 py-0.5 rounded bg-amber-400/90 text-zinc-950 text-[9px] font-black tracking-wide">
                            RAKİP 2
                          </span>
                        )}
                        {hasDealer && (
                          <span className="absolute -left-2 bottom-0 w-4 h-4 rounded-full bg-zinc-200 text-zinc-950 text-[9px] font-black flex items-center justify-center">
                            D
                          </span>
                        )}
                        {pos}
                      </button>
                    );
                  })}
                </div>

                {/* Starting Spot Selector */}
                <div className="flex flex-col items-center gap-1.5 w-full">
                  <div className="text-[11px] font-medium text-zinc-400">Başlangıç Noktası</div>
                  <div className="inline-flex bg-[#0e1014] border border-zinc-800 rounded-lg p-1 gap-1">
                    {(
                      [
                        { k: 'preflop', l: 'Preflop' },
                        { k: 'flop', l: 'Flop' },
                        { k: 'turn', l: 'Turn' },
                        { k: 'river', l: 'River' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.k}
                        type="button"
                        onClick={() => {
                          setStartSpot(opt.k);
                          if (opt.k === 'preflop' && (actionType === 'srp' || actionType === '3bp')) {
                            setActionType('vs_open');
                          } else if (opt.k !== 'preflop' && !['srp', '3bp'].includes(actionType)) {
                            setActionType('srp');
                          }
                        }}
                        className={`px-3.5 py-1.5 rounded-md text-xs font-semibold transition cursor-pointer ${
                          startSpot === opt.k
                            ? 'bg-zinc-200 text-zinc-950'
                            : 'text-zinc-400 hover:text-zinc-200'
                        }`}
                      >
                        {opt.l}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Action / Pot Type Selector */}
                <div className="flex flex-col items-center gap-1.5 w-full">
                  <div className="text-[11px] font-medium text-zinc-400">
                    {startSpot === 'preflop' ? 'Preflop Aksiyonu' : 'Pot Tipi'}
                  </div>
                  {startSpot === 'preflop' ? (
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 w-full max-w-md">
                      {(
                        [
                          { k: 'rfi', l: 'RFI (Açılış)' },
                          { k: 'vs_open', l: 'vs Open' },
                          { k: 'vs_3bet', l: 'vs 3-Bet' },
                          { k: 'vs_4bet', l: 'vs 4-Bet' },
                        ] as const
                      ).map((opt) => (
                        <button
                          key={opt.k}
                          type="button"
                          onClick={() => setActionType(opt.k)}
                          className={`py-2 px-3 rounded-lg border text-xs font-semibold transition cursor-pointer ${
                            actionType === opt.k
                              ? 'bg-[#22262f] border-zinc-300 text-white'
                              : 'bg-[#181b20] border-zinc-800 text-zinc-400 hover:text-zinc-200'
                          }`}
                        >
                          {opt.l}
                        </button>
                      ))}
                    </div>
                  ) : (
                    <div className="grid grid-cols-2 gap-2 w-full max-w-sm">
                      {(
                        [
                          { k: 'srp', l: 'SRP (Single Raised Pot)' },
                          { k: '3bp', l: '3BP (3-Bet Pot)' },
                        ] as const
                      ).map((opt) => (
                        <button
                          key={opt.k}
                          type="button"
                          onClick={() => setActionType(opt.k)}
                          className={`py-2 px-3 rounded-lg border text-xs font-semibold transition cursor-pointer ${
                            actionType === opt.k
                              ? 'bg-[#22262f] border-zinc-300 text-white'
                              : 'bg-[#181b20] border-zinc-800 text-zinc-400 hover:text-zinc-200'
                          }`}
                        >
                          {opt.l}
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <button
                  type="button"
                  onClick={startVisualDrill}
                  className="px-7 py-2.5 rounded-xl bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-sm flex items-center gap-2 cursor-pointer transition"
                >
                  <Play className="w-4 h-4 fill-current" />
                  Tam El Antrenmanını Başlat
                </button>
              </div>

              {/* Right Column: LIVE 13x13 GTO Chart morphing as you click seats & scenarios! */}
              <div className="flex flex-col gap-2">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500 px-1">
                  Seçili Konumun Canlı GTO Tablosu
                </div>
                {renderCompactMatrix(liveChart)}
              </div>
            </div>
          )}

          {/* ================= TAB 2B: FULL-HAND LIVE STUDY TABLE + SIDE 13x13 CHART ================= */}
          {tab === 'practice' && activeDrillSource && activeDrillSource.kind !== 'review' && (
            <div className="flex flex-col gap-4">
              {/* Top Bar */}
              <div className="rounded-xl bg-[#181b20] border border-zinc-800 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <button
                    type="button"
                    onClick={() => {
                      setActiveDrillSource(null);
                      setHandState(null);
                    }}
                    className="p-1.5 rounded-md bg-[#101216] hover:bg-zinc-800 border border-zinc-800 text-zinc-300 cursor-pointer"
                    title="Masa Seçimine Dön"
                  >
                    <ArrowLeft className="w-3.5 h-3.5" />
                  </button>
                  <span className="font-semibold text-zinc-100 text-xs">{activeDrillSource.title}</span>
                  {handState && (
                    <span className="px-2 py-0.5 rounded bg-zinc-800 text-[10px] font-medium text-zinc-300 uppercase">
                      {handState.phase} · {handState.players_mode === '3way' ? '3-Way' : '2-Way'}
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-3 text-xs tabular-nums">
                  <button
                    type="button"
                    onClick={() => setShowLiveChartInHand((v) => !v)}
                    className={`px-2.5 py-1 rounded-md border text-[11px] font-medium cursor-pointer transition ${
                      showLiveChartInHand
                        ? 'bg-zinc-200 border-zinc-200 text-zinc-950'
                        : 'bg-[#101216] border-zinc-700 text-zinc-300 hover:text-white'
                    }`}
                  >
                    {showLiveChartInHand ? 'Tabloyu Gizle' : 'Konum Tablosu'}
                  </button>
                  <span className="text-zinc-400">
                    Doğruluk: <strong className="text-zinc-100">%{accuracyPct}</strong> ({sessionStats.correct}/
                    {sessionStats.total})
                  </span>
                  <span className="text-zinc-400">
                    Seri: <strong className="text-emerald-400">{sessionStats.streak}</strong>
                  </span>
                </div>
              </div>

              <div
                className={`grid grid-cols-1 gap-4 items-start ${
                  showLiveChartInHand ? 'lg:grid-cols-[1fr_320px]' : ''
                }`}
              >
              {/* Live 6-Max Full-Hand Oval Table */}
              <div className="rounded-2xl bg-[#101216] border border-zinc-800 p-5 flex flex-col items-center gap-5">
                {loadingDrill || !handState ? (
                  <div className="py-14 text-zinc-500">El hazırlanıyor...</div>
                ) : (
                  <>
                    <div className="relative w-full max-w-[480px] h-[205px] my-4 rounded-[105px] border-2 border-zinc-800 bg-[radial-gradient(ellipse_at_center,_#163829_0%,_#0f261c_80%)] flex flex-col items-center justify-center gap-2 px-4">
                      <span className="px-3 py-0.5 rounded-full bg-[#0c0e12]/85 border border-zinc-700 text-[11px] font-semibold text-zinc-100 tabular-nums">
                        Pot: {handState.pot}
                        {handState.legal_actions && handState.legal_actions.call_amount > 0
                          ? ` · Görmek için: ${handState.legal_actions.call_amount}`
                          : ''}
                      </span>

                      {handState.board.length > 0 ? (
                        <div className="flex items-center justify-center gap-1.5">
                          {handState.board.map((c, i) => (
                            <PlayingCard key={`${c}-${i}`} card={c} fourColor={fourColor} size="sm" />
                          ))}
                        </div>
                      ) : (
                        <div className="text-[11px] text-zinc-300/75">Preflop · Tam El Antrenmanı</div>
                      )}

                      {SEAT_LAYOUT.map(({ pos, style, hasDealer }) => {
                        const seatObj = handState.seats.find((s) => s.position === pos);
                        const isH = seatObj?.is_human;
                        const isFolded = seatObj?.folded;
                        const isActiveVillain = Boolean(seatObj && !seatObj.is_human && !seatObj.folded);
                        return (
                          <div
                            key={pos}
                            style={style}
                            className={`absolute w-12 h-12 rounded-full flex flex-col items-center justify-center text-[10px] font-bold border-2 select-none transition ${
                              isH
                                ? 'bg-[#172822] border-emerald-400 text-white'
                                : isActiveVillain
                                ? 'bg-[#282017] border-amber-400 text-amber-200'
                                : 'bg-[#14161a]/80 border-zinc-800 text-zinc-600 opacity-45'
                            }`}
                          >
                            {isH && (
                              <span className="absolute -top-2 px-1 rounded bg-emerald-500 text-zinc-950 text-[8px] font-black">
                                SEN
                              </span>
                            )}
                            {seatObj?.last_action && !isFolded && !isH && (
                              <span className="absolute -top-2.5 px-1.5 rounded bg-amber-400 text-zinc-950 text-[8px] font-black uppercase whitespace-nowrap">
                                {seatObj.last_action}
                                {seatObj.last_action_amount > 0 ? ` ${seatObj.last_action_amount}` : ''}
                              </span>
                            )}
                            {hasDealer && (
                              <span className="absolute -left-1.5 bottom-0 w-3.5 h-3.5 rounded-full bg-zinc-200 text-zinc-950 text-[8px] font-black flex items-center justify-center">
                                D
                              </span>
                            )}
                            <span>{pos}</span>
                            {seatObj && !isFolded && (
                              <span className="text-[8px] font-normal text-zinc-300/80 tabular-nums">
                                {seatObj.chips}
                              </span>
                            )}
                          </div>
                        );
                      })}
                    </div>

                    {/* Showdown Revealed Villains */}
                    {handState.is_finished && (
                      <div className="flex flex-wrap items-center justify-center gap-3">
                        {handState.seats
                          .filter((s) => !s.is_human && s.hole_cards && s.hole_cards.length === 2)
                          .map((s) => (
                            <div
                              key={s.seat_idx}
                              className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#181b20] border border-zinc-800"
                            >
                              <span className="text-[11px] font-semibold text-amber-300">{s.position}:</span>
                              <div className="flex gap-1">
                                {s.hole_cards.map((c, i) => (
                                  <PlayingCard key={`${c}-${i}`} card={c} fourColor={fourColor} size="xs" />
                                ))}
                              </div>
                            </div>
                          ))}
                      </div>
                    )}

                    {/* Hero Hole Cards */}
                    <div className="flex items-center justify-center gap-2.5">
                      {handState.hero_cards.map((c, i) => (
                        <PlayingCard key={`${c}-${i}`} card={c} fourColor={fourColor} size="lg" />
                      ))}
                    </div>

                    {/* Street-by-Street Live GTO Grading Strip */}
                    {handState.street_grades.length > 0 && (
                      <div className="w-full max-w-lg flex flex-col gap-1.5">
                        {handState.street_grades.map((g, i) => (
                          <div
                            key={i}
                            className={`rounded-lg px-3 py-2 border flex flex-wrap items-center justify-between gap-2 text-[11px] ${
                              g.is_correct
                                ? 'bg-emerald-950/35 border-emerald-800/50 text-emerald-200'
                                : 'bg-rose-950/35 border-rose-800/50 text-rose-200'
                            }`}
                          >
                            <div className="flex items-center gap-2 font-semibold">
                              {g.is_correct ? (
                                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                              ) : (
                                <XCircle className="w-3.5 h-3.5 text-rose-400 shrink-0" />
                              )}
                              <span className="uppercase">{g.street}</span>
                              <span>· Sen: {g.user_action.toUpperCase()} (%{g.chosen_prob})</span>
                            </div>
                            <span className="text-zinc-300 tabular-nums">
                              GTO: <strong>{g.best_action.toUpperCase()}</strong> (%{g.best_prob})
                              {g.exploitability_badge ? ` · ${g.exploitability_badge}` : ''}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Action Controls OR Next Hand */}
                    {!handState.is_finished && handState.legal_actions ? (
                      <div className="grid grid-cols-3 gap-2.5 w-full max-w-md">
                        <button
                          type="button"
                          disabled={handBusy || !handState.legal_actions.can_fold}
                          onClick={() => submitFullHandAction('fold')}
                          className="py-2.5 px-4 rounded-lg bg-[#1c1f26] hover:bg-rose-950/70 hover:border-rose-800/70 border border-zinc-800 text-zinc-200 font-semibold text-sm cursor-pointer disabled:opacity-35 transition"
                        >
                          Fold <span className="text-xs text-zinc-500 font-normal">(F)</span>
                        </button>

                        {handState.legal_actions.can_check ? (
                          <button
                            type="button"
                            disabled={handBusy}
                            onClick={() => submitFullHandAction('check')}
                            className="py-2.5 px-4 rounded-lg bg-[#1e3a5f] hover:bg-[#254978] border border-blue-800/60 text-zinc-100 font-semibold text-sm cursor-pointer disabled:opacity-40 transition"
                          >
                            Check <span className="text-xs text-blue-200/70 font-normal">(C)</span>
                          </button>
                        ) : (
                          <button
                            type="button"
                            disabled={handBusy || handState.legal_actions.call_amount <= 0}
                            onClick={() => submitFullHandAction('call')}
                            className="py-2.5 px-4 rounded-lg bg-[#1e3a5f] hover:bg-[#254978] border border-blue-800/60 text-zinc-100 font-semibold text-sm cursor-pointer disabled:opacity-40 transition"
                          >
                            Call {handState.legal_actions.call_amount}{' '}
                            <span className="text-xs text-blue-200/70 font-normal">(C)</span>
                          </button>
                        )}

                        {handState.legal_actions.can_bet || handState.legal_actions.can_raise ? (
                          <button
                            type="button"
                            disabled={handBusy}
                            onClick={() => {
                              const leg = handState.legal_actions!;
                              const tgt = Math.max(
                                leg.min_raise_to,
                                Math.min(leg.max_raise_to, handState.suggested_bet || leg.min_raise_to)
                              );
                              submitFullHandAction(leg.can_bet ? 'bet' : 'raise', tgt);
                            }}
                            className="py-2.5 px-4 rounded-lg bg-[#195338] hover:bg-[#1f6645] border border-emerald-700/60 text-white font-semibold text-sm cursor-pointer disabled:opacity-40 transition"
                          >
                            {handState.legal_actions.can_bet ? 'Bet' : 'Raise'}{' '}
                            {Math.max(
                              handState.legal_actions.min_raise_to,
                              Math.min(
                                handState.legal_actions.max_raise_to,
                                handState.suggested_bet || handState.legal_actions.min_raise_to
                              )
                            )}{' '}
                            <span className="text-xs text-emerald-200/75 font-normal">(R)</span>
                          </button>
                        ) : (
                          <div className="py-2.5 px-4 rounded-lg bg-[#14161a] border border-zinc-800 text-zinc-500 text-xs flex items-center justify-center">
                            Raise Kapalı
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="w-full max-w-md flex flex-col items-center gap-2.5">
                        {handState.winners && handState.winners.length > 0 && (
                          <div className="text-xs font-semibold text-amber-300">
                            {handState.winners
                              .map((w) => `${w.name} +${w.amount} çip (${w.hand_name})`)
                              .join(' · ')}
                          </div>
                        )}
                        <button
                          type="button"
                          onClick={() => fetchNextQuestion(activeDrillSource)}
                          className="w-full py-2.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-xs flex items-center justify-center gap-1.5 cursor-pointer transition"
                        >
                          <RefreshCw className="w-3.5 h-3.5" />
                          Sonraki Tam El (Space)
                        </button>
                      </div>
                    )}
                  </>
                )}
              </div>

              {/* Side Compact 13x13 GTO Matrix during active hand */}
              {showLiveChartInHand && (
                <div className="flex flex-col gap-2">
                  {renderCompactMatrix(
                    liveChart,
                    handState && handState.street_grades.length > 0
                      ? handState.street_grades[0].hand_label
                      : null
                  )}
                </div>
              )}
              </div>
            </div>
          )}

          {/* ================= TAB 2C: SINGLE-SPOT MISTAKE REVIEW DRILL ================= */}
          {tab === 'practice' && activeDrillSource && activeDrillSource.kind === 'review' && (
            <div className="flex flex-col gap-4 max-w-2xl mx-auto">
              {/* Top Bar */}
              <div className="rounded-xl bg-[#181b20] border border-zinc-800 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <button
                    type="button"
                    onClick={() => {
                      setActiveDrillSource(null);
                      setQuestion(null);
                      setUserPick(null);
                    }}
                    className="p-1.5 rounded-md bg-[#101216] hover:bg-zinc-800 border border-zinc-800 text-zinc-300 cursor-pointer"
                    title="Masa Seçimine Dön"
                  >
                    <ArrowLeft className="w-3.5 h-3.5" />
                  </button>
                  <span className="font-semibold text-zinc-100 text-xs">{activeDrillSource.title}</span>
                </div>
                <div className="flex items-center gap-3 text-xs tabular-nums">
                  <span className="text-zinc-400">
                    Doğruluk: <strong className="text-zinc-100">%{accuracyPct}</strong> ({sessionStats.correct}/
                    {sessionStats.total})
                  </span>
                  <span className="text-zinc-400">
                    Seri: <strong className="text-emerald-400">{sessionStats.streak}</strong>
                  </span>
                </div>
              </div>

              {/* Visual Drill Table */}
              <div className="rounded-2xl bg-[#101216] border border-zinc-800 p-5 flex flex-col items-center gap-5">
                {loadingDrill || !question ? (
                  <div className="py-14 text-zinc-500">Senaryo çözülüyor...</div>
                ) : (
                  <>
                    {/* Mini Visual 6-Max Table showing Hero, Villain, Pot & Board */}
                    <div className="relative w-full max-w-[440px] h-[185px] my-3 rounded-[96px] border-2 border-zinc-800 bg-[radial-gradient(ellipse_at_center,_#163829_0%,_#0f261c_80%)] flex flex-col items-center justify-center gap-2 px-4">
                      {question.pot ? (
                        <span className="px-2.5 py-0.5 rounded-full bg-[#0c0e12]/85 border border-zinc-700 text-[11px] font-semibold text-zinc-100 tabular-nums">
                          Pot: {question.pot}
                          {question.to_call ? ` · Bet: ${question.to_call}` : ''}
                        </span>
                      ) : (
                        <span className="px-2.5 py-0.5 rounded-full bg-[#0c0e12]/80 border border-zinc-700 text-[10px] font-medium text-zinc-300">
                          Preflop · 100 BB
                        </span>
                      )}

                      {question.board && question.board.length > 0 ? (
                        <div className="flex items-center justify-center gap-1.5">
                          {question.board.map((c, i) => (
                            <PlayingCard key={`${c}-${i}`} card={c} fourColor={fourColor} size="sm" />
                          ))}
                        </div>
                      ) : (
                        <div className="text-[11px] text-zinc-300/80 text-center max-w-[260px]">
                          {question.action_context}
                        </div>
                      )}

                      {SEAT_LAYOUT.map(({ pos, style, hasDealer }) => {
                        const isH = question.hero_pos === pos;
                        const isV = question.villain_pos === pos;
                        return (
                          <div
                            key={pos}
                            style={style}
                            className={`absolute w-11 h-11 rounded-full flex items-center justify-center text-[10px] font-bold border-2 select-none ${
                              isH
                                ? 'bg-[#172822] border-emerald-400 text-white'
                                : isV
                                ? 'bg-[#282017] border-amber-400 text-amber-200'
                                : 'bg-[#14161a]/90 border-zinc-800 text-zinc-600'
                            }`}
                          >
                            {isH && (
                              <span className="absolute -top-2 px-1 rounded bg-emerald-500 text-zinc-950 text-[8px] font-black">
                                SEN
                              </span>
                            )}
                            {isV && !isH && (
                              <span className="absolute -top-2 px-1 rounded bg-amber-400 text-zinc-950 text-[8px] font-black">
                                VS
                              </span>
                            )}
                            {hasDealer && (
                              <span className="absolute -left-1.5 bottom-0 w-3.5 h-3.5 rounded-full bg-zinc-200 text-zinc-950 text-[8px] font-black flex items-center justify-center">
                                D
                              </span>
                            )}
                            {pos}
                          </div>
                        );
                      })}
                    </div>

                    {question.board && question.board.length > 0 && (
                      <div className="text-xs text-zinc-400 text-center">{question.action_context}</div>
                    )}

                    {/* Hero Hole Cards */}
                    <div className="flex flex-col items-center gap-1.5">
                      <div className="flex items-center justify-center gap-2.5">
                        {question.hero_cards.map((c, i) => (
                          <PlayingCard key={`${c}-${i}`} card={c} fourColor={fourColor} size="lg" />
                        ))}
                      </div>
                      <span className="text-xs font-semibold text-zinc-200">
                        {question.hand_key || question.hand_detail}
                      </span>
                    </div>

                    {/* Action Buttons or Grading */}
                    {userPick === null ? (
                      <div
                        className={`grid gap-2.5 w-full max-w-md ${
                          question.can_call && !(question.mode !== 'preflop' && !question.facing_bet)
                            ? 'grid-cols-3'
                            : 'grid-cols-2'
                        }`}
                      >
                        {!(question.mode !== 'preflop' && !question.facing_bet) && (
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
                            {question.mode !== 'preflop' && !question.facing_bet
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
                          {question.mode !== 'preflop' && !question.facing_bet
                            ? 'Bet'
                            : question.villain_pos
                            ? 'Raise / 3-Bet'
                            : 'Raise (Aç)'}{' '}
                          <span className="text-xs text-emerald-200/75 font-normal">(R)</span>
                        </button>
                      </div>
                    ) : (
                      <div className="w-full max-w-md flex flex-col gap-3">
                        {pickVerdict && (
                          <div
                            className={`rounded-xl px-4 py-2.5 border flex items-center gap-2 font-semibold text-xs ${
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
                            <div className="text-[10px] text-zinc-500">Raise / Bet</div>
                            <div className="text-sm font-bold text-zinc-100">%{question.probs.raise}</div>
                            {question.evs && (
                              <div className="text-[10px] text-zinc-400">EV {question.evs.raise}</div>
                            )}
                          </div>
                          <div className="rounded-lg bg-[#14161a] border border-zinc-800 p-2">
                            <div className="text-[10px] text-zinc-500">
                              {question.mode !== 'preflop' && !question.facing_bet ? 'Check' : 'Call'}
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

                        {question.exploitability_pct !== undefined && question.exploitability_pct !== null && (
                          <div className="text-center text-[11px] text-zinc-500 font-mono">
                            C++20 DCFR · Exploitability %{question.exploitability_pct} pot ·{' '}
                            {question.active_combos} kombo · {question.elapsed_ms}ms
                          </div>
                        )}

                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => fetchNextQuestion(activeDrillSource)}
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

          {/* ================= TAB 3: 13x13 GTO CHARTS ================= */}
          {tab === 'charts' && (
            <div className="grid grid-cols-1 lg:grid-cols-[240px_1fr] gap-5 items-start">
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

              {chartData && (
                <div className="flex flex-col gap-3.5">
                  <div className="rounded-xl bg-[#101216] border border-zinc-800 p-3.5 flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <div className="font-semibold text-sm text-zinc-100">{chartData.title}</div>
                      <div className="text-[11px] text-zinc-400 mt-0.5">{chartData.action_context}</div>
                    </div>
                    <div className="flex items-center gap-3 text-[11px] tabular-nums">
                      <span className="flex items-center gap-1.5 text-zinc-200">
                        <span className="w-2.5 h-2.5 rounded-sm bg-[#b83232]" />
                        Raise %{chartData.summary.raise_pct}
                      </span>
                      {chartData.can_call && (
                        <span className="flex items-center gap-1.5 text-zinc-200">
                          <span className="w-2.5 h-2.5 rounded-sm bg-[#277a4b]" />
                          Call %{chartData.summary.call_pct}
                        </span>
                      )}
                      <span className="flex items-center gap-1.5 text-zinc-300">
                        <span className="w-2.5 h-2.5 rounded-sm bg-[#264264]" />
                        Fold %{chartData.summary.fold_pct}
                      </span>
                    </div>
                  </div>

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
                                ? 'border-black/25 text-white'
                                : 'border-black/25 text-sky-100/80'
                            }`}
                          >
                            {key}
                          </button>
                        );
                      })
                    )}
                  </div>

                  <div className="rounded-xl bg-[#101216] border border-zinc-800 p-3.5 flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-3">
                      <span className="px-2.5 py-1 rounded-md bg-zinc-800 text-zinc-100 font-bold text-sm">
                        {activeHoverKey}
                      </span>
                      {activeHoverProbs && (
                        <div className="flex items-center gap-3 text-xs tabular-nums">
                          <span className="text-rose-400 font-semibold">Raise %{activeHoverProbs.raise}</span>
                          {chartData.can_call && (
                            <span className="text-emerald-400 font-semibold">Call %{activeHoverProbs.call}</span>
                          )}
                          <span className="text-sky-300">Fold %{activeHoverProbs.fold}</span>
                        </div>
                      )}
                    </div>
                  </div>

                  <p className="text-[11px] text-zinc-400 leading-relaxed px-1">{chartData.tip_tr}</p>
                </div>
              )}
            </div>
          )}

          {/* ================= TAB 4: PERSISTENT MISTAKES & LEAK REVIEW ================= */}
          {tab === 'mistakes' && (
            <div className="flex flex-col gap-4 max-w-3xl mx-auto">
              {/* Summary Strip */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3">
                  <div className="text-[10px] uppercase text-zinc-500">Toplam Çalışma</div>
                  <div className="text-lg font-bold text-zinc-100 tabular-nums mt-0.5">
                    {mistakesData?.stats.total_attempts ?? 0} el
                  </div>
                </div>
                <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3">
                  <div className="text-[10px] uppercase text-zinc-500">Genel Doğruluk</div>
                  <div className="text-lg font-bold text-zinc-100 tabular-nums mt-0.5">
                    %{mistakesData?.stats.accuracy_pct ?? 0}
                  </div>
                </div>
                <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3">
                  <div className="text-[10px] uppercase text-zinc-500">Açık Hata</div>
                  <div className="text-lg font-bold text-amber-300 tabular-nums mt-0.5">
                    {mistakesData?.stats.unresolved_count ?? 0}
                  </div>
                </div>
                <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3">
                  <div className="text-[10px] uppercase text-zinc-500">Düzeltilen</div>
                  <div className="text-lg font-bold text-emerald-400 tabular-nums mt-0.5">
                    {mistakesData?.stats.resolved_count ?? 0}
                  </div>
                </div>
              </div>

              {/* Action Bar: Review All Mistakes + Filters */}
              <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3.5 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-1.5 flex-wrap">
                  {(
                    [
                      { k: 'unresolved', l: 'Açık Hatalar' },
                      { k: 'game', l: 'Masa Elleri' },
                      { k: 'drill', l: 'Study Drill' },
                      { k: 'all', l: 'Tümü' },
                    ] as const
                  ).map((f) => (
                    <button
                      key={f.k}
                      type="button"
                      onClick={() => {
                        setMistakeFilter(f.k);
                        refreshMistakes(f.k);
                      }}
                      className={`px-2.5 py-1 rounded-md text-[11px] font-medium border cursor-pointer transition ${
                        mistakeFilter === f.k
                          ? 'bg-zinc-200 border-zinc-200 text-zinc-950'
                          : 'bg-[#101216] border-zinc-800 text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      {f.l}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-2">
                  {mistakesData && mistakesData.stats.resolved_count > 0 && (
                    <button
                      type="button"
                      onClick={() => {
                        api.clearResolvedMistakes().then(() => refreshMistakes());
                      }}
                      className="px-2.5 py-1.5 rounded-lg bg-[#101216] hover:bg-zinc-800 border border-zinc-800 text-[11px] text-zinc-400 hover:text-zinc-200 cursor-pointer"
                    >
                      Düzeltilenleri Temizle
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={!mistakesData || mistakesData.mistakes.filter((m) => !m.resolved).length === 0}
                    onClick={() => {
                      if (!mistakesData) return;
                      const openList = mistakesData.mistakes.filter((m) => !m.resolved);
                      startMistakeReview(openList.length > 0 ? openList : mistakesData.mistakes);
                    }}
                    className="px-3.5 py-1.5 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-xs flex items-center gap-1.5 cursor-pointer disabled:opacity-40 transition"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Hatalarımı Tekrar Çalış
                  </button>
                </div>
              </div>

              {/* Top Leaks */}
              {mistakesData && mistakesData.top_leaks.length > 0 && (
                <div className="rounded-xl bg-[#181b20] border border-zinc-800 p-3.5 flex flex-col gap-2">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                    En Çok Hata Yapılan Konumlar
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {mistakesData.top_leaks.map((lk) => (
                      <div
                        key={lk.key}
                        className="px-2.5 py-1.5 rounded-lg bg-[#101216] border border-zinc-800 flex items-center gap-2 text-[11px]"
                      >
                        <span className="text-zinc-200 font-medium">{lk.label}</span>
                        <span className="px-1.5 py-0.5 rounded bg-rose-950/60 border border-rose-800/50 text-rose-300 font-semibold tabular-nums">
                          {lk.mistakes} hata
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Saved Mistakes List */}
              {!mistakesData || mistakesData.mistakes.length === 0 ? (
                <div className="rounded-xl bg-[#101216] border border-zinc-800 py-12 px-4 text-center text-zinc-500 leading-relaxed">
                  Henüz kaydedilmiş hata yok. Masada oynadığın ellerdeki belirgin GTO hataları ve Study
                  drill&apos;lerinde yaptığın yanlışlar burada kalıcı olarak birikir.
                </div>
              ) : (
                <div className="flex flex-col gap-2">
                  {mistakesData.mistakes.map((m) => (
                    <div
                      key={m.id}
                      className={`rounded-xl border px-3.5 py-3 flex flex-wrap items-center justify-between gap-3 ${
                        m.resolved
                          ? 'bg-[#14171c] border-zinc-800/60 opacity-70'
                          : 'bg-[#181b20] border-zinc-800'
                      }`}
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <div className="flex items-center gap-1 shrink-0">
                          {m.hero_cards.map((c, i) => (
                            <PlayingCard key={`${c}-${i}`} card={c} fourColor={fourColor} size="xs" />
                          ))}
                        </div>
                        <div className="min-w-0">
                          <div className="flex items-center gap-2 flex-wrap">
                            <span
                              className={`text-[9px] font-semibold uppercase px-1.5 py-0.5 rounded border ${
                                m.source === 'game'
                                  ? 'bg-blue-950/60 border-blue-800/60 text-blue-200'
                                  : 'bg-zinc-800 border-zinc-700 text-zinc-300'
                              }`}
                            >
                              {m.source === 'game' ? 'Masa' : 'Drill'}
                            </span>
                            <span className="font-semibold text-zinc-100 truncate">{m.title}</span>
                            {m.resolved && (
                              <span className="text-[10px] text-emerald-400 font-semibold">✓ Düzeltildi</span>
                            )}
                          </div>
                          <div className="text-[11px] text-zinc-400 mt-1 flex items-center gap-2 flex-wrap">
                            <span>
                              Sen: <strong className="text-rose-300 uppercase">{m.user_action}</strong>
                            </span>
                            <span>→</span>
                            <span>
                              GTO:{' '}
                              <strong className="text-emerald-400 uppercase">
                                {m.best_action} (%{m.probs[m.best_action]})
                              </strong>
                            </span>
                            {m.board && m.board.length > 0 && (
                              <span className="font-mono text-[10px] text-zinc-500">
                                [{m.board.join(' ')}]
                              </span>
                            )}
                          </div>
                        </div>
                      </div>

                      <div className="flex items-center gap-1.5 shrink-0">
                        <button
                          type="button"
                          onClick={() => startMistakeReview([m])}
                          className="px-2.5 py-1.5 rounded-lg bg-[#101216] hover:bg-zinc-800 border border-zinc-700 text-zinc-200 font-medium text-[11px] cursor-pointer transition"
                        >
                          Tekrar Dene
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            api.deleteStudyMistake(m.id).then(() => refreshMistakes());
                          }}
                          title="Kaydı sil"
                          className="p-1.5 rounded-lg text-zinc-500 hover:text-rose-300 hover:bg-zinc-800 cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
