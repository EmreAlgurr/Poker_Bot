"""FastAPI backend serving the Texas Hold'em engine, Hybrid+MCCFR bots, Coach, and History."""

from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# Ensure backend directory is importable regardless of cwd
_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from bot_ai.benchmark import (
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_SNAPSHOT_V1_PATH,
    BenchmarkStore,
    run_full_benchmark,
)
from bot_ai.coach import analyze_completed_hand, get_live_coach_advice
from bot_ai.cpp_bridge import cpp_mccfr_train, cpp_status, is_cpp_available
from bot_ai.gto_charts import (
    CURRICULUM_BY_ID,
    generate_postflop_drill,
    generate_preflop_drill,
    generate_river_drill,
    get_study_chart,
    list_curriculum,
    list_study_spots,
    resolve_visual_preflop_spot,
)
from bot_ai.hybrid_bot import decide_action
from bot_ai.mccfr import BlueprintLookup, MCCFRTrainer
from bot_ai.ollama_coach import (
    build_poker_coach_context,
    chat_with_ollama,
    check_ollama_status,
    stream_chat_with_ollama,
)
from bot_ai.opponent_model import OpponentModel
from bot_ai.profiles import BOT_PROFILES, SIX_MAX_PRESETS
from bot_ai.study_session import (
    StudyHandSession,
    apply_study_hand_action,
    create_study_hand_session,
    serialize_study_hand_state,
)
from poker_engine.cards import cards_to_strs
from poker_engine.game import PokerTable
from storage.hand_history import HandHistoryStore
from storage.study_store import StudyMistakeStore

DATA_DIR = os.path.join(_BACKEND_DIR, "data")
BLUEPRINT_PATH = os.path.join(DATA_DIR, "mccfr_blueprint.json")
CHECKPOINT_PATH = os.path.join(DATA_DIR, "mccfr_checkpoint.pkl")
CPP_CHECKPOINT_PATH = os.path.join(DATA_DIR, "cpp_mccfr_v3.bin")
HISTORY_PATH = os.path.join(DATA_DIR, "hand_history.json")
STUDY_STORE_PATH = os.path.join(DATA_DIR, "study_mistakes.json")


class _TrainStatus:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.done = 0
        self.target = 0
        self.infosets = 0
        self.last_message = "Hazır"


class _BenchmarkStatus:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.last_message = "Henüz benchmark çalıştırılmadı"


class GameSession:
    """Active poker table session with bot opponent models and hand logs."""

    def __init__(self, game_id: str, table: PokerTable):
        self.game_id = game_id
        self.table = table
        self.hero_seat = 0
        self.opponent_models: Dict[int, OpponentModel] = {
            s.seat_idx: OpponentModel(seat_idx=s.seat_idx, name=s.name)
            for s in table.seats
        }
        self.hero_decisions: List[Dict[str, Any]] = []
        self.bot_thoughts: List[Dict[str, Any]] = []
        self.last_hand_analysis: Optional[Dict[str, Any]] = None
        self.hand_finalized = False

    def reset_hand_logs(self) -> None:
        self.hero_decisions = []
        self.bot_thoughts = []
        self.last_hand_analysis = None
        self.hand_finalized = False

    def _update_opponent_stats_from_hand(self) -> None:
        t = self.table
        saw_flop = len(t.board) >= 3
        showdown = t.phase == "showdown" and not t.won_without_showdown
        winner_seats = {w["seat"] for w in t.last_winners}

        # Track per-seat flags for this hand
        vpip_seats = set()
        pfr_seats = set()
        preflop_raises = 0

        for ev in t.hand_events:
            if ev.kind != "action" or ev.seat is None:
                continue
            seat_idx = ev.seat
            model = self.opponent_models[seat_idx]
            act = ev.action or ""

            if ev.street == "preflop":
                if preflop_raises == 1:
                    model.three_bet_opp += 1
                    if act in ("raise", "all_in"):
                        model.three_bet_cnt += 1
                if act in ("call", "bet", "raise", "all_in"):
                    vpip_seats.add(seat_idx)
                if act in ("bet", "raise", "all_in"):
                    pfr_seats.add(seat_idx)
                    preflop_raises += 1

            # Postflop/overall betting stats
            if act in ("bet", "raise", "all_in"):
                model.bets_raises += 1
            elif act == "call":
                model.calls += 1

            # Facing bet check: approximate from description or fold/call/raise when bet > 0
            if act == "fold":
                model.faced_bet_cnt += 1
                model.fold_to_bet_cnt += 1
            elif act == "call":
                model.faced_bet_cnt += 1

        for s in t.seats:
            if not s.in_hand:
                continue
            m = self.opponent_models[s.seat_idx]
            m.hands += 1
            if s.seat_idx in vpip_seats:
                m.vpip_cnt += 1
            if s.seat_idx in pfr_seats:
                m.pfr_cnt += 1
            if saw_flop and not (s.folded and len(t.board) == 0):
                # Approximation: non-folded preflop saw flop
                m.saw_flop_cnt += 1
            if showdown and not s.folded:
                m.wtsd_cnt += 1
                if s.seat_idx in winner_seats:
                    m.wsd_cnt += 1

    def finalize_hand_if_needed(self, history_store: HandHistoryStore) -> Optional[Dict[str, Any]]:
        if self.table.phase != "showdown" or self.hand_finalized:
            return self.last_hand_analysis

        self.hand_finalized = True
        self._update_opponent_stats_from_hand()
        analysis = analyze_completed_hand(
            table=self.table,
            hero_decisions=self.hero_decisions,
            bot_thoughts=self.bot_thoughts,
            hero_seat=self.hero_seat,
        )
        self.last_hand_analysis = analysis

        # Persist full hand history for step-by-step replay
        players_summary = []
        for s in self.table.seats:
            if not s.in_hand:
                continue
            players_summary.append(
                {
                    "seat_idx": s.seat_idx,
                    "name": s.name,
                    "is_human": s.is_human,
                    "profile": s.profile,
                    "position": self.table.hand_positions.get(s.seat_idx, ""),
                    "hole_cards": cards_to_strs(s.hole_cards),
                    "starting_stack": s.starting_stack_hand,
                    "ending_stack": s.chips,
                    "net_delta": s.chips - s.starting_stack_hand,
                }
            )

        record = {
            "hand_id": f"{self.game_id}-h{self.table.hand_number}-{uuid.uuid4().hex[:6]}",
            "game_id": self.game_id,
            "hand_number": self.table.hand_number,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": self.table.mode,
            "blinds": f"{self.table.small_blind}/{self.table.big_blind}",
            "dealer_idx": self.table.dealer_idx,
            "board": cards_to_strs(self.table.board),
            "total_pot": self.table.pot,
            "pots": self.table.last_pots,
            "winners": self.table.last_winners,
            "won_without_showdown": self.table.won_without_showdown,
            "players": players_summary,
            "events": [ev.to_dict() for ev in self.table.hand_events],
            "coach_analysis": analysis,
        }
        history_store.save_hand(record)
        return analysis

    def hud_stats(self) -> Dict[int, Dict[str, Any]]:
        return {idx: m.to_hud_dict() for idx, m in self.opponent_models.items()}


# Global runtime containers
blueprint = BlueprintLookup(BLUEPRINT_PATH if os.path.exists(BLUEPRINT_PATH) else None)
history_store = HandHistoryStore(HISTORY_PATH, max_hands=200)
study_store = StudyMistakeStore(STUDY_STORE_PATH)
benchmark_store = BenchmarkStore(DEFAULT_BENCHMARK_PATH, max_runs=50)
games: Dict[str, GameSession] = {}
study_sessions: Dict[str, StudyHandSession] = {}
train_status = _TrainStatus()
bench_status = _BenchmarkStatus()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.path.exists(BLUEPRINT_PATH) and not blueprint.loaded:
        blueprint.load(BLUEPRINT_PATH)
    yield


app = FastAPI(title="NeonHoldem AI Poker API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------- Request Schemas ----------------
class SeatConfigIn(BaseModel):
    name: str
    profile: str = "gto_pro"


class NewGameRequest(BaseModel):
    mode: str = Field(default="heads_up", pattern="^(heads_up|six_max)$")
    small_blind: int = Field(default=5, ge=1, le=500)
    big_blind: int = Field(default=10, ge=2, le=1000)
    starting_stack: int = Field(default=1000, ge=50, le=100000)
    hero_name: str = "Sen"
    hu_profile: str = "gto_pro"
    six_max_preset: str = "mixed"
    custom_bots: Optional[List[SeatConfigIn]] = None


class PlayerActionRequest(BaseModel):
    action: str = Field(pattern="^(fold|check|call|bet|raise|all_in)$")
    amount: int = 0


class RebuyRequest(BaseModel):
    amount: Optional[int] = None


class TrainRequest(BaseModel):
    iterations: int = Field(default=1000000, ge=1000, le=20000000)


class BenchmarkRequest(BaseModel):
    pairs_per_opponent: int = Field(default=500, ge=50, le=2500)


class ChatMessageIn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=4000)


class CoachChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: List[ChatMessageIn] = Field(default_factory=list)
    model: Optional[str] = None


# ---------------- Helper: Advance Bot Turns ----------------
def _advance_bots(session: GameSession) -> List[Dict[str, Any]]:
    """Run consecutive bot decisions until hero's turn or hand end."""
    emitted: List[Dict[str, Any]] = []
    table = session.table

    safety = 0
    while (
        table.phase not in ("idle", "showdown")
        and table.current_actor is not None
        and not table.seats[table.current_actor].is_human
    ):
        safety += 1
        if safety > 200:
            raise RuntimeError("Bot turn loop exceeded safety limit")

        actor_idx = table.current_actor
        seat = table.seats[actor_idx]
        decision = decide_action(
            table=table,
            seat_idx=actor_idx,
            profile_key=seat.profile,
            opponent_models=session.opponent_models,
            blueprint=blueprint,
        )
        thought_record = {
            "seat_idx": actor_idx,
            "player_name": seat.name,
            "profile": seat.profile,
            "hole_cards": cards_to_strs(seat.hole_cards),
            **decision.thought,
        }
        session.bot_thoughts.append(thought_record)

        new_evs = table.apply_action(
            seat_idx=actor_idx,
            action=decision.action,
            amount=decision.amount,
            thought=decision.thought,
        )
        emitted.extend(ev.to_dict() for ev in new_evs)

    return emitted


def _get_session(game_id: str) -> GameSession:
    session = games.get(game_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Oyun bulunamadı")
    return session


# ---------------- API Endpoints ----------------
@app.get("/api/health")
def health() -> Dict[str, Any]:
    latest_bench = benchmark_store.latest()
    return {
        "status": "ok",
        "blueprint": {
            "loaded": blueprint.loaded,
            "version": blueprint.version,
            "algorithm": blueprint.algorithm,
            "total_iterations": blueprint.total_iterations,
            "infosets": blueprint.infosets,
            "avg_regret": blueprint.avg_regret,
            "strategy_delta": blueprint.strategy_delta,
            "has_checkpoint": os.path.exists(CPP_CHECKPOINT_PATH) or os.path.exists(CHECKPOINT_PATH),
        },
        "cpp_engine": cpp_status(),
        "latest_elo": latest_bench["elo"] if latest_bench else None,
        "latest_tier": latest_bench["tier_tr"] if latest_bench else None,
    }


@app.get("/api/profiles")
def get_profiles() -> Dict[str, Any]:
    return {
        "profiles": [p.to_dict() for p in BOT_PROFILES.values()],
        "six_max_presets": list(SIX_MAX_PRESETS.values()),
    }


@app.post("/api/game/new")
def create_game(req: NewGameRequest) -> Dict[str, Any]:
    if req.mode == "heads_up":
        prof = BOT_PROFILES.get(req.hu_profile, BOT_PROFILES["gto_pro"])
        players_cfg = [
            {"name": req.hero_name, "is_human": True, "profile": "human", "chips": req.starting_stack},
            {"name": prof.name_tr, "is_human": False, "profile": prof.key, "chips": req.starting_stack},
        ]
    else:
        players_cfg = [
            {"name": req.hero_name, "is_human": True, "profile": "human", "chips": req.starting_stack},
        ]
        if req.custom_bots and len(req.custom_bots) == 5:
            bot_defs = [{"name": b.name, "profile": b.profile} for b in req.custom_bots]
        else:
            preset = SIX_MAX_PRESETS.get(req.six_max_preset, SIX_MAX_PRESETS["mixed"])
            bot_defs = preset["seats"]
        for b in bot_defs:
            players_cfg.append(
                {
                    "name": b["name"],
                    "is_human": False,
                    "profile": b["profile"],
                    "chips": req.starting_stack,
                }
            )

    table = PokerTable(
        mode=req.mode,
        small_blind=req.small_blind,
        big_blind=req.big_blind,
        starting_stack=req.starting_stack,
        players_config=players_cfg,
    )
    game_id = uuid.uuid4().hex[:10]
    session = GameSession(game_id=game_id, table=table)
    games[game_id] = session

    start_evs = [ev.to_dict() for ev in table.start_new_hand()]
    bot_evs = _advance_bots(session)
    all_evs = start_evs + bot_evs
    analysis = session.finalize_hand_if_needed(history_store)

    return {
        "game_id": game_id,
        "state": table.get_public_state(viewer_seat=session.hero_seat),
        "hud_stats": session.hud_stats(),
        "events": all_evs,
        "hand_analysis": analysis,
    }


@app.get("/api/game/{game_id}")
def get_game(game_id: str) -> Dict[str, Any]:
    session = _get_session(game_id)
    return {
        "game_id": game_id,
        "state": session.table.get_public_state(viewer_seat=session.hero_seat),
        "hud_stats": session.hud_stats(),
        "hand_analysis": session.last_hand_analysis,
    }


@app.post("/api/game/{game_id}/action")
def submit_action(game_id: str, req: PlayerActionRequest) -> Dict[str, Any]:
    session = _get_session(game_id)
    table = session.table

    if table.phase in ("idle", "showdown"):
        raise HTTPException(status_code=400, detail="Bu el tamamlandı, yeni el dağıtın")
    if table.current_actor != session.hero_seat:
        raise HTTPException(status_code=400, detail="Sıra sizde değil")

    # Capture quick coach snapshot before applying hero's action
    coach_snap = get_live_coach_advice(table, session.hero_seat, session.opponent_models, blueprint)
    if coach_snap.get("available"):
        session.hero_decisions.append(
            {
                "street": table.phase,
                "action": req.action,
                "amount": req.amount,
                "equity_pct": coach_snap["equity_pct"],
                "pot_odds_pct": coach_snap["pot_odds_pct"],
                "draws": coach_snap["draws"],
            }
        )
        # Auto-capture clear GTO mistakes from live play into persistent study_store
        gto_probs = coach_snap.get("gto_probs") or {}
        best_act = coach_snap.get("recommended_action")
        act_key = "fold" if req.action == "fold" else ("call" if req.action in ("check", "call") else "raise")
        if best_act and best_act in gto_probs and act_key in gto_probs:
            chosen_p = float(gto_probs.get(act_key, 0.0))
            best_p = float(gto_probs.get(best_act, 0.0))
            if act_key != best_act and chosen_p < 25.0 and best_p >= 55.0:
                hero_pos = table.hand_positions.get(session.hero_seat, "BTN")
                opp_seats = [
                    s for s in table.seats
                    if s.seat_idx != session.hero_seat and s.in_hand and not s.folded
                ]
                villain_pos = table.hand_positions.get(opp_seats[0].seat_idx) if opp_seats else None
                to_call_val = int(coach_snap.get("call_chips", 0))
                ctx_txt = (
                    f"Canlı Masa El #{table.hand_number} · {hero_pos} · Pot {table.pot} çip"
                    + (f" · Görmek için {to_call_val} çip" if to_call_val > 0 else " · Check/Bet sırası")
                )
                study_store.record_game_mistake(
                    hand_number=table.hand_number,
                    street=table.phase,
                    hero_pos=hero_pos,
                    villain_pos=villain_pos,
                    hero_cards=cards_to_strs(table.seats[session.hero_seat].hole_cards),
                    board=cards_to_strs(table.board),
                    hand_label=str(coach_snap.get("hand_label", "")),
                    pot=int(table.pot),
                    to_call=to_call_val,
                    can_call=True,
                    user_action=act_key,
                    best_action=str(best_act),
                    probs={k: float(v) for k, v in gto_probs.items()},
                    action_context=ctx_txt,
                )

    try:
        hero_evs = [
            ev.to_dict()
            for ev in table.apply_action(session.hero_seat, req.action, req.amount)
        ]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    bot_evs = _advance_bots(session)
    all_evs = hero_evs + bot_evs
    analysis = session.finalize_hand_if_needed(history_store)

    return {
        "game_id": game_id,
        "state": table.get_public_state(viewer_seat=session.hero_seat),
        "hud_stats": session.hud_stats(),
        "events": all_evs,
        "hand_analysis": analysis,
    }


@app.post("/api/game/{game_id}/next-hand")
def next_hand(game_id: str) -> Dict[str, Any]:
    session = _get_session(game_id)
    table = session.table

    if table.phase not in ("idle", "showdown"):
        raise HTTPException(status_code=400, detail="Mevcut el henüz bitmedi")

    table.auto_rebuy_bots()
    if table.seats[session.hero_seat].chips <= 0:
        raise HTTPException(status_code=400, detail="Çipiniz kalmadı, lütfen rebuy yapın")

    session.reset_hand_logs()
    start_evs = [ev.to_dict() for ev in table.start_new_hand()]
    bot_evs = _advance_bots(session)
    all_evs = start_evs + bot_evs
    analysis = session.finalize_hand_if_needed(history_store)

    return {
        "game_id": game_id,
        "state": table.get_public_state(viewer_seat=session.hero_seat),
        "hud_stats": session.hud_stats(),
        "events": all_evs,
        "hand_analysis": analysis,
    }


@app.post("/api/game/{game_id}/rebuy")
def rebuy(game_id: str, req: RebuyRequest) -> Dict[str, Any]:
    session = _get_session(game_id)
    try:
        added = session.table.rebuy_player(session.hero_seat, req.amount)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "game_id": game_id,
        "added": added,
        "state": session.table.get_public_state(viewer_seat=session.hero_seat),
    }


@app.get("/api/game/{game_id}/coach")
def get_coach(game_id: str) -> Dict[str, Any]:
    session = _get_session(game_id)
    return get_live_coach_advice(
        table=session.table,
        hero_seat=session.hero_seat,
        opponent_models=session.opponent_models,
        blueprint=blueprint,
    )


@app.get("/api/history")
def list_history(limit: int = 100) -> Dict[str, Any]:
    return {"hands": history_store.list_hands(limit=limit)}


@app.get("/api/history/{hand_id}")
def get_history_detail(hand_id: str) -> Dict[str, Any]:
    hand = history_store.get_hand(hand_id)
    if hand is None:
        raise HTTPException(status_code=404, detail="El kaydı bulunamadı")
    return hand


@app.post("/api/mccfr/train")
def start_mccfr_training(req: TrainRequest) -> Dict[str, Any]:
    with train_status.lock:
        if train_status.running:
            raise HTTPException(status_code=409, detail="MCCFR eğitimi zaten devam ediyor")
        train_status.running = True
        train_status.done = 0
        train_status.target = req.iterations
        train_status.last_message = "Çok-çekirdekli eğitim başlatılıyor..."

    use_cpp = is_cpp_available()
    workers = min(14 if use_cpp else 8, os.cpu_count() or 4)

    def _run() -> None:
        try:
            def _cb(done: int, total: int, infosets: int) -> None:
                with train_status.lock:
                    train_status.done = done
                    train_status.target = total
                    train_status.infosets = infosets
                    engine_tag = "C++20 OpenMP" if use_cpp else "Python"
                    train_status.last_message = f"{done:,}/{total:,} el tamamlandı ({workers} çekirdek · {engine_tag})"

            if use_cpp:
                stats = cpp_mccfr_train(
                    checkpoint_path=CPP_CHECKPOINT_PATH,
                    blueprint_json_path=BLUEPRINT_PATH,
                    iterations=req.iterations,
                    num_threads=workers,
                    seed=int(time.time()),
                    reset_from_scratch=False,
                    progress_callback=_cb,
                )
            else:
                trainer = MCCFRTrainer(seed=int(time.time()))
                trainer.load_checkpoint(CHECKPOINT_PATH, blueprint_fallback_path=BLUEPRINT_PATH)
                stats = trainer.train_parallel(
                    iterations=req.iterations,
                    workers=workers,
                    sync_rounds=max(4, req.iterations // 25000),
                    progress_callback=_cb,
                )
                trainer.save_checkpoint(CHECKPOINT_PATH)
                trainer.save_blueprint(BLUEPRINT_PATH)

            blueprint.load(BLUEPRINT_PATH)
            with train_status.lock:
                train_status.done = req.iterations
                train_status.infosets = stats["infosets"]
                train_status.last_message = (
                    f"Tamamlandı! Toplam {stats['total_iterations']:,} el ({stats['elapsed_seconds']}s, Regret: {stats['avg_regret']})"
                )
        except Exception as exc:
            with train_status.lock:
                train_status.last_message = f"Hata: {exc}"
        finally:
            with train_status.lock:
                train_status.running = False

    threading.Thread(target=_run, daemon=True).start()
    return {"started": True, "target": req.iterations, "workers": workers}


@app.get("/api/mccfr/status")
def get_mccfr_status() -> Dict[str, Any]:
    with train_status.lock:
        return {
            "running": train_status.running,
            "done": train_status.done,
            "target": train_status.target,
            "infosets": train_status.infosets or blueprint.infosets,
            "total_iterations": blueprint.total_iterations,
            "avg_regret": blueprint.avg_regret,
            "strategy_delta": blueprint.strategy_delta,
            "has_checkpoint": os.path.exists(CPP_CHECKPOINT_PATH) or os.path.exists(CHECKPOINT_PATH),
            "training_history": blueprint.training_history,
            "cpu_workers": min(14 if is_cpp_available() else 8, os.cpu_count() or 4),
            "cpp_available": is_cpp_available(),
            "algorithm": blueprint.algorithm,
            "loaded": blueprint.loaded,
            "message": train_status.last_message,
        }


@app.post("/api/benchmark/run")
def start_benchmark(req: BenchmarkRequest) -> Dict[str, Any]:
    with bench_status.lock:
        if bench_status.running:
            raise HTTPException(status_code=409, detail="Benchmark zaten çalışıyor")
        bench_status.running = True
        bench_status.last_message = (
            f"Duplicate Arena çalışıyor ({req.pairs_per_opponent * 2 * 5:,} el)..."
        )

    def _run() -> None:
        try:
            res = run_full_benchmark(
                blueprint_path=BLUEPRINT_PATH,
                snapshot_v1_path=DEFAULT_SNAPSHOT_V1_PATH,
                pairs_per_opponent=req.pairs_per_opponent,
                base_seed=424242,
                store=benchmark_store,
            )
            with bench_status.lock:
                bench_status.last_message = (
                    f"Tamamlandı! Poker Elo: {res['elo']} ({res['tier_tr']}) · {res['overall_bb_per_100']:+.2f} BB/100 ({res['elapsed_seconds']}s)"
                )
        except Exception as exc:
            with bench_status.lock:
                bench_status.last_message = f"Hata: {exc}"
        finally:
            with bench_status.lock:
                bench_status.running = False

    threading.Thread(target=_run, daemon=True).start()
    return {"started": True, "pairs_per_opponent": req.pairs_per_opponent}


@app.get("/api/benchmark/status")
def get_benchmark_status() -> Dict[str, Any]:
    latest = benchmark_store.latest()
    history = benchmark_store.list_runs(limit=25)
    with bench_status.lock:
        msg = bench_status.last_message
        if not bench_status.running and latest and msg == "Henüz benchmark çalıştırılmadı":
            msg = f"Son ölçüm: Elo {latest['elo']} ({latest['tier_tr']}) · {latest['total_hands']:,} duplicate el"
        return {
            "running": bench_status.running,
            "message": msg,
            "latest": latest,
            "history": history,
        }


@app.get("/api/ollama/status")
def ollama_status() -> Dict[str, Any]:
    return check_ollama_status()


def _prepare_coach_chat(game_id: str, req: CoachChatRequest) -> tuple[GameSession, str, str, List[Dict[str, str]]]:
    session = _get_session(game_id)
    table = session.table

    model = req.model
    if not model:
        st = check_ollama_status()
        if not st["online"]:
            raise HTTPException(status_code=503, detail=st["error"] or "Ollama sunucusu açık değil")
        if not st["models"]:
            raise HTTPException(
                status_code=503,
                detail="Ollama'da kurulu model yok. Terminalde 'ollama pull qwen2.5:7b' çalıştırın.",
            )
        model = st["recommended_model"]

    coach_advice = None
    if table.phase not in ("idle", "showdown") and table.current_actor == session.hero_seat:
        coach_advice = get_live_coach_advice(table, session.hero_seat, session.opponent_models, blueprint)

    system_prompt = build_poker_coach_context(
        table=table,
        hero_seat=session.hero_seat,
        coach_advice=coach_advice,
        hand_analysis=session.last_hand_analysis,
        opponent_models=session.opponent_models,
    )
    history_msgs = [{"role": m.role, "content": m.content} for m in req.history[-8:]]
    history_msgs.append({"role": "user", "content": req.message})
    return session, model, system_prompt, history_msgs


@app.post("/api/game/{game_id}/chat")
def chat_with_local_coach(game_id: str, req: CoachChatRequest) -> Dict[str, Any]:
    session, model, system_prompt, history_msgs = _prepare_coach_chat(game_id, req)
    try:
        reply = chat_with_ollama(messages=history_msgs, system_prompt=system_prompt, model=model)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "reply": reply,
        "model": model,
        "hand_number": session.table.hand_number,
        "phase": session.table.phase,
    }


@app.post("/api/game/{game_id}/chat/stream")
def stream_coach_chat(game_id: str, req: CoachChatRequest) -> StreamingResponse:
    _session, model, system_prompt, history_msgs = _prepare_coach_chat(game_id, req)
    return StreamingResponse(
        stream_chat_with_ollama(messages=history_msgs, system_prompt=system_prompt, model=model),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------- Study & Drill Endpoints ----------------
@app.get("/api/study/spots")
def study_list_spots() -> Dict[str, Any]:
    return {"spots": list_study_spots()}


@app.get("/api/study/chart/{spot_id}")
def study_get_chart(spot_id: str) -> Dict[str, Any]:
    chart = get_study_chart(spot_id)
    if chart is None:
        raise HTTPException(status_code=404, detail="GTO tablosu bulunamadı")
    return chart


@app.get("/api/study/resolve-chart")
def study_resolve_chart(
    hero_pos: str = "BB",
    villain_pos: Optional[str] = "BTN",
    action_type: str = "vs_open",
    players_mode: str = "2way",
) -> Dict[str, Any]:
    spot_id = resolve_visual_preflop_spot(hero_pos, villain_pos, action_type, players_mode=players_mode)
    chart = get_study_chart(spot_id)
    if chart is None:
        raise HTTPException(status_code=404, detail="GTO tablosu bulunamadı")
    return chart


@app.get("/api/study/drill/preflop/{spot_id}")
def study_drill_preflop(spot_id: str) -> Dict[str, Any]:
    drill = generate_preflop_drill(spot_id)
    if drill is None:
        raise HTTPException(status_code=404, detail="Drill spotu bulunamadı")
    return drill


class VisualDrillRequest(BaseModel):
    hero_pos: str = "BB"
    villain_pos: Optional[str] = "BTN"
    starting_spot: str = "preflop"  # preflop | flop | turn | river
    action_type: str = "vs_open"    # rfi | vs_open | vs_3bet | vs_4bet | srp | 3bp


@app.get("/api/study/curriculum")
def study_list_curriculum() -> Dict[str, Any]:
    return {"modules": list_curriculum()}


@app.get("/api/study/drill/module/{module_id}")
def study_drill_module(module_id: str) -> Dict[str, Any]:
    mod = CURRICULUM_BY_ID.get(module_id)
    if mod is None:
        raise HTTPException(status_code=404, detail="Çalışma modülü bulunamadı")
    if mod["kind"] == "preflop":
        import random
        chosen_spot = random.choice(mod["spot_ids"])
        drill = generate_preflop_drill(chosen_spot)
        if drill is None:
            raise HTTPException(status_code=404, detail="Spot bulunamadı")
        drill["module_id"] = module_id
        drill["module_title"] = mod["title"]
        return drill
    return generate_postflop_drill(blueprint=blueprint, module_id=module_id)


@app.post("/api/study/drill/visual")
def study_drill_visual(req: VisualDrillRequest) -> Dict[str, Any]:
    if req.starting_spot == "preflop":
        spot_id = resolve_visual_preflop_spot(req.hero_pos, req.villain_pos, req.action_type)
        drill = generate_preflop_drill(spot_id)
        if drill is None:
            raise HTTPException(status_code=404, detail="Spot bulunamadı")
        return drill
    pot_type = "3bp" if req.action_type == "3bp" else "srp"
    street = req.starting_spot if req.starting_spot in ("flop", "turn", "river") else "flop"
    v_pos = req.villain_pos if (req.villain_pos and req.villain_pos != req.hero_pos) else ("BB" if req.hero_pos != "BB" else "BTN")
    return generate_postflop_drill(
        blueprint=blueprint,
        hero_pos=req.hero_pos,
        villain_pos=v_pos,
        pot_type=pot_type,
        street=street,
    )


class RecordDrillRequest(BaseModel):
    spot_id: str
    title: str
    mode: str
    hero_pos: str
    villain_pos: Optional[str] = None
    user_action: str
    best_action: str
    probs: Dict[str, int]
    is_correct: bool
    hero_cards: List[str]
    board: Optional[List[str]] = None
    hand_key: Optional[str] = None
    hand_detail: Optional[str] = None
    pot: Optional[int] = None
    to_call: Optional[int] = None
    facing_bet: Optional[bool] = None
    can_call: bool = True
    action_context: str = ""
    evs: Optional[Dict[str, float]] = None
    module_id: Optional[str] = None
    review_mistake_id: Optional[str] = None


@app.post("/api/study/record")
def study_record_drill(req: RecordDrillRequest) -> Dict[str, Any]:
    return study_store.record_drill_attempt(**req.model_dump())


@app.get("/api/study/mistakes")
def study_get_mistakes(filter_mode: str = "all", limit: int = 80) -> Dict[str, Any]:
    return study_store.get_summary_and_mistakes(filter_mode=filter_mode, limit=limit)


@app.delete("/api/study/mistakes/{mistake_id}")
def study_delete_mistake(mistake_id: str) -> Dict[str, Any]:
    ok = study_store.delete_mistake(mistake_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Hata kaydı bulunamadı")
    return {"deleted": True, "id": mistake_id}


@app.post("/api/study/mistakes/clear-resolved")
def study_clear_resolved() -> Dict[str, Any]:
    removed = study_store.clear_resolved()
    return {"removed": removed}


class StudyHandStartRequest(BaseModel):
    hero_pos: str = "BB"
    villain_pos: Optional[str] = "BTN"
    starting_spot: str = "preflop"  # preflop | flop | turn | river
    action_type: str = "vs_open"    # rfi | vs_open | vs_3bet | vs_4bet | srp | 3bp
    players_mode: str = "2way"      # 2way | 3way
    module_id: Optional[str] = None


class StudyHandActionRequest(BaseModel):
    action: str = Field(pattern="^(fold|check|call|bet|raise|all_in)$")
    amount: int = 0


@app.post("/api/study/hand/start")
def study_hand_start(req: StudyHandStartRequest) -> Dict[str, Any]:
    try:
        sess = create_study_hand_session(
            blueprint=blueprint,
            hero_pos=req.hero_pos,
            villain_pos=req.villain_pos,
            starting_spot=req.starting_spot,
            action_type=req.action_type,
            players_mode=req.players_mode,
            module_id=req.module_id,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    study_sessions[sess.study_id] = sess
    # Keep session cache bounded
    if len(study_sessions) > 60:
        oldest = next(iter(study_sessions))
        study_sessions.pop(oldest, None)
    return serialize_study_hand_state(sess)


@app.post("/api/study/hand/{study_id}/action")
def study_hand_action(study_id: str, req: StudyHandActionRequest) -> Dict[str, Any]:
    sess = study_sessions.get(study_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Study eli bulunamadı")
    try:
        grade, state = apply_study_hand_action(sess, req.action, req.amount, blueprint)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Automatically persist every street decision & mistake to disk
    ctx_txt = (
        f"{sess.title} · {grade['street'].title()} · Pot {grade['pot']}"
        + (f" · Bet {grade['to_call']}" if grade["to_call"] > 0 else "")
    )
    study_store.record_drill_attempt(
        spot_id=sess.spot_id,
        title=f"{sess.title} ({grade['street'].title()})",
        mode=grade["street"],
        hero_pos=sess.hero_pos,
        villain_pos=sess.villain_positions[0] if sess.villain_positions else None,
        user_action=grade["user_action"],
        best_action=grade["best_action"],
        probs=grade["probs"],
        is_correct=grade["is_correct"],
        hero_cards=grade["hero_cards"],
        board=grade["board"],
        hand_key=grade["hand_label"] if grade["street"] == "preflop" else None,
        hand_detail=grade["hand_label"],
        pot=grade["pot"],
        to_call=grade["to_call"],
        facing_bet=grade["facing_bet"],
        can_call=grade["can_call"],
        action_context=ctx_txt,
        module_id=sess.module_id,
    )
    return {"grade": grade, "state": state}


@app.get("/api/study/drill/river")
def study_drill_river() -> Dict[str, Any]:
    try:
        return generate_river_drill()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
