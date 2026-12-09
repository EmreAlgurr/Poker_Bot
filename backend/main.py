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
    run_6max_benchmark,
    run_full_benchmark,
)
from bot_ai.coach import analyze_completed_hand, get_live_coach_advice
from bot_ai.cpp_bridge import (
    cpp_mccfr_train,
    cpp_status,
    get_v4_blueprint_stats,
    get_v5_6max_stats,
    get_v6_stats,
    is_cpp_available,
    is_cpp_v4_available,
    is_cpp_v5_available,
    is_cpp_v6_available,
)
from neural.rebel_net import get_rebel_1326_status
from neural.value_net import get_neural_cfv_status
from bot_ai.hybrid_bot import decide_action
from bot_ai.mccfr import BlueprintLookup, MCCFRTrainer
from bot_ai.opponent_model import OpponentModel
from bot_ai.profiles import BOT_PROFILES, SIX_MAX_PRESETS
from bot_ai.texas_solver import get_deep_solver_status, run_deep_blunder_analysis
from poker_engine.cards import cards_to_strs
from poker_engine.game import PokerTable
from storage.hand_history import HandHistoryStore
from storage.leak_store import LeakStore

DATA_DIR = os.path.join(_BACKEND_DIR, "data")
BLUEPRINT_PATH = os.path.join(DATA_DIR, "mccfr_blueprint.json")
CHECKPOINT_PATH = os.path.join(DATA_DIR, "mccfr_checkpoint.pkl")
CPP_CHECKPOINT_PATH = os.path.join(DATA_DIR, "cpp_mccfr_v3.bin")
HISTORY_PATH = os.path.join(DATA_DIR, "hand_history.json")
LEAK_STORE_PATH = os.path.join(DATA_DIR, "leak_history.json")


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
        self.think_mode: str = "standard"  # "standard" (<0.1s) | "pro_deep" (1-2s tournament mode)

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
leak_store = LeakStore(LEAK_STORE_PATH, max_leaks=400)
benchmark_store = BenchmarkStore(DEFAULT_BENCHMARK_PATH, max_runs=50)
games: Dict[str, GameSession] = {}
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
    pairs_per_opponent: int = Field(default=100, ge=20, le=2500)
    mode: str = Field(default="6max_v6", pattern="^(6max_v6|heads_up)$")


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
            think_mode=session.think_mode,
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
        # Auto-capture EV Blunders & Mistakes (0% rake) into persistent Leak Finder
        ev_bd = coach_snap.get("math_ev_breakdown") or {}
        gto_probs = coach_snap.get("gto_probs") or {}
        act_key = "fold" if req.action == "fold" else ("call" if req.action in ("check", "call") else "raise")
        ev_map: Dict[str, float] = {}
        if ev_bd.get("fold_ev") is not None:
            ev_map["fold"] = float(ev_bd["fold_ev"])
        if ev_bd.get("check_call_ev") is not None:
            ev_map["call"] = float(ev_bd["check_call_ev"])
        sizing_opts = ev_bd.get("sizing_options") or []
        if sizing_opts:
            ev_map["raise"] = max(float(s["ev_chips"]) for s in sizing_opts)

        # Auto-capture Blunders & Mistakes based on v6.1 GTO Pro policy deviation (0% rake)
        if gto_probs and act_key in gto_probs:
            best_gto_key = max(gto_probs.items(), key=lambda kv: kv[1])[0]
            best_ev_val = ev_map.get(best_gto_key, 0.0) if ev_map else 0.0
            chosen_ev_val = ev_map.get(act_key, 0.0) if ev_map else 0.0
            if act_key != best_gto_key:
                hero_pos = table.hand_positions.get(session.hero_seat, "BTN")
                opp_seats = [
                    s for s in table.seats
                    if s.seat_idx != session.hero_seat and s.in_hand and not s.folded
                ]
                villain_pos = table.hand_positions.get(opp_seats[0].seat_idx) if opp_seats else None
                active_ids = [s.seat_idx for s in table.seats if s.in_hand and not s.folded]
                n_seats = len(table.seats)
                post_order = [
                    (table.dealer_idx + off) % n_seats
                    for off in range(1, n_seats + 1)
                    if ((table.dealer_idx + off) % n_seats) in active_ids
                ]
                hero_is_ip = len(post_order) >= 2 and post_order[-1] == session.hero_seat
                eff_st = min(
                    table.seats[session.hero_seat].chips,
                    max((s.chips for s in opp_seats), default=table.seats[session.hero_seat].chips),
                )
                timeline_msgs = [
                    ev.description
                    for ev in table.hand_events
                    if ev.kind in ("action", "deal_street") and ev.description
                ][-12:]
                bb_val = max(1, int(table.big_blind))
                last_act_by_seat: Dict[int, str] = {}
                for ev in table.hand_events:
                    if ev.kind == "action" and ev.street == table.phase and ev.seat is not None and ev.action:
                        last_act_by_seat[int(ev.seat)] = str(ev.action)
                seat_states = []
                for s in table.seats:
                    pos_label = table.hand_positions.get(s.seat_idx, "")
                    if not pos_label:
                        continue
                    is_folded = bool(s.folded or not s.in_hand)
                    la = last_act_by_seat.get(s.seat_idx)
                    if is_folded and la is None:
                        la = "fold"
                    seat_states.append(
                        {
                            "pos": pos_label,
                            "is_hero": s.seat_idx == session.hero_seat,
                            "folded": is_folded,
                            "last_action": la,
                            "street_bet_bb": round(s.street_bet / bb_val, 1),
                            "stack_bb": round(s.chips / bb_val, 1),
                        }
                    )
                leak_store.record_leak(
                    hand_number=table.hand_number,
                    street=table.phase,
                    hero_pos=hero_pos,
                    villain_pos=villain_pos,
                    hero_is_ip=hero_is_ip,
                    hero_cards=cards_to_strs(table.seats[session.hero_seat].hole_cards),
                    board=cards_to_strs(table.board),
                    hand_label=str(coach_snap.get("hand_label", "")),
                    pot=int(table.pot),
                    to_call=int(coach_snap.get("call_chips", 0)),
                    eff_stack=int(eff_st),
                    big_blind=int(table.big_blind),
                    user_action=act_key,
                    best_action=best_gto_key,
                    chosen_ev_chips=chosen_ev_val,
                    best_ev_chips=best_ev_val,
                    gto_probs={k: float(v) for k, v in gto_probs.items()},
                    equity_pct=float(coach_snap.get("equity_pct", 0.0)),
                    use_gto_policy=True,
                    action_timeline=timeline_msgs,
                    seat_states=seat_states,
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
        if req.mode == "6max_v6":
            total_planned = req.pairs_per_opponent * 6 * 5
            bench_status.last_message = (
                f"6-Max v6.1 Duplicate Arena çalışıyor ({total_planned:,} el · 6 koltuk rotasyonu)..."
            )
        else:
            total_planned = req.pairs_per_opponent * 2 * 5
            bench_status.last_message = (
                f"1v1 HU Duplicate Arena çalışıyor ({total_planned:,} el)..."
            )

    def _run() -> None:
        try:
            if req.mode == "6max_v6":
                res = run_6max_benchmark(
                    blueprint_path=BLUEPRINT_PATH,
                    deals_per_opponent=req.pairs_per_opponent,
                    base_seed=424242,
                    store=benchmark_store,
                )
            else:
                res = run_full_benchmark(
                    blueprint_path=BLUEPRINT_PATH,
                    snapshot_v1_path=DEFAULT_SNAPSHOT_V1_PATH,
                    pairs_per_opponent=req.pairs_per_opponent,
                    base_seed=424242,
                    store=benchmark_store,
                )
            with bench_status.lock:
                label = res.get("engine_label", "GTO Pro")
                bench_status.last_message = (
                    f"Tamamlandı ({label})! Poker Elo: {res['elo']} ({res['tier_tr']}) · {res['overall_bb_per_100']:+.2f} BB/100 ({res['elapsed_seconds']}s)"
                )
        except Exception as exc:
            with bench_status.lock:
                bench_status.last_message = f"Hata: {exc}"
        finally:
            with bench_status.lock:
                bench_status.running = False

    threading.Thread(target=_run, daemon=True).start()
    return {"started": True, "pairs_per_opponent": req.pairs_per_opponent, "mode": req.mode}


@app.get("/api/benchmark/status")
def get_benchmark_status() -> Dict[str, Any]:
    all_runs = benchmark_store.list_runs(limit=50)
    history = [r for r in all_runs if r.get("mode") == "6max_v6"][:25]
    latest = history[0] if history else None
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


# ---------------- Leak Finder & On-Demand Deep Solver (0% Rake) ----------------
@app.get("/api/leaks")
def get_leaks(severity: str = "all", street: str = "all", limit: int = 100) -> Dict[str, Any]:
    return leak_store.summary_and_list(severity=severity, street=street, limit=limit)


@app.post("/api/leaks/{leak_id}/deep-solve")
def deep_solve_leak(leak_id: str) -> Dict[str, Any]:
    leak = leak_store.get_leak(leak_id)
    if leak is None:
        raise HTTPException(status_code=404, detail="Blunder kaydı bulunamadı")
    try:
        analysis = run_deep_blunder_analysis(leak)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    updated = leak_store.attach_deep_analysis(leak_id, analysis)
    return {"leak": updated, "deep_analysis": analysis}


@app.delete("/api/leaks/{leak_id}")
def delete_leak(leak_id: str) -> Dict[str, Any]:
    ok = leak_store.delete_leak(leak_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Kayıt bulunamadı")
    return {"deleted": True, "id": leak_id}


@app.post("/api/leaks/clear")
def clear_leaks() -> Dict[str, Any]:
    return {"removed": leak_store.clear_all()}


@app.post("/api/game/{game_id}/texas-solve")
def live_texas_solve(game_id: str) -> Dict[str, Any]:
    session = _get_session(game_id)
    table = session.table
    hero = table.seats[session.hero_seat]
    if len(table.board) not in (3, 4, 5) or len(hero.hole_cards) != 2:
        raise HTTPException(
            status_code=400,
            detail="TexasSolver yalnızca Postflop (Flop, Turn, River) ellerinde çalışır.",
        )

    opp_seats = [
        s for s in table.seats
        if s.seat_idx != session.hero_seat and s.in_hand and not s.folded
    ]
    active_ids = [s.seat_idx for s in table.seats if s.in_hand and not s.folded]
    n_seats = len(table.seats)
    post_order = [
        (table.dealer_idx + off) % n_seats
        for off in range(1, n_seats + 1)
        if ((table.dealer_idx + off) % n_seats) in active_ids
    ]
    hero_is_ip = len(post_order) >= 2 and post_order[-1] == session.hero_seat
    legal = table.get_legal_actions(session.hero_seat)
    eff_st = min(
        hero.chips,
        max((s.chips for s in opp_seats), default=hero.chips),
    )

    spot = {
        "board": cards_to_strs(table.board),
        "hero_cards": cards_to_strs(hero.hole_cards),
        "hero_is_ip": hero_is_ip,
        "pot": int(table.pot),
        "to_call": int(legal.call_amount if legal else 0),
        "eff_stack": int(max(20, eff_st)),
        "big_blind": int(table.big_blind),
    }
    try:
        return run_deep_blunder_analysis(spot)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/solver/status")
def solver_status() -> Dict[str, Any]:
    return get_deep_solver_status()


class ThinkModeRequest(BaseModel):
    think_mode: str = Field(default="standard", pattern="^(standard|pro_deep)$")


@app.post("/api/game/{game_id}/think-mode")
def set_think_mode(game_id: str, req: ThinkModeRequest) -> Dict[str, Any]:
    session = _get_session(game_id)
    session.think_mode = req.think_mode
    return {"game_id": game_id, "think_mode": session.think_mode}


@app.get("/api/pluribus/status")
def pluribus_status() -> Dict[str, Any]:
    return {
        "cpp_v4_available": is_cpp_v4_available(),
        "cpp_v5_available": is_cpp_v5_available(),
        "cpp_v6_available": is_cpp_v6_available(),
        "v4_blueprint": get_v4_blueprint_stats(),
        "v5_6max_blueprint": get_v5_6max_stats(),
        "v6_compact_6max": get_v6_stats(),
        "neural_cfv": get_neural_cfv_status(),
        "rebel_1326": get_rebel_1326_status(),
    }
