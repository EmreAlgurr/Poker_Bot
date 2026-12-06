"""Full-Hand Interactive Study Session engine (Preflop -> Flop -> Turn -> River -> Showdown).

Supports both 2-Way (Heads-Up postflop with live C++20 DCFR Solver) and
3-Way Multiway pots on a real 6-Max PokerTable, grading every Hero decision street-by-street.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from poker_engine.cards import canonical_hand_key, cards_to_strs
from poker_engine.game import PokerTable

from .coach import get_live_coach_advice
from .gto_charts import (
    CURRICULUM_BY_ID,
    STUDY_SPOTS_BY_ID,
    resolve_visual_preflop_spot,
)
from .hybrid_bot import decide_action
from .mccfr import BlueprintLookup
from .opponent_model import OpponentModel

SIX_MAX_POS_ORDER = ["BTN", "SB", "BB", "UTG", "HJ", "CO"]


def _dealer_idx_for_hero_pos(hero_pos: str) -> int:
    """Compute dealer_idx (before start_new_hand increments it by 1) so seat 0 gets `hero_pos`."""
    # In 6-max PokerTable.start_new_hand:
    #   dealer_idx = (dealer_idx + 1) % 6
    #   positions assigned clockwise starting at dealer_idx: BTN, SB, BB, UTG, HJ, CO
    #   So seat 0 has offset (0 - new_dealer) % 6 == pos_idx -> new_dealer = (-pos_idx) % 6
    pos_idx = SIX_MAX_POS_ORDER.index(hero_pos) if hero_pos in SIX_MAX_POS_ORDER else 2
    target_dealer = (-pos_idx) % 6
    return (target_dealer - 1) % 6


def _seat_for_pos(table: PokerTable, pos: str) -> Optional[int]:
    for s_idx, p in table.hand_positions.items():
        if p == pos:
            return s_idx
    return None


def _pick_multiway_villains(hero_pos: str, primary_villain: Optional[str]) -> Tuple[str, str]:
    """Pick 2 distinct villain positions for a realistic 3-way multiway pot."""
    v1 = primary_villain if (primary_villain and primary_villain != hero_pos) else ("BTN" if hero_pos != "BTN" else "CO")
    candidates = [p for p in ("CO", "BTN", "SB", "BB", "HJ", "UTG") if p != hero_pos and p != v1]
    v2 = candidates[0]
    return v1, v2


def _eval_hero_spot_gto(
    table: PokerTable,
    hero_seat: int,
    opponent_models: Dict[int, OpponentModel],
    blueprint: BlueprintLookup,
    preflop_spot_id: Optional[str],
) -> Dict[str, Any]:
    """Compute GTO action probabilities for Hero's current decision on the real table."""
    legal = table.get_legal_actions(hero_seat)
    hero_cards = table.seats[hero_seat].hole_cards
    hk = canonical_hand_key(hero_cards[0], hero_cards[1])

    # On preflop, if we have a matching calibrated 100 BB GTO chart and it's Hero's first preflop spot
    if table.phase == "preflop" and preflop_spot_id and preflop_spot_id in STUDY_SPOTS_BY_ID:
        chart = STUDY_SPOTS_BY_ID[preflop_spot_id]["chart"]
        raw = dict(chart.get(hk, {"raise": 0, "call": 0, "fold": 100}))
        if legal.can_check:
            raw["call"] += raw["fold"]
            raw["fold"] = 0
        if not (legal.can_bet or legal.can_raise):
            raw["call"] += raw["raise"]
            raw["raise"] = 0
        s = sum(raw.values()) or 100
        probs = {k: int(round(v * 100 / s)) for k, v in raw.items()}
        diff = 100 - sum(probs.values())
        top_k = max(probs.items(), key=lambda kv: kv[1])[0]
        probs[top_k] = max(0, probs[top_k] + diff)
        return {
            "probs": probs,
            "best_action": top_k,
            "hand_label": hk,
            "evs": None,
            "exploitability_pct": None,
            "suggested_bet": max(legal.min_raise_to, min(legal.max_raise_to, int(table.big_blind * 2.5)))
            if (legal.can_bet or legal.can_raise)
            else 0,
        }

    # Postflop (Flop / Turn / River) or subsequent preflop action: use live Coach + C++20 DCFR Solver
    adv = get_live_coach_advice(table, hero_seat, opponent_models, blueprint)
    gto = adv.get("gto_probs") or {"raise": 33.0, "call": 34.0, "fold": 33.0}
    probs = {k: int(round(float(gto.get(k, 0.0)))) for k in ("raise", "call", "fold")}
    diff = 100 - sum(probs.values())
    top_k = max(probs.items(), key=lambda kv: kv[1])[0]
    probs[top_k] = max(0, probs[top_k] + diff)

    sg_expl = None
    for f in adv.get("bot_strategy_factors", []):
        if f.get("key") == "cpp_subgame":
            sg_expl = f.get("badge")
            break

    return {
        "probs": probs,
        "best_action": top_k,
        "hand_label": adv.get("hand_label") or hk,
        "evs": None,
        "exploitability_badge": sg_expl,
        "suggested_bet": int(adv.get("suggested_bet_chips") or 0),
    }


@dataclass
class StudyHandSession:
    study_id: str
    table: PokerTable
    opponent_models: Dict[int, OpponentModel]
    hero_pos: str
    villain_positions: List[str]
    players_mode: str  # "2way" | "3way"
    title: str
    spot_id: str
    module_id: Optional[str] = None
    preflop_spot_id: Optional[str] = None
    used_preflop_chart: bool = False
    street_grades: List[Dict[str, Any]] = field(default_factory=list)
    current_gto: Optional[Dict[str, Any]] = None


def create_study_hand_session(
    blueprint: BlueprintLookup,
    hero_pos: str = "BB",
    villain_pos: Optional[str] = "BTN",
    starting_spot: str = "preflop",
    action_type: str = "vs_open",
    players_mode: str = "2way",
    module_id: Optional[str] = None,
    seed: Optional[int] = None,
) -> StudyHandSession:
    """Create a real 6-Max PokerTable positioned right at the requested study scenario."""
    rng = random.Random(seed)
    mod = CURRICULUM_BY_ID.get(module_id or "")

    if mod:
        hero_pos = mod["default_hero"]
        villain_pos = mod["default_villain"]
        if mod["kind"] == "preflop":
            starting_spot = "preflop"
            action_type = mod.get("action_type", "vs_open")
        else:
            starting_spot = rng.choice(mod["streets"])
            action_type = mod.get("pot_type", "srp")
        title = f"#{mod['num']} {mod['title']}"
    else:
        title = (
            f"{hero_pos}{f' vs {villain_pos}' if villain_pos and action_type != 'rfi' else ''} · "
            f"{'3-Way' if players_mode == '3way' else '2-Way'} ({starting_spot.title()})"
        )

    if hero_pos not in SIX_MAX_POS_ORDER:
        hero_pos = "BB"

    if players_mode == "3way":
        v1, v2 = _pick_multiway_villains(hero_pos, villain_pos)
        active_villains = [v1, v2]
    else:
        v1 = villain_pos if (villain_pos and villain_pos != hero_pos) else ("BTN" if hero_pos != "BTN" else "BB")
        active_villains = [] if (starting_spot == "preflop" and action_type == "rfi") else [v1]

    # Try up to 12 seeds so the scripted setup always reaches Hero's turn cleanly
    best_table: Optional[PokerTable] = None
    best_models: Optional[Dict[int, OpponentModel]] = None

    for attempt in range(12):
        cfg = [
            {"name": "Sen", "is_human": True, "profile": "human", "chips": 1000},
            {"name": "Bot 1", "is_human": False, "profile": "gto_pro", "chips": 1000},
            {"name": "Bot 2", "is_human": False, "profile": "gto_pro", "chips": 1000},
            {"name": "Bot 3", "is_human": False, "profile": "gto_pro", "chips": 1000},
            {"name": "Bot 4", "is_human": False, "profile": "gto_pro", "chips": 1000},
            {"name": "Bot 5", "is_human": False, "profile": "gto_pro", "chips": 1000},
        ]
        table = PokerTable(
            mode="six_max",
            small_blind=5,
            big_blind=10,
            starting_stack=1000,
            players_config=cfg,
        )
        table.dealer_idx = _dealer_idx_for_hero_pos(hero_pos)
        table.start_new_hand(seed=rng.randint(1, 2_000_000))

        # Rename bot seats to their exact positions for clarity
        for s in table.seats:
            if not s.is_human:
                s.name = table.hand_positions.get(s.seat_idx, s.name)

        models = {s.seat_idx: OpponentModel(s.seat_idx, s.name) for s in table.seats}
        active_set = {hero_pos} | set(active_villains)

        # Scripted preflop setup to land cleanly on the target scenario
        safety = 0
        hero_raised_once = False
        villain_opened = False
        villain_3bet = False
        target_street_idx = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}.get(starting_spot, 0)
        street_to_idx = {"preflop": 0, "flop": 1, "turn": 2, "river": 3, "showdown": 4}

        while table.phase not in ("idle", "showdown") and table.current_actor is not None:
            safety += 1
            if safety > 60:
                break
            cur_st = street_to_idx.get(table.phase, 0)
            actor = table.current_actor
            pos = table.hand_positions.get(actor, "")
            legal = table.get_legal_actions(actor)

            # Stop as soon as we reach the target street and it's Hero's turn!
            if cur_st == target_street_idx and actor == 0:
                if starting_spot == "preflop":
                    if action_type == "vs_3bet" and not villain_3bet:
                        pass  # Hero needs to open first so villain can 3-bet
                    elif action_type == "vs_4bet" and not villain_3bet:
                        pass
                    else:
                        break
                else:
                    break

            # Non-active seats fold preflop cleanly
            if cur_st == 0 and pos not in active_set:
                if legal.can_fold:
                    table.apply_action(actor, "fold", 0)
                else:
                    table.apply_action(actor, "check", 0)
                continue

            # Preflop scripted actions for active seats
            if cur_st == 0:
                if actor == 0:
                    # Hero auto-acts during setup (e.g. opening before facing 3-bet, or entering postflop)
                    if action_type in ("vs_3bet", "vs_4bet") and not hero_raised_once and (legal.can_bet or legal.can_raise):
                        hero_raised_once = True
                        amt = max(legal.min_raise_to, min(legal.max_raise_to, 25))
                        table.apply_action(actor, "raise" if legal.can_raise else "bet", amt)
                    elif action_type == "3bp" and not hero_raised_once and (legal.can_bet or legal.can_raise):
                        hero_raised_once = True
                        amt = max(legal.min_raise_to, min(legal.max_raise_to, 85 if villain_opened else 25))
                        table.apply_action(actor, "raise" if legal.can_raise else "bet", amt)
                    elif legal.can_check:
                        table.apply_action(actor, "check", 0)
                    else:
                        table.apply_action(actor, "call", legal.call_amount)
                else:
                    # Active villain seat preflop
                    if not villain_opened and (legal.can_bet or legal.can_raise):
                        villain_opened = True
                        amt = max(legal.min_raise_to, min(legal.max_raise_to, 25))
                        table.apply_action(actor, "raise" if legal.can_raise else "bet", amt)
                    elif (
                        action_type in ("vs_3bet", "vs_4bet", "3bp")
                        and not villain_3bet
                        and (legal.can_bet or legal.can_raise)
                    ):
                        villain_3bet = True
                        amt = max(legal.min_raise_to, min(legal.max_raise_to, 90))
                        table.apply_action(actor, "raise" if legal.can_raise else "bet", amt)
                    elif legal.can_check:
                        table.apply_action(actor, "check", 0)
                    else:
                        table.apply_action(actor, "call", legal.call_amount)
                continue

            # Postflop auto-advance until target_street_idx (and Hero's turn)
            if cur_st < target_street_idx:
                if legal.can_check:
                    table.apply_action(actor, "check", 0)
                else:
                    table.apply_action(actor, "call", legal.call_amount)
                continue

            # On target postflop street, bot acts before Hero using GTO Pro
            dec = decide_action(table, actor, "gto_pro", models, blueprint, rng=rng, fast_mode=True)
            table.apply_action(actor, dec.action, dec.amount, thought=dec.thought)

        if table.phase not in ("idle", "showdown") and table.current_actor == 0:
            best_table = table
            best_models = models
            break

    if best_table is None or best_models is None:
        raise RuntimeError("Bu pozisyon kombinasyonu için el kurulamadı, lütfen tekrar deneyin.")

    preflop_spot_id = (
        resolve_visual_preflop_spot(
            hero_pos,
            active_villains[0] if active_villains else None,
            action_type,
            players_mode=players_mode,
        )
        if starting_spot == "preflop"
        else None
    )

    session = StudyHandSession(
        study_id=uuid.uuid4().hex[:10],
        table=best_table,
        opponent_models=best_models,
        hero_pos=hero_pos,
        villain_positions=active_villains,
        players_mode=players_mode,
        title=title,
        spot_id=preflop_spot_id or (module_id or f"study_{starting_spot}_{action_type}"),
        module_id=module_id,
        preflop_spot_id=preflop_spot_id,
    )
    session.current_gto = _eval_hero_spot_gto(
        best_table, 0, best_models, blueprint, preflop_spot_id
    )
    return session


def serialize_study_hand_state(session: StudyHandSession) -> Dict[str, Any]:
    """Serialize live 6-Max study table state cleanly for the visual Study UI."""
    t = session.table
    pub = t.get_public_state(viewer_seat=0)
    hero_seat = t.seats[0]
    return {
        "study_id": session.study_id,
        "title": session.title,
        "spot_id": session.spot_id,
        "module_id": session.module_id,
        "players_mode": session.players_mode,
        "hero_pos": session.hero_pos,
        "villain_positions": session.villain_positions,
        "phase": pub["phase"],
        "pot": pub["pot"],
        "big_blind": pub["big_blind"],
        "board": pub["board"],
        "hero_cards": cards_to_strs(hero_seat.hole_cards),
        "seats": pub["seats"],
        "legal_actions": pub["legal_actions"],
        "winners": pub["winners"],
        "is_finished": pub["phase"] in ("idle", "showdown") or pub["current_actor"] != 0,
        "street_grades": session.street_grades,
        "suggested_bet": (session.current_gto or {}).get("suggested_bet", 0),
    }


def apply_study_hand_action(
    session: StudyHandSession,
    action: str,
    amount: int,
    blueprint: BlueprintLookup,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Grade Hero's action on the current street, apply it, and advance bots to next street or showdown."""
    t = session.table
    if t.phase in ("idle", "showdown") or t.current_actor != 0:
        raise ValueError("Bu el zaten tamamlandı.")

    gto = session.current_gto or _eval_hero_spot_gto(
        t, 0, session.opponent_models, blueprint, None if session.used_preflop_chart else session.preflop_spot_id
    )
    street_before = t.phase
    pot_before = t.pot
    legal_before = t.get_legal_actions(0)
    board_before = cards_to_strs(t.board)
    hero_cards_before = cards_to_strs(t.seats[0].hole_cards)

    act_key = "fold" if action == "fold" else ("call" if action in ("check", "call") else "raise")
    probs = gto["probs"]
    best_action = gto["best_action"]
    chosen_prob = probs.get(act_key, 0)
    is_correct = (act_key == best_action) or (chosen_prob >= 35)

    grade = {
        "street": street_before,
        "user_action": act_key,
        "best_action": best_action,
        "chosen_prob": chosen_prob,
        "best_prob": probs.get(best_action, 0),
        "probs": probs,
        "is_correct": is_correct,
        "hand_label": gto.get("hand_label", ""),
        "exploitability_badge": gto.get("exploitability_badge"),
        "pot": pot_before,
        "to_call": legal_before.call_amount,
        "board": board_before,
        "hero_cards": hero_cards_before,
        "can_call": True,
        "facing_bet": legal_before.call_amount > 0,
    }
    session.street_grades.append(grade)
    if street_before == "preflop":
        session.used_preflop_chart = True

    # Apply Hero's action on the real PokerTable
    if action in ("bet", "raise") and amount <= 0:
        amount = gto.get("suggested_bet") or legal_before.min_raise_to
    if action in ("bet", "raise"):
        amount = max(legal_before.min_raise_to, min(legal_before.max_raise_to, amount))
    elif action == "all_in":
        amount = legal_before.max_raise_to

    t.apply_action(0, action, amount)

    # Advance active bots until Hero's next decision (next street) or showdown
    rng = random.Random()
    safety = 0
    while t.phase not in ("idle", "showdown") and t.current_actor is not None and t.current_actor != 0:
        safety += 1
        if safety > 80:
            break
        actor = t.current_actor
        dec = decide_action(t, actor, "gto_pro", session.opponent_models, blueprint, rng=rng, fast_mode=True)
        t.apply_action(actor, dec.action, dec.amount, thought=dec.thought)

    # Recompute GTO for next street if Hero still has a decision
    if t.phase not in ("idle", "showdown") and t.current_actor == 0:
        session.current_gto = _eval_hero_spot_gto(t, 0, session.opponent_models, blueprint, None)
    else:
        session.current_gto = None

    return grade, serialize_study_hand_state(session)
