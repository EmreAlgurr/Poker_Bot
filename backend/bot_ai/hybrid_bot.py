"""Hybrid Pro + MCCFR GTO decision engine for poker bots."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from poker_engine.cards import canonical_hand_key
from poker_engine.evaluator import evaluate_with_description
from poker_engine.game import LegalActions, PokerTable

from .equity import (
    analyze_board_texture,
    build_opponent_range,
    detect_draws,
    estimate_equity,
)
from .mccfr import BlueprintLookup, fast_postflop_bucket
from .opponent_model import OpponentModel
from .preflop_ranges import (
    get_preflop_gto_probs,
    hand_preflop_bucket,
    hand_strength_percentile,
)
from .profiles import BotProfile, get_profile


@dataclass
class BotDecision:
    action: str  # fold | check | call | bet | raise | all_in
    amount: int
    thought: Dict[str, Any]


def _extract_street_context(table: PokerTable, seat_idx: int) -> Tuple[int, str, int, int, bool]:
    """Return (facing_raises_preflop, street_hist, prior_agg, role, is_ip)."""
    facing_raises_preflop = 0
    street_hist_chars: List[str] = []
    prior_raises = 0

    for ev in table.hand_events:
        if ev.kind == "action":
            act = ev.action or ""
            is_agg = act in ("bet", "raise", "all_in")
            if ev.street == "preflop" and is_agg:
                facing_raises_preflop += 1
            if ev.street == table.phase:
                if act in ("check", "call"):
                    street_hist_chars.append("c")
                elif act == "all_in":
                    street_hist_chars.append("a")
                elif is_agg:
                    street_hist_chars.append("l" if ev.amount >= table.big_blind * 4 else "m")
            elif ev.street != table.phase and is_agg:
                prior_raises += 1

    street_hist = "".join(street_hist_chars[-4:])
    prior_agg = min(2, prior_raises)

    # Determine IP/OOP relative to dealer clockwise order among non-folded players
    active = [s.seat_idx for s in table.seats if s.in_hand and not s.folded]
    n = len(table.seats)
    # Order clockwise starting left of dealer (first to act postflop -> last is BTN/IP)
    postflop_order = [
        (table.dealer_idx + off) % n
        for off in range(1, n + 1)
        if ((table.dealer_idx + off) % n) in active
    ]
    is_ip = len(postflop_order) >= 2 and postflop_order[-1] == seat_idx

    if table.phase == "preflop":
        role = 0 if seat_idx == table.sb_idx else 1
    else:
        role = 0 if is_ip else 1

    return facing_raises_preflop, street_hist, prior_agg, role, is_ip


def _normalize_probs(probs: Dict[str, float]) -> Dict[str, float]:
    cleaned = {k: max(0.0, float(v)) for k, v in probs.items()}
    s = sum(cleaned.values())
    if s <= 0:
        u = 1.0 / max(1, len(cleaned))
        return {k: u for k in cleaned}
    return {k: v / s for k, v in cleaned.items()}


def _sample_action(probs: Dict[str, float], rng: random.Random) -> str:
    # Prune tiny noise < 4% so bots don't make bizarre micro-frequency punts
    pruned = {k: (v if v >= 0.04 else 0.0) for k, v in probs.items()}
    if sum(pruned.values()) <= 0:
        return max(probs.items(), key=lambda kv: kv[1])[0]
    normed = _normalize_probs(pruned)
    r = rng.random()
    acc = 0.0
    for k, p in normed.items():
        acc += p
        if r <= acc:
            return k
    return max(normed.items(), key=lambda kv: kv[1])[0]


def _clamp_raise(target_to: int, legal: LegalActions) -> Tuple[str, int]:
    if not (legal.can_bet or legal.can_raise):
        if legal.can_check:
            return "check", 0
        return "call", legal.call_amount

    if target_to >= legal.max_raise_to * 0.90:
        return "all_in", legal.max_raise_to

    clamped = max(legal.min_raise_to, min(legal.max_raise_to, target_to))
    act = "bet" if legal.can_bet else "raise"
    return act, clamped


def _get_primary_opponent(
    table: PokerTable,
    seat_idx: int,
    opponent_models: Dict[int, OpponentModel],
) -> Optional[OpponentModel]:
    # Prefer preflop aggressor or first active non-folded opponent
    if table.preflop_aggressor is not None and table.preflop_aggressor != seat_idx:
        s = table.seats[table.preflop_aggressor]
        if s.in_hand and not s.folded and s.seat_idx in opponent_models:
            return opponent_models[s.seat_idx]
    for s in table.seats:
        if s.seat_idx != seat_idx and s.in_hand and not s.folded and s.seat_idx in opponent_models:
            return opponent_models[s.seat_idx]
    return None


def _postflop_ev_mini_solver(
    table: PokerTable,
    seat_idx: int,
    legal: LegalActions,
    equity: float,
    eff_equity: float,
    spr: float,
    is_ip: bool,
    is_dry: bool,
    has_strong_draw: bool,
    num_opp: int,
    profile: BotProfile,
    exploit: Dict[str, Any],
    opp_fold_to_bet: float,
) -> Tuple[Dict[str, float], int, Dict[str, float]]:
    """Compute analytical EV (in chips) for Fold, Check/Call, and Bet/Raise sizes.

    Returns (ev_softmax_probs, best_raise_to, ev_by_action).
    """
    pot = max(1, table.pot)
    temp = max(float(table.big_blind), pot * 0.18)

    # Penalty when opponent calls a bet/raise (opponent folds worst hands)
    if eff_equity >= 0.78:
        call_range_penalty = 0.04
    elif has_strong_draw and table.phase in ("flop", "turn"):
        call_range_penalty = 0.08
    elif eff_equity >= 0.56:
        call_range_penalty = 0.12
    else:
        call_range_penalty = 0.18
    if not legal.can_bet:
        call_range_penalty += 0.07  # raising an existing bet faces a much stronger continuing range
    if num_opp > 1:
        call_range_penalty += 0.05 * (num_opp - 1)

    ev_map: Dict[str, float] = {}
    if legal.can_check:
        realization = 1.03 if is_ip else 0.94
        ev_map["fold"] = -1e9
        ev_map["call"] = min(0.98, eff_equity * realization) * pot
    else:
        ev_map["fold"] = 0.0
        call_cost = legal.call_amount
        # Calling EV relative to folding (0.0)
        call_looseness = profile.call_station_bias + (exploit["call_looseness"] * profile.exploit_strength)
        adj_eq = min(0.99, max(0.01, eff_equity + call_looseness * 0.5))
        ev_map["call"] = adj_eq * (pot + call_cost) - call_cost

    best_raise_to = legal.min_raise_to
    if legal.can_bet or legal.can_raise:
        if legal.can_bet:
            fracs = [0.38, 0.70]
            if table.phase == "river" or not is_dry:
                fracs.append(1.10)
            candidates = [max(legal.min_raise_to, min(legal.max_raise_to, int(round(pot * f)))) for f in fracs]
        else:
            pot_after = pot + legal.call_amount
            candidates = [
                max(legal.min_raise_to, min(legal.max_raise_to, legal.current_bet + int(round(pot_after * 0.55)))),
                max(legal.min_raise_to, min(legal.max_raise_to, legal.current_bet + int(round(pot_after * 0.90)))),
            ]
        if spr <= 1.3 and eff_equity >= 0.56:
            candidates.append(legal.max_raise_to)

        best_agg_ev = -1e9
        for target_to in dict.fromkeys(candidates):
            added = target_to - table.seats[seat_idx].street_bet
            if added <= 0:
                continue
            # Fold equity from MDF + opponent fold tendency + multiway discount
            mdf_fe = added / max(1.0, pot + legal.call_amount + added)
            base_fe = 0.55 * mdf_fe + 0.45 * opp_fold_to_bet * (added / max(1.0, pot + added + 1e-6))
            fe = base_fe * profile.bluff_freq * exploit["bluff_mult"]
            if num_opp > 1:
                fe *= (0.68 ** (num_opp - 1))
            if not legal.can_bet:
                fe = max(0.05, min(0.38, fe * 0.80))  # raising vs an existing bet gets fewer folds
            else:
                fe = max(0.05, min(0.72, fe))

            eq_called = max(0.04, eff_equity - call_range_penalty)
            # EV of betting/raising relative to folding (or pot equity baseline)
            pot_when_called = pot + legal.call_amount + 2.0 * added - legal.call_amount
            ev_bet = fe * pot + (1.0 - fe) * (eq_called * (pot + added + (added - legal.call_amount)) - added)
            if ev_bet > best_agg_ev:
                best_agg_ev = ev_bet
                best_raise_to = target_to

        ev_map["raise"] = best_agg_ev
    else:
        ev_map["raise"] = -1e9

    # Softmax over legal actions
    legal_keys = [k for k in ("fold", "call", "raise") if ev_map[k] > -1e8]
    max_ev = max(ev_map[k] for k in legal_keys)
    exps = {k: math.exp(max(-12.0, min(0.0, (ev_map[k] - max_ev) / temp))) for k in ("fold", "call", "raise")}
    for k in ("fold", "call", "raise"):
        if k not in legal_keys:
            exps[k] = 0.0
    probs = _normalize_probs(exps)
    return probs, best_raise_to, {k: round(ev_map[k], 2) for k in legal_keys}


def decide_action(
    table: PokerTable,
    seat_idx: int,
    profile_key: str,
    opponent_models: Dict[int, OpponentModel],
    blueprint: BlueprintLookup,
    rng: Optional[random.Random] = None,
    fast_mode: bool = False,
) -> BotDecision:
    """Choose a legal action and construct a detailed Turkish explanation."""
    r = rng or random.Random()
    seat = table.seats[seat_idx]
    legal = table.get_legal_actions(seat_idx)
    profile: BotProfile = get_profile(profile_key)

    active_opponents = [
        s for s in table.seats if s.seat_idx != seat_idx and s.in_hand and not s.folded
    ]
    num_opp = max(1, len(active_opponents))
    eff_stack = min(
        seat.chips + seat.street_bet,
        max((s.chips + s.street_bet for s in active_opponents), default=seat.chips),
    )
    effective_bb = eff_stack / max(1, table.big_blind)
    pot_bb = table.pot / max(1, table.big_blind)
    to_call_bb = legal.call_amount / max(1, table.big_blind)
    spr = round(eff_stack / max(1, table.pot), 2)

    pot_odds = (
        legal.call_amount / (table.pot + legal.call_amount)
        if legal.call_amount > 0
        else 0.0
    )

    facing_raises_pre, street_hist, prior_agg, role, is_ip = _extract_street_context(table, seat_idx)
    primary_opp = _get_primary_opponent(table, seat_idx, opponent_models)
    exploit = primary_opp.get_exploit_modifiers() if primary_opp else {
        "bluff_mult": 1.0,
        "value_thinness": 0.0,
        "call_looseness": 0.0,
        "fold_equity_bonus": 0.0,
        "note": "Standart GTO dengesi kullanılıyor",
    }

    hand_key = canonical_hand_key(seat.hole_cards[0], seat.hole_cards[1])
    position = table.hand_positions.get(seat_idx, "BTN")

    # ================= PREFLOP =================
    if table.phase == "preflop":
        gto_probs, raise_size_bb = get_preflop_gto_probs(
            hand_key=hand_key,
            position=position,
            facing_raises=facing_raises_pre,
            num_active=len([s for s in table.seats if s.in_hand]),
            effective_bb=effective_bb,
            pot_bb=pot_bb,
            to_call_bb=to_call_bb,
        )

        pre_bucket = hand_preflop_bucket(hand_key)
        mccfr_raw = blueprint.query(
            street=0,
            role=role,
            bucket=pre_bucket,
            tex=0,
            prior_agg=0,
            street_hist=street_hist,
            facing_bet=not legal.can_check,
        )
        mccfr_3way = {
            "fold": mccfr_raw.get("f", 0.0),
            "call": mccfr_raw.get("c", 0.0),
            "raise": mccfr_raw.get("m", 0.0) + mccfr_raw.get("l", 0.0) + mccfr_raw.get("a", 0.0),
        }
        mccfr_3way = _normalize_probs(mccfr_3way)

        # Blend GTO preflop ranges + MCCFR blueprint
        w_mccfr = profile.mccfr_weight * (0.85 if len(active_opponents) == 1 else 0.45)
        if facing_raises_pre >= 1 and gto_probs["fold"] >= 0.78:
            w_mccfr = min(w_mccfr, 0.12)
        blended = {
            act: (1.0 - w_mccfr) * gto_probs[act] + w_mccfr * mccfr_3way[act]
            for act in ("fold", "call", "raise")
        }

        # Profile personality & exploitative adjustments
        pct = hand_strength_percentile(hand_key)
        if profile.vpip_shift > 0 and pct >= 0.25:
            shift = min(blended["fold"], profile.vpip_shift)
            blended["fold"] -= shift
            blended["call"] += shift * (0.7 if profile.key == "calling_station" else 0.4)
            blended["raise"] += shift * (0.3 if profile.key == "calling_station" else 0.6)
        elif profile.vpip_shift < 0 and pct < 0.72:
            take = abs(profile.vpip_shift) * 0.8
            moved = min(blended["call"] + blended["raise"], take)
            blended["fold"] += moved
            blended["call"] = max(0.0, blended["call"] - moved * 0.6)
            blended["raise"] = max(0.0, blended["raise"] - moved * 0.4)

        # Calling station rarely raises preflop unless premium
        if profile.key == "calling_station" and pct < 0.90:
            r_cut = blended["raise"] * 0.65
            blended["raise"] -= r_cut
            blended["call"] += r_cut

        # Exploitative open/3-bet widening vs high-fold opponent
        if exploit["fold_equity_bonus"] > 0.05 and facing_raises_pre <= 1:
            extra = min(blended["fold"], exploit["fold_equity_bonus"] * profile.exploit_strength)
            blended["fold"] -= extra
            blended["raise"] += extra

        blended["raise"] *= profile.aggression_mult

        # Enforce legality on probabilities
        if legal.can_check:
            blended["call"] += blended["fold"]
            blended["fold"] = 0.0
        if not (legal.can_bet or legal.can_raise):
            blended["call"] += blended["raise"]
            blended["raise"] = 0.0

        final_probs = _normalize_probs(blended)
        pick = _sample_action(final_probs, r)

        if pick == "fold":
            chosen_act, chosen_amt = "fold", 0
        elif pick == "call":
            if legal.can_check:
                chosen_act, chosen_amt = "check", 0
            else:
                chosen_act, chosen_amt = "call", legal.call_amount
        else:
            target = int(round(raise_size_bb * table.big_blind))
            if profile.key == "lag":
                target = int(round(target * 1.15))
            chosen_act, chosen_amt = _clamp_raise(target, legal)

        reason = (
            f"{position} pozisyonunda {hand_key} (güç %{int(pct*100)}). "
            f"{'GTO + MCCFR' if profile.key == 'gto_pro' else profile.name_tr} stratejisiyle "
            f"{chosen_act.upper()} seçildi."
        )
        return BotDecision(
            action=chosen_act,
            amount=chosen_amt,
            thought={
                "street": "preflop",
                "hand_category": hand_key,
                "equity_pct": round(pct * 100, 1),
                "pot_odds_pct": round(pot_odds * 100, 1),
                "spr": spr,
                "board_texture": ["Preflop"],
                "draws": [],
                "mccfr_probs": {k: round(v * 100, 1) for k, v in mccfr_3way.items()},
                "final_probs": {k: round(v * 100, 1) for k, v in final_probs.items()},
                "exploit_note": exploit["note"],
                "decision_reason": reason,
                "chosen_action": chosen_act,
                "chosen_amount": chosen_amt,
            },
        )

    # ================= POSTFLOP (FLOP / TURN / RIVER) =================
    street_map = {"flop": 1, "turn": 2, "river": 3}
    street_idx = street_map.get(table.phase, 1)

    _, cat_name, hand_detail, _ = evaluate_with_description(seat.hole_cards + table.board)
    texture = analyze_board_texture(table.board)
    draws = detect_draws(seat.hole_cards, table.board)
    bucket, tex_bucket = fast_postflop_bucket(seat.hole_cards, table.board)

    opp_vpip = primary_opp.vpip if primary_opp else 0.30
    opp_fold_to_bet = primary_opp.fold_to_bet if primary_opp else 0.42
    opp_was_pfr = table.preflop_aggressor is not None and table.preflop_aggressor != seat_idx
    postflop_agg_cnt = sum(
        1
        for ev in table.hand_events
        if ev.kind == "action" and ev.street != "preflop" and ev.seat != seat_idx and ev.action in ("bet", "raise", "all_in")
    )
    opp_range = build_opponent_range(
        was_preflop_raiser=opp_was_pfr,
        vpip_est=opp_vpip,
        is_heads_up=(len(table.seats) == 2),
        street_aggression=postflop_agg_cnt,
        preflop_raises=facing_raises_pre,
    )

    mc_iters = (110 if fast_mode else 360) if num_opp == 1 else (90 if fast_mode else 260)
    equity = estimate_equity(
        hero_cards=seat.hole_cards,
        board=table.board,
        num_opponents=num_opp,
        opponent_range=opp_range,
        iterations=mc_iters,
        rng=r,
    )

    # Effective equity adds slight implied odds for strong draws on flop/turn
    implied_bonus = draws["draw_equity_bonus"] * 0.25 if (table.phase in ("flop", "turn") and spr >= 1.5) else 0.0
    eff_equity = min(0.99, equity + implied_bonus)

    # Query MCCFR Blueprint
    mccfr_raw = blueprint.query(
        street=street_idx,
        role=role,
        bucket=bucket,
        tex=tex_bucket,
        prior_agg=prior_agg,
        street_hist=street_hist,
        facing_bet=not legal.can_check,
    )
    mccfr_3way = _normalize_probs(
        {
            "fold": mccfr_raw.get("f", 0.0),
            "call": mccfr_raw.get("c", 0.0),
            "raise": mccfr_raw.get("m", 0.0) + mccfr_raw.get("l", 0.0) + mccfr_raw.get("a", 0.0),
        }
    )

    has_strong_draw = draws["flush_draw"] or draws["oesd"]

    ev_probs, best_ev_raise_to, ev_summary = _postflop_ev_mini_solver(
        table=table,
        seat_idx=seat_idx,
        legal=legal,
        equity=equity,
        eff_equity=eff_equity,
        spr=spr,
        is_ip=is_ip,
        is_dry=texture["is_dry"],
        has_strong_draw=has_strong_draw,
        num_opp=num_opp,
        profile=profile,
        exploit=exploit,
        opp_fold_to_bet=opp_fold_to_bet,
    )

    # Blend EV Mini-Solver probabilities with MCCFR+ Blueprint (weighted by profile)
    w_mccfr = profile.mccfr_weight * (1.0 if num_opp == 1 else 0.45)
    blended = {
        act: (1.0 - w_mccfr) * ev_probs[act] + w_mccfr * mccfr_3way[act]
        for act in ("fold", "call", "raise")
    }
    blended["raise"] *= profile.aggression_mult
    if profile.key == "calling_station":
        shift = blended["raise"] * 0.65
        blended["raise"] -= shift
        blended["call"] += shift

    # Strict EV Blunder Guardrail: zero out actions losing > 0.25*pot vs best EV
    if profile.key in ("gto_pro", "tag") and ev_summary:
        best_ev_key = max(ev_summary.items(), key=lambda kv: kv[1])[0]
        best_ev_val = ev_summary[best_ev_key]
        blunder_cut = best_ev_val - 0.25 * max(float(table.pot), float(table.big_blind))
        for k, ev_val in ev_summary.items():
            if k != best_ev_key and ev_val < blunder_cut:
                blended[k] = 0.0

    if legal.can_check:
        blended["call"] += blended["fold"]
        blended["fold"] = 0.0
    if not (legal.can_bet or legal.can_raise):
        blended["call"] += blended["raise"]
        blended["raise"] = 0.0

    final_probs = _normalize_probs(blended)
    pick = _sample_action(final_probs, r)

    # Determine bet sizing using EV mini-solver + MCCFR sizing blend
    if pick == "fold":
        chosen_act, chosen_amt = "fold", 0
    elif pick == "call":
        if legal.can_check:
            chosen_act, chosen_amt = "check", 0
        else:
            chosen_act, chosen_amt = "call", legal.call_amount
    else:
        target = best_ev_raise_to
        if profile.key == "gto_pro":
            l_share = mccfr_raw.get("l", 0.25) + mccfr_raw.get("a", 0.05)
            m_share = mccfr_raw.get("m", 0.5)
            if legal.can_bet and l_share > m_share and target < int(round(table.pot * 0.7)):
                target = int(round(0.5 * target + 0.5 * table.pot * 0.75))
        if spr <= 1.20 and eff_equity >= 0.55:
            target = legal.max_raise_to
        chosen_act, chosen_amt = _clamp_raise(target, legal)

    draw_txt = f" | Çekiliş: {', '.join(draws['draw_labels'])}" if draws["draw_labels"] else ""
    reason = (
        f"El: {hand_detail}{draw_txt}. "
        f"Equity %{equity*100:.1f} vs Pot Odds %{pot_odds*100:.1f} (SPR {spr}). "
        f"{chosen_act.upper()}" + (f" ({chosen_amt})" if chosen_amt > 0 else "") + " seçildi."
    )

    return BotDecision(
        action=chosen_act,
        amount=chosen_amt,
        thought={
            "street": table.phase,
            "hand_category": hand_detail,
            "equity_pct": round(equity * 100, 1),
            "pot_odds_pct": round(pot_odds * 100, 1),
            "spr": spr,
            "board_texture": texture["tags"],
            "draws": draws["draw_labels"],
            "mccfr_probs": {k: round(v * 100, 1) for k, v in mccfr_3way.items()},
            "final_probs": {k: round(v * 100, 1) for k, v in final_probs.items()},
            "ev_summary": ev_summary,
            "exploit_note": exploit["note"],
            "decision_reason": reason,
            "chosen_action": chosen_act,
            "chosen_amount": chosen_amt,
        },
    )
