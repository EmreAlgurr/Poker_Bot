"""Tests for MCCFR Blueprint, Hybrid Bot AI, Opponent Model, and Coach."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot_ai.coach import get_live_coach_advice
from bot_ai.equity import calculate_exact_outs
from bot_ai.hybrid_bot import decide_action
from bot_ai.mccfr import BlueprintLookup
from bot_ai.opponent_model import OpponentModel
from poker_engine.cards import str_to_card
from poker_engine.game import PokerTable

BLUEPRINT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "mccfr_blueprint.json",
)


def test_blueprint_loaded_and_valid():
    assert os.path.exists(BLUEPRINT_PATH), "mccfr_blueprint.json must exist"
    bp = BlueprintLookup(BLUEPRINT_PATH)
    assert bp.loaded is True
    assert bp.total_iterations >= 100000
    assert bp.infosets >= 1000
    probs = bp.query(street=0, role=0, bucket=19, tex=0, prior_agg=0, street_hist="", facing_bet=True)
    assert abs(sum(probs.values()) - 1.0) < 0.05


def test_all_bot_profiles_heads_up_and_six_max_simulation():
    bp = BlueprintLookup(BLUEPRINT_PATH)
    rng = random.Random(123)

    # 1. Heads-Up across all 4 profiles (40 hands)
    for prof in ("gto_pro", "tag", "lag", "calling_station"):
        cfg = [
            {"name": "BotA", "is_human": False, "profile": prof, "chips": 1000},
            {"name": "BotB", "is_human": False, "profile": "gto_pro", "chips": 1000},
        ]
        table = PokerTable(mode="heads_up", small_blind=5, big_blind=10, starting_stack=1000, players_config=cfg, seed=99)
        models = {s.seat_idx: OpponentModel(s.seat_idx, s.name) for s in table.seats}
        for _ in range(10):
            table.auto_rebuy_bots()
            table.start_new_hand()
            steps = 0
            while table.phase not in ("idle", "showdown") and table.current_actor is not None:
                actor = table.current_actor
                dec = decide_action(table, actor, table.seats[actor].profile, models, bp, rng=rng)
                assert dec.thought["decision_reason"]
                table.apply_action(actor, dec.action, dec.amount, thought=dec.thought)
                steps += 1
                assert steps < 100
            assert table.phase == "showdown"

    # 2. 6-Max simulation (20 hands)
    table6 = PokerTable(mode="six_max", small_blind=5, big_blind=10, starting_stack=1000, seed=77)
    models6 = {s.seat_idx: OpponentModel(s.seat_idx, s.name) for s in table6.seats}
    for _ in range(20):
        for s in table6.seats:
            if s.chips <= 0:
                s.chips = 1000
        table6.start_new_hand()
        steps = 0
        while table6.phase not in ("idle", "showdown") and table6.current_actor is not None:
            actor = table6.current_actor
            # Test live coach on seat 0 when seat 0 acts
            if actor == 0:
                advice = get_live_coach_advice(table6, 0, models6, bp)
                assert advice["available"] is True
                assert 0.0 <= advice["equity_pct"] <= 100.0
                assert advice["headline_action"]
                assert len(advice["decision_steps"]) == 4
                assert len(advice["action_reasons"]) == 3
                assert "equity" in advice["metrics_explained"]
                assert "pot_odds" in advice["metrics_explained"]
                assert "spr" in advice["metrics_explained"]
                assert advice["gto_mix_note"]
                assert "outs_analysis" in advice
                assert "math_ev_breakdown" in advice
                assert len(advice["bot_strategy_factors"]) >= 4
                assert "math_vs_bot_comparison" in advice
            dec = decide_action(table6, actor, table6.seats[actor].profile, models6, bp, rng=rng)
            table6.apply_action(actor, dec.action, dec.amount, thought=dec.thought)
            steps += 1
            assert steps < 150
        assert table6.phase == "showdown"


def test_calculate_exact_outs_deduplication():
    # 1. Pure Turn flush draw (6s 4s on As Ks Jd 2c -> 9 spades)
    turn_fd = calculate_exact_outs(
        [str_to_card("6s"), str_to_card("4s")],
        [str_to_card("As"), str_to_card("Ks"), str_to_card("Jd"), str_to_card("2c")],
    )
    assert turn_fd["street"] == "turn"
    assert turn_fd["total_outs"] == 9

    # 1b. Flush draw + Wheel gutshot (4s 5s on As Ks 9d 2c -> 9 spades + 3 non-spade 3s = 12 outs)
    turn_fd_wheel = calculate_exact_outs(
        [str_to_card("4s"), str_to_card("5s")],
        [str_to_card("As"), str_to_card("Ks"), str_to_card("9d"), str_to_card("2c")],
    )
    assert turn_fd_wheel["total_outs"] == 12

    # 2. Flop Flush Draw + OESD combo (9h 8h on 7h 6c 2h) ->
    # 2 SF outs (Th, 5h) + 7 Flush outs + 6 non-heart straight outs (T/5) + 6 overcard top-pair outs (9/8) = 21 unique outs,
    # and no card double-counted!
    flop_combo = calculate_exact_outs(
        [str_to_card("9h"), str_to_card("8h")],
        [str_to_card("7h"), str_to_card("6c"), str_to_card("2h")],
    )
    assert flop_combo["street"] == "flop"
    all_out_cards = [c for cat in flop_combo["categories"] for c in cat["cards"]]
    assert len(all_out_cards) == len(set(all_out_cards)) == flop_combo["total_outs"]
    assert flop_combo["total_outs"] == 21
    assert flop_combo["by_river_pct"] > flop_combo["next_card_pct"]

    # 3. River has 0 outs
    river = calculate_exact_outs(
        [str_to_card("9h"), str_to_card("8h")],
        [str_to_card("7h"), str_to_card("6c"), str_to_card("2h"), str_to_card("Kd"), str_to_card("Ac")],
    )
    assert river["total_outs"] == 0
