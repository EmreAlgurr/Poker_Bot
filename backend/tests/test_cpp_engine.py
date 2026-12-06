"""Unit tests for the C++20 OpenMP poker engine, DCFR subgame solver, and 1326-combo range tracker."""

from __future__ import annotations

import ctypes
import random

from bot_ai.cpp_bridge import (
    _ENGINE,
    cpp_estimate_equity,
    cpp_fast_postflop_bucket,
    cpp_preflop_bucket,
    cpp_solve_postflop_subgame,
    is_cpp_available,
)
from bot_ai.range_tracker import build_1326_range
from poker_engine.cards import str_to_card
from poker_engine.evaluator import evaluate_cards
from poker_engine.game import PokerTable


def test_cpp_dll_loaded_and_evaluator_parity():
    assert is_cpp_available()
    rng = random.Random(12345)
    deck = list(range(52))
    for _ in range(500):
        cards = rng.sample(deck, 9)
        a1 = cards[0:2] + cards[4:9]
        a2 = cards[2:4] + cards[4:9]
        py_cmp = (evaluate_cards(a1) > evaluate_cards(a2)) - (evaluate_cards(a1) < evaluate_cards(a2))
        c1 = _ENGINE.lib.cpp_evaluate_cards((ctypes.c_int * 7)(*a1), 7)
        c2 = _ENGINE.lib.cpp_evaluate_cards((ctypes.c_int * 7)(*a2), 7)
        cpp_cmp = (c1 > c2) - (c1 < c2)
        assert py_cmp == cpp_cmp


def test_cpp_bucketing_ranges():
    b_aa = cpp_preflop_bucket(str_to_card("As"), str_to_card("Ah"))
    b_72 = cpp_preflop_bucket(str_to_card("7c"), str_to_card("2d"))
    assert 0 <= b_72 < b_aa <= 15

    board = [str_to_card(x) for x in ["As", "Ks", "7d"]]
    b_nuts, tex = cpp_fast_postflop_bucket([str_to_card("Ah"), str_to_card("Ad")], board)
    b_air, _ = cpp_fast_postflop_bucket([str_to_card("3c"), str_to_card("2h")], board)
    assert 0 <= b_air < b_nuts <= 15
    assert 0 <= tex <= 3


def test_cpp_river_and_turn_dcfr_subgame_solver():
    board_river = [str_to_card(x) for x in ["Ks", "9s", "4s", "7c", "2h"]]
    nuts = [str_to_card("As"), str_to_card("Qs")]  # Nut flush
    air = [str_to_card("6d"), str_to_card("5h")]   # Pure air, no spade blocker

    r0 = [0.5] * 1326
    r1 = [0.5] * 1326

    res_nuts = cpp_solve_postflop_subgame(
        board_river, nuts, True, 100.0, 150.0, 0.0, 0, 10, r0, r1, max_iters=120, target_exploitability_pct=0.35
    )
    assert res_nuts is not None
    assert res_nuts["exploitability_pct"] < 1.0
    assert max(res_nuts["ev_raise"], res_nuts["ev_call"]) > 130.0
    assert abs(sum(res_nuts["probs"].values()) - 1.0) < 1e-4

    # Facing a large bet on River: Nut flush never folds, pure air folds heavily
    res_nuts_facing = cpp_solve_postflop_subgame(
        board_river, nuts, False, 200.0, 150.0, 100.0, 0, 100, r0, r1, max_iters=120, target_exploitability_pct=0.35
    )
    res_air_facing = cpp_solve_postflop_subgame(
        board_river, air, False, 200.0, 150.0, 100.0, 0, 100, r0, r1, max_iters=120, target_exploitability_pct=0.35
    )
    assert res_nuts_facing is not None and res_air_facing is not None
    assert res_nuts_facing["probs"]["fold"] < 0.02
    assert res_air_facing["probs"]["fold"] > 0.70

    # Turn 4-card exact 44-runout solver
    board_turn = [str_to_card(x) for x in ["Ks", "9s", "4s", "7c"]]
    res_turn = cpp_solve_postflop_subgame(
        board_turn, nuts, True, 100.0, 150.0, 0.0, 0, 10, r0, r1, max_iters=60, target_exploitability_pct=0.6
    )
    assert res_turn is not None
    assert res_turn["exploitability_pct"] < 1.0


def test_range_tracker_and_cpp_equity():
    table = PokerTable(
        mode="heads_up",
        small_blind=5,
        big_blind=10,
        starting_stack=1000,
        players_config=[
            {"name": "Hero", "is_human": True, "profile": "human", "chips": 1000},
            {"name": "Bot", "is_human": False, "profile": "gto_pro", "chips": 1000},
        ],
    )
    table.start_new_hand(seed=99)
    r = build_1326_range(table, 1)
    assert len(r) == 1326
    assert sum(r) > 0.0

    eq = cpp_estimate_equity(
        [str_to_card("As"), str_to_card("Ah")],
        [str_to_card("Ad"), str_to_card("7c"), str_to_card("2s")],
        num_opponents=1,
        range_weights_1326=r,
        iterations=400,
        seed=42,
    )
    assert eq > 0.90
