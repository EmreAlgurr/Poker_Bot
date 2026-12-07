"""Tests for HoldemGTO v4 (Pluribus-Class) C++20 Engine + RTX 4060 CFV Value Network."""

from __future__ import annotations

import os
import sys

import pytest
from fastapi.testclient import TestClient

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from bot_ai.cpp_bridge import (
    cpp_postflop_bucket_2d_64,
    cpp_preflop_exact_169,
    cpp_solve_flop_depth_limited,
    is_cpp_v4_available,
)
from main import app
from neural.value_net import get_neural_cfv_status, is_neural_cfv_ready, predict_flop_leaf_cfv
from poker_engine.cards import str_to_card


def test_preflop_exact_169_bijection():
    assert is_cpp_v4_available()
    seen = set()
    for c1 in range(51):
        for c2 in range(c1 + 1, 52):
            b = cpp_preflop_exact_169(c1, c2)
            assert 0 <= b < 169
            seen.add(b)
    assert len(seen) == 169
    # AA must map to 12, 22 to 0
    assert cpp_preflop_exact_169(str_to_card("As"), str_to_card("Ah")) == 12
    assert cpp_preflop_exact_169(str_to_card("2s"), str_to_card("2h")) == 0


def test_postflop_2d_64_draw_separation():
    board = [str_to_card("Ks"), str_to_card("7s"), str_to_card("2d")]
    # Nut Flush Draw (As 5s) vs pure air (9c 4h)
    b_nfd, tex = cpp_postflop_bucket_2d_64(str_to_card("As"), str_to_card("5s"), board)
    b_air, _ = cpp_postflop_bucket_2d_64(str_to_card("9c"), str_to_card("4h"), board)
    assert 0 <= b_nfd < 64
    assert 0 <= b_air < 64
    assert 0 <= tex <= 3
    assert (b_nfd & 3) == 3  # Nut flush draw tier
    assert (b_air & 3) == 0  # No draw tier
    assert b_nfd > b_air


def test_neural_cfv_and_depth_limited_flop_solver():
    st = get_neural_cfv_status()
    assert st["torch_available"] is True
    board = [str_to_card("As"), str_to_card("Kd"), str_to_card("7s")]
    hero = [str_to_card("Qs"), str_to_card("Js")]
    r_uniform = [1.0] * 1326

    if is_neural_cfv_ready():
        pair = predict_flop_leaf_cfv(board, 100.0, 900.0, True, r_uniform, r_uniform)
        assert pair is not None
        p0, p1 = pair
        assert len(p0) == 64 and len(p1) == 64
    else:
        p0 = [0.5] * 64
        p1 = [0.5] * 64

    res = cpp_solve_flop_depth_limited(
        board=board,
        hero_cards=hero,
        hero_is_oop=False,
        pot=100.0,
        eff_stack=900.0,
        to_call=0.0,
        hero_street_bet=0,
        min_raise_add=33,
        hero_range_1326=r_uniform,
        opp_range_1326=r_uniform,
        leaf_cfv_p0_64=p0,
        leaf_cfv_p1_64=p1,
        max_iters=30,
        target_exploitability_pct=0.5,
    )
    assert res is not None
    assert abs(sum(res["probs"].values()) - 1.0) < 0.02


def test_pluribus_status_endpoint():
    client = TestClient(app)
    resp = client.get("/api/pluribus/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["cpp_v4_available"] is True
    assert data["cpp_v5_available"] is True
    assert "v4_blueprint" in data
    assert "v5_6max_blueprint" in data
    assert "neural_cfv" in data
    assert "rebel_1326" in data


def test_v5_6max_and_rebel_1326_depth_limited_flop():
    from bot_ai.cpp_bridge import cpp_solve_flop_depth_limited_1326, is_cpp_v5_available
    from neural.rebel_net import get_rebel_1326_status, is_rebel_1326_ready, predict_rebel_1326_flop_cfv

    assert is_cpp_v5_available()
    st = get_rebel_1326_status()
    assert st["torch_available"] is True

    board = [str_to_card("As"), str_to_card("Kd"), str_to_card("7s")]
    hero = [str_to_card("Qs"), str_to_card("Js")]
    r_uniform = [1.0] * 1326

    if is_rebel_1326_ready():
        pair = predict_rebel_1326_flop_cfv(board, 100.0, 900.0, True, r_uniform, r_uniform)
        assert pair is not None
        p0, p1 = pair
        assert len(p0) == 1326 and len(p1) == 1326
    else:
        p0 = [0.5] * 1326
        p1 = [0.5] * 1326

    res = cpp_solve_flop_depth_limited_1326(
        board=board,
        hero_cards=hero,
        hero_is_oop=False,
        pot=100.0,
        eff_stack=900.0,
        to_call=0.0,
        hero_street_bet=0,
        min_raise_add=33,
        hero_range_1326=r_uniform,
        opp_range_1326=r_uniform,
        leaf_cfv_p0_1326=p0,
        leaf_cfv_p1_1326=p1,
        max_iters=30,
        target_exploitability_pct=0.5,
    )
    assert res is not None
    assert abs(sum(res["probs"].values()) - 1.0) < 0.02


def test_v6_compact_6max_blueprint():
    from bot_ai.cpp_bridge import (
        cpp_postflop_bucket_v6_24,
        cpp_v6_query,
        ensure_v6_loaded,
        get_v6_stats,
        is_cpp_v6_available,
    )

    assert is_cpp_v6_available()
    assert ensure_v6_loaded()
    st = get_v6_stats()
    assert st["total_iterations"] >= 1_000_000
    assert st["infosets"] >= 5_000

    # Preflop UTG AA should overwhelmingly raise, UTG 72o should overwhelmingly fold (no open-limp mask=29)
    q_aa = cpp_v6_query(0, 0, 0, 0, cpp_preflop_exact_169(str_to_card("As"), str_to_card("Ah")), 0, 0, 0, 29)
    q_72 = cpp_v6_query(0, 0, 0, 0, cpp_preflop_exact_169(str_to_card("7s"), str_to_card("2d")), 0, 0, 0, 29)
    assert q_aa is not None and q_aa["probs"]["raise"] > 0.85
    assert q_72 is not None and q_72["probs"]["fold"] > 0.70

    # Postflop 24-bucket draw separation
    b_nfd, _ = cpp_postflop_bucket_v6_24(
        str_to_card("As"), str_to_card("5s"),
        [str_to_card("Ks"), str_to_card("7s"), str_to_card("2d"), str_to_card("9c")],
    )
    assert 0 <= b_nfd < 24 and (b_nfd % 3) == 2
