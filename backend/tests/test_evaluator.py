"""Tests for the 5/6/7-card bitmask poker evaluator."""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from poker_engine.cards import str_to_card
from poker_engine.evaluator import evaluate_7, evaluate_with_description


def cards(*strs: str):
    return [str_to_card(s) for s in strs]


def test_all_nine_categories_strict_ordering():
    royal_flush = evaluate_7(cards("As", "Ks", "Qs", "Js", "Ts", "2c", "3d"))
    straight_flush = evaluate_7(cards("9h", "8h", "7h", "6h", "5h", "Ac", "Kd"))
    wheel_sf = evaluate_7(cards("5c", "4c", "3c", "2c", "Ac", "Kd", "Qh"))
    quads = evaluate_7(cards("Ah", "Ad", "Ac", "As", "Ks", "2d", "3c"))
    full_house = evaluate_7(cards("Kh", "Kd", "Kc", "8s", "8d", "2c", "3h"))
    flush = evaluate_7(cards("As", "Js", "9s", "6s", "2s", "Kd", "Qh"))
    straight = evaluate_7(cards("Ts", "9d", "8h", "7c", "6s", "2d", "3c"))
    wheel_straight = evaluate_7(cards("As", "2d", "3h", "4c", "5s", "Kd", "Qc"))
    trips = evaluate_7(cards("Qs", "Qd", "Qh", "Ac", "9s", "4d", "2c"))
    two_pair = evaluate_7(cards("As", "Ad", "Kh", "Kc", "Qs", "4d", "2c"))
    one_pair = evaluate_7(cards("Js", "Jd", "Ah", "Kc", "9s", "4d", "2c"))
    high_card = evaluate_7(cards("As", "Kd", "Jh", "9c", "6s", "4d", "2c"))

    ordered = [
        high_card,
        one_pair,
        two_pair,
        trips,
        wheel_straight,
        straight,
        flush,
        full_house,
        quads,
        wheel_sf,
        straight_flush,
        royal_flush,
    ]
    for i in range(len(ordered) - 1):
        assert ordered[i] < ordered[i + 1], f"Ordering failed at index {i}"


def test_7card_edge_cases():
    # Two trips -> Full House uses higher trip + lower trip as pair
    two_trips = evaluate_7(cards("Ks", "Kd", "Kh", "8c", "8s", "8d", "2c"))
    score_k8, _, detail_k8, _ = evaluate_with_description(cards("Ks", "Kd", "Kh", "8c", "8s", "8d", "2c"))
    assert (score_k8 >> 20) == 6
    assert "Papazlar" in detail_k8 and "8'ler" in detail_k8
    assert two_trips == score_k8

    # Three pairs -> Two Pair uses top 2 pairs and 3rd pair rank as kicker if highest
    three_pairs_kicker = evaluate_7(cards("Qs", "Qd", "7h", "7c", "Jd", "Jc", "2s"))
    # Top 2 pairs: Q and J, kicker is 7 (higher than 2!)
    explicit_qj7 = evaluate_7(cards("Qs", "Qd", "Jh", "Jc", "7s", "3d", "2c"))
    assert three_pairs_kicker == explicit_qj7

    # 6-card flush picks top 5 ranks of flush suit
    flush_6 = evaluate_7(cards("As", "Qs", "9s", "6s", "4s", "2s", "Kd"))
    flush_5 = evaluate_7(cards("As", "Qs", "9s", "6s", "4s", "Kc", "Td"))
    assert flush_6 == flush_5

    # Quads + pair picks highest kicker outside quad
    quads_pair = evaluate_7(cards("5s", "5d", "5h", "5c", "Ks", "Kd", "3c"))
    quads_k = evaluate_7(cards("5s", "5d", "5h", "5c", "Ks", "9d", "3c"))
    assert quads_pair == quads_k


def test_evaluator_speed():
    hand = cards("As", "Kd", "Qh", "Jc", "9s", "5d", "2c")
    t0 = time.perf_counter()
    for _ in range(50000):
        evaluate_7(hand)
    elapsed = time.perf_counter() - t0
    rate = 50000 / elapsed
    assert rate > 50000, f"Evaluator too slow: {rate:.0f} evals/s"
