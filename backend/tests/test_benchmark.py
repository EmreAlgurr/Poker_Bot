"""Tests for MCCFR+ exact checkpointing, Duplicate Elo Benchmark, and benchmark API."""

import os
import random
import sys
import tempfile

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot_ai.benchmark import (
    ANCHOR_OPPONENTS,
    compute_poker_elo,
    play_duplicate_pair,
)
from bot_ai.mccfr import BlueprintLookup, MCCFRTrainer
from bot_ai.opponent_model import OpponentModel
from main import app

BLUEPRINT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "mccfr_blueprint.json",
)


def test_exact_checkpoint_roundtrip():
    t1 = MCCFRTrainer(seed=11)
    t1.train(iterations=250)
    sample_key = next(iter(t1.nodes.keys()))
    orig_regret = list(t1.nodes[sample_key].regret_sum)
    orig_strat = list(t1.nodes[sample_key].strategy_sum)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "test_ckpt.pkl")
        t1.save_checkpoint(ckpt)

        t2 = MCCFRTrainer(seed=11)
        loaded = t2.load_checkpoint(ckpt)
        assert loaded is True
        assert t2.total_iterations == 250
        assert t2.nodes[sample_key].regret_sum == orig_regret
        assert t2.nodes[sample_key].strategy_sum == orig_strat


def test_duplicate_pair_zero_sum_and_determinism():
    bp = BlueprintLookup(BLUEPRINT_PATH if os.path.exists(BLUEPRINT_PATH) else None)
    opp = ANCHOR_OPPONENTS[2]  # TAG
    m_a = {0: OpponentModel(0, "C"), 1: OpponentModel(1, "O")}
    m_b = {0: OpponentModel(0, "O"), 1: OpponentModel(1, "C")}
    net1_ch, net1_op = play_duplicate_pair(bp, opp, bp, 777, m_a, m_b, random.Random(42))
    assert net1_ch + net1_op == 0

    m_a2 = {0: OpponentModel(0, "C"), 1: OpponentModel(1, "O")}
    m_b2 = {0: OpponentModel(0, "O"), 1: OpponentModel(1, "C")}
    net2_ch, net2_op = play_duplicate_pair(bp, opp, bp, 777, m_a2, m_b2, random.Random(42))
    assert net1_ch == net2_ch
    assert net1_op == net2_op


def test_compute_poker_elo_monotonicity():
    weak_matches = [
        {"anchor_elo": 800, "win_prob": 0.45},
        {"anchor_elo": 1100, "win_prob": 0.25},
        {"anchor_elo": 1350, "win_prob": 0.15},
    ]
    strong_matches = [
        {"anchor_elo": 800, "win_prob": 0.92},
        {"anchor_elo": 1100, "win_prob": 0.80},
        {"anchor_elo": 1350, "win_prob": 0.65},
    ]
    elo_weak, _ = compute_poker_elo(weak_matches)
    elo_strong, _ = compute_poker_elo(strong_matches)
    assert elo_strong > elo_weak + 250


def test_mccfr_and_benchmark_status_endpoints():
    with TestClient(app) as client:
        r_m = client.get("/api/mccfr/status")
        assert r_m.status_code == 200
        body_m = r_m.json()
        assert "avg_regret" in body_m
        assert "has_checkpoint" in body_m
        assert "cpu_workers" in body_m

        r_b = client.get("/api/benchmark/status")
        assert r_b.status_code == 200
        body_b = r_b.json()
        assert "running" in body_b
        assert "history" in body_b
