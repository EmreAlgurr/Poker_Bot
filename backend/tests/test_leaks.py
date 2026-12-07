"""Tests for EV-based Leak Finder, Blunder thresholds (0% rake), and on-demand Deep Solver."""

from __future__ import annotations

from fastapi.testclient import TestClient

from bot_ai.texas_solver import get_deep_solver_status, run_deep_blunder_analysis
from main import app
from storage.leak_store import LeakStore, classify_ev_loss


def test_ev_loss_blunder_thresholds():
    assert classify_ev_loss(0.4, 5.0) is None
    assert classify_ev_loss(1.2, 6.0) == "mistake"
    assert classify_ev_loss(0.8, 10.0) == "mistake"
    assert classify_ev_loss(2.5, 10.0) == "blunder"
    assert classify_ev_loss(1.2, 18.0) == "blunder"


def test_leak_store_persistence_and_deep_solve(tmp_path):
    store = LeakStore(str(tmp_path / "leaks.json"))
    # Small EV loss ignored
    assert (
        store.record_leak(
            hand_number=1,
            street="river",
            hero_pos="BB",
            villain_pos="BTN",
            hero_is_ip=False,
            hero_cards=["As", "Kd"],
            board=["Kh", "9c", "4s", "2d", "7h"],
            hand_label="Top Pair",
            pot=100,
            to_call=50,
            eff_stack=400,
            big_blind=10,
            user_action="call",
            best_action="raise",
            chosen_ev_chips=42.0,
            best_ev_chips=45.0,
            gto_probs={"raise": 60.0, "call": 40.0, "fold": 0.0},
            equity_pct=78.0,
        )
        is None
    )

    # Clear 4.2 BB Blunder recorded
    entry = store.record_leak(
        hand_number=2,
        street="river",
        hero_pos="BB",
        villain_pos="BTN",
        hero_is_ip=False,
        hero_cards=["As", "Qs"],
        board=["Ks", "9s", "4s", "7c", "2h"],
        hand_label="Nut Flush",
        pot=120,
        to_call=60,
        eff_stack=300,
        big_blind=10,
        user_action="fold",
        best_action="call",
        chosen_ev_chips=0.0,
        best_ev_chips=42.0,
        gto_probs={"raise": 55.0, "call": 45.0, "fold": 0.0},
        equity_pct=99.0,
    )
    assert entry is not None
    assert entry["severity"] == "blunder"
    assert entry["ev_loss_bb"] == 4.2

    # On-demand Deep Solver (TexasSolver CLI or High-Precision C++20 DCFR fallback)
    deep = run_deep_blunder_analysis(entry)
    assert deep["exploitability_pct"] < 1.0
    assert deep["probs"]["fold"] < 5.0

    # Reload from disk
    store.attach_deep_analysis(entry["id"], deep)
    reloaded = LeakStore(str(tmp_path / "leaks.json"))
    summary = reloaded.summary_and_list()
    assert summary["stats"]["blunder_count"] == 1
    assert summary["stats"]["total_ev_lost_bb"] == 4.2
    assert summary["leaks"][0]["deep_analysis"] is not None


def test_leak_and_solver_api_endpoints():
    client = TestClient(app)
    r_st = client.get("/api/solver/status")
    assert r_st.status_code == 200
    assert r_st.json()["rake_pct"] == 0.0

    r_lk = client.get("/api/leaks")
    assert r_lk.status_code == 200
    assert "stats" in r_lk.json()
    assert "leaks" in r_lk.json()
