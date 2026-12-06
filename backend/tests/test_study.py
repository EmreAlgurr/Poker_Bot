"""Tests for 31 100 BB GTO Preflop Charts, 18-Module Curriculum, and Visual SRP/3BP Drills."""

from __future__ import annotations

from fastapi.testclient import TestClient

from main import app


def test_study_spots_charts_and_drills():
    client = TestClient(app)

    r_spots = client.get("/api/study/spots")
    assert r_spots.status_code == 200
    spots = r_spots.json()["spots"]
    assert len(spots) >= 30

    # Verify full 169-hand matrix for BB vs BTN & Facing 3-Bet / 4-Bet
    for sid in ("bb_vs_btn", "sb_vs_btn", "btn_vs_bb_3bet", "utg_vs_btn_3bet", "bb_vs_btn_4bet"):
        r_chart = client.get(f"/api/study/chart/{sid}")
        assert r_chart.status_code == 200
        chart = r_chart.json()
        assert len(chart["chart"]) == 169
        for hk, probs in chart["chart"].items():
            assert probs["raise"] + probs["call"] + probs["fold"] == 100, f"Invalid sum for {sid}:{hk}"
        assert chart["chart"]["AA"]["raise"] == 100

    # Verify 18-module curriculum
    r_cur = client.get("/api/study/curriculum")
    assert r_cur.status_code == 200
    mods = r_cur.json()["modules"]
    assert len(mods) == 18

    # Verify module drills across Preflop, Postflop SRP, and Postflop 3BP
    for mod_id in ("mod_bb_defence", "mod_facing_3bet_ip", "mod_cbet_flops_ip", "mod_bb_vs_ip_srp", "mod_3bp_ip_raiser"):
        r_m = client.get(f"/api/study/drill/module/{mod_id}")
        assert r_m.status_code == 200
        d = r_m.json()
        assert len(d["hero_cards"]) == 2
        assert sum(d["probs"].values()) == 100

    # Verify Visual Table Drill endpoint (Preflop vs 3-Bet + Postflop 3BP Turn/River)
    r_v1 = client.post(
        "/api/study/drill/visual",
        json={"hero_pos": "BTN", "villain_pos": "BB", "starting_spot": "preflop", "action_type": "vs_3bet"},
    )
    assert r_v1.status_code == 200
    assert r_v1.json()["mode"] == "preflop"

    r_v2 = client.post(
        "/api/study/drill/visual",
        json={"hero_pos": "BB", "villain_pos": "BTN", "starting_spot": "river", "action_type": "3bp"},
    )
    assert r_v2.status_code == 200
    d_v2 = r_v2.json()
    assert len(d_v2["board"]) == 5
    assert d_v2["exploitability_pct"] < 1.0
