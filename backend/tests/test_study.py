"""Tests for 100 BB GTO Preflop 13x13 Charts and Live C++20 DCFR River Drill endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from main import app


def test_study_spots_charts_and_drills():
    client = TestClient(app)

    r_spots = client.get("/api/study/spots")
    assert r_spots.status_code == 200
    spots = r_spots.json()["spots"]
    assert len(spots) == 16
    spot_ids = {s["id"] for s in spots}
    assert "bb_vs_btn" in spot_ids
    assert "rfi_utg" in spot_ids

    # Verify full 169-hand matrix for BB vs BTN
    r_chart = client.get("/api/study/chart/bb_vs_btn")
    assert r_chart.status_code == 200
    chart = r_chart.json()
    assert len(chart["chart"]) == 169
    for hk, probs in chart["chart"].items():
        assert probs["raise"] + probs["call"] + probs["fold"] == 100, f"Invalid sum for {hk}"
    assert chart["chart"]["AA"]["raise"] == 100
    assert chart["chart"]["72o"]["fold"] == 100

    # Verify Preflop Drill
    r_pre = client.get("/api/study/drill/preflop/bb_vs_btn")
    assert r_pre.status_code == 200
    d_pre = r_pre.json()
    assert len(d_pre["hero_cards"]) == 2
    assert d_pre["best_action"] in ("raise", "call", "fold")

    # Verify Live C++20 DCFR River Drill
    r_riv = client.get("/api/study/drill/river")
    assert r_riv.status_code == 200
    d_riv = r_riv.json()
    assert len(d_riv["hero_cards"]) == 2
    assert len(d_riv["board"]) == 5
    assert d_riv["exploitability_pct"] < 1.0
    assert sum(d_riv["probs"].values()) == 100
