"""Integration tests for the FastAPI endpoints."""

import os
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app


def _play_hand_to_completion(client: TestClient, game_id: str, initial_res: dict) -> dict:
    data = initial_res
    safety = 0
    while data["state"]["phase"] != "showdown":
        safety += 1
        assert safety < 50
        legal = data["state"]["legal_actions"]
        assert legal is not None
        # Check live coach endpoint while it's hero's turn
        coach = client.get(f"/api/game/{game_id}/coach")
        assert coach.status_code == 200
        coach_body = coach.json()
        assert coach_body["available"] is True
        assert coach_body["headline_action"]
        assert len(coach_body["decision_steps"]) == 4
        assert len(coach_body["action_reasons"]) == 3
        assert "pot_odds" in coach_body["metrics_explained"]

        act = "check" if legal["can_check"] else "call"
        resp = client.post(f"/api/game/{game_id}/action", json={"action": act, "amount": 0})
        assert resp.status_code == 200
        data = resp.json()
    return data


def test_health_and_profiles():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["blueprint"]["loaded"] is True
        assert body["blueprint"]["total_iterations"] >= 100000

        rp = client.get("/api/profiles")
        assert rp.status_code == 200
        assert len(rp.json()["profiles"]) == 4
        assert len(rp.json()["six_max_presets"]) == 3


def test_heads_up_and_six_max_full_lifecycle_and_history():
    with TestClient(app) as client:
        # 1. Heads-Up game
        hu = client.post(
            "/api/game/new",
            json={
                "mode": "heads_up",
                "small_blind": 5,
                "big_blind": 10,
                "starting_stack": 1000,
                "hero_name": "TestHero",
                "hu_profile": "gto_pro",
            },
        )
        assert hu.status_code == 200
        hu_data = hu.json()
        gid = hu_data["game_id"]
        done = _play_hand_to_completion(client, gid, hu_data)
        assert done["hand_analysis"] is not None

        # Next hand (if hero busted by calling an all-in, rebuy first)
        if done["state"]["seats"][0]["chips"] <= 0:
            rb = client.post(f"/api/game/{gid}/rebuy", json={})
            assert rb.status_code == 200
            assert rb.json()["added"] == 1000
        nxt = client.post(f"/api/game/{gid}/next-hand")
        assert nxt.status_code == 200
        assert nxt.json()["state"]["hand_number"] == 2

        # 2. 6-Max game
        sm = client.post(
            "/api/game/new",
            json={
                "mode": "six_max",
                "small_blind": 5,
                "big_blind": 10,
                "starting_stack": 1000,
                "hero_name": "TestHero",
                "six_max_preset": "mixed",
            },
        )
        assert sm.status_code == 200
        sm_data = sm.json()
        assert len(sm_data["state"]["seats"]) == 6
        _play_hand_to_completion(client, sm_data["game_id"], sm_data)

        # 3. History persisted
        hist = client.get("/api/history")
        assert hist.status_code == 200
        hands = hist.json()["hands"]
        assert len(hands) >= 2
        detail = client.get(f"/api/history/{hands[0]['hand_id']}")
        assert detail.status_code == 200
        assert len(detail.json()["events"]) > 0
