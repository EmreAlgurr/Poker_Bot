"""Tests for local Ollama AI coach context grounding and FastAPI endpoints."""

import os
import sys
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot_ai.coach import get_live_coach_advice
from bot_ai.mccfr import BlueprintLookup
from bot_ai.ollama_coach import build_poker_coach_context
from bot_ai.opponent_model import OpponentModel
from main import app
from poker_engine.cards import str_to_card
from poker_engine.game import PokerTable

BLUEPRINT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "mccfr_blueprint.json",
)


def test_build_poker_coach_context_is_grounded():
    table = PokerTable(mode="heads_up", small_blind=5, big_blind=10, starting_stack=1000, seed=1)
    table.start_new_hand()
    table.seats[0].hole_cards = [str_to_card("Ah"), str_to_card("Kh")]
    bp = BlueprintLookup(BLUEPRINT_PATH)
    models = {0: OpponentModel(0, "Sen"), 1: OpponentModel(1, "GTO Pro")}
    models[1].hands = 5
    models[1].vpip_cnt = 3

    actor = table.current_actor
    assert actor is not None
    advice = get_live_coach_advice(table, actor, models, bp)
    ctx = build_poker_coach_context(table, actor, advice, None, models)

    assert "Ah Kh" in ctx
    assert "Equity" in ctx
    assert "MCCFR+" in ctx
    assert "Saf Matematik EV" in ctx


def test_ollama_status_and_chat_endpoints():
    with TestClient(app) as client:
        # 1. Offline status check (mock ConnectError)
        with patch("bot_ai.ollama_coach.httpx.get", side_effect=httpx.ConnectError("offline")):
            r_off = client.get("/api/ollama/status")
            assert r_off.status_code == 200
            assert r_off.json()["online"] is False

        # 2. Online status check with installed qwen2.5:7b
        mock_tags = MagicMock()
        mock_tags.status_code = 200
        mock_tags.json.return_value = {"models": [{"name": "qwen2.5:7b"}]}
        mock_tags.raise_for_status.return_value = None

        with patch("bot_ai.ollama_coach.httpx.get", return_value=mock_tags):
            r_on = client.get("/api/ollama/status")
            assert r_on.status_code == 200
            assert r_on.json()["online"] is True
            assert r_on.json()["recommended_model"] == "qwen2.5:7b"

        # 3. Create game & chat with grounded mock Ollama response
        g = client.post(
            "/api/game/new",
            json={"mode": "heads_up", "small_blind": 5, "big_blind": 10, "starting_stack": 1000},
        )
        assert g.status_code == 200
        gid = g.json()["game_id"]

        mock_chat = MagicMock()
        mock_chat.status_code = 200
        mock_chat.json.return_value = {"message": {"content": "Bu elde pot oranı uygun görünüyor."}}
        mock_chat.raise_for_status.return_value = None

        with (
            patch("bot_ai.ollama_coach.httpx.get", return_value=mock_tags),
            patch("bot_ai.ollama_coach.httpx.post", return_value=mock_chat) as post_spy,
        ):
            res = client.post(
                f"/api/game/{gid}/chat",
                json={"message": "Neden bu hamle?", "history": []},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["model"] == "qwen2.5:7b"
            assert "pot oranı" in body["reply"]
            sent_payload = post_spy.call_args.kwargs["json"]
            assert sent_payload["messages"][0]["role"] == "system"
            assert "MEVCUT EL BİLGİSİ" in sent_payload["messages"][0]["content"]

        # 4. Streaming endpoint test
        mock_stream_resp = MagicMock()
        mock_stream_resp.status_code = 200
        mock_stream_resp.raise_for_status.return_value = None
        mock_stream_resp.iter_lines.return_value = [
            '{"message":{"content":"Merhaba "},"done":false}',
            '{"message":{"content":"koç!"},"done":true}',
        ]
        mock_stream_cm = MagicMock()
        mock_stream_cm.__enter__.return_value = mock_stream_resp
        mock_stream_cm.__exit__.return_value = False

        with (
            patch("bot_ai.ollama_coach.httpx.get", return_value=mock_tags),
            patch("bot_ai.ollama_coach.httpx.stream", return_value=mock_stream_cm),
        ):
            sres = client.post(
                f"/api/game/{gid}/chat/stream",
                json={"message": "Kısaca anlat", "history": []},
            )
            assert sres.status_code == 200
            assert sres.text == "Merhaba koç!"
