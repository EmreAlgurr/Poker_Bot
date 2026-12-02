"""Grounded local Ollama AI poker coach with live streaming (100% offline on local GPU)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator, List, Optional

import httpx

from poker_engine.cards import cards_to_strs
from poker_engine.game import PokerTable

from .opponent_model import OpponentModel

OLLAMA_BASE_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
PREFERRED_MODEL_PREFIXES = ("qwen2.5", "gemma2", "llama3.1", "llama3", "mistral")
_OLLAMA_OPTIONS = {
    "temperature": 0.30,
    "num_predict": 260,
    "num_ctx": 2048,
}


def _pick_recommended_model(models: List[str]) -> str:
    for prefix in PREFERRED_MODEL_PREFIXES:
        for m in models:
            if m.lower().startswith(prefix):
                return m
    return models[0] if models else "qwen2.5:7b"


def check_ollama_status(base_url: str = OLLAMA_BASE_URL) -> Dict[str, Any]:
    """Query local Ollama server for availability and installed models."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = httpx.get(url, timeout=2.0)
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return {
            "online": True,
            "models": models,
            "recommended_model": _pick_recommended_model(models),
            "url": base_url,
            "error": None if models else "Ollama açık ancak henüz model indirilmemiş.",
        }
    except (httpx.ConnectError, httpx.ConnectTimeout):
        return {
            "online": False,
            "models": [],
            "recommended_model": "qwen2.5:7b",
            "url": base_url,
            "error": "Yerel Ollama sunucusu (11434) çalışmıyor.",
        }
    except Exception as exc:
        return {
            "online": False,
            "models": [],
            "recommended_model": "qwen2.5:7b",
            "url": base_url,
            "error": f"Ollama bağlantı hatası: {exc}",
        }


def build_poker_coach_context(
    table: PokerTable,
    hero_seat: int,
    coach_advice: Optional[Dict[str, Any]],
    hand_analysis: Optional[Dict[str, Any]],
    opponent_models: Dict[int, OpponentModel],
) -> str:
    """Build a compact, number-grounded Turkish system prompt for fast GPU inference."""
    hero = table.seats[hero_seat]
    hero_cards = " ".join(cards_to_strs(hero.hole_cards)) if hero.hole_cards else "Yok"
    board_str = " ".join(cards_to_strs(table.board)) if table.board else "Henüz açılmadı (Preflop)"
    pos = table.hand_positions.get(hero_seat, "?")

    lines: List[str] = [
        "Sen profesyonel bir No-Limit Texas Hold'em koçusun. Türkçe, net ve öz cevap ver.",
        "TERİMLER: GTO = Oyun Teorisi Optimali (Game Theory Optimal), EV = Beklenen Değer, MDF = Minimum Savunma Frekansı.",
        "KURAL: Sadece aşağıdaki gerçek kartları ve hesaplanmış rakamları kullan; sayı uydurma. En fazla 4-5 kısa cümle veya 3 kısa maddeyle yanıtla.",
        "",
        "=== MEVCUT EL BİLGİSİ ===",
        f"Format: {'1v1 Heads-Up' if table.mode == 'heads_up' else '6-Max'} | Blind: {table.small_blind}/{table.big_blind} | El #{table.hand_number}",
        f"Aşama: {table.phase.upper()} | Pozisyon: {pos} | Stack: {hero.chips} | Kartlar: {hero_cards} | Board: {board_str} | Pot: {table.pot}",
    ]

    act_lines = [ev.description for ev in table.hand_events if ev.kind != "new_hand"]
    if act_lines:
        lines.append("Aksiyonlar: " + " -> ".join(act_lines[-10:]))

    if coach_advice and coach_advice.get("available"):
        lines.append("")
        lines.append("=== HESAPLANMIŞ MATEMATİK & GTO ===")
        lines.append(
            f"El: {coach_advice.get('hand_label')} ({coach_advice.get('hand_tier', '')}) | "
            f"Equity: %{coach_advice.get('equity_pct')} | Pot Oranı: %{coach_advice.get('pot_odds_pct')} | SPR: {coach_advice.get('spr')}"
        )
        outs = coach_advice.get("outs_analysis") or {}
        if outs.get("total_outs", 0) > 0:
            cats = ", ".join(f"{c['name']}: {c['count']}" for c in outs.get("categories", []))
            lines.append(
                f"Out: {outs['total_outs']} ({cats}) | Sonraki Kart: %{outs.get('next_card_pct')} | River: %{outs.get('by_river_pct')}"
            )
        elif outs.get("summary_tr"):
            lines.append(f"Gelişme: {outs['summary_tr']}")

        mev = coach_advice.get("math_ev_breakdown") or {}
        if mev:
            lines.append(f"Saf Matematik EV En İyisi: {mev.get('best_math_label')}")
            lines.append(f"- {mev.get('check_call_label')}: {mev.get('check_call_formula')}")
            for sopt in mev.get("sizing_options", []):
                lines.append(f"- {sopt['label']} ({sopt['amount_chips']} çip): {sopt['ev_chips']:+.1f} çip (Fold %{sopt['fold_equity_pct']})")

        comp = coach_advice.get("math_vs_bot_comparison") or {}
        if comp:
            lines.append(f"Bot GTO Önerisi: {comp.get('bot_pick')} | Farklılık: {comp.get('explanation_tr')}")

        for fac in coach_advice.get("bot_strategy_factors", []):
            if fac["key"] in ("mccfr", "mdf"):
                lines.append(f"- {fac['title']} ({fac['badge']}): {fac['explanation']}")

    if hand_analysis:
        lines.append("")
        lines.append(f"=== EL SONU: Net {hand_analysis.get('hero_net', 0):+d} çip ===")
        for w in hand_analysis.get("winners", []):
            lines.append(f"Kazanan: {w.get('name')} (+{w.get('amount')}, {w.get('hand_detail')})")
        for bt in hand_analysis.get("bot_thoughts", [])[-4:]:
            cards_txt = " ".join(bt.get("hole_cards", []))
            lines.append(
                f"Bot ({bt.get('player_name')} [{cards_txt}] {bt.get('street')}): {bt.get('decision_reason')}"
            )

    opp_lines = []
    for idx, m in opponent_models.items():
        if idx != hero_seat and m.hands > 0:
            hud = m.to_hud_dict()
            opp_lines.append(
                f"{hud['name']} ({hud['hands']} el, {hud['archetype']}, VPIP %{hud['vpip']}, Fold-to-Bet %{hud['fold_to_bet']})"
            )
    if opp_lines:
        lines.append("Rakipler: " + " | ".join(opp_lines))

    return "\n".join(lines)


def chat_with_ollama(
    messages: List[Dict[str, str]],
    system_prompt: str,
    model: str,
    base_url: str = OLLAMA_BASE_URL,
) -> str:
    """Send a synchronous chat completion request to the local Ollama server."""
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "keep_alive": "30m",
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        "options": _OLLAMA_OPTIONS,
    }
    try:
        resp = httpx.post(url, json=payload, timeout=60.0)
        if resp.status_code == 404:
            raise RuntimeError(
                f"'{model}' modeli Ollama'da bulunamadı. Terminalde 'ollama pull {model}' çalıştırın."
            )
        resp.raise_for_status()
        data = resp.json()
        content = (data.get("message") or {}).get("content", "").strip()
        if not content:
            raise RuntimeError("Ollama boş yanıt döndürdü.")
        return content
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise RuntimeError(
            "Yerel Ollama sunucusuna bağlanılamadı. Ollama uygulamasının açık olduğundan emin olun."
        ) from exc
    except httpx.TimeoutException as exc:
        raise RuntimeError("Ollama yanıt süresi doldu (60s). Daha kısa bir soru veya daha hafif model deneyebilirsiniz.") from exc


def stream_chat_with_ollama(
    messages: List[Dict[str, str]],
    system_prompt: str,
    model: str,
    base_url: str = OLLAMA_BASE_URL,
) -> Iterator[str]:
    """Stream tokens live from the local Ollama server as NDJSON chunks arrive."""
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": True,
        "keep_alive": "30m",
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        "options": _OLLAMA_OPTIONS,
    }
    timeout = httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)
    try:
        with httpx.stream("POST", url, json=payload, timeout=timeout) as resp:
            if resp.status_code == 404:
                yield f"\n[Hata: '{model}' modeli Ollama'da bulunamadı. 'ollama pull {model}' çalıştırın.]"
                return
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = (chunk.get("message") or {}).get("content", "")
                if text:
                    yield text
                if chunk.get("done"):
                    break
    except (httpx.ConnectError, httpx.ConnectTimeout):
        yield "\n[Hata: Yerel Ollama sunucusuna bağlanılamadı.]"
    except httpx.TimeoutException:
        yield "\n[Hata: Ollama yanıt süresi doldu.]"
