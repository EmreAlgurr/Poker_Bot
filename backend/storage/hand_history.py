"""Thread-safe JSON persistence for completed poker hands and replay logs."""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List, Optional


class HandHistoryStore:
    """Stores up to `max_hands` completed hands in a JSON file (newest first)."""

    def __init__(self, file_path: str, max_hands: int = 200):
        self.file_path = file_path
        self.max_hands = max_hands
        self._lock = threading.Lock()
        self._hands: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self._hands = data[: self.max_hands]
            except (OSError, json.JSONDecodeError):
                self._hands = []

    def _persist(self) -> None:
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        tmp_path = self.file_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._hands, f, ensure_ascii=False)
        os.replace(tmp_path, self.file_path)

    def save_hand(self, record: Dict[str, Any]) -> None:
        with self._lock:
            self._hands.insert(0, record)
            if len(self._hands) > self.max_hands:
                self._hands = self._hands[: self.max_hands]
            self._persist()

    def list_hands(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            summaries: List[Dict[str, Any]] = []
            for h in self._hands[:limit]:
                hero_entry = next((p for p in h.get("players", []) if p.get("is_human")), None)
                summaries.append(
                    {
                        "hand_id": h["hand_id"],
                        "timestamp": h["timestamp"],
                        "hand_number": h.get("hand_number", 0),
                        "mode": h.get("mode", "heads_up"),
                        "blinds": h.get("blinds", "5/10"),
                        "board": h.get("board", []),
                        "pot": h.get("total_pot", 0),
                        "hero_cards": hero_entry.get("hole_cards", []) if hero_entry else [],
                        "hero_net": hero_entry.get("net_delta", 0) if hero_entry else 0,
                        "winners": h.get("winners", []),
                        "won_without_showdown": h.get("won_without_showdown", False),
                    }
                )
            return summaries

    def get_hand(self, hand_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for h in self._hands:
                if h.get("hand_id") == hand_id:
                    return h
            return None

    def clear(self) -> None:
        with self._lock:
            self._hands = []
            self._persist()
