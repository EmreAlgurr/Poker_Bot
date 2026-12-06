"""Persistent JSON store for Study Drill history, Live Table Mistakes, and Leak Analytics."""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class StudyMistakeStore:
    """Thread-safe disk persistence for study drill results and live game mistakes."""

    def __init__(self, file_path: str, max_mistakes: int = 300, max_attempts: int = 1000):
        self.file_path = file_path
        self.max_mistakes = max_mistakes
        self.max_attempts = max_attempts
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = {
            "attempts": [],
            "mistakes": [],
        }
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.file_path):
            return
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                self._data["attempts"] = list(raw.get("attempts", []))
                self._data["mistakes"] = list(raw.get("mistakes", []))
        except Exception:
            self._data = {"attempts": [], "mistakes": []}

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        tmp = self.file_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.file_path)

    def record_drill_attempt(
        self,
        spot_id: str,
        title: str,
        mode: str,
        hero_pos: str,
        villain_pos: Optional[str],
        user_action: str,
        best_action: str,
        probs: Dict[str, int],
        is_correct: bool,
        hero_cards: List[str],
        board: Optional[List[str]] = None,
        hand_key: Optional[str] = None,
        hand_detail: Optional[str] = None,
        pot: Optional[int] = None,
        to_call: Optional[int] = None,
        facing_bet: Optional[bool] = None,
        can_call: bool = True,
        action_context: str = "",
        evs: Optional[Dict[str, float]] = None,
        module_id: Optional[str] = None,
        review_mistake_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record a drill attempt; save mistake if wrong, or mark resolved if reviewed correctly."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            attempt = {
                "id": uuid.uuid4().hex[:10],
                "timestamp": now,
                "spot_id": spot_id,
                "module_id": module_id,
                "title": title,
                "mode": mode,
                "hero_pos": hero_pos,
                "villain_pos": villain_pos,
                "user_action": user_action,
                "best_action": best_action,
                "is_correct": bool(is_correct),
                "hand_key": hand_key,
            }
            self._data["attempts"].append(attempt)
            if len(self._data["attempts"]) > self.max_attempts:
                self._data["attempts"] = self._data["attempts"][-self.max_attempts :]

            resolved_id = None
            created_mistake_id = None

            if review_mistake_id:
                for m in self._data["mistakes"]:
                    if m["id"] == review_mistake_id:
                        m["review_count"] = int(m.get("review_count", 0)) + 1
                        if is_correct:
                            m["resolved"] = True
                            m["resolved_at"] = now
                            resolved_id = review_mistake_id
                        break
            elif not is_correct:
                created_mistake_id = uuid.uuid4().hex[:10]
                mistake = {
                    "id": created_mistake_id,
                    "source": "drill",
                    "timestamp": now,
                    "spot_id": spot_id,
                    "module_id": module_id,
                    "title": title,
                    "mode": mode,
                    "hero_pos": hero_pos,
                    "villain_pos": villain_pos,
                    "action_context": action_context,
                    "can_call": can_call,
                    "facing_bet": facing_bet,
                    "hero_cards": list(hero_cards),
                    "board": list(board) if board else [],
                    "hand_key": hand_key,
                    "hand_detail": hand_detail,
                    "pot": pot,
                    "to_call": to_call,
                    "user_action": user_action,
                    "best_action": best_action,
                    "probs": {k: int(round(v)) for k, v in probs.items()},
                    "evs": evs,
                    "resolved": False,
                    "review_count": 0,
                }
                self._data["mistakes"].insert(0, mistake)
                if len(self._data["mistakes"]) > self.max_mistakes:
                    self._data["mistakes"] = self._data["mistakes"][: self.max_mistakes]

            self._save()
            return {
                "attempt_id": attempt["id"],
                "created_mistake_id": created_mistake_id,
                "resolved_mistake_id": resolved_id,
            }

    def record_game_mistake(
        self,
        hand_number: int,
        street: str,
        hero_pos: str,
        villain_pos: Optional[str],
        hero_cards: List[str],
        board: List[str],
        hand_label: str,
        pot: int,
        to_call: int,
        can_call: bool,
        user_action: str,
        best_action: str,
        probs: Dict[str, float],
        action_context: str,
    ) -> str:
        """Auto-save a clear GTO mistake made during live table play."""
        now = datetime.now(timezone.utc).isoformat()
        probs_int = {k: int(round(v)) for k, v in probs.items()}
        diff = 100 - sum(probs_int.values())
        if probs_int:
            tk = max(probs_int.items(), key=lambda kv: kv[1])[0]
            probs_int[tk] = max(0, probs_int[tk] + diff)

        mid = uuid.uuid4().hex[:10]
        street_tr = {"preflop": "Preflop", "flop": "Flop", "turn": "Turn", "river": "River"}.get(street, street)
        title = f"Masa El #{hand_number} · {hero_pos} ({street_tr})"
        mistake = {
            "id": mid,
            "source": "game",
            "timestamp": now,
            "spot_id": f"game_{street}_{hero_pos.lower()}",
            "module_id": None,
            "title": title,
            "mode": street,
            "hero_pos": hero_pos,
            "villain_pos": villain_pos,
            "action_context": action_context,
            "can_call": can_call,
            "facing_bet": to_call > 0,
            "hero_cards": list(hero_cards),
            "board": list(board),
            "hand_key": hand_label if street == "preflop" else None,
            "hand_detail": hand_label,
            "pot": pot,
            "to_call": to_call,
            "user_action": user_action,
            "best_action": best_action,
            "probs": probs_int,
            "evs": None,
            "resolved": False,
            "review_count": 0,
        }
        with self._lock:
            self._data["mistakes"].insert(0, mistake)
            if len(self._data["mistakes"]) > self.max_mistakes:
                self._data["mistakes"] = self._data["mistakes"][: self.max_mistakes]
            self._save()
        return mid

    def get_summary_and_mistakes(self, filter_mode: str = "all", limit: int = 80) -> Dict[str, Any]:
        with self._lock:
            attempts = list(self._data["attempts"])
            mistakes = list(self._data["mistakes"])

        total_attempts = len(attempts)
        correct_attempts = sum(1 for a in attempts if a.get("is_correct"))
        overall_acc = round((correct_attempts / total_attempts) * 100.0, 1) if total_attempts > 0 else 0.0

        unresolved = [m for m in mistakes if not m.get("resolved")]
        resolved = [m for m in mistakes if m.get("resolved")]
        game_mistakes_cnt = sum(1 for m in unresolved if m.get("source") == "game")
        drill_mistakes_cnt = sum(1 for m in unresolved if m.get("source") == "drill")

        # Aggregate leaks by (title / spot_id) across unresolved mistakes
        leak_buckets: Dict[str, Dict[str, Any]] = {}
        for m in unresolved:
            key = m.get("spot_id") or m.get("title") or "unknown"
            label = m.get("title", key)
            if m.get("source") == "game":
                key = f"game_{m.get('hero_pos', 'POS')}_{m.get('mode', 'preflop')}"
                label = f"Masa · {m.get('hero_pos', '')} ({str(m.get('mode', '')).title()})"
            if key not in leak_buckets:
                leak_buckets[key] = {
                    "key": key,
                    "label": label,
                    "spot_id": m.get("spot_id"),
                    "module_id": m.get("module_id"),
                    "source": m.get("source"),
                    "mistakes": 0,
                }
            leak_buckets[key]["mistakes"] += 1

        top_leaks = sorted(leak_buckets.values(), key=lambda x: x["mistakes"], reverse=True)[:6]

        if filter_mode == "unresolved":
            filtered = unresolved
        elif filter_mode == "game":
            filtered = [m for m in mistakes if m.get("source") == "game"]
        elif filter_mode == "drill":
            filtered = [m for m in mistakes if m.get("source") == "drill"]
        else:
            filtered = mistakes

        return {
            "stats": {
                "total_attempts": total_attempts,
                "correct_attempts": correct_attempts,
                "accuracy_pct": overall_acc,
                "unresolved_count": len(unresolved),
                "resolved_count": len(resolved),
                "game_mistakes_count": game_mistakes_cnt,
                "drill_mistakes_count": drill_mistakes_cnt,
            },
            "top_leaks": top_leaks,
            "mistakes": filtered[:limit],
        }

    def delete_mistake(self, mistake_id: str) -> bool:
        with self._lock:
            before = len(self._data["mistakes"])
            self._data["mistakes"] = [m for m in self._data["mistakes"] if m["id"] != mistake_id]
            changed = len(self._data["mistakes"]) != before
            if changed:
                self._save()
            return changed

    def clear_resolved(self) -> int:
        with self._lock:
            before = len(self._data["mistakes"])
            self._data["mistakes"] = [m for m in self._data["mistakes"] if not m.get("resolved")]
            removed = before - len(self._data["mistakes"])
            if removed > 0:
                self._save()
            return removed
