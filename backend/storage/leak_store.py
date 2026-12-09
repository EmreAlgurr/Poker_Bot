"""Persistent EV-based Leak Finder & Blunder Tracker (0% Rake)."""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def classify_ev_loss(ev_loss_bb: float, ev_loss_pot_pct: float) -> Optional[str]:
    """Classify a decision's EV loss into 'blunder', 'mistake', or None (acceptable).

    Calibrated 0%-rake poker thresholds:
      - BLUNDER : >= 2.5 BB lost  OR  (>= 15% of pot lost AND >= 1.0 BB)
      - MISTAKE : >= 1.0 BB lost  OR  (>= 8% of pot lost AND >= 0.6 BB)
    """
    if ev_loss_bb >= 2.5 or (ev_loss_pot_pct >= 15.0 and ev_loss_bb >= 1.0):
        return "blunder"
    if ev_loss_bb >= 1.0 or (ev_loss_pot_pct >= 8.0 and ev_loss_bb >= 0.6):
        return "mistake"
    return None


def classify_gto_deviation(chosen_prob_pct: float, best_prob_pct: float) -> Optional[str]:
    """Classify a decision by how strongly it deviates from our v6.1 GTO Pro policy (0-100 scale).

    - BLUNDER : chosen action < 10% GTO freq AND best action >= 60% (or gap >= 75%)
    - MISTAKE : chosen action < 22% GTO freq AND best action >= 48% (or gap >= 50%)
    """
    gap = float(best_prob_pct) - float(chosen_prob_pct)
    if (chosen_prob_pct < 10.0 and best_prob_pct >= 60.0) or gap >= 75.0:
        return "blunder"
    if (chosen_prob_pct < 22.0 and best_prob_pct >= 48.0) or gap >= 50.0:
        return "mistake"
    return None


class LeakStore:
    """Thread-safe disk persistence for live table EV Blunders, Mistakes, and Deep Solver analyses."""

    def __init__(self, file_path: str, max_leaks: int = 400):
        self.file_path = file_path
        self.max_leaks = max_leaks
        self._lock = threading.Lock()
        self._leaks: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.file_path):
            return
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                self._leaks = raw
            elif isinstance(raw, dict):
                self._leaks = list(raw.get("leaks", []))
        except Exception:
            self._leaks = []

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        tmp = self.file_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"leaks": self._leaks}, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.file_path)

    def record_leak(
        self,
        hand_number: int,
        street: str,
        hero_pos: str,
        villain_pos: Optional[str],
        hero_is_ip: bool,
        hero_cards: List[str],
        board: List[str],
        hand_label: str,
        pot: int,
        to_call: int,
        eff_stack: int,
        big_blind: int,
        user_action: str,
        best_action: str,
        chosen_ev_chips: float,
        best_ev_chips: float,
        gto_probs: Dict[str, float],
        equity_pct: float,
        use_gto_policy: bool = False,
        action_timeline: Optional[List[str]] = None,
        seat_states: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Record a leak if v6.1 GTO policy deviation (or EV loss) crosses Mistake/Blunder threshold."""
        ev_loss_chips = max(0.0, float(best_ev_chips) - float(chosen_ev_chips))
        bb = max(1, int(big_blind))
        ev_loss_bb = round(ev_loss_chips / bb, 2)
        ev_loss_pot_pct = round((ev_loss_chips / max(1.0, float(pot))) * 100.0, 1)

        if use_gto_policy and gto_probs:
            chosen_p = float(gto_probs.get(user_action, 0.0))
            best_p = float(max(gto_probs.values()))
            severity = classify_gto_deviation(chosen_p, best_p)
        else:
            severity = classify_ev_loss(ev_loss_bb, ev_loss_pot_pct)
        if severity is None:
            return None

        entry = {
            "id": uuid.uuid4().hex[:10],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "hand_number": int(hand_number),
            "street": street,
            "hero_pos": hero_pos,
            "villain_pos": villain_pos,
            "hero_is_ip": bool(hero_is_ip),
            "hero_cards": list(hero_cards),
            "board": list(board),
            "hand_label": hand_label,
            "pot": int(pot),
            "to_call": int(to_call),
            "eff_stack": int(eff_stack),
            "big_blind": bb,
            "user_action": user_action,
            "best_action": best_action,
            "chosen_ev_chips": round(float(chosen_ev_chips), 1),
            "best_ev_chips": round(float(best_ev_chips), 1),
            "ev_loss_chips": round(ev_loss_chips, 1),
            "ev_loss_bb": ev_loss_bb,
            "ev_loss_pot_pct": ev_loss_pot_pct,
            "severity": severity,  # "blunder" | "mistake"
            "gto_probs": {k: round(float(v), 1) for k, v in gto_probs.items()},
            "equity_pct": round(float(equity_pct), 1),
            "action_timeline": list(action_timeline or [])[-12:],
            "seat_states": list(seat_states or []),
            "deep_analysis": None,
        }
        with self._lock:
            self._leaks.insert(0, entry)
            if len(self._leaks) > self.max_leaks:
                self._leaks = self._leaks[: self.max_leaks]
            self._save()
        return entry

    def get_leak(self, leak_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for item in self._leaks:
                if item["id"] == leak_id:
                    return dict(item)
        return None

    def attach_deep_analysis(self, leak_id: str, analysis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        with self._lock:
            for item in self._leaks:
                if item["id"] == leak_id:
                    item["deep_analysis"] = analysis
                    self._save()
                    return dict(item)
        return None

    def delete_leak(self, leak_id: str) -> bool:
        with self._lock:
            before = len(self._leaks)
            self._leaks = [x for x in self._leaks if x["id"] != leak_id]
            changed = len(self._leaks) != before
            if changed:
                self._save()
            return changed

    def clear_all(self) -> int:
        with self._lock:
            n = len(self._leaks)
            self._leaks = []
            self._save()
            return n

    def summary_and_list(self, severity: str = "all", street: str = "all", limit: int = 100) -> Dict[str, Any]:
        with self._lock:
            items = list(self._leaks)

        blunders = [x for x in items if x["severity"] == "blunder"]
        mistakes = [x for x in items if x["severity"] == "mistake"]
        total_ev_bb = round(sum(float(x["ev_loss_bb"]) for x in items), 2)
        blunder_ev_bb = round(sum(float(x["ev_loss_bb"]) for x in blunders), 2)

        by_street: Dict[str, Dict[str, Any]] = {}
        by_pos: Dict[str, Dict[str, Any]] = {}
        for x in items:
            st = x["street"]
            if st not in by_street:
                by_street[st] = {"street": st, "count": 0, "blunders": 0, "ev_loss_bb": 0.0}
            by_street[st]["count"] += 1
            if x["severity"] == "blunder":
                by_street[st]["blunders"] += 1
            by_street[st]["ev_loss_bb"] = round(by_street[st]["ev_loss_bb"] + float(x["ev_loss_bb"]), 2)

            pos = x["hero_pos"]
            if pos not in by_pos:
                by_pos[pos] = {"position": pos, "count": 0, "blunders": 0, "ev_loss_bb": 0.0}
            by_pos[pos]["count"] += 1
            if x["severity"] == "blunder":
                by_pos[pos]["blunders"] += 1
            by_pos[pos]["ev_loss_bb"] = round(by_pos[pos]["ev_loss_bb"] + float(x["ev_loss_bb"]), 2)

        filtered = items
        if severity in ("blunder", "mistake"):
            filtered = [x for x in filtered if x["severity"] == severity]
        if street in ("preflop", "flop", "turn", "river"):
            filtered = [x for x in filtered if x["street"] == street]

        return {
            "stats": {
                "total_leaks": len(items),
                "blunder_count": len(blunders),
                "mistake_count": len(mistakes),
                "total_ev_lost_bb": total_ev_bb,
                "blunder_ev_lost_bb": blunder_ev_bb,
                "thresholds": {
                    "blunder_bb": 2.5,
                    "blunder_pot_pct": 15.0,
                    "mistake_bb": 1.0,
                    "mistake_pot_pct": 8.0,
                    "rake_pct": 0.0,
                },
            },
            "by_street": sorted(by_street.values(), key=lambda d: d["ev_loss_bb"], reverse=True),
            "by_position": sorted(by_pos.values(), key=lambda d: d["ev_loss_bb"], reverse=True),
            "leaks": filtered[:limit],
        }
