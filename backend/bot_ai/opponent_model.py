"""Real-time Bayesian opponent modeling for exploitative poker adjustments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class OpponentModel:
    """Tracks session statistics for a player and computes Bayesian-smoothed exploit adjustments."""

    seat_idx: int
    name: str
    hands: int = 0
    vpip_cnt: int = 0
    pfr_cnt: int = 0
    three_bet_cnt: int = 0
    three_bet_opp: int = 0
    cbet_cnt: int = 0
    cbet_opp: int = 0
    fold_to_bet_cnt: int = 0
    faced_bet_cnt: int = 0
    bets_raises: int = 0
    calls: int = 0
    saw_flop_cnt: int = 0
    wtsd_cnt: int = 0
    wsd_cnt: int = 0

    def _smooth(self, count: int, opportunities: int, baseline: float, prior: float = 10.0) -> float:
        return (count + prior * baseline) / (opportunities + prior)

    @property
    def vpip(self) -> float:
        return self._smooth(self.vpip_cnt, self.hands, 0.28, prior=8.0)

    @property
    def pfr(self) -> float:
        return self._smooth(self.pfr_cnt, self.hands, 0.20, prior=8.0)

    @property
    def three_bet(self) -> float:
        return self._smooth(self.three_bet_cnt, self.three_bet_opp, 0.08, prior=10.0)

    @property
    def fold_to_bet(self) -> float:
        return self._smooth(self.fold_to_bet_cnt, self.faced_bet_cnt, 0.42, prior=10.0)

    @property
    def aggression_factor(self) -> float:
        # Smoothed AF = (bets+raises) / calls
        return (self.bets_raises + 3.0) / (self.calls + 2.0)

    def archetype_tr(self) -> str:
        if self.hands < 3:
            return "Veri Toplanıyor"
        v = self.vpip
        f = self.fold_to_bet
        af = self.aggression_factor
        if f >= 0.56:
            return "Çok Fold Ediyor (Nit)"
        if v >= 0.44 and f <= 0.30:
            return "Calling Station"
        if v >= 0.38 and af >= 2.1:
            return "Agresif (LAG)"
        if v <= 0.21 and af >= 1.5:
            return "Sıkı/Agresif (TAG)"
        if v <= 0.22:
            return "Sıkı/Pasif"
        return "Dengeli"

    def get_exploit_modifiers(self) -> Dict[str, Any]:
        """Compute multipliers to exploit this player's tendencies."""
        f = self.fold_to_bet
        v = self.vpip
        af = self.aggression_factor

        bluff_mult = 1.0
        value_thinness = 0.0  # negative = value bet thinner
        call_looseness = 0.0  # positive = call wider vs bluffs
        fold_equity_bonus = 0.0
        notes = []

        if self.hands >= 3:
            if f > 0.50:
                delta = min(0.25, f - 0.42)
                bluff_mult += delta * 2.2
                fold_equity_bonus += delta * 0.7
                notes.append(f"Rakip sık fold ediyor (%{int(f*100)}) -> blöf sıklığı artırıldı")
            elif f < 0.33 and v > 0.36:
                bluff_mult -= 0.35
                value_thinness -= 0.06
                notes.append(f"Rakip Calling Station (VPIP %{int(v*100)}) -> blöf azaltıldı, ince value bet açıldı")

            if af > 2.4:
                call_looseness += 0.05
                notes.append(f"Rakip çok agresif (AF {af:.1f}) -> bluff-catch eşiği genişletildi")
            elif af < 0.85 and self.bets_raises + self.calls >= 6:
                call_looseness -= 0.05
                notes.append("Rakip pasif -> büyük bahislerine saygı duyuluyor")

        return {
            "bluff_mult": max(0.45, min(1.75, bluff_mult)),
            "value_thinness": value_thinness,
            "call_looseness": call_looseness,
            "fold_equity_bonus": fold_equity_bonus,
            "note": "; ".join(notes) if notes else "Standart GTO dengesi kullanılıyor",
        }

    def to_hud_dict(self) -> Dict[str, Any]:
        raw_vpip = round((self.vpip_cnt / self.hands) * 100) if self.hands > 0 else 0
        raw_pfr = round((self.pfr_cnt / self.hands) * 100) if self.hands > 0 else 0
        raw_3b = round((self.three_bet_cnt / self.three_bet_opp) * 100) if self.three_bet_opp > 0 else 0
        raw_ftb = round((self.fold_to_bet_cnt / self.faced_bet_cnt) * 100) if self.faced_bet_cnt > 0 else 0
        raw_af = round(self.bets_raises / max(1, self.calls), 2) if (self.bets_raises + self.calls) > 0 else 0.0
        return {
            "seat_idx": self.seat_idx,
            "name": self.name,
            "hands": self.hands,
            "vpip": raw_vpip,
            "pfr": raw_pfr,
            "three_bet": raw_3b,
            "fold_to_bet": raw_ftb,
            "af": raw_af,
            "archetype": self.archetype_tr(),
        }
