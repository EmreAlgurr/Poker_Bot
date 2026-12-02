"""169-hand strength ranking and position-aware GTO preflop range logic."""

from __future__ import annotations

from typing import Dict, Tuple

from poker_engine.cards import RANKS, all_canonical_hands

_RANK_IDX = {ch: i for i, ch in enumerate(RANKS)}


def _raw_hand_score(hand_key: str) -> float:
    """Compute a Chen/equity calibrated playability score for a canonical hand."""
    r1 = _RANK_IDX[hand_key[0]]
    r2 = _RANK_IDX[hand_key[1]]
    suited = len(hand_key) == 3 and hand_key[2] == "s"
    is_pair = len(hand_key) == 2

    # Base value from high card (0..12 -> 1..10 scale)
    high_val = {
        12: 10.0, 11: 8.0, 10: 7.0, 9: 6.0, 8: 5.0,
        7: 4.5, 6: 4.0, 5: 3.5, 4: 3.0, 3: 2.5,
        2: 2.0, 1: 1.5, 0: 1.0,
    }[r1]

    if is_pair:
        score = max(5.0, high_val * 2.0)
        if r1 == 3:  # 55
            score += 0.5
        return score

    score = high_val
    if suited:
        score += 2.2
    gap = r1 - r2 - 1
    if gap == 0:
        score += 0.4
    elif gap == 1:
        score -= 1.0
    elif gap == 2:
        score -= 2.0
    elif gap == 3:
        score -= 4.0
    else:
        score -= 5.0

    # Straight bonus for low-to-mid connected cards without big cards
    if gap <= 1 and r1 < 10:
        score += 1.0
    # Slight Broadway synergy
    if r1 >= 8 and r2 >= 8:
        score += 0.6
    # Ace-low suited wheel bonus
    if r1 == 12 and suited and r2 <= 3:
        score += 0.8
    return score


_ALL_169 = all_canonical_hands()
_RAW_SCORES = {h: _raw_hand_score(h) for h in _ALL_169}
_SORTED_169 = sorted(_ALL_169, key=lambda h: _RAW_SCORES[h])

# Percentile in [0.0, 1.0], where 1.0 is AA and 0.0 is weakest trash (32o/72o)
HAND_PERCENTILE: Dict[str, float] = {
    h: idx / (len(_SORTED_169) - 1) for idx, h in enumerate(_SORTED_169)
}

# Explicit top tier overrides so premium ordering is crisp
_PREMIUM_OVERRIDE = {
    "AA": 1.00, "KK": 0.994, "QQ": 0.988, "AKs": 0.982, "JJ": 0.976,
    "AQs": 0.970, "KQs": 0.964, "AKo": 0.958, "TT": 0.952, "AJs": 0.945,
    "KJs": 0.938, "ATs": 0.930, "99": 0.923, "AQo": 0.916, "QJs": 0.910,
}
HAND_PERCENTILE.update(_PREMIUM_OVERRIDE)

# Bucket 0..19 for MCCFR preflop abstraction
HAND_BUCKET_20: Dict[str, int] = {
    h: min(19, int(HAND_PERCENTILE[h] * 20)) for h in _ALL_169
}


def hand_strength_percentile(hand_key: str) -> float:
    return HAND_PERCENTILE.get(hand_key, 0.25)


def hand_preflop_bucket(hand_key: str) -> int:
    return HAND_BUCKET_20.get(hand_key, 4)


def _is_suited_connector_or_broadway(hand_key: str) -> bool:
    if len(hand_key) != 3:
        return False
    r1 = _RANK_IDX[hand_key[0]]
    r2 = _RANK_IDX[hand_key[1]]
    return hand_key[2] == "s" and ((r1 - r2 <= 2 and r2 >= 2) or r1 == 12)


def get_preflop_gto_probs(
    hand_key: str,
    position: str,
    facing_raises: int,
    num_active: int,
    effective_bb: float,
    pot_bb: float,
    to_call_bb: float,
) -> Tuple[Dict[str, float], float]:
    """Return (action_probs {fold, call, raise}, suggested_raise_size_bb)."""
    pct = hand_strength_percentile(hand_key)
    is_hu = num_active <= 2
    playable_suited = _is_suited_connector_or_broadway(hand_key)

    # Short stack (< 16 BB) push/fold tendencies
    if effective_bb < 16.0:
        if facing_raises == 0:
            open_cutoff = 0.42 if is_hu else 0.72
            if pct >= open_cutoff:
                return {"fold": 0.02, "call": 0.08, "raise": 0.90}, effective_bb
            return {"fold": 0.90, "call": 0.05, "raise": 0.05}, 2.2
        else:
            call_cutoff = 0.62 if is_hu else 0.80
            if pct >= call_cutoff:
                return {"fold": 0.04, "call": 0.36, "raise": 0.60}, effective_bb
            return {"fold": 0.92, "call": 0.06, "raise": 0.02}, effective_bb

    # 1. Unopened pot (or limped pot facing_raises == 0)
    if facing_raises == 0:
        if is_hu:
            # HU SB/BTN opens ~82%; BB checks or raises vs SB limp
            if "SB" in position or "BTN" in position:
                rfi_cutoff = 0.22
                open_size = 2.3
            else:
                # BB facing SB limp
                rfi_cutoff = 0.64
                open_size = 3.5
        else:
            cutoff_map = {
                "UTG": 0.82,
                "HJ": 0.75,
                "CO": 0.66,
                "BTN": 0.50,
                "SB": 0.54,
                "BB": 0.68,
            }
            rfi_cutoff = cutoff_map.get(position, 0.68)
            open_size = 2.5 if position != "SB" else 3.0

        # If BB has option to check (to_call == 0), never fold!
        can_check = to_call_bb <= 0.01
        if pct >= rfi_cutoff:
            # Strong hands raise with high frequency
            raise_p = min(0.96, 0.68 + (pct - rfi_cutoff) * 1.4)
            if can_check:
                return {"fold": 0.0, "call": 1.0 - raise_p, "raise": raise_p}, open_size
            return {"fold": max(0.0, 0.12 - (pct - rfi_cutoff)), "call": 0.08, "raise": raise_p}, open_size
        elif pct >= rfi_cutoff - 0.10:
            if can_check:
                return {"fold": 0.0, "call": 0.75, "raise": 0.25}, open_size
            # Occasional SB/BTN open with suited connectors
            r_freq = 0.35 if playable_suited else 0.18
            c_freq = 0.22 if is_hu else 0.05
            return {"fold": max(0.0, 1.0 - r_freq - c_freq), "call": c_freq, "raise": r_freq}, open_size
        else:
            if can_check:
                return {"fold": 0.0, "call": 0.94, "raise": 0.06}, open_size
            return {"fold": 0.92, "call": 0.04, "raise": 0.04}, open_size

    # 2. Facing 1 Raise (RFI)
    if facing_raises == 1:
        three_bet_val_cutoff = 0.88 if is_hu else 0.92
        three_bet_bluff_low = 0.55 if is_hu else 0.68
        if position == "BB":
            call_cutoff = 0.24 if is_hu else 0.42
        elif position == "BTN":
            call_cutoff = 0.56
        elif position == "SB":
            call_cutoff = 0.68  # 3-bet or fold mostly from SB
        else:
            call_cutoff = 0.70

        three_bet_size = max(7.5, to_call_bb * 3.1 + 1.0)
        if position in ("SB", "BB"):
            three_bet_size = max(9.0, to_call_bb * 3.5 + 1.0)

        # Pot odds adjustment if open size is huge
        size_penalty = max(0.0, (to_call_bb - 3.0) * 0.035)
        adj_call_cutoff = min(0.92, call_cutoff + size_penalty)

        if pct >= three_bet_val_cutoff:
            return {"fold": 0.0, "call": 0.16, "raise": 0.84}, three_bet_size
        if three_bet_bluff_low <= pct < three_bet_val_cutoff and playable_suited:
            return {"fold": 0.15, "call": 0.48, "raise": 0.37}, three_bet_size
        if pct >= adj_call_cutoff:
            return {"fold": 0.10, "call": 0.78, "raise": 0.12}, three_bet_size
        if to_call_bb <= 2.2 and position == "BB" and pct >= adj_call_cutoff - 0.12:
            return {"fold": 0.32, "call": 0.62, "raise": 0.06}, three_bet_size
        return {"fold": 0.90, "call": 0.07, "raise": 0.03}, three_bet_size

    # 3. Facing 3-Bet (facing_raises == 2)
    if facing_raises == 2:
        four_bet_cutoff = 0.955 if not is_hu else 0.93
        call_cutoff = 0.82 if not is_hu else 0.70
        four_bet_size = max(21.0, to_call_bb * 2.45)

        if pct >= four_bet_cutoff:
            return {"fold": 0.0, "call": 0.18, "raise": 0.82}, four_bet_size
        if pct >= call_cutoff:
            return {"fold": 0.12, "call": 0.74, "raise": 0.14}, four_bet_size
        if playable_suited and pct >= call_cutoff - 0.10 and to_call_bb <= 11.0:
            return {"fold": 0.55, "call": 0.30, "raise": 0.15}, four_bet_size
        return {"fold": 0.93, "call": 0.05, "raise": 0.02}, four_bet_size

    # 4. Facing 4-Bet+ (facing_raises >= 3)
    if pct >= 0.98:  # AA, KK, QQ, AKs
        return {"fold": 0.0, "call": 0.25, "raise": 0.75}, effective_bb
    if pct >= 0.945:  # JJ, AKo, AQs
        return {"fold": 0.25, "call": 0.55, "raise": 0.20}, effective_bb
    return {"fold": 0.96, "call": 0.03, "raise": 0.01}, effective_bb
