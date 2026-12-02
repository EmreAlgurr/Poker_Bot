"""Fast bitmask 5/6/7-card Texas Hold'em hand evaluator with 8192-entry lookup tables."""

from __future__ import annotations

from typing import List, Sequence, Tuple

from .cards import RANK_NAMES_TR, RANK_PLURAL_TR, RANKS

CATEGORY_NAMES_TR = [
    "Yüksek Kart",
    "Bir Çift",
    "İki Çift",
    "Üçlü (Set)",
    "Kent (Straight)",
    "Floş (Flush)",
    "Full House",
    "Kare (Four of a Kind)",
    "Sıralı Floş (Straight Flush)",
]

# Precompute 13-bit lookup tables (0..8191)
_POPCOUNT: List[int] = [0] * 8192
_HIGHEST_BIT: List[int] = [-1] * 8192
_STRAIGHT_HIGH: List[int] = [-1] * 8192
_TOP5_SCORE: List[int] = [0] * 8192

for _mask in range(1, 8192):
    _POPCOUNT[_mask] = _mask.bit_count()
    _HIGHEST_BIT[_mask] = _mask.bit_length() - 1

    # Top up to 5 ranks packed into 20 bits (4 bits per rank)
    _m = _mask
    _score = 0
    for _shift in (16, 12, 8, 4, 0):
        if _m == 0:
            break
        _r = _m.bit_length() - 1
        _score |= _r << _shift
        _m ^= 1 << _r
    _TOP5_SCORE[_mask] = _score

    # Check straights from Ace-high (T-J-Q-K-A) down to 6-high, then wheel (A-2-3-4-5)
    _sh = -1
    for _high in range(12, 3, -1):
        _window = 0x1F << (_high - 4)
        if (_mask & _window) == _window:
            _sh = _high
            break
    if _sh == -1 and (_mask & 0b1000000001111) == 0b1000000001111:
        _sh = 3  # 5-high straight (wheel)
    _STRAIGHT_HIGH[_mask] = _sh


def evaluate_cards(cards: Sequence[int]) -> int:
    """Evaluate 5, 6, or 7 cards into a strictly ordered integer score.

    Higher score strictly means a stronger poker hand.
    Encoding: (category << 20) | subscore
    Categories: 0=High Card .. 8=Straight Flush.
    """
    popcount = _POPCOUNT
    highest_bit = _HIGHEST_BIT
    straight_high = _STRAIGHT_HIGH

    s0 = s1 = s2 = s3 = 0
    b1 = b2 = b3 = b4 = 0

    for c in cards:
        bit = 1 << (c >> 2)
        su = c & 3
        if su == 0:
            s0 |= bit
        elif su == 1:
            s1 |= bit
        elif su == 2:
            s2 |= bit
        else:
            s3 |= bit

        b4 |= b3 & bit
        b3 |= b2 & bit
        b2 |= b1 & bit
        b1 |= bit

    flush_mask = 0
    if popcount[s0] >= 5:
        flush_mask = s0
    elif popcount[s1] >= 5:
        flush_mask = s1
    elif popcount[s2] >= 5:
        flush_mask = s2
    elif popcount[s3] >= 5:
        flush_mask = s3

    if flush_mask:
        sf = straight_high[flush_mask]
        if sf >= 0:
            return (8 << 20) | sf

    if b4:
        q = highest_bit[b4]
        k = highest_bit[b1 ^ (1 << q)]
        return (7 << 20) | (q << 16) | (k << 12)

    trips = b3 ^ b4
    pairs = b2 ^ b3

    if trips:
        t = highest_bit[trips]
        pair_cand = pairs | (trips ^ (1 << t))
        if pair_cand:
            p = highest_bit[pair_cand]
            return (6 << 20) | (t << 16) | (p << 12)

    if flush_mask:
        return (5 << 20) | _TOP5_SCORE[flush_mask]

    st = straight_high[b1]
    if st >= 0:
        return (4 << 20) | st

    if trips:
        t = highest_bit[trips]
        rem = b1 ^ (1 << t)
        k0 = highest_bit[rem]
        k1 = highest_bit[rem ^ (1 << k0)] if rem ^ (1 << k0) else 0
        return (3 << 20) | (t << 16) | (k0 << 12) | (k1 << 8)

    if pairs:
        if popcount[pairs] >= 2:
            hp = highest_bit[pairs]
            lp = highest_bit[pairs ^ (1 << hp)]
            rem = b1 ^ (1 << hp) ^ (1 << lp)
            k0 = highest_bit[rem] if rem else 0
            return (2 << 20) | (hp << 16) | (lp << 12) | (k0 << 8)
        p = highest_bit[pairs]
        rem = b1 ^ (1 << p)
        k0 = highest_bit[rem]
        rem1 = rem ^ (1 << k0)
        k1 = highest_bit[rem1] if rem1 else 0
        rem2 = rem1 ^ (1 << k1) if k1 >= 0 and rem1 else 0
        k2 = highest_bit[rem2] if rem2 else 0
        return (1 << 20) | (p << 16) | (k0 << 12) | (k1 << 8) | (k2 << 4)

    return _TOP5_SCORE[b1]


def evaluate_7(cards: Sequence[int]) -> int:
    """Evaluate 7 cards (alias to evaluate_cards)."""
    return evaluate_cards(cards)


def evaluate_6(cards: Sequence[int]) -> int:
    """Evaluate 6 cards (alias to evaluate_cards)."""
    return evaluate_cards(cards)


def evaluate_5(cards: Sequence[int]) -> int:
    """Evaluate 5 cards (alias to evaluate_cards)."""
    return evaluate_cards(cards)


def score_category(score: int) -> int:
    return score >> 20


def evaluate_with_description(cards: Sequence[int]) -> Tuple[int, str, str, List[str]]:
    """Return (score, category_name_tr, detail_tr, key_ranks)."""
    score = evaluate_cards(cards)
    cat = score >> 20
    sub = score & 0xFFFFF
    r0 = (sub >> 16) & 0xF
    r1 = (sub >> 12) & 0xF
    r2 = (sub >> 8) & 0xF
    cat_name = CATEGORY_NAMES_TR[cat]

    if cat == 8:
        if sub == 12:
            detail = "Royal Floş!"
        else:
            detail = f"Sıralı Floş ({RANK_NAMES_TR[sub]} Yüksek)"
        return score, cat_name, detail, [RANKS[sub]]
    if cat == 7:
        detail = f"Kare {RANK_PLURAL_TR[r0]}"
        return score, cat_name, detail, [RANKS[r0], RANKS[r1]]
    if cat == 6:
        detail = f"Full House ({RANK_PLURAL_TR[r0]} üzerine {RANK_PLURAL_TR[r1]})"
        return score, cat_name, detail, [RANKS[r0], RANKS[r1]]
    if cat == 5:
        detail = f"Floş ({RANK_NAMES_TR[r0]} Yüksek)"
        return score, cat_name, detail, [RANKS[r0]]
    if cat == 4:
        detail = f"Kent ({RANK_NAMES_TR[sub]} Yüksek)"
        return score, cat_name, detail, [RANKS[sub]]
    if cat == 3:
        detail = f"Üçlü {RANK_PLURAL_TR[r0]}"
        return score, cat_name, detail, [RANKS[r0]]
    if cat == 2:
        detail = f"İki Çift ({RANK_PLURAL_TR[r0]} ve {RANK_PLURAL_TR[r1]})"
        return score, cat_name, detail, [RANKS[r0], RANKS[r1]]
    if cat == 1:
        detail = f"Bir Çift {RANK_PLURAL_TR[r0]}"
        return score, cat_name, detail, [RANKS[r0]]

    detail = f"Yüksek Kart {RANK_NAMES_TR[r0]}"
    return score, cat_name, detail, [RANKS[r0]]
