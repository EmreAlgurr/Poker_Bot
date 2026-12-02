"""Card representation, deck management, and 169 canonical hand keys."""

from __future__ import annotations

import random
from typing import Iterable, List, Optional, Sequence

# Ranks: 0..12 -> '2'..'A'
RANKS = "23456789TJQKA"
# Suits: 0=clubs, 1=diamonds, 2=hearts, 3=spades
SUITS = "cdhs"

RANK_MAP = {ch: i for i, ch in enumerate(RANKS)}
SUIT_MAP = {ch: i for i, ch in enumerate(SUITS)}

RANK_NAMES_TR = [
    "2'li",
    "3'lü",
    "4'lü",
    "5'li",
    "6'lı",
    "7'li",
    "8'li",
    "9'lu",
    "10'lu",
    "Vale",
    "Kız",
    "Papaz",
    "As",
]

RANK_PLURAL_TR = [
    "2'ler",
    "3'ler",
    "4'ler",
    "5'ler",
    "6'lar",
    "7'ler",
    "8'ler",
    "9'lar",
    "10'lar",
    "Valeler",
    "Kızlar",
    "Papazlar",
    "Aslar",
]


def card_rank(card: int) -> int:
    return card >> 2


def card_suit(card: int) -> int:
    return card & 3


def card_to_str(card: int) -> str:
    """Convert integer card (0..51) to string like 'As' or 'Td'."""
    return RANKS[card >> 2] + SUITS[card & 3]


def str_to_card(s: str) -> int:
    """Convert string like 'As' or 'Td' to integer card (0..51)."""
    if len(s) != 2:
        raise ValueError(f"Invalid card string: {s!r}")
    r = RANK_MAP.get(s[0].upper())
    su = SUIT_MAP.get(s[1].lower())
    if r is None or su is None:
        raise ValueError(f"Invalid card string: {s!r}")
    return (r << 2) | su


def cards_to_strs(cards: Sequence[int]) -> List[str]:
    return [card_to_str(c) for c in cards]


def canonical_hand_key(c1: int, c2: int) -> str:
    """Return one of the 169 canonical starting hand keys (e.g. 'AA', 'AKs', 'AKo')."""
    r1, s1 = c1 >> 2, c1 & 3
    r2, s2 = c2 >> 2, c2 & 3
    if r1 < r2:
        r1, r2 = r2, r1
    if r1 == r2:
        return RANKS[r1] + RANKS[r2]
    suffix = "s" if s1 == s2 else "o"
    return RANKS[r1] + RANKS[r2] + suffix


def all_canonical_hands() -> List[str]:
    """Return all 169 canonical hand keys ordered by rank."""
    hands: List[str] = []
    for r1 in range(12, -1, -1):
        for r2 in range(12, -1, -1):
            if r1 == r2:
                hands.append(RANKS[r1] + RANKS[r2])
            elif r1 > r2:
                hands.append(RANKS[r1] + RANKS[r2] + "s")
            else:
                hands.append(RANKS[r2] + RANKS[r1] + "o")
    return hands


class Deck:
    """Standard 52-card deck with optional RNG seeding and card exclusion."""

    def __init__(self, seed: Optional[int] = None, exclude: Optional[Iterable[int]] = None):
        self._rng = random.Random(seed)
        excluded = set(exclude) if exclude else set()
        self.cards: List[int] = [c for c in range(52) if c not in excluded]
        self._rng.shuffle(self.cards)

    def draw(self, count: int = 1) -> List[int]:
        if count > len(self.cards):
            raise ValueError(f"Cannot draw {count} cards, only {len(self.cards)} left")
        dealt = self.cards[:count]
        del self.cards[:count]
        return dealt

    def draw_one(self) -> int:
        if not self.cards:
            raise ValueError("Deck is empty")
        return self.cards.pop(0)
