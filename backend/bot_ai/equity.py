"""Monte Carlo range-vs-hand equity calculator, board texture, and draw detection."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from poker_engine.cards import all_canonical_hands, canonical_hand_key, card_to_str
from poker_engine.evaluator import CATEGORY_NAMES_TR, evaluate_cards

from .preflop_ranges import hand_strength_percentile

_ALL_HANDS = all_canonical_hands()
# Pre-index all 1326 two-card combos by canonical hand key for fast weighted range sampling
_COMBOS_BY_KEY: Dict[str, List[Tuple[int, int]]] = {h: [] for h in _ALL_HANDS}
for _c1 in range(52):
    for _c2 in range(_c1 + 1, 52):
        _k = canonical_hand_key(_c1, _c2)
        _COMBOS_BY_KEY[_k].append((_c1, _c2))


def analyze_board_texture(board: Sequence[int]) -> Dict[str, Any]:
    """Classify board wetness, connectedness, pairing, and flush possibilities."""
    if not board:
        return {
            "is_wet": False,
            "is_dry": True,
            "monotone": False,
            "two_tone": False,
            "rainbow": False,
            "paired": False,
            "connected": False,
            "high_card": 0,
            "tags": ["Preflop"],
            "texture_bucket": 0,
        }

    ranks = [c >> 2 for c in board]
    suits = [c & 3 for c in board]

    suit_counts: Dict[int, int] = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1
    max_suit = max(suit_counts.values())

    rank_counts: Dict[int, int] = {}
    for r in ranks:
        rank_counts[r] = rank_counts.get(r, 0) + 1
    paired = any(cnt >= 2 for cnt in rank_counts.values())

    unique_ranks = sorted(set(ranks))
    connected = False
    for i in range(len(unique_ranks)):
        for j in range(i + 1, len(unique_ranks)):
            if unique_ranks[j] - unique_ranks[i] <= 4:
                if j - i >= 1 and len(unique_ranks) >= 3:
                    # Check if at least 3 ranks lie within a 5-rank window
                    window_cnt = sum(1 for r in unique_ranks if unique_ranks[i] <= r <= unique_ranks[i] + 4)
                    if window_cnt >= 3:
                        connected = True
                        break
        if connected:
            break

    monotone = max_suit >= 3
    two_tone = max_suit == 2
    rainbow = max_suit == 1
    is_wet = monotone or two_tone or connected or paired

    tags: List[str] = []
    if monotone:
        tags.append("Monotone (Floş Tehlikesi)")
    elif two_tone:
        tags.append("İki Renk (Floş Çekilişi)")
    else:
        tags.append("Rainbow")
    if paired:
        tags.append("Çiftli Tahta")
    if connected:
        tags.append("Bağlantılı (Kent Tehlikesi)")
    if not is_wet:
        tags.append("Kuru Tahta")

    return {
        "is_wet": is_wet,
        "is_dry": not is_wet,
        "monotone": monotone,
        "two_tone": two_tone,
        "rainbow": rainbow,
        "paired": paired,
        "connected": connected,
        "high_card": max(ranks),
        "tags": tags,
        "texture_bucket": 1 if (monotone or connected or (two_tone and paired)) else 0,
    }


def detect_draws(hole_cards: Sequence[int], board: Sequence[int]) -> Dict[str, Any]:
    """Detect flush draws, OESD, gutshots, and overcards for hero on flop/turn."""
    if len(hole_cards) < 2 or len(board) < 3:
        return {
            "flush_draw": False,
            "nut_flush_draw": False,
            "oesd": False,
            "gutshot": False,
            "overcards": 0,
            "draw_equity_bonus": 0.0,
            "draw_labels": [],
        }

    all_cards = list(hole_cards) + list(board)
    hole_ranks = [c >> 2 for c in hole_cards]
    hole_suits = [c & 3 for c in hole_cards]
    board_ranks = [c >> 2 for c in board]

    # Flush draw: 4 of same suit where hero holds at least 1 of that suit (only on flop/turn)
    flush_draw = False
    nut_flush_draw = False
    if len(board) < 5:
        for s in range(4):
            s_cards = [c for c in all_cards if (c & 3) == s]
            hero_s = [c for c in hole_cards if (c & 3) == s]
            if len(s_cards) == 4 and len(hero_s) >= 1:
                flush_draw = True
                if any((c >> 2) == 12 for c in hero_s):
                    nut_flush_draw = True

    # Straight draws via 5-card windows on rank bitmask (only on flop/turn)
    oesd = False
    gutshot = False
    if len(board) < 5:
        rank_mask = 0
        for c in all_cards:
            rank_mask |= 1 << (c >> 2)
        # Include ace as low bit for wheel draws by mapping bit 12 -> bit -1 concept
        # Instead iterate 10 possible 5-card straights: A-2-3-4-5 up to T-J-Q-K-A
        windows = [0b1000000001111] + [0x1F << start for start in range(0, 9)]
        board_mask = 0
        for c in board:
            board_mask |= 1 << (c >> 2)

        for w in windows:
            have = (rank_mask & w).bit_count()
            board_have = (board_mask & w).bit_count()
            # Must use at least 1 hole card in the draw and not already have straight
            if have == 4 and board_have < 4:
                missing = w & ~rank_mask
                # Check if missing card is at either end of the window
                if w == 0b1000000001111:
                    # A2345: missing A (1<<12) or 5 (1<<3) would be open-ended only on 5, A-low is gutshot
                    if missing == (1 << 4):  # impossible in this mask, wait
                        pass
                    gutshot = True
                else:
                    low_bit = w & -w
                    high_bit = 1 << (w.bit_length() - 1)
                    if missing == low_bit or missing == high_bit:
                        oesd = True
                    else:
                        gutshot = True

    max_board_rank = max(board_ranks)
    overcards = sum(1 for r in hole_ranks if r > max_board_rank)

    draw_labels: List[str] = []
    bonus = 0.0
    if nut_flush_draw:
        draw_labels.append("Nut Floş Çekilişi")
        bonus += 0.18
    elif flush_draw:
        draw_labels.append("Floş Çekilişi")
        bonus += 0.16
    if oesd:
        draw_labels.append("Açık Kent Çekilişi (OESD)")
        bonus += 0.14
    elif gutshot:
        draw_labels.append("İç Kent Çekilişi (Gutshot)")
        bonus += 0.07
    if overcards == 2 and len(board) == 3:
        draw_labels.append("2 Overcard")
        bonus += 0.06

    return {
        "flush_draw": flush_draw,
        "nut_flush_draw": nut_flush_draw,
        "oesd": oesd,
        "gutshot": gutshot,
        "overcards": overcards,
        "draw_equity_bonus": min(0.32, bonus),
        "draw_labels": draw_labels,
    }


def build_opponent_range(
    was_preflop_raiser: bool = False,
    vpip_est: float = 0.30,
    is_heads_up: bool = False,
    street_aggression: int = 0,
    preflop_raises: int = 1,
) -> Dict[str, float]:
    """Construct a 169-hand weight dictionary narrowed by preflop & postflop aggression."""
    weights: Dict[str, float] = {}
    agg_shift = min(0.38, street_aggression * 0.16)
    threebet_floor = 0.68 if preflop_raises >= 2 else 0.0
    if preflop_raises >= 3:
        threebet_floor = 0.84

    if was_preflop_raiser:
        base_cut = 0.28 if is_heads_up else max(0.48, 1.0 - vpip_est * 1.15)
        cutoff = min(0.92, max(base_cut, threebet_floor) + agg_shift * 0.65)
        for h in _ALL_HANDS:
            pct = hand_strength_percentile(h)
            if pct >= cutoff:
                weights[h] = 1.0
            elif pct >= cutoff - 0.10:
                weights[h] = 0.30
    else:
        top_cut = 0.88 if not is_heads_up else 0.76
        base_low = 0.18 if is_heads_up else max(0.32, 1.0 - vpip_est * 1.35)
        low_cut = min(0.82, max(base_low, threebet_floor * 0.85) + agg_shift * 0.70)
        for h in _ALL_HANDS:
            pct = hand_strength_percentile(h)
            if pct >= top_cut:
                weights[h] = 0.60 if (street_aggression > 0 or preflop_raises >= 2) else 0.35
            elif pct >= low_cut:
                weights[h] = 1.0
            elif pct >= low_cut - 0.08:
                weights[h] = 0.25
    if not weights:
        for h in _ALL_HANDS:
            weights[h] = 1.0
    return weights


def estimate_equity(
    hero_cards: Sequence[int],
    board: Sequence[int],
    num_opponents: int = 1,
    opponent_range: Optional[Dict[str, float]] = None,
    iterations: int = 400,
    rng: Optional[random.Random] = None,
) -> float:
    """Estimate hero's win/tie equity in [0.0, 1.0] via Monte Carlo simulation."""
    if len(hero_cards) != 2:
        return 0.5

    r = rng or random
    used = set(hero_cards) | set(board)
    deck_pool = [c for c in range(52) if c not in used]
    board_needed = 5 - len(board)
    num_opponents = max(1, min(5, num_opponents))

    # Build weighted combo pool for first opponent if range is supplied
    weighted_combos: Optional[List[Tuple[int, int]]] = None
    combo_weights: Optional[List[float]] = None
    if opponent_range:
        wc: List[Tuple[int, int]] = []
        cw: List[float] = []
        for h_key, w in opponent_range.items():
            if w <= 0.01:
                continue
            for c1, c2 in _COMBOS_BY_KEY.get(h_key, ()):
                if c1 not in used and c2 not in used:
                    wc.append((c1, c2))
                    cw.append(w)
        if wc:
            weighted_combos = wc
            combo_weights = cw

    wins = 0.0
    hero_base = list(hero_cards) + list(board)
    eval_fn = evaluate_cards

    # Precompute cumulative weights if sampling from range
    cum_weights: Optional[List[float]] = None
    total_w = 0.0
    if weighted_combos and combo_weights:
        cum_weights = []
        acc = 0.0
        for w in combo_weights:
            acc += w
            cum_weights.append(acc)
        total_w = acc

    import bisect

    for _ in range(iterations):
        opp_hands: List[Tuple[int, int]] = []
        local_excluded = set()

        # Sample primary opponent from weighted range if available
        if weighted_combos and cum_weights and total_w > 0:
            for _attempt in range(5):
                pick_val = r.random() * total_w
                idx = bisect.bisect_left(cum_weights, pick_val)
                if idx >= len(weighted_combos):
                    idx = len(weighted_combos) - 1
                c1, c2 = weighted_combos[idx]
                opp_hands.append((c1, c2))
                local_excluded.add(c1)
                local_excluded.add(c2)
                break

        # Fill remaining opponents and runout from remaining deck
        avail = [c for c in deck_pool if c not in local_excluded] if local_excluded else deck_pool
        needed_from_avail = (num_opponents - len(opp_hands)) * 2 + board_needed
        sampled = r.sample(avail, needed_from_avail)

        pos = 0
        while len(opp_hands) < num_opponents:
            opp_hands.append((sampled[pos], sampled[pos + 1]))
            pos += 2
        runout = sampled[pos : pos + board_needed]

        full_board = list(board) + runout
        hero_score = eval_fn(list(hero_cards) + full_board)

        best_opp = -1
        for c1, c2 in opp_hands:
            sc = eval_fn([c1, c2] + full_board)
            if sc > best_opp:
                best_opp = sc

        if hero_score > best_opp:
            wins += 1.0
        elif hero_score == best_opp:
            # Approximate split pot credit
            ties = sum(1 for c1, c2 in opp_hands if eval_fn([c1, c2] + full_board) == hero_score)
            wins += 1.0 / (ties + 1)

    return wins / iterations


def calculate_exact_outs(hole_cards: Sequence[int], board: Sequence[int]) -> Dict[str, Any]:
    """Compute deduplicated exact outs and improvement probabilities for learner coaching."""
    if len(hole_cards) != 2:
        return {
            "street": "unknown",
            "total_outs": 0,
            "unseen_cards": 0,
            "next_card_pct": 0.0,
            "by_river_pct": 0.0,
            "rule_4_2_note": "",
            "categories": [],
            "summary_tr": "",
        }

    # Preflop: educational flop-hit probabilities
    if len(board) == 0:
        r0, s0 = hole_cards[0] >> 2, hole_cards[0] & 3
        r1, s1 = hole_cards[1] >> 2, hole_cards[1] & 3
        if r0 == r1:
            note = "Cep çiftiyle flopta Üçlü (Set) yakalama şansın %11.8 (~8.5 elde 1)."
        elif s0 == s1:
            note = "Aynı renk (suited) kartlarla flopta doğrudan floş (%0.8) veya floş çekilişi (%10.9) yakalama şansın ~%11.8; çift yakalama ~%29."
        else:
            note = "Farklı renk (unpaired) kartlarla flopta en az bir çift veya daha iyi el yakalama şansın ~%32.4."
        return {
            "street": "preflop",
            "total_outs": 0,
            "unseen_cards": 50,
            "next_card_pct": 0.0,
            "by_river_pct": 0.0,
            "rule_4_2_note": "Preflopta out hesabı yerine elin flopta gelişme ihtimali (%11.8 – %32.4) kullanılır.",
            "categories": [],
            "summary_tr": note,
        }

    # River: no unseen cards left
    if len(board) >= 5:
        return {
            "street": "river",
            "total_outs": 0,
            "unseen_cards": 0,
            "next_card_pct": 0.0,
            "by_river_pct": 0.0,
            "rule_4_2_note": "River'da açılacak kart kalmadı; karar mevcut el gücü, pot oranı ve blöf ihtimaline dayanır.",
            "categories": [],
            "summary_tr": "Tüm tahta kartları açıldı (%0 yeni gelişme ihtimali).",
        }

    used = set(hole_cards) | set(board)
    unseen_cards = [c for c in range(52) if c not in used]
    cur_score = evaluate_cards(list(hole_cards) + list(board))
    cur_cat = cur_score >> 20
    hole_ranks = {c >> 2 for c in hole_cards}
    max_board_rank = max(c >> 2 for c in board)

    # Deduplicated: each unseen card classified by its best resulting category
    cat_cards: Dict[int, List[str]] = {}
    for c in unseen_cards:
        new_score = evaluate_cards(list(hole_cards) + list(board) + [c])
        new_cat = new_score >> 20
        c_rank = c >> 2
        is_out = False

        if new_cat >= 4 and new_cat > cur_cat:
            if len(board) == 4 and new_cat in (4, 5):
                # Exclude cards where board alone already achieves >= new_score
                board_only = evaluate_cards(list(board) + [c])
                if board_only < new_score:
                    is_out = True
            else:
                is_out = True
        elif new_cat == 3 and cur_cat < 3 and c_rank in hole_ranks:
            is_out = True
        elif new_cat == 2 and cur_cat < 2 and c_rank in hole_ranks:
            is_out = True
        elif new_cat == 1 and cur_cat == 0 and c_rank in hole_ranks and c_rank > max_board_rank:
            is_out = True

        if is_out:
            cat_cards.setdefault(new_cat, []).append(card_to_str(c))

    categories: List[Dict[str, Any]] = []
    for cat_id in sorted(cat_cards.keys(), reverse=True):
        name = "Üst Çift (Top Pair)" if cat_id == 1 else CATEGORY_NAMES_TR[cat_id]
        cards_list = cat_cards[cat_id]
        categories.append(
            {
                "category_id": cat_id,
                "name": name,
                "count": len(cards_list),
                "cards": cards_list,
            }
        )

    total_outs = sum(item["count"] for item in categories)
    n_unseen = len(unseen_cards)
    next_pct = round((total_outs / n_unseen) * 100.0, 1) if n_unseen > 0 else 0.0

    if len(board) == 3:
        miss_both = ((47 - total_outs) / 47.0) * ((46 - total_outs) / 46.0)
        by_river_pct = round((1.0 - miss_both) * 100.0, 1)
        rule_note = (
            f"4-2 Kuralı (Flop): {total_outs} out × 4 ≈ %{min(99, total_outs * 4)} "
            f"(Tam olasılık: Turn+River %{by_river_pct}, sadece Turn %{next_pct})"
        )
        street_name = "flop"
    else:
        by_river_pct = next_pct
        rule_note = f"4-2 Kuralı (Turn): {total_outs} out × 2 ≈ %{min(99, total_outs * 2)} (Tam olasılık: %{next_pct})"
        street_name = "turn"

    if total_outs == 0:
        summary_tr = "Mevcut eli net şekilde iyileştiren belirgin bir out görünmüyor."
    else:
        parts = [f"{item['name']}: {item['count']}" for item in categories]
        summary_tr = f"Toplam {total_outs} benzersiz out var ({', '.join(parts)})."

    return {
        "street": street_name,
        "total_outs": total_outs,
        "unseen_cards": n_unseen,
        "next_card_pct": next_pct,
        "by_river_pct": by_river_pct,
        "rule_4_2_note": rule_note,
        "categories": categories,
        "summary_tr": summary_tr,
    }
