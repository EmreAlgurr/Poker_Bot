"""Real 1,326-combo Bayesian range tracker for Postflop Subgame Solving.

Tracks exact per-combo weights (float[1326]) for both Hero and Villain
using preflop range priors and street-by-street action narrowing.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from poker_engine.cards import canonical_hand_key
from poker_engine.game import PokerTable

from .cpp_bridge import cpp_fast_postflop_bucket, is_cpp_available
from .opponent_model import OpponentModel
from .preflop_ranges import HAND_PERCENTILE

# Precompute (c1, c2, canonical_key, preflop_percentile) for all 1,326 combos once at import
_ALL_COMBOS: List[Tuple[int, int, str, float]] = []
for _c1 in range(51):
    for _c2 in range(_c1 + 1, 52):
        _key = canonical_hand_key(_c1, _c2)
        _ALL_COMBOS.append((_c1, _c2, _key, HAND_PERCENTILE[_key]))


def _preflop_weight(pct: float, role_actions: List[str], vpip_est: float, is_heads_up: bool) -> float:
    """Estimate preflop continuation weight for a combo based on preflop actions + opponent VPIP."""
    # If opponent is a maniac/random/calling station (high VPIP > 0.65), keep wide garbage in their range!
    if vpip_est >= 0.68:
        return 1.0 if pct >= 0.12 else 0.55

    raises = sum(1 for a in role_actions if a in ("bet", "raise", "all_in"))
    called = any(a == "call" for a in role_actions)

    if raises >= 2:
        # 3-bet / 4-bet range: polarized top 12% + suited wheel/broadway bluffs
        if pct >= 0.86:
            return 1.0
        if pct >= 0.72:
            return 0.45
        if pct >= 0.55:
            return 0.12
        return 0.0
    if raises == 1:
        # Standard open / iso-raise range
        cutoff = max(0.15, 0.24 - max(0.0, vpip_est - 0.55)) if is_heads_up else max(0.35, 1.0 - max(0.18, min(0.55, vpip_est * 1.1)))
        if pct >= cutoff + 0.12:
            return 1.0
        if pct >= cutoff:
            return 0.55
        return 0.0
    if called:
        # Preflop call range: capped at very top (AA/KK usually 3-bet), wide in middle
        if pct >= 0.94:
            return 0.25
        low_cut = max(0.10, 0.18 - max(0.0, vpip_est - 0.55)) if is_heads_up else max(0.30, 1.0 - max(0.24, min(0.68, vpip_est * 1.25)))
        if pct >= low_cut:
            return 1.0
        if pct >= low_cut - 0.08:
            return 0.35
        return 0.0

    # Checked BB or no voluntary action yet
    if is_heads_up:
        return 1.0 if pct >= 0.10 else 0.35
    return 1.0 if pct >= 0.25 else 0.25


def build_1326_range(
    table: PokerTable,
    seat_idx: int,
    opponent_model: Optional[OpponentModel] = None,
    max_active_combos: int = 380,
) -> List[float]:
    """Build a realistic 1,326-combo range weight vector for `seat_idx` at the current street."""
    is_hu = len(table.seats) == 2
    vpip_est = opponent_model.vpip if opponent_model else (0.58 if is_hu else 0.28)

    pre_acts: List[str] = []
    flop_acts: List[str] = []
    turn_acts: List[str] = []
    river_acts: List[str] = []

    for ev in table.hand_events:
        if ev.kind == "action" and ev.seat == seat_idx and ev.action:
            if ev.street == "preflop":
                pre_acts.append(ev.action)
            elif ev.street == "flop":
                flop_acts.append(ev.action)
            elif ev.street == "turn":
                turn_acts.append(ev.action)
            elif ev.street == "river":
                river_acts.append(ev.action)

    board = table.board
    board_set = set(board)
    weights = [0.0] * 1326

    # Step 1: Preflop prior weights
    active_indices: List[int] = []
    for idx, (c1, c2, _key, pct) in enumerate(_ALL_COMBOS):
        if c1 in board_set or c2 in board_set:
            continue
        w = _preflop_weight(pct, pre_acts, vpip_est, is_hu)
        if w > 0.0:
            weights[idx] = w
            active_indices.append(idx)

    # Step 2: Postflop Bayesian narrowing using prior-street actions (flop -> turn -> river)
    use_cpp = is_cpp_available()
    if use_cpp and len(board) >= 3:
        # Narrow on Flop actions using the 3-card flop
        if flop_acts:
            flop_board = board[:3]
            flop_agg = any(a in ("bet", "raise", "all_in") for a in flop_acts)
            flop_call = any(a == "call" for a in flop_acts) and not flop_agg
            for idx in active_indices:
                c1, c2, _, _ = _ALL_COMBOS[idx]
                b, _ = cpp_fast_postflop_bucket((c1, c2), flop_board)
                if flop_agg:
                    # Value (top pair+, two pair+) + draws (OESD/FD/combo) + small bluff freq
                    if b >= 8:
                        mult = 1.0
                    elif b in (2, 3, 4, 7):
                        mult = 0.85
                    elif b >= 5:
                        mult = 0.35
                    else:
                        mult = 0.22
                elif flop_call:
                    # Calling flop: pairs, draws, A-high; rarely pure air, rarely slowplayed monsters
                    if b in (2, 3, 4, 5, 6, 7, 8, 9):
                        mult = 1.0
                    elif b >= 10:
                        mult = 0.65
                    elif b == 1:
                        mult = 0.45
                    else:
                        mult = 0.08
                else:
                    # Check-check flop: medium/weak hands + occasional traps
                    if b >= 11:
                        mult = 0.35
                    elif b >= 5:
                        mult = 0.85
                    else:
                        mult = 0.70
                weights[idx] *= mult

        # Narrow on Turn actions if we are on River (or after a turn bet/call)
        if turn_acts and len(board) >= 4:
            turn_board = board[:4]
            turn_agg = any(a in ("bet", "raise", "all_in") for a in turn_acts)
            turn_call = any(a == "call" for a in turn_acts) and not turn_agg
            for idx in active_indices:
                if weights[idx] < 1e-4:
                    continue
                c1, c2, _, _ = _ALL_COMBOS[idx]
                b, _ = cpp_fast_postflop_bucket((c1, c2), turn_board)
                if turn_agg:
                    turn_raises = sum(1 for a in turn_acts if a in ("bet", "raise", "all_in"))
                    if turn_raises >= 2 or (len(turn_acts) >= 2 and turn_acts[-1] in ("raise", "all_in")):
                        # Turn check-raise / 3-bet: heavily polarized to very strong hands + top draws
                        if b >= 11:
                            mult = 1.0
                        elif b in (9, 10, 4):
                            mult = 0.60
                        elif b == 3:
                            mult = 0.35
                        else:
                            mult = 0.04
                    elif b >= 9:
                        mult = 1.0
                    elif b in (3, 4, 7, 8):
                        mult = 0.75
                    elif b in (2, 6):
                        mult = 0.30
                    else:
                        mult = 0.12
                elif turn_call:
                    if b in (3, 4, 6, 7, 8, 9, 10):
                        mult = 1.0
                    elif b >= 11:
                        mult = 0.70
                    elif b in (2, 5):
                        mult = 0.50
                    else:
                        mult = 0.05
                else:
                    if b >= 11:
                        mult = 0.30
                    elif b >= 5:
                        mult = 0.80
                    else:
                        mult = 0.65
                weights[idx] *= mult

        # Narrow on River actions if opponent already bet/raised on River
        if river_acts and len(board) == 5:
            river_agg = any(a in ("bet", "raise", "all_in") for a in river_acts)
            if river_agg:
                for idx in active_indices:
                    if weights[idx] < 1e-4:
                        continue
                    c1, c2, _, _ = _ALL_COMBOS[idx]
                    b, _ = cpp_fast_postflop_bucket((c1, c2), board)
                    if b >= 11:
                        mult = 1.0
                    elif b >= 9:
                        mult = 0.75
                    elif b >= 7:
                        mult = 0.25
                    else:
                        mult = 0.12
                    weights[idx] *= mult

    # Prune tiny tail weights so the C++ subgame solver stays ultra-fast (< 30-80ms)
    if max_active_combos > 0:
        nonzero = [(weights[i], i) for i in active_indices if weights[i] > 1e-4]
        if len(nonzero) > max_active_combos:
            nonzero.sort(reverse=True)
            keep = {i for _, i in nonzero[:max_active_combos]}
            for i in active_indices:
                if i not in keep:
                    weights[i] = 0.0

    # Safety fallback if range collapsed
    if sum(weights) <= 1e-6:
        for idx, (c1, c2, _, pct) in enumerate(_ALL_COMBOS):
            if c1 not in board_set and c2 not in board_set and pct >= 0.40:
                weights[idx] = 1.0

    return weights
