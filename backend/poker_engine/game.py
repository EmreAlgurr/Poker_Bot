"""Full No-Limit Texas Hold'em game state machine (Heads-Up & 6-Max, side pots, short all-in)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .cards import Deck, canonical_hand_key, cards_to_strs
from .evaluator import evaluate_7, evaluate_with_description


@dataclass
class LegalActions:
    can_fold: bool
    can_check: bool
    call_amount: int
    can_bet: bool
    can_raise: bool
    min_raise_to: int
    max_raise_to: int
    current_bet: int
    player_street_bet: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "can_fold": self.can_fold,
            "can_check": self.can_check,
            "call_amount": self.call_amount,
            "can_bet": self.can_bet,
            "can_raise": self.can_raise,
            "min_raise_to": self.min_raise_to,
            "max_raise_to": self.max_raise_to,
            "current_bet": self.current_bet,
            "player_street_bet": self.player_street_bet,
        }


@dataclass
class ActionEvent:
    seq: int
    kind: str  # new_hand | post_blind | deal_street | action | pot_award | showdown
    street: str
    seat: Optional[int] = None
    player_name: Optional[str] = None
    action: Optional[str] = None
    amount: int = 0  # chips added or pot awarded
    to_amount: int = 0  # street_bet after action
    pot_after: int = 0
    stack_after: Optional[int] = None
    cards: List[str] = field(default_factory=list)
    board: List[str] = field(default_factory=list)
    description: str = ""
    thought: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "seq": self.seq,
            "kind": self.kind,
            "street": self.street,
            "seat": self.seat,
            "player_name": self.player_name,
            "action": self.action,
            "amount": self.amount,
            "to_amount": self.to_amount,
            "pot_after": self.pot_after,
            "stack_after": self.stack_after,
            "cards": list(self.cards),
            "board": list(self.board),
            "description": self.description,
        }
        if self.thought is not None:
            d["thought"] = self.thought
        return d


@dataclass
class PlayerSeat:
    seat_idx: int
    name: str
    is_human: bool
    profile: str
    chips: int
    hole_cards: List[int] = field(default_factory=list)
    in_hand: bool = False
    folded: bool = False
    all_in: bool = False
    street_bet: int = 0
    total_contribution: int = 0
    has_acted: bool = False
    acted_on_full_raise: bool = False
    last_action: Optional[str] = None
    last_action_amount: int = 0
    starting_stack_hand: int = 0

    def reset_for_hand(self) -> None:
        self.hole_cards = []
        self.in_hand = self.chips > 0
        self.folded = False
        self.all_in = False
        self.street_bet = 0
        self.total_contribution = 0
        self.has_acted = False
        self.acted_on_full_raise = False
        self.last_action = None
        self.last_action_amount = 0
        self.starting_stack_hand = self.chips


class PokerTable:
    """No-Limit Texas Hold'em table supporting 2-player Heads-Up and 6-Max."""

    def __init__(
        self,
        mode: str = "heads_up",
        small_blind: int = 5,
        big_blind: int = 10,
        starting_stack: int = 1000,
        players_config: Optional[List[Dict[str, Any]]] = None,
        seed: Optional[int] = None,
    ):
        if mode not in ("heads_up", "six_max"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.starting_stack = starting_stack
        self.base_seed = seed

        if players_config is None:
            if mode == "heads_up":
                players_config = [
                    {"name": "Sen", "is_human": True, "profile": "human"},
                    {"name": "GTO Pro", "is_human": False, "profile": "gto_pro"},
                ]
            else:
                players_config = [
                    {"name": "Sen", "is_human": True, "profile": "human"},
                    {"name": "Bot Alpha", "is_human": False, "profile": "gto_pro"},
                    {"name": "Bot Shark", "is_human": False, "profile": "tag"},
                    {"name": "Bot Viper", "is_human": False, "profile": "lag"},
                    {"name": "Bot Kaya", "is_human": False, "profile": "calling_station"},
                    {"name": "Bot Apex", "is_human": False, "profile": "gto_pro"},
                ]

        self.seats: List[PlayerSeat] = [
            PlayerSeat(
                seat_idx=i,
                name=cfg.get("name", f"Oyuncu {i+1}"),
                is_human=bool(cfg.get("is_human", False)),
                profile=cfg.get("profile", "human" if cfg.get("is_human") else "gto_pro"),
                chips=int(cfg.get("chips", starting_stack)),
            )
            for i, cfg in enumerate(players_config)
        ]

        self.hand_number = 0
        self.dealer_idx = -1
        self.sb_idx = -1
        self.bb_idx = -1
        self.phase = "idle"  # idle | preflop | flop | turn | river | showdown
        self.deck: Optional[Deck] = None
        self.board: List[int] = []
        self.pot = 0
        self.current_bet = 0
        self.last_full_raise = big_blind
        self.current_actor: Optional[int] = None
        self.event_seq = 0
        self.hand_events: List[ActionEvent] = []
        self.last_pots: List[Dict[str, Any]] = []
        self.last_winners: List[Dict[str, Any]] = []
        self.won_without_showdown = False
        self.hand_positions: Dict[int, str] = {}
        self.preflop_aggressor: Optional[int] = None

    def _emit(
        self,
        kind: str,
        seat: Optional[int] = None,
        action: Optional[str] = None,
        amount: int = 0,
        to_amount: int = 0,
        cards: Optional[List[str]] = None,
        description: str = "",
        thought: Optional[Dict[str, Any]] = None,
    ) -> ActionEvent:
        self.event_seq += 1
        p_name = self.seats[seat].name if seat is not None else None
        stack_after = self.seats[seat].chips if seat is not None else None
        ev = ActionEvent(
            seq=self.event_seq,
            kind=kind,
            street=self.phase,
            seat=seat,
            player_name=p_name,
            action=action,
            amount=amount,
            to_amount=to_amount,
            pot_after=self.pot,
            stack_after=stack_after,
            cards=cards or [],
            board=cards_to_strs(self.board),
            description=description,
            thought=thought,
        )
        self.hand_events.append(ev)
        return ev

    def _next_active_seat(self, from_idx: int, require_chips: bool = False, in_hand_only: bool = False) -> Optional[int]:
        n = len(self.seats)
        for offset in range(1, n + 1):
            idx = (from_idx + offset) % n
            s = self.seats[idx]
            if require_chips and s.chips <= 0:
                continue
            if in_hand_only and (not s.in_hand or s.folded or s.all_in):
                continue
            return idx
        return None

    def _active_order_from_dealer(self) -> List[int]:
        n = len(self.seats)
        order: List[int] = []
        for offset in range(n):
            idx = (self.dealer_idx + offset) % n
            if self.seats[idx].in_hand:
                order.append(idx)
        return order

    def _assign_positions(self) -> None:
        order = self._active_order_from_dealer()
        count = len(order)
        self.hand_positions = {}
        if count == 2:
            self.hand_positions[order[0]] = "SB/BTN"
            self.hand_positions[order[1]] = "BB"
        elif count == 3:
            names = ["BTN", "SB", "BB"]
            for idx, pos in zip(order, names):
                self.hand_positions[idx] = pos
        elif count == 4:
            names = ["BTN", "SB", "BB", "CO"]
            for idx, pos in zip(order, names):
                self.hand_positions[idx] = pos
        elif count == 5:
            names = ["BTN", "SB", "BB", "HJ", "CO"]
            for idx, pos in zip(order, names):
                self.hand_positions[idx] = pos
        else:
            names = ["BTN", "SB", "BB", "UTG", "HJ", "CO"]
            for i, idx in enumerate(order):
                self.hand_positions[idx] = names[i] if i < len(names) else f"MP{i}"

    def rebuy_player(self, seat_idx: int, amount: Optional[int] = None) -> int:
        """Top up a player's stack to starting_stack (or add specified amount)."""
        if self.phase not in ("idle", "showdown"):
            raise ValueError("Cannot rebuy during an active hand")
        seat = self.seats[seat_idx]
        if amount is None:
            target = self.starting_stack
            if seat.chips < target:
                added = target - seat.chips
                seat.chips = target
                return added
            return 0
        if amount <= 0:
            raise ValueError("Rebuy amount must be positive")
        seat.chips += amount
        return amount

    def auto_rebuy_bots(self) -> List[int]:
        """Ensure bots with 0 chips rebuy before a new hand in cash-game mode."""
        rebought: List[int] = []
        for s in self.seats:
            if not s.is_human and s.chips <= 0:
                s.chips = self.starting_stack
                rebought.append(s.seat_idx)
        return rebought

    def start_new_hand(self, seed: Optional[int] = None) -> List[ActionEvent]:
        """Reset table for a new hand, post blinds, deal hole cards, and set first actor."""
        eligible_seats = [s for s in self.seats if s.chips > 0]
        if len(eligible_seats) < 2:
            raise ValueError("Need at least 2 players with chips to start a hand")

        self.hand_number += 1
        hand_seed = seed if seed is not None else (self.base_seed + self.hand_number if self.base_seed is not None else None)
        self.deck = Deck(seed=hand_seed)
        self.board = []
        self.pot = 0
        self.current_bet = 0
        self.last_full_raise = self.big_blind
        self.current_actor = None
        self.event_seq = 0
        self.hand_events = []
        self.last_pots = []
        self.last_winners = []
        self.won_without_showdown = False
        self.preflop_aggressor = None

        for s in self.seats:
            s.reset_for_hand()

        # Rotate dealer clockwise to an active seat
        if self.dealer_idx < 0:
            self.dealer_idx = eligible_seats[0].seat_idx
        else:
            nxt = self._next_active_seat(self.dealer_idx, require_chips=True)
            self.dealer_idx = nxt if nxt is not None else eligible_seats[0].seat_idx

        active_count = len(eligible_seats)
        if active_count == 2:
            # Heads-Up: Dealer is SB and acts first preflop
            self.sb_idx = self.dealer_idx
            bb_nxt = self._next_active_seat(self.sb_idx, require_chips=True)
            assert bb_nxt is not None
            self.bb_idx = bb_nxt
        else:
            sb_nxt = self._next_active_seat(self.dealer_idx, require_chips=True)
            assert sb_nxt is not None
            self.sb_idx = sb_nxt
            bb_nxt = self._next_active_seat(self.sb_idx, require_chips=True)
            assert bb_nxt is not None
            self.bb_idx = bb_nxt

        self._assign_positions()
        self.phase = "preflop"
        self._emit("new_hand", description=f"El #{self.hand_number} başladı")

        # Post Small Blind
        sb_seat = self.seats[self.sb_idx]
        sb_amt = min(self.small_blind, sb_seat.chips)
        sb_seat.chips -= sb_amt
        sb_seat.street_bet = sb_amt
        sb_seat.total_contribution = sb_amt
        if sb_seat.chips == 0:
            sb_seat.all_in = True
        self.pot += sb_amt
        self._emit(
            "post_blind",
            seat=self.sb_idx,
            action="sb",
            amount=sb_amt,
            to_amount=sb_amt,
            description=f"{sb_seat.name} Small Blind ({sb_amt}) koydu",
        )

        # Post Big Blind
        bb_seat = self.seats[self.bb_idx]
        bb_amt = min(self.big_blind, bb_seat.chips)
        bb_seat.chips -= bb_amt
        bb_seat.street_bet = bb_amt
        bb_seat.total_contribution = bb_amt
        if bb_seat.chips == 0:
            bb_seat.all_in = True
        self.pot += bb_amt
        self.current_bet = max(sb_amt, bb_amt)
        self.last_full_raise = self.big_blind
        self._emit(
            "post_blind",
            seat=self.bb_idx,
            action="bb",
            amount=bb_amt,
            to_amount=bb_amt,
            description=f"{bb_seat.name} Big Blind ({bb_amt}) koydu",
        )

        # Deal 2 hole cards to each active seat starting clockwise from SB
        order = self._active_order_from_dealer()
        # Rotate order so SB is first to be dealt
        if self.sb_idx in order:
            pos = order.index(self.sb_idx)
            order = order[pos:] + order[:pos]
        for idx in order:
            self.seats[idx].hole_cards = self.deck.draw(2)

        # Determine first preflop actor
        if active_count == 2:
            first = self.sb_idx if not self.seats[self.sb_idx].all_in else self._next_active_seat(self.sb_idx, in_hand_only=True)
        else:
            first = self._next_active_seat(self.bb_idx, in_hand_only=True)

        # Check if everyone (or all but 1) is already all-in from blinds
        able_to_act = [s for s in self.seats if s.in_hand and not s.folded and not s.all_in]
        if len(able_to_act) <= 1:
            # Auto-runout immediately
            self._auto_runout_and_showdown()
        else:
            self.current_actor = first

        return list(self.hand_events)

    def get_legal_actions(self, seat_idx: int) -> LegalActions:
        """Compute exact legal actions for seat_idx."""
        seat = self.seats[seat_idx]
        to_call = max(0, self.current_bet - seat.street_bet)
        call_amount = min(to_call, seat.chips)
        max_raise_to = seat.street_bet + seat.chips

        can_check = to_call == 0
        can_fold = to_call > 0

        # Can the player bet or raise?
        # Must have more chips than needed to call, AND either:
        # - no bet has been made yet on this street (current_bet == 0), OR
        # - player has not yet acted on the current full raise
        has_chips_to_raise = seat.chips > to_call
        raising_open = (self.current_bet == 0) or (not seat.acted_on_full_raise)
        # Also if everyone else not folded is already all-in, raising has no meaning
        other_non_allin = any(
            s.seat_idx != seat_idx and s.in_hand and not s.folded and not s.all_in
            for s in self.seats
        )
        can_raise_or_bet = has_chips_to_raise and raising_open and other_non_allin

        can_bet = can_raise_or_bet and self.current_bet == 0
        can_raise = can_raise_or_bet and self.current_bet > 0

        if can_bet:
            min_raise_to = min(max_raise_to, self.big_blind)
        elif can_raise:
            min_raise_to = min(max_raise_to, self.current_bet + self.last_full_raise)
        else:
            min_raise_to = max_raise_to

        return LegalActions(
            can_fold=can_fold,
            can_check=can_check,
            call_amount=call_amount,
            can_bet=can_bet,
            can_raise=can_raise,
            min_raise_to=min_raise_to,
            max_raise_to=max_raise_to,
            current_bet=self.current_bet,
            player_street_bet=seat.street_bet,
        )

    def apply_action(
        self,
        seat_idx: int,
        action: str,
        amount: int = 0,
        thought: Optional[Dict[str, Any]] = None,
    ) -> List[ActionEvent]:
        """Apply a player's action and advance the game state. Returns newly emitted events."""
        if self.phase in ("idle", "showdown"):
            raise ValueError(f"Hand is not active (phase={self.phase})")
        if self.current_actor != seat_idx:
            raise ValueError(f"Not seat {seat_idx}'s turn (current_actor={self.current_actor})")

        start_idx = len(self.hand_events)
        seat = self.seats[seat_idx]
        legal = self.get_legal_actions(seat_idx)
        action = action.lower().strip()

        if action == "fold":
            if not legal.can_fold:
                # Gracefully disallow folding when check is free? Better to raise ValueError so bugs are caught.
                raise ValueError("Cannot fold when check is available")
            seat.folded = True
            seat.has_acted = True
            seat.acted_on_full_raise = True
            seat.last_action = "fold"
            seat.last_action_amount = 0
            self._emit(
                "action",
                seat=seat_idx,
                action="fold",
                amount=0,
                to_amount=seat.street_bet,
                description=f"{seat.name} Fold etti",
                thought=thought,
            )

        elif action == "check":
            if not legal.can_check:
                raise ValueError("Cannot check when facing a bet")
            seat.has_acted = True
            seat.acted_on_full_raise = True
            seat.last_action = "check"
            seat.last_action_amount = 0
            self._emit(
                "action",
                seat=seat_idx,
                action="check",
                amount=0,
                to_amount=seat.street_bet,
                description=f"{seat.name} Check yaptı",
                thought=thought,
            )

        elif action == "call":
            if legal.can_check or legal.call_amount <= 0:
                raise ValueError("Nothing to call")
            added = legal.call_amount
            seat.chips -= added
            seat.street_bet += added
            seat.total_contribution += added
            self.pot += added
            if seat.chips == 0:
                seat.all_in = True
            seat.has_acted = True
            seat.acted_on_full_raise = True
            seat.last_action = "all_in" if seat.all_in else "call"
            seat.last_action_amount = added
            desc = f"{seat.name} All-in Call ({added})" if seat.all_in else f"{seat.name} Call ({added})"
            self._emit(
                "action",
                seat=seat_idx,
                action=seat.last_action,
                amount=added,
                to_amount=seat.street_bet,
                description=desc,
                thought=thought,
            )

        elif action in ("bet", "raise", "all_in"):
            if action == "all_in":
                target_to = legal.max_raise_to
                if target_to <= self.current_bet:
                    # Treat all-in that doesn't exceed current_bet as a call
                    return self.apply_action(seat_idx, "call", 0, thought=thought)
            else:
                target_to = int(amount)

            if not (legal.can_bet or legal.can_raise):
                raise ValueError("Bet/Raise is not legal right now")

            # Clamp or validate bounds
            if target_to < legal.min_raise_to:
                if target_to == legal.max_raise_to:
                    pass  # short all-in is always allowed
                else:
                    raise ValueError(
                        f"Raise to {target_to} is below minimum {legal.min_raise_to}"
                    )
            if target_to > legal.max_raise_to:
                raise ValueError(
                    f"Raise to {target_to} exceeds maximum stack {legal.max_raise_to}"
                )

            added = target_to - seat.street_bet
            if added <= 0:
                raise ValueError("Bet/Raise must add positive chips")

            prev_bet = self.current_bet
            raise_increment = target_to - prev_bet

            seat.chips -= added
            seat.street_bet = target_to
            seat.total_contribution += added
            self.pot += added
            if seat.chips == 0:
                seat.all_in = True

            is_opening_bet = prev_bet == 0
            is_full_raise = (raise_increment >= self.last_full_raise) if not is_opening_bet else (target_to >= self.big_blind or seat.all_in)

            if target_to > self.current_bet:
                self.current_bet = target_to
                if is_opening_bet:
                    self.last_full_raise = max(self.big_blind, target_to)
                    # Reset everyone else's acted_on_full_raise
                    for s in self.seats:
                        if s.seat_idx != seat_idx and s.in_hand and not s.folded and not s.all_in:
                            s.acted_on_full_raise = False
                elif raise_increment >= self.last_full_raise:
                    self.last_full_raise = raise_increment
                    for s in self.seats:
                        if s.seat_idx != seat_idx and s.in_hand and not s.folded and not s.all_in:
                            s.acted_on_full_raise = False
                else:
                    # Short all-in: does NOT reopen raising for players who already acted on full raise
                    pass

            if self.phase == "preflop":
                self.preflop_aggressor = seat_idx

            seat.has_acted = True
            seat.acted_on_full_raise = True

            if seat.all_in:
                ev_action = "all_in"
                desc = f"{seat.name} All-in ({target_to})"
            elif is_opening_bet:
                ev_action = "bet"
                desc = f"{seat.name} Bet ({target_to})"
            else:
                ev_action = "raise"
                desc = f"{seat.name} Raise -> {target_to}"

            seat.last_action = ev_action
            seat.last_action_amount = target_to
            self._emit(
                "action",
                seat=seat_idx,
                action=ev_action,
                amount=added,
                to_amount=target_to,
                description=desc,
                thought=thought,
            )

        else:
            raise ValueError(f"Unknown action: {action!r}")

        self._advance_after_action(seat_idx)
        return self.hand_events[start_idx:]

    def _advance_after_action(self, last_actor_idx: int) -> None:
        not_folded = [s for s in self.seats if s.in_hand and not s.folded]
        if len(not_folded) == 1:
            self._award_uncontested(not_folded[0].seat_idx)
            return

        # Find next player clockwise who still needs to act in this betting round
        next_actor = self._find_next_actor_on_street(last_actor_idx)
        if next_actor is not None:
            self.current_actor = next_actor
            return

        # Betting round is complete! Advance to next street or showdown.
        self._advance_street()

    def _find_next_actor_on_street(self, from_idx: int) -> Optional[int]:
        n = len(self.seats)
        for offset in range(1, n + 1):
            idx = (from_idx + offset) % n
            s = self.seats[idx]
            if not s.in_hand or s.folded or s.all_in:
                continue
            if not s.has_acted or s.street_bet < self.current_bet:
                return idx
        return None

    def _advance_street(self) -> None:
        # Check if <= 1 non-folded player has chips remaining
        able_to_bet = [s for s in self.seats if s.in_hand and not s.folded and not s.all_in]
        if len(able_to_bet) <= 1:
            self._auto_runout_and_showdown()
            return

        if self.phase == "preflop":
            self._deal_flop()
        elif self.phase == "flop":
            self._deal_turn()
        elif self.phase == "turn":
            self._deal_river()
        elif self.phase == "river":
            self._resolve_showdown()
            return

        # Postflop: first active non-all-in player clockwise from dealer acts first
        first = self._next_active_seat(self.dealer_idx, in_hand_only=True)
        self.current_actor = first

    def _reset_street_betting(self) -> None:
        self.current_bet = 0
        self.last_full_raise = self.big_blind
        for s in self.seats:
            s.street_bet = 0
            s.has_acted = False
            s.acted_on_full_raise = False
            if not s.folded and not s.all_in:
                s.last_action = None
                s.last_action_amount = 0

    def _deal_flop(self) -> None:
        assert self.deck is not None
        self._reset_street_betting()
        self.phase = "flop"
        cards = self.deck.draw(3)
        self.board.extend(cards)
        c_strs = cards_to_strs(cards)
        self._emit("deal_street", cards=c_strs, description=f"Flop açıldı: {' '.join(c_strs)}")

    def _deal_turn(self) -> None:
        assert self.deck is not None
        self._reset_street_betting()
        self.phase = "turn"
        cards = self.deck.draw(1)
        self.board.extend(cards)
        c_strs = cards_to_strs(cards)
        self._emit("deal_street", cards=c_strs, description=f"Turn açıldı: {c_strs[0]}")

    def _deal_river(self) -> None:
        assert self.deck is not None
        self._reset_street_betting()
        self.phase = "river"
        cards = self.deck.draw(1)
        self.board.extend(cards)
        c_strs = cards_to_strs(cards)
        self._emit("deal_street", cards=c_strs, description=f"River açıldı: {c_strs[0]}")

    def _auto_runout_and_showdown(self) -> None:
        if len(self.board) == 0:
            self._deal_flop()
        if len(self.board) == 3:
            self._deal_turn()
        if len(self.board) == 4:
            self._deal_river()
        self._resolve_showdown()

    def _award_uncontested(self, winner_idx: int) -> None:
        self.phase = "showdown"
        self.current_actor = None
        self.won_without_showdown = True
        winner = self.seats[winner_idx]
        won_amt = self.pot
        winner.chips += won_amt
        self.last_pots = [{"amount": won_amt, "eligible": [winner_idx], "label": "Ana Pot"}]
        self.last_winners = [
            {
                "seat": winner_idx,
                "name": winner.name,
                "amount": won_amt,
                "hand_name": "Rakipler Fold Etti",
                "hand_detail": "Rakipler çekildiği için potu kazandı",
                "pot_label": "Ana Pot",
            }
        ]
        self._emit(
            "pot_award",
            seat=winner_idx,
            amount=won_amt,
            description=f"{winner.name} {won_amt} çip kazandı (rakipler fold etti)",
        )

    def _compute_side_pots(self) -> List[Dict[str, Any]]:
        contribs = [
            (s.seat_idx, s.total_contribution, s.folded)
            for s in self.seats
            if s.in_hand and s.total_contribution > 0
        ]
        levels = sorted({c for _, c, _ in contribs})
        raw_pots: List[Dict[str, Any]] = []
        prev = 0
        for lvl in levels:
            slice_amt = lvl - prev
            if slice_amt <= 0:
                continue
            contributors = [idx for idx, c, _ in contribs if c >= lvl]
            eligible = sorted(idx for idx, c, folded in contribs if c >= lvl and not folded)
            pot_amt = slice_amt * len(contributors)
            raw_pots.append({"amount": pot_amt, "eligible": eligible})
            prev = lvl

        # Merge consecutive pots with identical eligible sets
        merged: List[Dict[str, Any]] = []
        for p in raw_pots:
            if merged and merged[-1]["eligible"] == p["eligible"]:
                merged[-1]["amount"] += p["amount"]
            else:
                merged.append(dict(p))

        for i, p in enumerate(merged):
            if i == 0:
                p["label"] = "Ana Pot"
            elif len(p["eligible"]) == 1:
                p["label"] = "Karşılıksız İade"
            else:
                p["label"] = f"Yan Pot {i}"
        return merged

    def _resolve_showdown(self) -> None:
        self.phase = "showdown"
        self.current_actor = None
        self.won_without_showdown = False

        pots = self._compute_side_pots()
        self.last_pots = pots

        # Evaluate all non-folded players
        eval_map: Dict[int, Tuple[int, str, str]] = {}
        for s in self.seats:
            if s.in_hand and not s.folded:
                score, cat_name, detail, _ = evaluate_with_description(s.hole_cards + self.board)
                eval_map[s.seat_idx] = (score, cat_name, detail)

        # Emit showdown hand reveals
        revealed = [
            f"{self.seats[idx].name}: {' '.join(cards_to_strs(self.seats[idx].hole_cards))} ({eval_map[idx][2]})"
            for idx in sorted(eval_map.keys())
        ]
        self._emit("showdown", description="Showdown: " + " | ".join(revealed))

        # Distribute each pot; odd chips go clockwise starting left of dealer
        n = len(self.seats)
        clockwise_from_sb = [
            (self.dealer_idx + off) % n for off in range(1, n + 1)
        ]

        total_won_by_seat: Dict[int, int] = {}
        winners_list: List[Dict[str, Any]] = []

        for pot_info in pots:
            eligible = pot_info["eligible"]
            pot_amt = pot_info["amount"]
            if not eligible or pot_amt <= 0:
                continue
            best_score = max(eval_map[idx][0] for idx in eligible)
            pot_winners = [idx for idx in eligible if eval_map[idx][0] == best_score]
            # Order pot_winners clockwise from left of dealer for odd chips
            pot_winners.sort(key=lambda idx: clockwise_from_sb.index(idx))

            share = pot_amt // len(pot_winners)
            remainder = pot_amt % len(pot_winners)

            for i, w_idx in enumerate(pot_winners):
                gain = share + (1 if i < remainder else 0)
                self.seats[w_idx].chips += gain
                total_won_by_seat[w_idx] = total_won_by_seat.get(w_idx, 0) + gain
                _, cat_name, detail = eval_map[w_idx]
                winners_list.append(
                    {
                        "seat": w_idx,
                        "name": self.seats[w_idx].name,
                        "amount": gain,
                        "hand_name": cat_name,
                        "hand_detail": detail,
                        "pot_label": pot_info["label"],
                    }
                )
                self._emit(
                    "pot_award",
                    seat=w_idx,
                    amount=gain,
                    description=f"{self.seats[w_idx].name} {pot_info['label']} ({gain} çip) kazandı — {detail}",
                )

        self.last_winners = winners_list

    def get_public_state(self, viewer_seat: int = 0) -> Dict[str, Any]:
        """Serialize current table state, hiding opponent hole cards until showdown."""
        showdown_reveal = self.phase == "showdown" and not self.won_without_showdown
        seats_out = []
        for s in self.seats:
            reveal_cards = (
                s.seat_idx == viewer_seat
                or (showdown_reveal and s.in_hand and not s.folded)
            )
            hole_strs = cards_to_strs(s.hole_cards) if (reveal_cards and s.hole_cards) else []
            hand_desc = ""
            if reveal_cards and len(s.hole_cards) == 2 and len(self.board) >= 3 and not s.folded:
                _, _, hand_desc, _ = evaluate_with_description(s.hole_cards + self.board)
            elif reveal_cards and len(s.hole_cards) == 2:
                hand_desc = canonical_hand_key(s.hole_cards[0], s.hole_cards[1])

            seats_out.append(
                {
                    "seat_idx": s.seat_idx,
                    "name": s.name,
                    "is_human": s.is_human,
                    "profile": s.profile,
                    "position": self.hand_positions.get(s.seat_idx, ""),
                    "chips": s.chips,
                    "hole_cards": hole_strs,
                    "has_cards": len(s.hole_cards) == 2 and not s.folded,
                    "in_hand": s.in_hand,
                    "folded": s.folded,
                    "all_in": s.all_in,
                    "street_bet": s.street_bet,
                    "total_contribution": s.total_contribution,
                    "last_action": s.last_action,
                    "last_action_amount": s.last_action_amount,
                    "hand_description": hand_desc,
                    "is_dealer": s.seat_idx == self.dealer_idx,
                    "is_sb": s.seat_idx == self.sb_idx,
                    "is_bb": s.seat_idx == self.bb_idx,
                    "is_turn": s.seat_idx == self.current_actor,
                }
            )

        legal = None
        if self.current_actor == viewer_seat and self.phase not in ("idle", "showdown"):
            legal = self.get_legal_actions(viewer_seat).to_dict()

        return {
            "mode": self.mode,
            "hand_number": self.hand_number,
            "phase": self.phase,
            "small_blind": self.small_blind,
            "big_blind": self.big_blind,
            "starting_stack": self.starting_stack,
            "dealer_idx": self.dealer_idx,
            "sb_idx": self.sb_idx,
            "bb_idx": self.bb_idx,
            "current_actor": self.current_actor,
            "pot": self.pot,
            "current_bet": self.current_bet,
            "board": cards_to_strs(self.board),
            "seats": seats_out,
            "legal_actions": legal,
            "pots": self.last_pots,
            "winners": self.last_winners,
            "won_without_showdown": self.won_without_showdown,
        }
