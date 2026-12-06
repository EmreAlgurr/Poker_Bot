"""External Sampling MCCFR+ (Linear CFR) with exact checkpointing and multi-core parallel training."""

from __future__ import annotations

import json
import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from poker_engine.cards import canonical_hand_key
from poker_engine.evaluator import evaluate_cards

from .preflop_ranges import hand_preflop_bucket

ABSTRACT_ACTIONS = ("f", "c", "m", "l", "a")
_STRAIGHT_WINDOWS = (
    0b1000000001111,
    0x1F << 0,
    0x1F << 1,
    0x1F << 2,
    0x1F << 3,
    0x1F << 4,
    0x1F << 5,
    0x1F << 6,
    0x1F << 7,
    0x1F << 8,
)
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fast_board_meta(board: Sequence[int]) -> Tuple[int, int, int, int, int, int, int]:
    """Compute compact bitmask board metadata once per street.

    Returns (board_mask, pair_mask, trip_mask, top_board, mid_board, max_board_suit_cnt, tex_bucket).
    """
    b1 = b2 = b3 = 0
    s0 = s1 = s2 = s3 = 0
    top_r = -1
    mid_r = -1
    for c in board:
        r = c >> 2
        bit = 1 << r
        b3 |= b2 & bit
        b2 |= b1 & bit
        b1 |= bit

        su = c & 3
        if su == 0:
            s0 += 1
        elif su == 1:
            s1 += 1
        elif su == 2:
            s2 += 1
        else:
            s3 += 1

        if r > top_r:
            mid_r = top_r
            top_r = r
        elif r > mid_r and r != top_r:
            mid_r = r

    if mid_r < 0:
        mid_r = top_r
    max_suit = max(s0, s1, s2, s3)
    paired = b2 != 0

    # Check if 3+ unique board ranks lie inside any 5-rank straight window
    connected = False
    for shift in range(9):
        if (b1 & (0x1F << shift)).bit_count() >= 3:
            connected = True
            break
    if not connected and (b1 & 0b1000000001111).bit_count() >= 3:
        connected = True

    tex_bucket = 1 if (max_suit >= 3 or connected or (max_suit == 2 and paired)) else 0
    return b1, b2, b3, top_r, mid_r, max_suit, tex_bucket


def _fast_bucket_with_meta(
    hole_cards: Sequence[int],
    board: Sequence[int],
    board_meta: Tuple[int, int, int, int, int, int, int],
) -> int:
    """Zero-allocation postflop strength bucket 0..9."""
    b_mask, b_pair, b_trip, top_board, mid_board, _, _ = board_meta
    score = evaluate_cards((hole_cards[0], hole_cards[1], *board))
    cat = score >> 20
    sub = score & 0xFFFFF
    top_r = (sub >> 16) & 0xF

    h0_r = hole_cards[0] >> 2
    h1_r = hole_cards[1] >> 2
    if h0_r < h1_r:
        hi_h, lo_h = h1_r, h0_r
    else:
        hi_h, lo_h = h0_r, h1_r

    if cat >= 6:
        bucket = 9
    elif cat == 5:
        bucket = 9 if top_r >= 11 else 8
    elif cat == 4:
        bucket = 8
    elif cat == 3:
        if (b_trip >> top_r) & 1:
            bucket = 5 if hi_h >= 11 else 4
        else:
            bucket = 8 if h0_r == h1_r else 7
    elif cat == 2:
        p2 = (sub >> 12) & 0xF
        if ((b_pair >> top_r) & 1) and ((b_pair >> p2) & 1):
            bucket = 3
        elif top_r >= top_board:
            bucket = 7
        else:
            bucket = 6
    elif cat == 1:
        if (b_pair >> top_r) & 1:
            bucket = 1 if hi_h == 12 else 0
        elif top_r > top_board:
            bucket = 5
        elif top_r == top_board:
            kicker = (sub >> 12) & 0xF
            bucket = 5 if kicker >= 9 else 4
        elif top_r >= mid_board:
            bucket = 3
        else:
            bucket = 2
    else:
        if (hi_h == 12 and lo_h >= 10) or (lo_h > top_board):
            bucket = 1
        else:
            bucket = 0

    # Fast bitmask draw boost on Flop and Turn
    if len(board) < 5 and bucket < 7:
        h_s0 = hole_cards[0] & 3
        h_s1 = hole_cards[1] & 3
        has_fd = False
        if h_s0 == h_s1:
            cnt = 2
            for c in board:
                if (c & 3) == h_s0:
                    cnt += 1
            if cnt == 4:
                has_fd = True
        else:
            c0 = 1
            c1 = 1
            for c in board:
                su = c & 3
                if su == h_s0:
                    c0 += 1
                elif su == h_s1:
                    c1 += 1
            if c0 == 4 or c1 == 4:
                has_fd = True

        if has_fd:
            return min(8, bucket + 2)

        all_mask = b_mask | (1 << h0_r) | (1 << h1_r)
        oesd = False
        gutshot = False
        for idx, w in enumerate(_STRAIGHT_WINDOWS):
            if (all_mask & w).bit_count() == 4 and (b_mask & w).bit_count() < 4:
                if idx == 0:
                    gutshot = True
                else:
                    missing = w & ~all_mask
                    low_bit = w & -w
                    high_bit = 1 << (w.bit_length() - 1)
                    if missing == low_bit or missing == high_bit:
                        oesd = True
                        break
                    gutshot = True
        if oesd:
            bucket = min(8, bucket + 2)
        elif gutshot:
            bucket = min(7, bucket + 1)

    return bucket


def fast_postflop_bucket(hole_cards: Sequence[int], board: Sequence[int]) -> Tuple[int, int]:
    """Compute (strength_bucket 0..9, texture_bucket 0..1) quickly for MCCFR & runtime lookup."""
    meta = _fast_board_meta(board)
    bucket = _fast_bucket_with_meta(hole_cards, board, meta)
    return bucket, meta[6]


class _NodeData:
    __slots__ = ("actions", "regret_sum", "strategy_sum")

    def __init__(self, actions: Tuple[str, ...]):
        n = len(actions)
        self.actions = actions
        self.regret_sum = [0.0] * n
        self.strategy_sum = [0.0] * n

    def get_strategy(self) -> List[float]:
        pos_sum = 0.0
        for r in self.regret_sum:
            if r > 0.0:
                pos_sum += r
        if pos_sum > 0.0:
            return [r / pos_sum if r > 0.0 else 0.0 for r in self.regret_sum]
        u = 1.0 / len(self.actions)
        return [u] * len(self.actions)

    def get_average_strategy(self) -> List[float]:
        s_sum = sum(self.strategy_sum)
        if s_sum > 0.0:
            return [s / s_sum for s in self.strategy_sum]
        u = 1.0 / len(self.actions)
        return [u] * len(self.actions)


def _mccfr_worker(
    args: Tuple[
        Dict[str, Tuple[Tuple[str, ...], List[float], List[float]]],
        int,
        int,
        int,
    ],
) -> Tuple[
    Dict[str, List[float]],
    Dict[str, List[float]],
    Dict[str, Tuple[Tuple[str, ...], List[float], List[float]]],
]:
    """Top-level multiprocessing worker for External Sampling MCCFR+."""
    snapshot_nodes, iterations, start_iter, seed = args
    trainer = MCCFRTrainer(seed=seed)
    trainer.total_iterations = start_iter

    for key, (acts, r_sum, s_sum) in snapshot_nodes.items():
        node = _NodeData(acts)
        node.regret_sum = list(r_sum)
        node.strategy_sum = list(s_sum)
        trainer.nodes[key] = node

    trainer.train(iterations=iterations)

    delta_regrets: Dict[str, List[float]] = {}
    delta_strats: Dict[str, List[float]] = {}
    new_nodes: Dict[str, Tuple[Tuple[str, ...], List[float], List[float]]] = {}

    for key, node in trainer.nodes.items():
        snap = snapshot_nodes.get(key)
        if snap is None:
            new_nodes[key] = (node.actions, node.regret_sum, node.strategy_sum)
        else:
            _, r0, s0 = snap
            n = len(r0)
            dr = [node.regret_sum[i] - r0[i] for i in range(n)]
            ds = [node.strategy_sum[i] - s0[i] for i in range(n)]
            if any(x != 0.0 for x in dr):
                delta_regrets[key] = dr
            if any(x != 0.0 for x in ds):
                delta_strats[key] = ds

    return delta_regrets, delta_strats, new_nodes


class MCCFRTrainer:
    """External Sampling MCCFR+ with Linear CFR weighting on a 4-street NLHE abstraction."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.nodes: Dict[str, _NodeData] = {}
        self.total_iterations = 0
        self.stack_size = 200  # 100 BB where SB=1, BB=2
        self.avg_regret = 0.0
        self.strategy_delta = 0.0
        self.training_history: List[Dict[str, Any]] = []

    def _get_legal(
        self,
        street: int,
        to_call: int,
        actor_stack: int,
        other_stack: int,
        raises_on_street: int,
    ) -> Tuple[str, ...]:
        acts: List[str] = []
        if to_call > 0:
            acts.append("f")
        acts.append("c")

        can_raise = raises_on_street < 2 and actor_stack > to_call and other_stack > 0
        if can_raise:
            acts.append("m")
            acts.append("l")
            if raises_on_street == 1 or actor_stack <= 60:
                acts.append("a")
        return tuple(acts)

    def _bet_target(
        self,
        act: str,
        street: int,
        pot: int,
        to_call: int,
        actor_bet: int,
        actor_stack: int,
        other_stack: int,
    ) -> int:
        max_add = min(actor_stack, to_call + other_stack)
        if act == "a":
            return max_add
        pot_after_call = pot + to_call
        if street == 0 and actor_bet <= 2 and to_call <= 2:
            target_add = 4 if act == "m" else 6
        else:
            mult = 0.5 if act == "m" else 1.0
            raise_amt = max(2, int(pot_after_call * mult))
            target_add = to_call + raise_amt
        return min(max_add, max(to_call + 2, target_add))

    def _get_node(self, key: str, actions: Tuple[str, ...]) -> _NodeData:
        node = self.nodes.get(key)
        if node is None:
            node = _NodeData(actions)
            self.nodes[key] = node
        return node

    def _cfr(
        self,
        traverser: int,
        iteration_weight: float,
        buckets: Tuple[List[int], List[int]],
        textures: List[int],
        winner_p0: int,
        street: int,
        actor: int,
        stacks: Tuple[int, int],
        street_bets: Tuple[int, int],
        pot: int,
        prior_agg: int,
        street_hist: str,
        raises_on_street: int,
        acted_count: int,
    ) -> float:
        other = 1 - actor
        to_call = max(0, street_bets[other] - street_bets[actor])

        if acted_count >= 2 and to_call == 0:
            if street == 3 or stacks[0] == 0 or stacks[1] == 0:
                if winner_p0 == 0:
                    return 0.0
                half_pot = pot * 0.5
                if winner_p0 == 1:
                    return half_pot if traverser == 0 else -half_pot
                return -half_pot if traverser == 0 else half_pot

            next_street = street + 1
            next_prior_agg = min(2, prior_agg + (1 if raises_on_street > 0 else 0))
            return self._cfr(
                traverser,
                iteration_weight,
                buckets,
                textures,
                winner_p0,
                next_street,
                1,
                stacks,
                (0, 0),
                pot,
                next_prior_agg,
                "",
                0,
                0,
            )

        legal = self._get_legal(street, to_call, stacks[actor], stacks[other], raises_on_street)
        bucket = buckets[actor][street]
        tex = textures[street]
        key = f"{street}|{actor}|{bucket}|{tex}|{prior_agg}|{street_hist}|{''.join(legal)}"
        node = self._get_node(key, legal)
        strategy = node.get_strategy()

        def apply_branch(act: str) -> float:
            if act == "f":
                actor_invested = self.stack_size - stacks[actor]
                if actor == traverser:
                    return -float(actor_invested)
                return float(actor_invested)

            if act == "c":
                added = min(to_call, stacks[actor])
                new_stacks = (
                    (stacks[0] - added, stacks[1]) if actor == 0 else (stacks[0], stacks[1] - added)
                )
                new_bets = (
                    (street_bets[0] + added, street_bets[1])
                    if actor == 0
                    else (street_bets[0], street_bets[1] + added)
                )
                return self._cfr(
                    traverser,
                    iteration_weight,
                    buckets,
                    textures,
                    winner_p0,
                    street,
                    other,
                    new_stacks,
                    new_bets,
                    pot + added,
                    prior_agg,
                    street_hist + "c",
                    raises_on_street,
                    acted_count + 1,
                )

            added = self._bet_target(
                act, street, pot, to_call, street_bets[actor], stacks[actor], stacks[other]
            )
            new_stacks = (
                (stacks[0] - added, stacks[1]) if actor == 0 else (stacks[0], stacks[1] - added)
            )
            new_bets = (
                (street_bets[0] + added, street_bets[1])
                if actor == 0
                else (street_bets[0], street_bets[1] + added)
            )
            return self._cfr(
                traverser,
                iteration_weight,
                buckets,
                textures,
                winner_p0,
                street,
                other,
                new_stacks,
                new_bets,
                pot + added,
                prior_agg,
                street_hist + act,
                raises_on_street + 1,
                acted_count + 1,
            )

        if actor == traverser:
            n_acts = len(legal)
            utils = [0.0] * n_acts
            node_util = 0.0
            for i, act in enumerate(legal):
                u = apply_branch(act)
                utils[i] = u
                node_util += strategy[i] * u

            regrets = node.regret_sum
            for i in range(n_acts):
                r_new = regrets[i] + (utils[i] - node_util)
                regrets[i] = r_new if r_new > 0.0 else 0.0
            return node_util
        else:
            s_sum = node.strategy_sum
            for i in range(len(legal)):
                s_sum[i] += iteration_weight * strategy[i]

            r_val = self.rng.random()
            cum = 0.0
            chosen_act = legal[-1]
            for i, p in enumerate(strategy):
                cum += p
                if r_val <= cum:
                    chosen_act = legal[i]
                    break
            return apply_branch(chosen_act)

    def _compute_avg_regret(self) -> float:
        if not self.nodes:
            return 0.0
        denom = max(1, self.total_iterations)
        total = 0.0
        for node in self.nodes.values():
            total += sum(r for r in node.regret_sum if r > 0.0) / denom
        return round(total / len(self.nodes), 6)

    def _record_convergence(self, prev_avgs: Dict[str, List[float]]) -> None:
        self.avg_regret = self._compute_avg_regret()
        if prev_avgs:
            deltas: List[float] = []
            for key, old_p in prev_avgs.items():
                node = self.nodes.get(key)
                if node is not None:
                    new_p = node.get_average_strategy()
                    deltas.append(sum(abs(a - b) for a, b in zip(old_p, new_p)) * 0.5)
            self.strategy_delta = round(sum(deltas) / len(deltas), 6) if deltas else 0.0
        else:
            self.strategy_delta = 0.0

        self.training_history.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "total_iterations": self.total_iterations,
                "infosets": len(self.nodes),
                "avg_regret": self.avg_regret,
                "strategy_delta": self.strategy_delta,
            }
        )
        if len(self.training_history) > 50:
            self.training_history = self.training_history[-50:]

    def train(
        self,
        iterations: int = 100000,
        progress_callback: Optional[Callable[[int, int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Run single-process External Sampling MCCFR+ for `iterations` deals."""
        t0 = time.perf_counter()
        prev_avgs = {k: n.get_average_strategy() for k, n in self.nodes.items()}
        deck = list(range(52))
        rng_sample = self.rng.sample

        for it in range(1, iterations + 1):
            self.total_iterations += 1
            cards = rng_sample(deck, 9)
            p0 = cards[0:2]
            p1 = cards[2:4]
            board = cards[4:9]

            b0_pre = hand_preflop_bucket(canonical_hand_key(p0[0], p0[1]))
            b1_pre = hand_preflop_bucket(canonical_hand_key(p1[0], p1[1]))

            b_fl = board[:3]
            b_tu = board[:4]
            m_fl = _fast_board_meta(b_fl)
            m_tu = _fast_board_meta(b_tu)
            m_ri = _fast_board_meta(board)

            b0_fl = _fast_bucket_with_meta(p0, b_fl, m_fl)
            b1_fl = _fast_bucket_with_meta(p1, b_fl, m_fl)
            b0_tu = _fast_bucket_with_meta(p0, b_tu, m_tu)
            b1_tu = _fast_bucket_with_meta(p1, b_tu, m_tu)
            b0_ri = _fast_bucket_with_meta(p0, board, m_ri)
            b1_ri = _fast_bucket_with_meta(p1, board, m_ri)

            s0 = evaluate_cards((*p0, *board))
            s1 = evaluate_cards((*p1, *board))
            winner_p0 = 1 if s0 > s1 else (-1 if s1 > s0 else 0)

            buckets = ([b0_pre, b0_fl, b0_tu, b0_ri], [b1_pre, b1_fl, b1_tu, b1_ri])
            textures = [0, m_fl[6], m_tu[6], m_ri[6]]
            weight = float(self.total_iterations)

            for traverser in (0, 1):
                self._cfr(
                    traverser=traverser,
                    iteration_weight=weight,
                    buckets=buckets,
                    textures=textures,
                    winner_p0=winner_p0,
                    street=0,
                    actor=0,
                    stacks=(self.stack_size - 1, self.stack_size - 2),
                    street_bets=(1, 2),
                    pot=3,
                    prior_agg=0,
                    street_hist="",
                    raises_on_street=0,
                    acted_count=0,
                )

            if progress_callback and it % 5000 == 0:
                progress_callback(it, iterations, len(self.nodes))

        self._record_convergence(prev_avgs)
        elapsed = time.perf_counter() - t0
        return {
            "iterations_added": iterations,
            "total_iterations": self.total_iterations,
            "infosets": len(self.nodes),
            "avg_regret": self.avg_regret,
            "strategy_delta": self.strategy_delta,
            "elapsed_seconds": round(elapsed, 2),
        }

    def train_parallel(
        self,
        iterations: int = 200000,
        workers: Optional[int] = None,
        sync_rounds: int = 4,
        progress_callback: Optional[Callable[[int, int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Run synchronized multi-core External Sampling MCCFR+ across CPU cores."""
        if workers is None:
            workers = min(8, os.cpu_count() or 4)
        if workers <= 1 or iterations < 15000:
            return self.train(iterations=iterations, progress_callback=progress_callback)

        # Ensure child processes on Windows spawn can import backend modules cleanly
        cur_pp = os.environ.get("PYTHONPATH", "")
        if _BACKEND_DIR not in cur_pp:
            os.environ["PYTHONPATH"] = _BACKEND_DIR + (os.pathsep + cur_pp if cur_pp else "")

        t0 = time.perf_counter()
        prev_avgs = {k: n.get_average_strategy() for k, n in self.nodes.items()}

        sync_rounds = max(1, min(sync_rounds, iterations // workers))
        done_total = 0

        with ProcessPoolExecutor(max_workers=workers) as pool:
            for r_idx in range(sync_rounds):
                remaining = iterations - done_total
                round_iters = remaining if r_idx == sync_rounds - 1 else (iterations // sync_rounds)
                if round_iters <= 0:
                    continue

                snapshot = {
                    k: (n.actions, list(n.regret_sum), list(n.strategy_sum))
                    for k, n in self.nodes.items()
                }
                base_per_w = round_iters // workers
                rem_w = round_iters % workers
                tasks = []
                cur_start = self.total_iterations
                for w_idx in range(workers):
                    w_iters = base_per_w + (1 if w_idx < rem_w else 0)
                    if w_iters <= 0:
                        continue
                    seed = self.rng.randint(1, 2_000_000_000)
                    tasks.append((snapshot, w_iters, cur_start, seed))
                    cur_start += w_iters

                results = list(pool.map(_mccfr_worker, tasks))
                for delta_regrets, delta_strats, new_nodes in results:
                    for key, dr in delta_regrets.items():
                        node = self.nodes[key]
                        for i, d in enumerate(dr):
                            v = node.regret_sum[i] + d
                            node.regret_sum[i] = v if v > 0.0 else 0.0
                    for key, ds in delta_strats.items():
                        node = self.nodes[key]
                        for i, d in enumerate(ds):
                            node.strategy_sum[i] += d
                    for key, (acts, r_sum, s_sum) in new_nodes.items():
                        existing = self.nodes.get(key)
                        if existing is None:
                            n = _NodeData(acts)
                            n.regret_sum = [x if x > 0.0 else 0.0 for x in r_sum]
                            n.strategy_sum = list(s_sum)
                            self.nodes[key] = n
                        else:
                            for i in range(len(acts)):
                                v = existing.regret_sum[i] + r_sum[i]
                                existing.regret_sum[i] = v if v > 0.0 else 0.0
                                existing.strategy_sum[i] += s_sum[i]

                self.total_iterations += round_iters
                done_total += round_iters
                if progress_callback:
                    progress_callback(done_total, iterations, len(self.nodes))

        self._record_convergence(prev_avgs)
        elapsed = time.perf_counter() - t0
        return {
            "iterations_added": iterations,
            "total_iterations": self.total_iterations,
            "infosets": len(self.nodes),
            "avg_regret": self.avg_regret,
            "strategy_delta": self.strategy_delta,
            "workers": workers,
            "elapsed_seconds": round(elapsed, 2),
        }

    def export_blueprint(self) -> Dict[str, Any]:
        strategy_map: Dict[str, Dict[str, float]] = {}
        for key, node in self.nodes.items():
            avg = node.get_average_strategy()
            strategy_map[key] = {
                act: round(prob, 4) for act, prob in zip(node.actions, avg)
            }
        return {
            "version": 2,
            "algorithm": "External Sampling MCCFR+ (Linear CFR)",
            "total_iterations": self.total_iterations,
            "infosets": len(strategy_map),
            "avg_regret": self.avg_regret,
            "strategy_delta": self.strategy_delta,
            "training_history": self.training_history,
            "strategies": strategy_map,
        }

    def save_blueprint(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = self.export_blueprint()
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)

    def save_checkpoint(self, path: str) -> None:
        """Persist exact regret_sum and strategy_sum so training resumes losslessly."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "version": 2,
            "total_iterations": self.total_iterations,
            "avg_regret": self.avg_regret,
            "strategy_delta": self.strategy_delta,
            "training_history": self.training_history,
            "nodes": {
                k: (n.actions, n.regret_sum, n.strategy_sum)
                for k, n in self.nodes.items()
            },
        }
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

    def load_checkpoint(self, checkpoint_path: str, blueprint_fallback_path: Optional[str] = None) -> bool:
        """Load exact checkpoint if available; fall back to blueprint JSON if not."""
        if os.path.exists(checkpoint_path):
            with open(checkpoint_path, "rb") as f:
                data = pickle.load(f)
            self.total_iterations = int(data.get("total_iterations", 0))
            self.avg_regret = float(data.get("avg_regret", 0.0))
            self.strategy_delta = float(data.get("strategy_delta", 0.0))
            self.training_history = list(data.get("training_history", []))
            self.nodes = {}
            for k, (acts, r_sum, s_sum) in data.get("nodes", {}).items():
                n = _NodeData(acts)
                n.regret_sum = list(r_sum)
                n.strategy_sum = list(s_sum)
                self.nodes[k] = n
            return True
        if blueprint_fallback_path and os.path.exists(blueprint_fallback_path):
            self.load_into_trainer(blueprint_fallback_path)
            return True
        return False

    def load_into_trainer(self, path: str) -> None:
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.total_iterations = int(data.get("total_iterations", 0))
        self.avg_regret = float(data.get("avg_regret", 0.0))
        self.strategy_delta = float(data.get("strategy_delta", 0.0))
        self.training_history = list(data.get("training_history", []))
        strategies = data.get("strategies", {})
        for key, act_probs in strategies.items():
            acts = tuple(act_probs.keys())
            node = _NodeData(acts)
            for i, a in enumerate(acts):
                p = float(act_probs[a])
                node.strategy_sum[i] = p * max(1, self.total_iterations)
                node.regret_sum[i] = p
            self.nodes[key] = node


class BlueprintLookup:
    """Fast runtime lookup over a trained MCCFR blueprint JSON."""

    def __init__(self, blueprint_path: Optional[str] = None):
        self.loaded = False
        self.version = 2
        self.total_iterations = 0
        self.infosets = 0
        self.avg_regret = 0.0
        self.strategy_delta = 0.0
        self.training_history: List[Dict[str, Any]] = []
        self.algorithm = "External Sampling MCCFR+ (Linear CFR)"
        self.strategies: Dict[str, Dict[str, float]] = {}
        self.prefix_index: Dict[str, Dict[str, float]] = {}
        if blueprint_path and os.path.exists(blueprint_path):
            self.load(blueprint_path)

    def load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.version = int(data.get("version", 2))
        self.total_iterations = int(data.get("total_iterations", 0))
        self.avg_regret = float(data.get("avg_regret", 0.0))
        self.strategy_delta = float(data.get("strategy_delta", 0.0))
        self.training_history = list(data.get("training_history", []))
        self.strategies = data.get("strategies", {})
        self.infosets = len(self.strategies)
        self.algorithm = data.get("algorithm", self.algorithm)
        self.prefix_index = {}
        for k, probs in self.strategies.items():
            parts = k.split("|")
            prefix = "|".join(parts[:6]) if len(parts) >= 6 else k
            existing = self.prefix_index.get(prefix)
            if existing is None or len(probs) > len(existing):
                self.prefix_index[prefix] = probs
        self.loaded = self.infosets > 0

    def query(
        self,
        street: int,
        role: int,
        bucket: int,
        tex: int,
        prior_agg: int,
        street_hist: str,
        facing_bet: bool,
    ) -> Dict[str, float]:
        """Lookup closest matching blueprint strategy and return normalized probabilities."""
        if self.version >= 3:
            candidates = [
                (tex, prior_agg, street_hist),
                (tex, min(1, prior_agg), street_hist[-1:] if street_hist else ""),
                (tex, 0, "m" if facing_bet else ""),
                (0, 0, "m" if facing_bet else ""),
            ]
            for delta in (0, -1, 1, -2, 2):
                b = max(0, min(15, bucket + delta))
                for t_c, a_c, h_c in candidates:
                    k = f"s{street}|r{role}|b{b}|t{t_c}|a{a_c}|h{h_c}"
                    found = self.prefix_index.get(k) or self.strategies.get(k)
                    if found:
                        return dict(found)
        else:
            candidates_v2 = [
                f"{street}|{role}|{bucket}|{tex}|{prior_agg}|{street_hist}",
                f"{street}|{role}|{bucket}|{tex}|{min(1, prior_agg)}|{street_hist[-1:] if street_hist else ''}",
                f"{street}|{role}|{bucket}|{tex}|0|{'m' if facing_bet else ''}",
                f"{street}|{role}|{bucket}|0|0|{'m' if facing_bet else ''}",
            ]
            for delta in (0, -1, 1, -2, 2):
                b = max(0, bucket + delta)
                for cand in candidates_v2:
                    parts = cand.split("|")
                    parts[2] = str(b)
                    k = "|".join(parts)
                    found = self.prefix_index.get(k) or self.strategies.get(k)
                    if found:
                        return dict(found)

        if facing_bet:
            return {"f": 0.45, "c": 0.42, "m": 0.09, "l": 0.04}
        return {"c": 0.60, "m": 0.25, "l": 0.15}
