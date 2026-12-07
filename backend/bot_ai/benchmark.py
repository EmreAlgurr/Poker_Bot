"""Duplicate-dealing Poker Elo Benchmark Arena & history persistence."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from bot_ai.cpp_bridge import cpp_v6_load, get_v6_stats
from bot_ai.hybrid_bot import BotDecision, decide_action
from bot_ai.mccfr import BlueprintLookup
from bot_ai.opponent_model import OpponentModel
from poker_engine.game import PokerTable

DEFAULT_BLUEPRINT_PATH = os.path.join(_BACKEND_DIR, "data", "mccfr_blueprint.json")
DEFAULT_SNAPSHOT_V1_PATH = os.path.join(_BACKEND_DIR, "data", "snapshots", "blueprint_v1_120k.json")
DEFAULT_BENCHMARK_PATH = os.path.join(_BACKEND_DIR, "data", "benchmark_history.json")

ANCHOR_OPPONENTS: List[Dict[str, Any]] = [
    {"key": "random_bot", "name_tr": "Rastgele Bot", "anchor_elo": 800, "profile": "random"},
    {"key": "calling_station", "name_tr": "Calling Station", "anchor_elo": 1100, "profile": "calling_station"},
    {"key": "tag", "name_tr": "TAG Köpekbalığı", "anchor_elo": 1350, "profile": "tag"},
    {"key": "lag", "name_tr": "LAG Avcı", "anchor_elo": 1400, "profile": "lag"},
    {"key": "gto_baseline_v1", "name_tr": "Eski GTO v1 (120k El)", "anchor_elo": 1550, "profile": "gto_pro"},
]

ANCHOR_OPPONENTS_6MAX: List[Dict[str, Any]] = [
    {"key": "random_6max", "name_tr": "5× Rastgele Bot", "anchor_elo": 800, "profile": "random"},
    {"key": "calling_station_6max", "name_tr": "5× Calling Station", "anchor_elo": 1100, "profile": "calling_station"},
    {"key": "tag_6max", "name_tr": "5× TAG Köpekbalığı", "anchor_elo": 1350, "profile": "tag"},
    {"key": "lag_6max", "name_tr": "5× LAG Avcı", "anchor_elo": 1400, "profile": "lag"},
    {"key": "gto_v3_6max", "name_tr": "5× Eski GTO v3 (12M El)", "anchor_elo": 1550, "profile": "gto_pro", "use_v6": False},
]


def _random_bot_action(table: PokerTable, seat_idx: int, rng: random.Random) -> Tuple[str, int]:
    legal = table.get_legal_actions(seat_idx)
    choices: List[Tuple[str, int]] = []
    if legal.can_fold:
        choices.append(("fold", 0))
    if legal.can_check:
        choices.append(("check", 0))
    elif legal.call_amount > 0:
        choices.append(("call", legal.call_amount))
    if legal.can_bet or legal.can_raise:
        act = "bet" if legal.can_bet else "raise"
        choices.append((act, legal.min_raise_to))
        mid = min(legal.max_raise_to, max(legal.min_raise_to, legal.current_bet + table.pot))
        choices.append((act, mid))
    return rng.choice(choices)


def _update_models_for_hand(table: PokerTable, models: Dict[int, OpponentModel]) -> None:
    vpip_seats = set()
    pfr_seats = set()
    preflop_raises = 0
    for ev in table.hand_events:
        if ev.kind != "action" or ev.seat is None:
            continue
        m = models[ev.seat]
        act = ev.action or ""
        if ev.street == "preflop":
            if preflop_raises == 1:
                m.three_bet_opp += 1
                if act in ("raise", "all_in"):
                    m.three_bet_cnt += 1
            if act in ("call", "bet", "raise", "all_in"):
                vpip_seats.add(ev.seat)
            if act in ("bet", "raise", "all_in"):
                pfr_seats.add(ev.seat)
                preflop_raises += 1
        if act in ("bet", "raise", "all_in"):
            m.bets_raises += 1
        elif act == "call":
            m.calls += 1
        if act == "fold":
            m.faced_bet_cnt += 1
            m.fold_to_bet_cnt += 1
        elif act == "call":
            m.faced_bet_cnt += 1

    for s in table.seats:
        if not s.in_hand:
            continue
        m = models[s.seat_idx]
        m.hands += 1
        if s.seat_idx in vpip_seats:
            m.vpip_cnt += 1
        if s.seat_idx in pfr_seats:
            m.pfr_cnt += 1


def play_duplicate_pair(
    challenger_bp: BlueprintLookup,
    opp_cfg: Dict[str, Any],
    opp_bp: BlueprintLookup,
    pair_seed: int,
    models_a: Dict[int, OpponentModel],
    models_b: Dict[int, OpponentModel],
    rng: random.Random,
) -> Tuple[int, int]:
    """Play 2 mirrored Heads-Up hands (100 BB) with identical seed and swapped seats.

    Returns (net_challenger_chips, net_opponent_chips) where sum == 0.
    """
    opp_key = opp_cfg["key"]
    opp_prof = opp_cfg["profile"]
    total_challenger_net = 0

    for challenger_seat in (0, 1):
        opp_seat = 1 - challenger_seat
        cfg = [None, None]
        cfg[challenger_seat] = {"name": "Challenger", "is_human": False, "profile": "gto_pro", "chips": 1000}
        cfg[opp_seat] = {"name": opp_cfg["name_tr"], "is_human": False, "profile": opp_prof, "chips": 1000}
        table = PokerTable(
            mode="heads_up",
            small_blind=5,
            big_blind=10,
            starting_stack=1000,
            players_config=cfg,  # type: ignore[arg-type]
        )
        # Keep dealer_idx = -1 so start_new_hand sets dealer_idx = 0 on both A & B (exact card mirror!)
        table.start_new_hand(seed=pair_seed)
        models = models_a if challenger_seat == 0 else models_b

        safety = 0
        while table.phase not in ("idle", "showdown") and table.current_actor is not None:
            safety += 1
            if safety > 120:
                raise RuntimeError("Benchmark hand exceeded 120 actions")
            actor = table.current_actor
            if actor == challenger_seat:
                dec: BotDecision = decide_action(
                    table, actor, "gto_pro", models, challenger_bp, rng=rng, fast_mode=True, use_subgame_solver=True
                )
                table.apply_action(actor, dec.action, dec.amount)
            else:
                if opp_key == "random_bot":
                    act, amt = _random_bot_action(table, actor, rng)
                    table.apply_action(actor, act, amt)
                else:
                    dec = decide_action(
                        table, actor, opp_prof, models, opp_bp, rng=rng, fast_mode=True, use_subgame_solver=False
                    )
                    table.apply_action(actor, dec.action, dec.amount)

        _update_models_for_hand(table, models)
        net_ch = table.seats[challenger_seat].chips - 1000
        total_challenger_net += net_ch

    return total_challenger_net, -total_challenger_net


def _run_opponent_match_worker(
    args: Tuple[str, str, Dict[str, Any], int, int],
) -> Dict[str, Any]:
    """Top-level worker running `pairs` duplicate hand pairs against one anchor opponent."""
    challenger_bp_path, snapshot_v1_path, opp_cfg, pairs, base_seed = args
    challenger_bp = BlueprintLookup(challenger_bp_path)
    opp_bp = BlueprintLookup(
        snapshot_v1_path
        if (opp_cfg["key"] == "gto_baseline_v1" and os.path.exists(snapshot_v1_path))
        else challenger_bp_path
    )
    rng = random.Random(base_seed + hash(opp_cfg["key"]) % 100000)

    models_a = {0: OpponentModel(0, "Challenger"), 1: OpponentModel(1, opp_cfg["name_tr"])}
    models_b = {0: OpponentModel(0, opp_cfg["name_tr"]), 1: OpponentModel(1, "Challenger")}

    pair_bbs: List[float] = []
    for k in range(pairs):
        net_ch, _ = play_duplicate_pair(
            challenger_bp=challenger_bp,
            opp_cfg=opp_cfg,
            opp_bp=opp_bp,
            pair_seed=base_seed + k * 13 + 7,
            models_a=models_a,
            models_b=models_b,
            rng=rng,
        )
        pair_bbs.append(net_ch / 10.0)  # big_blind = 10

    hands = pairs * 2
    mean_pair_bb = statistics.mean(pair_bbs)
    bb_per_100 = (mean_pair_bb / 2.0) * 100.0
    mbb_per_hand = bb_per_100 * 10.0
    if pairs > 1:
        se_pair = statistics.stdev(pair_bbs) / math.sqrt(pairs)
        ci95_bb100 = 1.96 * (se_pair / 2.0) * 100.0
    else:
        ci95_bb100 = 0.0

    # Logistic win-rate mapping: +25 BB/100 corresponds to ~73% match win probability
    win_prob = 1.0 / (1.0 + math.exp(-max(-200.0, min(200.0, bb_per_100)) / 25.0))

    if bb_per_100 - ci95_bb100 > 0:
        verdict = "Net Galibiyet"
    elif bb_per_100 > 0:
        verdict = "Üstün"
    elif bb_per_100 + ci95_bb100 >= 0:
        verdict = "Başabaş"
    else:
        verdict = "Geride"

    return {
        "opponent_key": opp_cfg["key"],
        "opponent_name": opp_cfg["name_tr"],
        "anchor_elo": opp_cfg["anchor_elo"],
        "pairs": pairs,
        "hands": hands,
        "bb_per_100": round(bb_per_100, 2),
        "ci95_bb_per_100": round(ci95_bb100, 2),
        "mbb_per_hand": round(mbb_per_hand, 1),
        "win_prob": round(win_prob, 4),
        "verdict_tr": verdict,
    }


def compute_poker_elo(matches: List[Dict[str, Any]]) -> Tuple[int, str]:
    """Compute Maximum-Likelihood Poker Elo from anchor opponent match scores."""
    if not matches:
        return 1200, "Başlangıç"

    observed_score = sum(float(m["win_prob"]) for m in matches)
    lo, hi = 600.0, 2600.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        expected = sum(
            1.0 / (1.0 + 10.0 ** ((float(m["anchor_elo"]) - mid) / 400.0))
            for m in matches
        )
        if expected < observed_score:
            lo = mid
        else:
            hi = mid

    elo = int(round(0.5 * (lo + hi)))
    if elo < 1200:
        tier = "Başlangıç"
    elif elo < 1450:
        tier = "Orta"
    elif elo < 1600:
        tier = "Güçlü"
    elif elo < 1750:
        tier = "Pro"
    else:
        tier = "Usta / GTO Elite"
    return elo, tier


class BenchmarkStore:
    """Thread-safe JSON persistence for Poker Elo benchmark runs."""

    def __init__(self, file_path: str = DEFAULT_BENCHMARK_PATH, max_runs: int = 50):
        self.file_path = file_path
        self.max_runs = max_runs
        self._lock = threading.Lock()
        self._runs: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self._runs = data[: self.max_runs]
            except (OSError, json.JSONDecodeError):
                self._runs = []

    def _persist(self) -> None:
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        tmp = self.file_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._runs, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.file_path)

    def save_run(self, run: Dict[str, Any]) -> None:
        with self._lock:
            self._runs.insert(0, run)
            if len(self._runs) > self.max_runs:
                self._runs = self._runs[: self.max_runs]
            self._persist()

    def latest(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._runs[0] if self._runs else None

    def list_runs(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._runs[:limit])


def run_full_benchmark(
    blueprint_path: str = DEFAULT_BLUEPRINT_PATH,
    snapshot_v1_path: str = DEFAULT_SNAPSHOT_V1_PATH,
    pairs_per_opponent: int = 250,
    base_seed: int = 2026,
    workers: int = 5,
    store: Optional[BenchmarkStore] = None,
) -> Dict[str, Any]:
    """Run Duplicate-Dealing Heads-Up matches against all anchor opponents and compute Elo."""
    t0 = time.perf_counter()

    cur_pp = os.environ.get("PYTHONPATH", "")
    if _BACKEND_DIR not in cur_pp:
        os.environ["PYTHONPATH"] = _BACKEND_DIR + (os.pathsep + cur_pp if cur_pp else "")

    bp = BlueprintLookup(blueprint_path if os.path.exists(blueprint_path) else None)
    tasks = [
        (blueprint_path, snapshot_v1_path, opp, pairs_per_opponent, base_seed + idx * 10000)
        for idx, opp in enumerate(ANCHOR_OPPONENTS)
    ]

    if workers > 1 and pairs_per_opponent >= 50:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            matches = list(pool.map(_run_opponent_match_worker, tasks))
    else:
        matches = [_run_opponent_match_worker(t) for t in tasks]

    elo, tier = compute_poker_elo(matches)
    overall_bb100 = round(statistics.mean(m["bb_per_100"] for m in matches), 2)
    overall_mbb = round(overall_bb100 * 10.0, 1)
    total_hands = sum(m["hands"] for m in matches)
    elapsed = round(time.perf_counter() - t0, 2)

    result = {
        "run_id": uuid.uuid4().hex[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "heads_up",
        "engine_label": "HoldemGTO v3 (1v1 HU)",
        "blueprint_iterations": bp.total_iterations,
        "infosets": bp.infosets,
        "avg_regret": bp.avg_regret,
        "pairs_per_opponent": pairs_per_opponent,
        "total_hands": total_hands,
        "elo": elo,
        "tier_tr": tier,
        "overall_bb_per_100": overall_bb100,
        "overall_mbb_per_hand": overall_mbb,
        "elapsed_seconds": elapsed,
        "matches": matches,
    }

    if store is not None:
        store.save_run(result)
    return result


def play_duplicate_6max_deal(
    challenger_bp: BlueprintLookup,
    opp_cfg: Dict[str, Any],
    opp_bp: BlueprintLookup,
    deal_seed: int,
    models_by_rot: List[Dict[int, OpponentModel]],
) -> int:
    """Play 6 mirrored 6-Max hands (100 BB) rotating Challenger through seats 0..5.

    Every rotation uses the exact same deck (`deal_seed`) and same action RNG seed so
    identical policies produce exact 0.00 +/- 0.00 BB/100 zero-sum variance.
    Returns total Challenger net chips across the 6 hands.
    """
    opp_key = opp_cfg["key"]
    opp_prof = opp_cfg["profile"]
    opp_use_v6 = bool(opp_cfg.get("use_v6", False))
    total_net = 0

    for challenger_seat in range(6):
        cfg = []
        for s in range(6):
            if s == challenger_seat:
                cfg.append({"name": "GTO v6.1", "is_human": False, "profile": "gto_pro", "chips": 1000})
            else:
                cfg.append({"name": f"{opp_cfg['name_tr']} #{s+1}", "is_human": False, "profile": opp_prof, "chips": 1000})

        table = PokerTable(
            mode="six_max",
            small_blind=5,
            big_blind=10,
            starting_stack=1000,
            players_config=cfg,
        )
        table.start_new_hand(seed=deal_seed)
        models = models_by_rot[challenger_seat]
        rot_rng = random.Random(deal_seed * 31 + 7)

        safety = 0
        while table.phase not in ("idle", "showdown") and table.current_actor is not None:
            safety += 1
            if safety > 160:
                raise RuntimeError("6-Max benchmark hand exceeded 160 actions")
            actor = table.current_actor
            if actor == challenger_seat:
                dec = decide_action(
                    table,
                    actor,
                    "gto_pro",
                    models,
                    challenger_bp,
                    rng=rot_rng,
                    fast_mode=True,
                    use_subgame_solver=True,
                    use_v6=True,
                )
                table.apply_action(actor, dec.action, dec.amount)
            else:
                if opp_key == "random_6max":
                    act, amt = _random_bot_action(table, actor, rot_rng)
                    table.apply_action(actor, act, amt)
                else:
                    dec = decide_action(
                        table,
                        actor,
                        opp_prof,
                        models,
                        opp_bp,
                        rng=rot_rng,
                        fast_mode=True,
                        use_subgame_solver=False,
                        use_v6=opp_use_v6,
                    )
                    table.apply_action(actor, dec.action, dec.amount)

        _update_models_for_hand(table, models)
        total_net += table.seats[challenger_seat].chips - 1000

    return total_net


def _run_6max_opponent_match_worker(
    args: Tuple[str, Dict[str, Any], int, int],
) -> Dict[str, Any]:
    """Worker running `deals` duplicate 6-Max deals (x6 hands each) against a 5-opponent pool."""
    bp_path, opp_cfg, deals, base_seed = args
    bp = BlueprintLookup(bp_path if os.path.exists(bp_path) else None)
    # Ensure latest v6.1 checkpoint is loaded inside worker process
    cpp_v6_load()

    models_by_rot = [
        {s: OpponentModel(s, f"Seat {s}") for s in range(6)}
        for _ in range(6)
    ]

    deal_bbs: List[float] = []
    for k in range(deals):
        net_ch = play_duplicate_6max_deal(
            challenger_bp=bp,
            opp_cfg=opp_cfg,
            opp_bp=bp,
            deal_seed=base_seed + k * 13 + 7,
            models_by_rot=models_by_rot,
        )
        deal_bbs.append(net_ch / 10.0)  # big_blind = 10

    hands = deals * 6
    mean_deal_bb = statistics.mean(deal_bbs)
    bb_per_100 = (mean_deal_bb / 6.0) * 100.0
    mbb_per_hand = bb_per_100 * 10.0
    if deals > 1:
        se_deal = statistics.stdev(deal_bbs) / math.sqrt(deals)
        ci95_bb100 = 1.96 * (se_deal / 6.0) * 100.0
    else:
        ci95_bb100 = 0.0

    # In 6-Max, +20 BB/100 corresponds to ~73% match win probability
    win_prob = 1.0 / (1.0 + math.exp(-max(-200.0, min(200.0, bb_per_100)) / 20.0))

    if bb_per_100 - ci95_bb100 > 0:
        verdict = "Net Galibiyet"
    elif bb_per_100 > 0:
        verdict = "Üstün"
    elif bb_per_100 + ci95_bb100 >= 0:
        verdict = "Başabaş"
    else:
        verdict = "Geride"

    return {
        "opponent_key": opp_cfg["key"],
        "opponent_name": opp_cfg["name_tr"],
        "anchor_elo": opp_cfg["anchor_elo"],
        "pairs": deals,
        "hands": hands,
        "bb_per_100": round(bb_per_100, 2),
        "ci95_bb_per_100": round(ci95_bb100, 2),
        "mbb_per_hand": round(mbb_per_hand, 1),
        "win_prob": round(win_prob, 4),
        "verdict_tr": verdict,
    }


def run_6max_benchmark(
    blueprint_path: str = DEFAULT_BLUEPRINT_PATH,
    deals_per_opponent: int = 100,
    base_seed: int = 424242,
    workers: int = 5,
    store: Optional[BenchmarkStore] = None,
) -> Dict[str, Any]:
    """Run True 6-Max Duplicate-Dealing matches (6 seat rotations/deal) for HoldemGTO v6.1."""
    t0 = time.perf_counter()

    cur_pp = os.environ.get("PYTHONPATH", "")
    if _BACKEND_DIR not in cur_pp:
        os.environ["PYTHONPATH"] = _BACKEND_DIR + (os.pathsep + cur_pp if cur_pp else "")

    # Refresh v6.1 checkpoint stats from disk (picks up overnight training automatically!)
    v6_stats = cpp_v6_load() or get_v6_stats()

    tasks = [
        (blueprint_path, opp, deals_per_opponent, base_seed + idx * 10000)
        for idx, opp in enumerate(ANCHOR_OPPONENTS_6MAX)
    ]

    if workers > 1 and deals_per_opponent >= 20:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            matches = list(pool.map(_run_6max_opponent_match_worker, tasks))
    else:
        matches = [_run_6max_opponent_match_worker(t) for t in tasks]

    elo, tier = compute_poker_elo(matches)
    overall_bb100 = round(statistics.mean(m["bb_per_100"] for m in matches), 2)
    overall_mbb = round(overall_bb100 * 10.0, 1)
    total_hands = sum(m["hands"] for m in matches)
    elapsed = round(time.perf_counter() - t0, 2)

    result = {
        "run_id": uuid.uuid4().hex[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "6max_v6",
        "engine_label": "HoldemGTO v6.1 (6-Max)",
        "blueprint_iterations": int(v6_stats.get("total_iterations", 0)),
        "infosets": int(v6_stats.get("infosets", 0)),
        "avg_regret": float(v6_stats.get("avg_regret", 0.0)),
        "pairs_per_opponent": deals_per_opponent,
        "total_hands": total_hands,
        "elo": elo,
        "tier_tr": tier,
        "overall_bb_per_100": overall_bb100,
        "overall_mbb_per_hand": overall_mbb,
        "elapsed_seconds": elapsed,
        "matches": matches,
    }

    if store is not None:
        store.save_run(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Duplicate Poker Elo Benchmark Arena")
    parser.add_argument("--mode", type=str, default="6max_v6", choices=["6max_v6", "heads_up"])
    parser.add_argument("--pairs", type=int, default=100, help="Duplicate deals/pairs per opponent")
    parser.add_argument("--blueprint", type=str, default=DEFAULT_BLUEPRINT_PATH)
    parser.add_argument("--snapshot-v1", type=str, default=DEFAULT_SNAPSHOT_V1_PATH)
    parser.add_argument("--history", type=str, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--seed", type=int, default=424242)
    args = parser.parse_args()

    store = BenchmarkStore(args.history)
    if args.mode == "6max_v6":
        print(f"6-Max v6.1 Duplicate Benchmark basliyor ({args.pairs} dagitim/masa = {args.pairs * 6 * len(ANCHOR_OPPONENTS_6MAX):,} el)...")
        res = run_6max_benchmark(
            blueprint_path=args.blueprint,
            deals_per_opponent=args.pairs,
            base_seed=args.seed,
            store=store,
        )
    else:
        print(f"1v1 HU Duplicate Benchmark basliyor ({args.pairs} cift/rakip = {args.pairs * 2 * len(ANCHOR_OPPONENTS):,} el)...")
        res = run_full_benchmark(
            blueprint_path=args.blueprint,
            snapshot_v1_path=args.snapshot_v1,
            pairs_per_opponent=args.pairs,
            base_seed=args.seed,
            store=store,
        )
    print(
        f"\n>>> POKER ELO: {res['elo']} ({res['tier_tr']}) | "
        f"Ortalama: {res['overall_bb_per_100']:+.2f} BB/100 ({res['overall_mbb_per_hand']:+.1f} mbb/h) | "
        f"Egitim: {res['blueprint_iterations']:,} el ({res['infosets']:,} infoset) | "
        f"Sure: {res['elapsed_seconds']}s <<<"
    )
    for m in res["matches"]:
        print(
            f"  - {m['opponent_name']:<24} (Elo {m['anchor_elo']}) : "
            f"{m['bb_per_100']:+7.2f} +/- {m['ci95_bb_per_100']:.2f} BB/100 "
            f"({m['mbb_per_hand']:+6.1f} mbb/h) [{m['verdict_tr']}]"
        )


if __name__ == "__main__":
    main()
