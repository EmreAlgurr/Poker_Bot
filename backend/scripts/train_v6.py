"""HoldemGTO v6-XL 6-Max Sweet-Spot Trainer (~100k-140k high-signal infosets).

Architecture:
- Preflop : 169 exact hands x 6 positions (UTG..BB) x 4 pot types x Squeeze/Multiway flag
- Postflop: 64 2D Draw/Blocker buckets x IP/OOP x HU/Multiway x SRP/3BP x 4 Textures x 3 SPR x 4 Facing
- Full 4-street (Preflop -> Flop -> Turn -> River) 5-action multi-sizing tree!

Presets (on 12-thread CPU):
  --preset quick :   20,000,000 hands (~1 min, smoke bootstrap)
  --preset 1h    :  800,000,000 hands (~45-60 min -> ~7,000 visits/infoset)
  --preset 3h    : 2,400,000,000 hands (~2.5-3 hours -> ~20,000+ visits/infoset!)
  --preset 8h    : 6,500,000,000 hands (~7-9 hours overnight -> ~55,000+ visits/infoset!)

Saves a lossless checkpoint after every round (~3-6 min) so you can stop & resume anytime!
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from bot_ai.cpp_bridge import cpp_v6_train, is_cpp_v6_available


PRESETS = {
    "quick": (20_000_000, 1),
    "1h": (800_000_000, 16),       # 16 rounds x 50M
    "3h": (2_400_000_000, 48),     # 48 rounds x 50M
    "8h": (6_500_000_000, 130),    # 130 rounds x 50M
}


def main() -> None:
    parser = argparse.ArgumentParser(description="HoldemGTO v6-XL 6-Max Sweet-Spot Trainer")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default=None)
    parser.add_argument("--hands", type=int, default=None, help="Custom total 6-Max hands to add")
    parser.add_argument("--rounds", type=int, default=None, help="Custom number of checkpoint rounds")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    if not is_cpp_v6_available():
        raise SystemExit("ERROR: C++20 v6 engine (poker_cpp.dll) unavailable.")

    if args.preset:
        total_hands, rounds = PRESETS[args.preset]
    else:
        total_hands = args.hands or 50_000_000
        rounds = args.rounds or max(1, total_hands // 50_000_000)

    per_round = max(1_000_000, total_hands // max(1, rounds))
    print(
        f"HoldemGTO v6-XL 6-Max Trainer | +{total_hands:,} hands "
        f"({rounds} rounds x {per_round:,}) | threads={args.threads}",
        flush=True,
    )
    t0 = time.perf_counter()

    base_seed = int(time.time_ns() & 0xFFFFFFFF)
    for r in range(rounds):
        st = cpp_v6_train(
            iterations=per_round,
            num_threads=args.threads,
            seed=(base_seed ^ (7600 + r * 1019)),
            reset_from_scratch=(args.reset and r == 0),
        )
        spd = st["iterations_added"] / max(0.01, st["elapsed_seconds"])
        vpi = st["total_iterations"] / max(1, st["infosets"])
        elapsed_min = (time.perf_counter() - t0) / 60.0
        print(
            f"  Round {r+1:3d}/{rounds} [{elapsed_min:5.1f}m] -> Total: {st['total_iterations']:,} hands | "
            f"Infosets: {st['infosets']:,} ({vpi:,.0f} visits/infoset) | "
            f"AvgRegret: {st['avg_regret']:.6f} | Delta: {st['strategy_delta']:.6f} | "
            f"{spd:,.0f} hands/s",
            flush=True,
        )

    print(f"[DONE] Finished in {(time.perf_counter() - t0)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
