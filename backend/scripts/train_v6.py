"""HoldemGTO v6 Compact-Pro 6-Max Sweet-Spot Trainer.

Trains the ~25k-40k-infoset Native 6-Max 4-Street MCCFR+ Blueprint:
- Preflop: 169 exact hands x 6 positions (UTG..BB) x 4 pot types (ZERO preflop abstraction)
- Postflop: 24 2D Draw/Blocker-aware buckets x IP/OOP x HU/Multiway x Texture x SPR x Facing
- Full 4-street (Preflop -> Flop -> Turn -> River) 5-action multi-sizing tree!

Usage:
    # Quick (~60s, +24M 6-Max hands)
    .\\backend\\.venv\\Scripts\\python.exe backend\\scripts\\train_v6.py --hands 24000000

    # Deep overnight (~15-25 min, +300M 6-Max hands -> 10,000+ visits/infoset!)
    .\\backend\\.venv\\Scripts\\python.exe backend\\scripts\\train_v6.py --hands 300000000 --rounds 10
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


def main() -> None:
    parser = argparse.ArgumentParser(description="HoldemGTO v6 Compact-Pro 6-Max Trainer")
    parser.add_argument("--hands", type=int, default=60_000_000, help="Total 6-Max hands to add")
    parser.add_argument("--rounds", type=int, default=3, help="Number of checkpoint rounds")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    if not is_cpp_v6_available():
        raise SystemExit("ERROR: C++20 v6 engine (poker_cpp.dll) unavailable.")

    per_round = max(1_000_000, args.hands // max(1, args.rounds))
    print(f"HoldemGTO v6 Compact-Pro 6-Max Trainer | +{args.hands:,} hands ({args.rounds} rounds x {per_round:,}) | threads={args.threads}", flush=True)
    t0 = time.perf_counter()

    for r in range(args.rounds):
        st = cpp_v6_train(
            iterations=per_round,
            num_threads=args.threads,
            seed=6600 + r * 1013,
            reset_from_scratch=(args.reset and r == 0),
        )
        spd = st["iterations_added"] / max(0.01, st["elapsed_seconds"])
        vpi = st["total_iterations"] / max(1, st["infosets"])
        print(
            f"  Round {r+1}/{args.rounds} -> Total: {st['total_iterations']:,} hands | "
            f"Infosets: {st['infosets']:,} ({vpi:,.0f} visits/infoset) | "
            f"AvgRegret: {st['avg_regret']:.6f} | Delta: {st['strategy_delta']:.6f} | "
            f"{st['elapsed_seconds']:.1f}s ({spd:,.0f} hands/s)",
            flush=True,
        )

    print(f"[DONE] Finished in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
