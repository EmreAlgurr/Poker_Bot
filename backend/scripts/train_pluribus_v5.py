"""HoldemGTO v5 ("True 6-Max Pluribus + ReBeL-1326") Training Pipeline.

Runs ALL 4 Pluribus/ReBeL pillars on your 16-core CPU + RTX 4060 8GB GPU:
1. Native 6-Max C++20 OpenMP External-Sampling MCCFR+ (`cpp_mccfr_6max_v5.bin`):
   - Real 6-player NLHE (UTG/HJ/CO/BTN/SB/BB), HU/3-way/4+way multiway pots
   - Exact 169 Preflop + 64 2D Postflop + 3 SPR + 5-action multi-sizing tree
2. End-to-End ReBeL-1326 Iterative Self-Play Loop (`rebel_1326_net.pt`):
   - Plays real 6-Max self-play hands to collect in-distribution Turn belief states
   - Solves exact 1,326-combo 48-river-runout Turn DCFR on 14 CPU cores
   - Trains ~16.7M-param 6-Block 1024-dim ReBeL-1326 Residual Net on RTX 4060 CUDA (FP16 AMP)

Usage:
    # Fast smoke bootstrap (~60-90s)
    .\\backend\\.venv\\Scripts\\python.exe backend\\scripts\\train_pluribus_v5.py --mode quick

    # Strong 6-Max Pluribus (~25-35 min)
    .\\backend\\.venv\\Scripts\\python.exe backend\\scripts\\train_pluribus_v5.py --mode strong

    # Overnight Monster 6-Max Pluribus + ReBeL (~3-4 hours, resumable checkpoints!)
    .\\backend\\.venv\\Scripts\\python.exe backend\\scripts\\train_pluribus_v5.py --mode overnight
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from bot_ai.cpp_bridge import cpp_v5_6max_train, is_cpp_v5_available
from neural.rebel_net import get_rebel_1326_status, run_rebel_selfplay_iteration


PRESETS = {
    "quick": {
        "sixmax_iters": 4_000_000,
        "sixmax_rounds": 1,
        "rebel_states_per_round": 250,
        "rebel_dcfr_iters": 30,
        "rebel_epochs": 20,
        "rebel_rounds": 1,
    },
    "strong": {
        "sixmax_iters": 20_000_000,
        "sixmax_rounds": 3,        # 60M native 6-Max hands
        "rebel_states_per_round": 1_500,
        "rebel_dcfr_iters": 40,
        "rebel_epochs": 30,
        "rebel_rounds": 3,         # 4,500 real 6-Max self-play Turn DCFR subgames
    },
    "overnight": {
        "sixmax_iters": 35_000_000,
        "sixmax_rounds": 8,        # 280M native 6-Max hands!
        "rebel_states_per_round": 3_000,
        "rebel_dcfr_iters": 45,
        "rebel_epochs": 35,
        "rebel_rounds": 8,         # 24,000 real 6-Max self-play Turn DCFR subgames!
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="HoldemGTO v5 True 6-Max Pluribus + ReBeL-1326 Pipeline")
    parser.add_argument("--mode", choices=list(PRESETS.keys()), default="quick")
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--skip-6max", action="store_true")
    parser.add_argument("--skip-rebel", action="store_true")
    args = parser.parse_args()

    if not is_cpp_v5_available():
        raise SystemExit("ERROR: C++20 v5 engine (poker_cpp.dll) is not available.")

    cfg = PRESETS[args.mode]
    print("=" * 76, flush=True)
    print(f" HoldemGTO v5 (True 6-Max Pluribus + ReBeL-1326) | mode={args.mode} | threads={args.threads}", flush=True)
    print(f" GPU Status: {get_rebel_1326_status()}", flush=True)
    print("=" * 76, flush=True)

    t_all = time.perf_counter()

    if not args.skip_6max:
        for r in range(cfg["sixmax_rounds"]):
            print(f"\n[Native 6-Max v5 Blueprint] Round {r + 1}/{cfg['sixmax_rounds']} (+{cfg['sixmax_iters']:,} 6-Max hands)...", flush=True)
            st = cpp_v5_6max_train(
                iterations=cfg["sixmax_iters"],
                num_threads=args.threads,
                seed=5500 + r * 1009,
                reset_from_scratch=(args.reset and r == 0),
            )
            speed = st["iterations_added"] / max(0.01, st["elapsed_seconds"])
            print(
                f"  -> Total: {st['total_iterations']:,} 6-Max hands | Infosets: {st['infosets']:,} | "
                f"AvgRegret: {st['avg_regret']:.6f} | {st['elapsed_seconds']:.2f}s ({speed:,.0f} hands/s)",
                flush=True,
            )

    if not args.skip_rebel:
        for r in range(cfg["rebel_rounds"]):
            print(
                f"\n[RTX 4060 ReBeL-1326 Self-Play] Round {r + 1}/{cfg['rebel_rounds']} "
                f"(+{cfg['rebel_states_per_round']:,} real 6-Max Turn states, {cfg['rebel_epochs']} epochs)...",
                flush=True,
            )
            res = run_rebel_selfplay_iteration(
                new_states=cfg["rebel_states_per_round"],
                dcfr_iters=cfg["rebel_dcfr_iters"],
                epochs=cfg["rebel_epochs"],
                num_threads=args.threads,
                seed=9900 + r * 277,
                append_buffer=not (args.reset and r == 0),
            )
            print(
                f"  -> GPU: {res['gpu_name'] or res['device']} ({res['params']/1e6:.1f}M params) | "
                f"Buffer: {res['buffer_size']:,} states | Collect: {res['collect_seconds']}s | "
                f"DCFR Solve: {res['solve_seconds']}s | GPU Train: {res['train_seconds']}s | "
                f"Val MAE: {res['val_mae_pot_share']:.4f} pot-share",
                flush=True,
            )

    print(f"\n[DONE] HoldemGTO v5 pipeline finished in {time.perf_counter() - t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
