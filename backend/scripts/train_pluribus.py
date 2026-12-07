"""HoldemGTO v4 ("Pluribus-Class") Multi-Stage Training Pipeline.

Combines:
1. C++20 OpenMP v4 Blueprint Trainer:
   - Zero-abstraction 169 exact Preflop hands
   - 64 2D Postflop buckets (16 hand-strength tiers x 4 draw/blocker tiers)
   - 3 SPR buckets + 5-action multi-sizing tree (Fold, Call, 33%, 75%, Overbet/All-in)
2. 14-Core C++20 Turn DCFR Ground-Truth Generator + RTX 4060 CUDA PyTorch CFV Value Network:
   - Generates exact 44-river-runout Turn DCFR Counterfactual Value targets
   - Trains 4-Block Residual MLP (~2.2M params, FP16 AMP) on RTX 4060 GPU
   - Powers live Depth-Limited Flop Subgame Search (<25ms)

Usage:
    # Fast bootstrap (~40s)
    .\\backend\\.venv\\Scripts\\python.exe backend\\scripts\\train_pluribus.py --mode quick

    # Strong training (~8-12 min)
    .\\backend\\.venv\\Scripts\\python.exe backend\\scripts\\train_pluribus.py --mode strong

    # Overnight Pluribus-grade run (hours, resumable checkpoints every stage)
    .\\backend\\.venv\\Scripts\\python.exe backend\\scripts\\train_pluribus.py --mode overnight
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from bot_ai.cpp_bridge import cpp_v4_train, is_cpp_v4_available
from neural.value_net import generate_and_train_cfv_net, get_neural_cfv_status


PRESETS = {
    "quick": {
        "v4_iters": 12_000_000,
        "v4_rounds": 1,
        "cfv_samples_per_round": 1_200,
        "cfv_dcfr_iters": 35,
        "cfv_epochs": 30,
        "cfv_rounds": 1,
    },
    "strong": {
        "v4_iters": 40_000_000,
        "v4_rounds": 2,
        "cfv_samples_per_round": 4_000,
        "cfv_dcfr_iters": 45,
        "cfv_epochs": 40,
        "cfv_rounds": 2,
    },
    "overnight": {
        "v4_iters": 50_000_000,
        "v4_rounds": 6,          # 300,000,000 hands total!
        "cfv_samples_per_round": 6_000,
        "cfv_dcfr_iters": 50,
        "cfv_epochs": 45,
        "cfv_rounds": 8,         # 48,000 exact Turn DCFR subgames on RTX 4060!
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description="HoldemGTO v4 Pluribus-Class Training Pipeline")
    parser.add_argument("--mode", choices=list(PRESETS.keys()), default="quick")
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--reset", action="store_true", help="Reset v4 blueprint & CFV dataset from scratch")
    parser.add_argument("--skip-blueprint", action="store_true")
    parser.add_argument("--skip-neural", action="store_true")
    args = parser.parse_args()

    if not is_cpp_v4_available():
        raise SystemExit("ERROR: C++20 v4 engine (poker_cpp.dll) is not available.")

    cfg = PRESETS[args.mode]
    print("=" * 72, flush=True)
    print(f" HoldemGTO v4 (Pluribus-Class) Training Pipeline | mode={args.mode} | threads={args.threads}", flush=True)
    print(f" GPU Status: {get_neural_cfv_status()}", flush=True)
    print("=" * 72, flush=True)

    t_all = time.perf_counter()

    if not args.skip_blueprint:
        for r in range(cfg["v4_rounds"]):
            print(f"\n[Blueprint v4] Round {r + 1}/{cfg['v4_rounds']} (+{cfg['v4_iters']:,} hands)...")
            st = cpp_v4_train(
                iterations=cfg["v4_iters"],
                num_threads=args.threads,
                seed=4200 + r * 997,
                reset_from_scratch=(args.reset and r == 0),
            )
            speed = st["iterations_added"] / max(0.01, st["elapsed_seconds"])
            print(
                f"  -> Total: {st['total_iterations']:,} hands | Infosets: {st['infosets']:,} | "
                f"AvgRegret: {st['avg_regret']:.6f} | Delta: {st['strategy_delta']:.6f} | "
                f"{st['elapsed_seconds']:.2f}s ({speed:,.0f} hands/s)",
                flush=True,
            )

    if not args.skip_neural:
        for r in range(cfg["cfv_rounds"]):
            print(
                f"\n[RTX 4060 CFV-Net] Round {r + 1}/{cfg['cfv_rounds']} "
                f"(+{cfg['cfv_samples_per_round']:,} Turn DCFR subgames, {cfg['cfv_epochs']} epochs)..."
            )
            res = generate_and_train_cfv_net(
                new_samples=cfg["cfv_samples_per_round"],
                dcfr_iters=cfg["cfv_dcfr_iters"],
                epochs=cfg["cfv_epochs"],
                num_threads=args.threads,
                seed=7700 + r * 131,
                append_dataset=not (args.reset and r == 0),
            )
            print(
                f"  -> Device: {res['gpu_name'] or res['device']} | "
                f"Dataset: {res['total_dataset_samples']:,} subgames | "
                f"Gen: {res['gen_seconds']}s | Train: {res['train_seconds']}s | "
                f"Val MAE: {res['val_mae_pot_share']:.4f} pot-share",
                flush=True,
            )

    print(f"\n[DONE] Pipeline finished in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
