"""CLI script to train and save the MCCFR+ GTO blueprint & exact checkpoint."""

from __future__ import annotations

import argparse
import os
import sys

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from bot_ai.mccfr import MCCFRTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MCCFR+ GTO poker blueprint (multi-core)")
    parser.add_argument("--iterations", type=int, default=600000, help="Number of MCCFR deals to add")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="CPU worker processes")
    parser.add_argument("--fresh", action="store_true", help="Start fresh instead of resuming checkpoint")
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(_BACKEND_DIR, "data", "mccfr_blueprint.json"),
        help="Output blueprint JSON path",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(_BACKEND_DIR, "data", "mccfr_checkpoint.pkl"),
        help="Exact pickle checkpoint path",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = parser.parse_args()

    trainer = MCCFRTrainer(seed=args.seed)
    if not args.fresh:
        loaded = trainer.load_checkpoint(args.checkpoint, blueprint_fallback_path=args.out)
        if loaded:
            print(
                f"Mevcut checkpoint/blueprint yuklendi ({trainer.total_iterations:,} el, {len(trainer.nodes):,} infoset)."
            )

    def on_progress(done: int, total: int, infosets: int) -> None:
        pct = done * 100.0 / total
        print(f"  [MCCFR+] {done:,}/{total:,} ({pct:.1f}%) | Infoset: {infosets:,}", flush=True)

    print(
        f"MCCFR+ Cok-Cekirdekli Egitim basliyor: +{args.iterations:,} el | {args.workers} CPU cekirdegi..."
    )
    stats = trainer.train_parallel(
        iterations=args.iterations,
        workers=args.workers,
        sync_rounds=4,
        progress_callback=on_progress,
    )
    trainer.save_checkpoint(args.checkpoint)
    trainer.save_blueprint(args.out)
    print(
        f"Tamamlandi! Sure: {stats['elapsed_seconds']}s | "
        f"Toplam Iterasyon: {stats['total_iterations']:,} | "
        f"Infoset: {stats['infosets']:,} | Avg Regret: {stats['avg_regret']} | "
        f"Strategy Delta: {stats['strategy_delta']}"
    )


if __name__ == "__main__":
    main()
