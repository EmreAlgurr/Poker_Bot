"""RTX 4060 PyTorch Residual Counterfactual Value Network (CFV-Net).

Predicts exact Turn-continuation Counterfactual Values (in pot-share units)
for all 64 2D postflop buckets (16 hand-strength tiers x 4 draw/blocker tiers)
given the public board, pot/SPR state, position, and both players' belief ranges.

Used as the leaf-value oracle inside our C++20 Depth-Limited Flop Subgame Solver
(DeepStack / ReBeL / Pluribus architecture).
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

from bot_ai.cpp_bridge import cpp_encode_cfv_features, cpp_generate_turn_cfv_dataset, is_cpp_v4_available

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(_BACKEND_DIR, "data", "cfv_value_net.pt")
DEFAULT_DATASET_PATH = os.path.join(_BACKEND_DIR, "data", "cfv_dataset.npz")

INPUT_DIM = 188
OUTPUT_DIM = 64


if TORCH_AVAILABLE:

    class _ResBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.05) -> None:
            super().__init__()
            self.fc1 = nn.Linear(dim, dim)
            self.ln1 = nn.LayerNorm(dim)
            self.fc2 = nn.Linear(dim, dim)
            self.ln2 = nn.LayerNorm(dim)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.ln1(self.fc1(x)))
            h = self.drop(h)
            h = self.ln2(self.fc2(h))
            return F.silu(x + h)

    class CFVValueNet(nn.Module):
        """4-Block Residual MLP (~2.2M params) for fast (<0.5ms on RTX 4060) CFV inference."""

        def __init__(self, in_dim: int = INPUT_DIM, hidden: int = 512, num_blocks: int = 4, out_dim: int = OUTPUT_DIM) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
            )
            self.blocks = nn.ModuleList([_ResBlock(hidden) for _ in range(num_blocks)])
            self.head = nn.Linear(hidden, out_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.stem(x)
            for blk in self.blocks:
                h = blk(h)
            return self.head(h)


class _CFVRuntime:
    def __init__(self) -> None:
        self.model: Optional[Any] = None
        self.device: Optional[Any] = None
        self.meta: Dict[str, Any] = {"loaded": False, "device": "none", "samples_trained": 0, "val_mae": None}
        self._tried_load = False

    def ensure_loaded(self, model_path: str = DEFAULT_MODEL_PATH) -> bool:
        if self.model is not None:
            return True
        if self._tried_load:
            return False
        self._tried_load = True
        return self.load(model_path)

    def load(self, model_path: str = DEFAULT_MODEL_PATH) -> bool:
        if not TORCH_AVAILABLE or not os.path.isfile(model_path):
            return False
        try:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(model_path, map_location=dev, weights_only=False)
            hidden = int(ckpt.get("hidden", 512))
            num_blocks = int(ckpt.get("num_blocks", 4))
            model = CFVValueNet(INPUT_DIM, hidden, num_blocks, OUTPUT_DIM).to(dev)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.model = model
            self.device = dev
            self.meta = {
                "loaded": True,
                "device": str(dev),
                "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
                "samples_trained": int(ckpt.get("samples_trained", 0)),
                "epochs": int(ckpt.get("epochs", 0)),
                "val_mae": ckpt.get("val_mae"),
                "val_huber": ckpt.get("val_huber"),
            }
            return True
        except Exception:
            self.model = None
            return False


_RUNTIME = _CFVRuntime()
_CACHED_CUDA_OK: Optional[bool] = None
_CACHED_GPU_NAME: Optional[str] = None


def is_neural_cfv_ready() -> bool:
    return _RUNTIME.ensure_loaded()


def get_neural_cfv_status() -> Dict[str, Any]:
    global _CACHED_CUDA_OK, _CACHED_GPU_NAME
    _RUNTIME.ensure_loaded()
    if _CACHED_CUDA_OK is None:
        _CACHED_CUDA_OK = bool(TORCH_AVAILABLE and torch.cuda.is_available())
        _CACHED_GPU_NAME = torch.cuda.get_device_name(0) if _CACHED_CUDA_OK else None
    return {
        "torch_available": TORCH_AVAILABLE,
        "cuda_available": _CACHED_CUDA_OK,
        "gpu_name": _CACHED_GPU_NAME,
        **dict(_RUNTIME.meta),
    }


def predict_flop_leaf_cfv(
    board: Sequence[int],
    pot: float,
    eff_stack: float,
    hero_is_ip: bool,
    range_p0_1326: Sequence[float],
    range_p1_1326: Sequence[float],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Predict 64-bucket Turn-continuation CFV vectors for P0 & P1 on RTX 4060 GPU.

    When called on a 3-card Flop, evaluates 6 stratified deterministic Turn cards
    (exact 4-card in-distribution Turn inputs!) in a single batch=12 GPU forward pass (~2 ms)
    and averages them to obtain the expected Flop->Turn continuation CFV!
    """
    if not TORCH_AVAILABLE or not is_cpp_v4_available() or not _RUNTIME.ensure_loaded():
        return None
    assert _RUNTIME.model is not None and _RUNTIME.device is not None

    if len(board) == 3:
        bset = set(int(c) for c in board)
        rem = [c for c in range(52) if c not in bset]
        # Pick 6 evenly spaced Turn cards covering all 4 suits & low/mid/high ranks
        step = max(1, len(rem) // 6)
        turn_cards = [rem[(i * step) % len(rem)] for i in range(6)]
        xs = []
        for tc in turn_cards:
            b4 = [int(board[0]), int(board[1]), int(board[2]), tc]
            xs.append(cpp_encode_cfv_features(b4, pot, eff_stack, hero_is_ip, range_p0_1326, range_p1_1326))
            xs.append(cpp_encode_cfv_features(b4, pot, eff_stack, not hero_is_ip, range_p1_1326, range_p0_1326))
        batch = np.stack(xs, axis=0)
        with torch.no_grad():
            t_in = torch.from_numpy(batch).to(_RUNTIME.device, non_blocking=True)
            out = _RUNTIME.model(t_in).clamp(-0.4, 1.4).cpu().numpy().astype(np.float32)
        p0_avg = out[0::2].mean(axis=0)
        p1_avg = out[1::2].mean(axis=0)
        # ReBeL / DeepStack zero-sum conservation projection: E[p0] + E[p1] == 1.0 pot
        zs_shift = 0.5 * (float(p0_avg.mean() + p1_avg.mean()) - 1.0)
        p0_avg = np.clip(p0_avg - zs_shift, 0.0, 1.0).astype(np.float32)
        p1_avg = np.clip(p1_avg - zs_shift, 0.0, 1.0).astype(np.float32)
        return p0_avg, p1_avg

    x0 = cpp_encode_cfv_features(board, pot, eff_stack, hero_is_ip, range_p0_1326, range_p1_1326)
    x1 = cpp_encode_cfv_features(board, pot, eff_stack, not hero_is_ip, range_p1_1326, range_p0_1326)
    batch = np.stack([x0, x1], axis=0)

    with torch.no_grad():
        t_in = torch.from_numpy(batch).to(_RUNTIME.device, non_blocking=True)
        out = _RUNTIME.model(t_in).clamp(-0.4, 1.4).cpu().numpy().astype(np.float32)
    zs_shift = 0.5 * (float(out[0].mean() + out[1].mean()) - 1.0)
    return (
        np.clip(out[0] - zs_shift, 0.0, 1.0).astype(np.float32),
        np.clip(out[1] - zs_shift, 0.0, 1.0).astype(np.float32),
    )


def generate_and_train_cfv_net(
    new_samples: int = 1200,
    dcfr_iters: int = 40,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    num_threads: int = 14,
    seed: int = 42,
    append_dataset: bool = True,
    model_path: str = DEFAULT_MODEL_PATH,
    dataset_path: str = DEFAULT_DATASET_PATH,
) -> Dict[str, Any]:
    """Generate Turn DCFR ground-truth data on 14 CPU cores and train CFVValueNet on RTX 4060 CUDA."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch kurulu değil.")
    if not is_cpp_v4_available():
        raise RuntimeError("C++20 v4 motoru kullanılabilir değil.")

    t_gen0 = time.perf_counter()
    X_new, Y_new, M_new, ok_cnt = cpp_generate_turn_cfv_dataset(
        num_samples=new_samples,
        dcfr_iters=dcfr_iters,
        num_threads=num_threads,
        seed=seed,
    )
    gen_sec = round(time.perf_counter() - t_gen0, 2)

    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
    if append_dataset and os.path.isfile(dataset_path):
        old = np.load(dataset_path)
        X = np.concatenate([old["X"], X_new], axis=0)
        Y = np.concatenate([old["Y"], Y_new], axis=0)
        M = np.concatenate([old["M"], M_new], axis=0)
    else:
        X, Y, M = X_new, Y_new, M_new

    np.savez_compressed(dataset_path, X=X, Y=Y, M=M)

    # Train/Val split (90/10)
    N = X.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    split = max(1, int(N * 0.9))
    tr_idx, va_idx = perm[:split], perm[split:]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CFVValueNet(INPUT_DIM, hidden=512, num_blocks=4, out_dim=OUTPUT_DIM).to(dev)
    if os.path.isfile(model_path):
        try:
            ckpt = torch.load(model_path, map_location=dev, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
        except Exception:
            pass

    X_tr = torch.from_numpy(X[tr_idx]).to(dev)
    Y_tr = torch.from_numpy(Y[tr_idx]).to(dev)
    M_tr = torch.from_numpy(M[tr_idx]).to(dev)

    X_va = torch.from_numpy(X[va_idx]).to(dev)
    Y_va = torch.from_numpy(Y[va_idx]).to(dev)
    M_va = torch.from_numpy(M[va_idx]).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    t_tr0 = time.perf_counter()
    best_val_mae = 1e9
    best_val_huber = 1e9
    best_state = None

    for ep in range(epochs):
        model.train()
        order = torch.randperm(X_tr.shape[0], device=dev)
        for start in range(0, X_tr.shape[0], batch_size):
            b_idx = order[start : start + batch_size]
            xb, yb, mb = X_tr[b_idx], Y_tr[b_idx], M_tr[b_idx]
            opt.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    pred = model(xb)
                    diff = F.smooth_l1_loss(pred, yb, reduction="none", beta=0.05)
                    loss = (diff * mb).sum() / mb.sum().clamp_min(1.0)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                pred = model(xb)
                diff = F.smooth_l1_loss(pred, yb, reduction="none", beta=0.05)
                loss = (diff * mb).sum() / mb.sum().clamp_min(1.0)
                loss.backward()
                opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(X_va)
            v_huber = ((F.smooth_l1_loss(vp, Y_va, reduction="none", beta=0.05) * M_va).sum() / M_va.sum().clamp_min(1.0)).item()
            v_mae = (((vp - Y_va).abs() * M_va).sum() / M_va.sum().clamp_min(1.0)).item()
            if v_mae < best_val_mae:
                best_val_mae = v_mae
                best_val_huber = v_huber
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_sec = round(time.perf_counter() - t_tr0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(
        {
            "state_dict": best_state or model.state_dict(),
            "hidden": 512,
            "num_blocks": 4,
            "samples_trained": int(N),
            "epochs": int(epochs),
            "val_mae": round(float(best_val_mae), 5),
            "val_huber": round(float(best_val_huber), 6),
        },
        model_path,
    )

    # Hot-reload into runtime singleton
    _RUNTIME._tried_load = False
    _RUNTIME.load(model_path)

    return {
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
        "new_samples": int(ok_cnt),
        "total_dataset_samples": int(N),
        "gen_seconds": gen_sec,
        "train_seconds": train_sec,
        "epochs": int(epochs),
        "val_mae_pot_share": round(float(best_val_mae), 5),
        "val_huber": round(float(best_val_huber), 6),
        "model_path": model_path,
    }
