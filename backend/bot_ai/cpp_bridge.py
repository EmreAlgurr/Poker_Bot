"""Python ctypes bridge to the C++20 OpenMP Poker Engine (poker_cpp.dll).

Provides:
- Ultra-fast 7-card bitmask evaluator & 16-bucket abstraction
- Fast C++ Monte Carlo equity vs weighted 1,326-combo ranges
- Real-Time PioSOLVER-style DCFR River & Turn Subgame Solver (with exact Nash Exploitability)
- High-speed multi-core C++20 DCFR/MCCFR+ blueprint trainer
"""

from __future__ import annotations

import ctypes
import os
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CPP_DIR = os.path.join(_BACKEND_DIR, "cpp_engine")
_DLL_PATH = os.path.join(_CPP_DIR, "poker_cpp.dll")


class CSubgameResult(ctypes.Structure):
    _fields_ = [
        ("prob_fold", ctypes.c_double),
        ("prob_call", ctypes.c_double),
        ("prob_raise", ctypes.c_double),
        ("ev_fold", ctypes.c_double),
        ("ev_call", ctypes.c_double),
        ("ev_raise", ctypes.c_double),
        ("best_raise_to", ctypes.c_int),
        ("exploitability_pct", ctypes.c_double),
        ("iterations", ctypes.c_int),
        ("active_combos", ctypes.c_int),
        ("elapsed_ms", ctypes.c_double),
        ("valid", ctypes.c_int),
        ("num_actions", ctypes.c_int),
        ("action_types", ctypes.c_int * 8),
        ("action_amounts", ctypes.c_int * 8),
        ("action_probs", ctypes.c_double * 8),
        ("action_evs", ctypes.c_double * 8),
    ]


class CMCCFRTrainStats(ctypes.Structure):
    _fields_ = [
        ("total_iterations", ctypes.c_int64),
        ("iterations_added", ctypes.c_int64),
        ("infosets", ctypes.c_int),
        ("avg_regret", ctypes.c_double),
        ("strategy_delta", ctypes.c_double),
        ("elapsed_seconds", ctypes.c_double),
        ("threads_used", ctypes.c_int),
    ]


PROGRESS_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int64, ctypes.c_int64, ctypes.c_int)


class _CppEngine:
    def __init__(self) -> None:
        self.lib: Optional[ctypes.CDLL] = None
        self.available: bool = False
        self.version: int = 0
        self.error: Optional[str] = None
        self._load()

    def _load(self) -> None:
        if not os.path.exists(_DLL_PATH):
            self.error = f"poker_cpp.dll not found at {_DLL_PATH}"
            return
        try:
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(_CPP_DIR)
                mingw_bin = r"C:\msys64\mingw64\bin"
                if os.path.isdir(mingw_bin):
                    os.add_dll_directory(mingw_bin)
            lib = ctypes.CDLL(_DLL_PATH)

            lib.cpp_version.restype = ctypes.c_int

            lib.cpp_evaluate_cards.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            lib.cpp_evaluate_cards.restype = ctypes.c_uint32

            lib.cpp_preflop_bucket.argtypes = [ctypes.c_int, ctypes.c_int]
            lib.cpp_preflop_bucket.restype = ctypes.c_int

            lib.cpp_fast_postflop_bucket.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.cpp_fast_postflop_bucket.restype = None

            lib.cpp_estimate_equity.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_uint64,
            ]
            lib.cpp_estimate_equity.restype = ctypes.c_double

            lib.cpp_solve_postflop_subgame.argtypes = [
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_double,
                ctypes.POINTER(CSubgameResult),
            ]
            lib.cpp_solve_postflop_subgame.restype = None

            lib.cpp_mccfr_train.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_int64,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_int,
                PROGRESS_CB_TYPE,
                ctypes.POINTER(CMCCFRTrainStats),
            ]
            lib.cpp_mccfr_train.restype = ctypes.c_int

            self.version = int(lib.cpp_version())
            self.lib = lib
            self.available = True
            self.error = None
        except Exception as exc:
            self.error = str(exc)
            self.available = False


_ENGINE = _CppEngine()


def is_cpp_available() -> bool:
    return _ENGINE.available


def cpp_status() -> Dict[str, Any]:
    return {
        "available": _ENGINE.available,
        "version": _ENGINE.version,
        "dll_path": _DLL_PATH,
        "error": _ENGINE.error,
    }


def cpp_preflop_bucket(c1: int, c2: int) -> int:
    assert _ENGINE.lib is not None
    return int(_ENGINE.lib.cpp_preflop_bucket(int(c1), int(c2)))


def cpp_fast_postflop_bucket(hole_cards: Sequence[int], board: Sequence[int]) -> Tuple[int, int]:
    assert _ENGINE.lib is not None
    b_arr = (ctypes.c_int * len(board))(*[int(c) for c in board])
    out_b = ctypes.c_int(0)
    out_t = ctypes.c_int(0)
    _ENGINE.lib.cpp_fast_postflop_bucket(
        int(hole_cards[0]),
        int(hole_cards[1]),
        b_arr,
        len(board),
        ctypes.byref(out_b),
        ctypes.byref(out_t),
    )
    return int(out_b.value), int(out_t.value)


def cpp_estimate_equity(
    hero_cards: Sequence[int],
    board: Sequence[int],
    num_opponents: int = 1,
    range_weights_1326: Optional[Sequence[float]] = None,
    iterations: int = 500,
    seed: int = 1337,
) -> float:
    assert _ENGINE.lib is not None
    b_len = len(board)
    b_arr = (ctypes.c_int * max(1, b_len))(*[int(c) for c in board]) if b_len > 0 else (ctypes.c_int * 1)(0)
    if range_weights_1326 is not None and len(range_weights_1326) == 1326:
        r_arr = (ctypes.c_float * 1326)(*range_weights_1326)
        r_ptr = ctypes.cast(r_arr, ctypes.POINTER(ctypes.c_float))
    else:
        r_ptr = ctypes.POINTER(ctypes.c_float)()

    return float(
        _ENGINE.lib.cpp_estimate_equity(
            int(hero_cards[0]),
            int(hero_cards[1]),
            b_arr,
            b_len,
            int(num_opponents),
            r_ptr,
            int(iterations),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
        )
    )


def cpp_solve_postflop_subgame(
    board: Sequence[int],
    hero_cards: Sequence[int],
    hero_is_oop: bool,
    pot: float,
    eff_stack: float,
    to_call: float,
    hero_street_bet: int,
    min_raise_add: int,
    hero_range_1326: Sequence[float],
    opp_range_1326: Sequence[float],
    max_iters: int = 200,
    target_exploitability_pct: float = 0.35,
) -> Optional[Dict[str, Any]]:
    """Run exact blocker-aware C++20 DCFR Subgame Solver for Turn (4) or River (5)."""
    if not _ENGINE.available or _ENGINE.lib is None:
        return None
    if len(board) not in (3, 4, 5):
        return None

    b_arr = (ctypes.c_int * len(board))(*[int(c) for c in board])
    r0_arr = (ctypes.c_float * 1326)(*hero_range_1326)
    r1_arr = (ctypes.c_float * 1326)(*opp_range_1326)
    out = CSubgameResult()

    _ENGINE.lib.cpp_solve_postflop_subgame(
        b_arr,
        len(board),
        int(hero_cards[0]),
        int(hero_cards[1]),
        1 if hero_is_oop else 0,
        float(pot),
        float(eff_stack),
        float(to_call),
        int(hero_street_bet),
        int(max(1, min_raise_add)),
        r0_arr,
        r1_arr,
        int(max_iters),
        float(target_exploitability_pct),
        ctypes.byref(out),
    )
    if not out.valid:
        return None

    type_names = {0: "fold", 1: "check" if to_call <= 0 else "call", 2: "bet" if to_call <= 0 else "raise", 3: "all_in"}
    actions = []
    for i in range(out.num_actions):
        actions.append(
            {
                "type": type_names.get(int(out.action_types[i]), "call"),
                "added": int(out.action_amounts[i]),
                "prob": round(float(out.action_probs[i]), 4),
                "ev": round(float(out.action_evs[i]), 2),
            }
        )

    return {
        "probs": {
            "fold": float(out.prob_fold),
            "call": float(out.prob_call),
            "raise": float(out.prob_raise),
        },
        "ev_fold": round(float(out.ev_fold), 2),
        "ev_call": round(float(out.ev_call), 2),
        "ev_raise": round(float(out.ev_raise), 2),
        "best_raise_to": int(out.best_raise_to),
        "exploitability_pct": round(float(out.exploitability_pct), 3),
        "iterations": int(out.iterations),
        "active_combos": int(out.active_combos),
        "elapsed_ms": round(float(out.elapsed_ms), 2),
        "actions": actions,
    }


def cpp_mccfr_train(
    checkpoint_path: str,
    blueprint_json_path: str,
    iterations: int,
    num_threads: int = 12,
    seed: int = 42,
    reset_from_scratch: bool = False,
    progress_callback: Optional[Callable[[int, int, int], None]] = None,
) -> Dict[str, Any]:
    """Run high-speed C++20 OpenMP DCFR/MCCFR+ blueprint training."""
    if not _ENGINE.available or _ENGINE.lib is None:
        raise RuntimeError(f"C++ engine unavailable: {_ENGINE.error}")

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    os.makedirs(os.path.dirname(blueprint_json_path), exist_ok=True)

    def _cb(done: int, total: int, infosets: int) -> None:
        if progress_callback:
            progress_callback(int(done), int(total), int(infosets))

    c_cb = PROGRESS_CB_TYPE(_cb) if progress_callback else PROGRESS_CB_TYPE()
    out = CMCCFRTrainStats()

    ok = _ENGINE.lib.cpp_mccfr_train(
        checkpoint_path.encode("utf-8"),
        blueprint_json_path.encode("utf-8"),
        int(iterations),
        int(num_threads),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        1 if reset_from_scratch else 0,
        c_cb,
        ctypes.byref(out),
    )
    if not ok:
        raise RuntimeError("C++ MCCFR training failed to save checkpoint/blueprint")

    return {
        "total_iterations": int(out.total_iterations),
        "iterations_added": int(out.iterations_added),
        "infosets": int(out.infosets),
        "avg_regret": round(float(out.avg_regret), 6),
        "strategy_delta": round(float(out.strategy_delta), 6),
        "elapsed_seconds": round(float(out.elapsed_seconds), 2),
        "threads_used": int(out.threads_used),
    }
