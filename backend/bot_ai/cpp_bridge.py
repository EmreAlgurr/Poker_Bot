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


class CV4QueryResult(ctypes.Structure):
    _fields_ = [
        ("found", ctypes.c_int),
        ("prob_f", ctypes.c_double),
        ("prob_c", ctypes.c_double),
        ("prob_m", ctypes.c_double),
        ("prob_l", ctypes.c_double),
        ("prob_a", ctypes.c_double),
        ("prob_raise_total", ctypes.c_double),
        ("best_action", ctypes.c_int),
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

            if self.version >= 4:
                lib.cpp_preflop_exact_169.argtypes = [ctypes.c_int, ctypes.c_int]
                lib.cpp_preflop_exact_169.restype = ctypes.c_int

                lib.cpp_postflop_bucket_2d_64.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int),
                ]
                lib.cpp_postflop_bucket_2d_64.restype = None

                lib.cpp_v4_train.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_int64,
                    ctypes.c_int,
                    ctypes.c_uint64,
                    ctypes.c_int,
                    ctypes.POINTER(CMCCFRTrainStats),
                ]
                lib.cpp_v4_train.restype = ctypes.c_int

                lib.cpp_v4_load.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(CMCCFRTrainStats),
                ]
                lib.cpp_v4_load.restype = ctypes.c_int

                lib.cpp_v4_query.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_int,
                    ctypes.POINTER(CV4QueryResult),
                ]
                lib.cpp_v4_query.restype = None

                lib.cpp_solve_flop_depth_limited.argtypes = [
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
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(CSubgameResult),
                ]
                lib.cpp_solve_flop_depth_limited.restype = None

                lib.cpp_encode_cfv_features.argtypes = [
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.cpp_encode_cfv_features.restype = None

                lib.cpp_generate_turn_cfv_dataset.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.cpp_generate_turn_cfv_dataset.restype = ctypes.c_int

            if self.version >= 5:
                lib.cpp_v5_6max_train.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_int64,
                    ctypes.c_int,
                    ctypes.c_uint64,
                    ctypes.c_int,
                    ctypes.POINTER(CMCCFRTrainStats),
                ]
                lib.cpp_v5_6max_train.restype = ctypes.c_int

                lib.cpp_v5_6max_load.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(CMCCFRTrainStats),
                ]
                lib.cpp_v5_6max_load.restype = ctypes.c_int

                lib.cpp_v5_6max_query.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_int,
                    ctypes.POINTER(CV4QueryResult),
                ]
                lib.cpp_v5_6max_query.restype = None

                lib.cpp_solve_flop_depth_limited_1326.argtypes = [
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
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(CSubgameResult),
                ]
                lib.cpp_solve_flop_depth_limited_1326.restype = None

                lib.cpp_encode_rebel_1326_features.argtypes = [
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.cpp_encode_rebel_1326_features.restype = None

                lib.cpp_solve_rebel_1326_batch.argtypes = [
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.cpp_solve_rebel_1326_batch.restype = ctypes.c_int

            if self.version >= 6:
                lib.cpp_postflop_bucket_v6_24.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int),
                ]
                lib.cpp_postflop_bucket_v6_24.restype = None

                lib.cpp_v6_train.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_int64,
                    ctypes.c_int,
                    ctypes.c_uint64,
                    ctypes.c_int,
                    ctypes.POINTER(CMCCFRTrainStats),
                ]
                lib.cpp_v6_train.restype = ctypes.c_int

                lib.cpp_v6_load.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(CMCCFRTrainStats),
                ]
                lib.cpp_v6_load.restype = ctypes.c_int

                lib.cpp_v6_query.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_uint32,
                    ctypes.POINTER(CV4QueryResult),
                ]
                lib.cpp_v6_query.restype = None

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


# ======================= v4 PLURIBUS-CLASS WRAPPERS =======================

_V4_CKPT_DEFAULT = os.path.join(_BACKEND_DIR, "data", "cpp_mccfr_v4.bin")
_V4_LOADED = False
_V4_STATS: Dict[str, Any] = {"loaded": False, "total_iterations": 0, "infosets": 0, "avg_regret": 0.0}


def is_cpp_v4_available() -> bool:
    return _ENGINE.available and _ENGINE.version >= 4


def cpp_preflop_exact_169(c1: int, c2: int) -> int:
    if not is_cpp_v4_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v4 engine unavailable")
    return int(_ENGINE.lib.cpp_preflop_exact_169(int(c1), int(c2)))


def cpp_postflop_bucket_2d_64(c1: int, c2: int, board: Sequence[int]) -> Tuple[int, int]:
    if not is_cpp_v4_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v4 engine unavailable")
    b_arr = (ctypes.c_int * len(board))(*board)
    ob = ctypes.c_int(0)
    ot = ctypes.c_int(0)
    _ENGINE.lib.cpp_postflop_bucket_2d_64(int(c1), int(c2), b_arr, len(board), ctypes.byref(ob), ctypes.byref(ot))
    return int(ob.value), int(ot.value)


def cpp_v4_load(checkpoint_path: str = _V4_CKPT_DEFAULT) -> Dict[str, Any]:
    global _V4_LOADED, _V4_STATS
    if not is_cpp_v4_available() or _ENGINE.lib is None or not os.path.isfile(checkpoint_path):
        return dict(_V4_STATS)
    out = CMCCFRTrainStats()
    ok = _ENGINE.lib.cpp_v4_load(checkpoint_path.encode("utf-8"), ctypes.byref(out))
    if ok:
        _V4_LOADED = True
        _V4_STATS = {
            "loaded": True,
            "total_iterations": int(out.total_iterations),
            "infosets": int(out.infosets),
            "avg_regret": round(float(out.avg_regret), 6),
            "strategy_delta": round(float(out.strategy_delta), 6),
        }
    return dict(_V4_STATS)


def ensure_v4_blueprint_loaded() -> bool:
    if _V4_LOADED:
        return True
    if os.path.isfile(_V4_CKPT_DEFAULT):
        cpp_v4_load(_V4_CKPT_DEFAULT)
    return _V4_LOADED


def get_v4_blueprint_stats() -> Dict[str, Any]:
    ensure_v4_blueprint_loaded()
    return dict(_V4_STATS)


def cpp_v4_train(
    iterations: int,
    checkpoint_path: str = _V4_CKPT_DEFAULT,
    num_threads: int = 14,
    seed: int = 42,
    reset_from_scratch: bool = False,
) -> Dict[str, Any]:
    global _V4_LOADED, _V4_STATS
    if not is_cpp_v4_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v4 engine unavailable")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    out = CMCCFRTrainStats()
    ok = _ENGINE.lib.cpp_v4_train(
        checkpoint_path.encode("utf-8"),
        int(iterations),
        int(num_threads),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        1 if reset_from_scratch else 0,
        ctypes.byref(out),
    )
    if not ok:
        raise RuntimeError("C++ v4 MCCFR training failed to save checkpoint")
    _V4_LOADED = True
    _V4_STATS = {
        "loaded": True,
        "total_iterations": int(out.total_iterations),
        "iterations_added": int(out.iterations_added),
        "infosets": int(out.infosets),
        "avg_regret": round(float(out.avg_regret), 6),
        "strategy_delta": round(float(out.strategy_delta), 6),
        "elapsed_seconds": round(float(out.elapsed_seconds), 2),
        "threads_used": int(out.threads_used),
    }
    return dict(_V4_STATS)


def cpp_v4_query(
    street: int,
    role: int,
    bucket: int,
    tex: int,
    prior_agg: int,
    spr_bucket: int,
    legal_mask: int,
    hist_packed: int,
    hist_len: int,
) -> Optional[Dict[str, Any]]:
    if not is_cpp_v4_available() or _ENGINE.lib is None or not ensure_v4_blueprint_loaded():
        return None
    out = CV4QueryResult()
    _ENGINE.lib.cpp_v4_query(
        int(street),
        int(role),
        int(bucket),
        int(tex),
        int(prior_agg),
        int(spr_bucket),
        int(legal_mask) & 31,
        int(hist_packed) & 0xFFF,
        int(hist_len),
        ctypes.byref(out),
    )
    if out.found == 0:
        return None
    return {
        "found": int(out.found),
        "probs": {
            "fold": float(out.prob_f),
            "call": float(out.prob_c),
            "raise": float(out.prob_raise_total),
        },
        "sizing_probs": {
            "small": float(out.prob_m),
            "large": float(out.prob_l),
            "overbet": float(out.prob_a),
        },
        "best_action": int(out.best_action),
    }


def cpp_solve_flop_depth_limited(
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
    leaf_cfv_p0_64: Sequence[float],
    leaf_cfv_p1_64: Sequence[float],
    max_iters: int = 50,
    target_exploitability_pct: float = 0.35,
) -> Optional[Dict[str, Any]]:
    """Depth-Limited Flop DCFR Subgame Solver powered by RTX 4060 Neural CFV Leaf Oracle."""
    if not is_cpp_v4_available() or _ENGINE.lib is None or len(board) != 3 or len(hero_cards) != 2:
        return None

    b_arr = (ctypes.c_int * 3)(*board)
    r0_arr = (ctypes.c_float * 1326)(*hero_range_1326)
    r1_arr = (ctypes.c_float * 1326)(*opp_range_1326)
    cfv0_arr = (ctypes.c_float * 64)(*leaf_cfv_p0_64)
    cfv1_arr = (ctypes.c_float * 64)(*leaf_cfv_p1_64)
    out = CSubgameResult()

    _ENGINE.lib.cpp_solve_flop_depth_limited(
        b_arr,
        3,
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
        cfv0_arr,
        cfv1_arr,
        ctypes.byref(out),
    )
    if not out.valid:
        return None

    type_names = {0: "fold", 1: "check" if to_call <= 0 else "call", 2: "bet" if to_call <= 0 else "raise", 3: "all_in"}
    actions = [
        {
            "type": type_names.get(int(out.action_types[i]), "call"),
            "added": int(out.action_amounts[i]),
            "prob": round(float(out.action_probs[i]), 4),
            "ev": round(float(out.action_evs[i]), 2),
        }
        for i in range(out.num_actions)
    ]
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


def cpp_encode_cfv_features(
    board: Sequence[int],
    pot: float,
    eff_stack: float,
    hero_is_ip: bool,
    range_p0_1326: Sequence[float],
    range_p1_1326: Sequence[float],
):
    """Encode 188-float CFV feature vector matching C++ Turn DCFR dataset generator bit-for-bit."""
    import numpy as np

    if not is_cpp_v4_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v4 engine unavailable")
    b_arr = (ctypes.c_int * len(board))(*board)
    r0_arr = (ctypes.c_float * 1326)(*range_p0_1326)
    r1_arr = (ctypes.c_float * 1326)(*range_p1_1326)
    out = np.zeros(188, dtype=np.float32)
    _ENGINE.lib.cpp_encode_cfv_features(
        b_arr,
        len(board),
        float(pot),
        float(eff_stack),
        1 if hero_is_ip else 0,
        r0_arr,
        r1_arr,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def cpp_generate_turn_cfv_dataset(
    num_samples: int,
    dcfr_iters: int = 45,
    num_threads: int = 14,
    seed: int = 42,
):
    """Generate exact Turn DCFR Counterfactual Value ground-truth dataset on 14 CPU cores."""
    import numpy as np

    if not is_cpp_v4_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v4 engine unavailable")
    X = np.zeros((num_samples, 188), dtype=np.float32)
    Y = np.zeros((num_samples, 64), dtype=np.float32)
    M = np.zeros((num_samples, 64), dtype=np.float32)
    ok_count = _ENGINE.lib.cpp_generate_turn_cfv_dataset(
        int(num_samples),
        int(dcfr_iters),
        int(num_threads),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        Y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        M.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return X, Y, M, int(ok_count)


# ======================= v6 COMPACT-PRO 6-MAX SWEET-SPOT WRAPPERS =======================

_V6_CKPT_DEFAULT = os.path.join(_BACKEND_DIR, "data", "cpp_mccfr_6max_v6.bin")
_V6_LOADED = False
_V6_STATS: Dict[str, Any] = {"loaded": False, "total_iterations": 0, "infosets": 0, "avg_regret": 0.0}


def is_cpp_v6_available() -> bool:
    return _ENGINE.available and _ENGINE.version >= 6


def cpp_postflop_bucket_v6_24(c1: int, c2: int, board: Sequence[int]) -> Tuple[int, int]:
    if not is_cpp_v6_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v6 engine unavailable")
    b_arr = (ctypes.c_int * len(board))(*board)
    ob = ctypes.c_int(0)
    ot = ctypes.c_int(0)
    _ENGINE.lib.cpp_postflop_bucket_v6_24(int(c1), int(c2), b_arr, len(board), ctypes.byref(ob), ctypes.byref(ot))
    return int(ob.value), int(ot.value)


def cpp_v6_load(checkpoint_path: str = _V6_CKPT_DEFAULT) -> Dict[str, Any]:
    global _V6_LOADED, _V6_STATS
    if not is_cpp_v6_available() or _ENGINE.lib is None or not os.path.isfile(checkpoint_path):
        return dict(_V6_STATS)
    out = CMCCFRTrainStats()
    ok = _ENGINE.lib.cpp_v6_load(checkpoint_path.encode("utf-8"), ctypes.byref(out))
    if ok:
        _V6_LOADED = True
        _V6_STATS = {
            "loaded": True,
            "total_iterations": int(out.total_iterations),
            "infosets": int(out.infosets),
            "avg_regret": round(float(out.avg_regret), 6),
            "strategy_delta": round(float(out.strategy_delta), 6),
        }
    return dict(_V6_STATS)


def ensure_v6_loaded() -> bool:
    if _V6_LOADED:
        return True
    if os.path.isfile(_V6_CKPT_DEFAULT):
        cpp_v6_load(_V6_CKPT_DEFAULT)
    return _V6_LOADED


def get_v6_stats() -> Dict[str, Any]:
    ensure_v6_loaded()
    return dict(_V6_STATS)


def cpp_v6_train(
    iterations: int,
    checkpoint_path: str = _V6_CKPT_DEFAULT,
    num_threads: int = 12,
    seed: int = 42,
    reset_from_scratch: bool = False,
) -> Dict[str, Any]:
    global _V6_LOADED, _V6_STATS
    if not is_cpp_v6_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v6 engine unavailable")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    out = CMCCFRTrainStats()
    ok = _ENGINE.lib.cpp_v6_train(
        checkpoint_path.encode("utf-8"),
        int(iterations),
        int(num_threads),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        1 if reset_from_scratch else 0,
        ctypes.byref(out),
    )
    if not ok:
        raise RuntimeError("C++ v6 MCCFR training failed to save checkpoint")
    _V6_LOADED = True
    _V6_STATS = {
        "loaded": True,
        "total_iterations": int(out.total_iterations),
        "iterations_added": int(out.iterations_added),
        "infosets": int(out.infosets),
        "avg_regret": round(float(out.avg_regret), 6),
        "strategy_delta": round(float(out.strategy_delta), 6),
        "elapsed_seconds": round(float(out.elapsed_seconds), 2),
        "threads_used": int(out.threads_used),
    }
    return dict(_V6_STATS)


def cpp_v6_query(
    street: int,
    pos_or_ip: int,
    multiway: int,
    pot_3bp: int,
    bucket: int,
    tex: int,
    spr_b: int,
    facing_state: int,
    legal_mask: int,
) -> Optional[Dict[str, Any]]:
    if not is_cpp_v6_available() or _ENGINE.lib is None or not ensure_v6_loaded():
        return None
    out = CV4QueryResult()
    _ENGINE.lib.cpp_v6_query(
        int(street),
        int(pos_or_ip),
        int(multiway),
        int(pot_3bp),
        int(bucket),
        int(tex),
        int(spr_b),
        int(facing_state),
        int(legal_mask) & 31,
        ctypes.byref(out),
    )
    if out.found == 0:
        return None
    return {
        "found": int(out.found),
        "probs": {
            "fold": float(out.prob_f),
            "call": float(out.prob_c),
            "raise": float(out.prob_raise_total),
        },
        "sizing_probs": {
            "small": float(out.prob_m),
            "large": float(out.prob_l),
            "overbet": float(out.prob_a),
        },
        "best_action": int(out.best_action),
    }


# ======================= v5 NATIVE 6-MAX PLURIBUS & ReBeL-1326 WRAPPERS =======================

_V5_6MAX_CKPT_DEFAULT = os.path.join(_BACKEND_DIR, "data", "cpp_mccfr_6max_v5.bin")
_V5_6MAX_LOADED = False
_V5_6MAX_STATS: Dict[str, Any] = {"loaded": False, "total_iterations": 0, "infosets": 0, "avg_regret": 0.0}


def is_cpp_v5_available() -> bool:
    return _ENGINE.available and _ENGINE.version >= 5


def cpp_v5_6max_load(checkpoint_path: str = _V5_6MAX_CKPT_DEFAULT) -> Dict[str, Any]:
    global _V5_6MAX_LOADED, _V5_6MAX_STATS
    if not is_cpp_v5_available() or _ENGINE.lib is None or not os.path.isfile(checkpoint_path):
        return dict(_V5_6MAX_STATS)
    out = CMCCFRTrainStats()
    ok = _ENGINE.lib.cpp_v5_6max_load(checkpoint_path.encode("utf-8"), ctypes.byref(out))
    if ok:
        _V5_6MAX_LOADED = True
        _V5_6MAX_STATS = {
            "loaded": True,
            "total_iterations": int(out.total_iterations),
            "infosets": int(out.infosets),
            "avg_regret": round(float(out.avg_regret), 6),
            "strategy_delta": round(float(out.strategy_delta), 6),
        }
    return dict(_V5_6MAX_STATS)


def ensure_v5_6max_loaded() -> bool:
    if _V5_6MAX_LOADED:
        return True
    if os.path.isfile(_V5_6MAX_CKPT_DEFAULT):
        cpp_v5_6max_load(_V5_6MAX_CKPT_DEFAULT)
    return _V5_6MAX_LOADED


def get_v5_6max_stats() -> Dict[str, Any]:
    ensure_v5_6max_loaded()
    return dict(_V5_6MAX_STATS)


def cpp_v5_6max_train(
    iterations: int,
    checkpoint_path: str = _V5_6MAX_CKPT_DEFAULT,
    num_threads: int = 14,
    seed: int = 42,
    reset_from_scratch: bool = False,
) -> Dict[str, Any]:
    global _V5_6MAX_LOADED, _V5_6MAX_STATS
    if not is_cpp_v5_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v5 6-Max engine unavailable")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    out = CMCCFRTrainStats()
    ok = _ENGINE.lib.cpp_v5_6max_train(
        checkpoint_path.encode("utf-8"),
        int(iterations),
        int(num_threads),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        1 if reset_from_scratch else 0,
        ctypes.byref(out),
    )
    if not ok:
        raise RuntimeError("C++ v5 6-Max MCCFR training failed to save checkpoint")
    _V5_6MAX_LOADED = True
    _V5_6MAX_STATS = {
        "loaded": True,
        "total_iterations": int(out.total_iterations),
        "iterations_added": int(out.iterations_added),
        "infosets": int(out.infosets),
        "avg_regret": round(float(out.avg_regret), 6),
        "strategy_delta": round(float(out.strategy_delta), 6),
        "elapsed_seconds": round(float(out.elapsed_seconds), 2),
        "threads_used": int(out.threads_used),
    }
    return dict(_V5_6MAX_STATS)


def cpp_v5_6max_query(
    street: int,
    pos: int,
    active_bucket: int,
    bucket: int,
    tex: int,
    spr_bucket: int,
    pot_type: int,
    legal_mask: int,
    hist_packed: int,
    hist_len: int,
) -> Optional[Dict[str, Any]]:
    if not is_cpp_v5_available() or _ENGINE.lib is None or not ensure_v5_6max_loaded():
        return None
    out = CV4QueryResult()
    _ENGINE.lib.cpp_v5_6max_query(
        int(street),
        int(pos),
        int(active_bucket),
        int(bucket),
        int(tex),
        int(spr_bucket),
        int(pot_type),
        int(legal_mask) & 31,
        int(hist_packed) & 0xFFF,
        int(hist_len),
        ctypes.byref(out),
    )
    if out.found == 0:
        return None
    return {
        "found": int(out.found),
        "probs": {
            "fold": float(out.prob_f),
            "call": float(out.prob_c),
            "raise": float(out.prob_raise_total),
        },
        "sizing_probs": {
            "small": float(out.prob_m),
            "large": float(out.prob_l),
            "overbet": float(out.prob_a),
        },
        "best_action": int(out.best_action),
    }


def cpp_solve_flop_depth_limited_1326(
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
    leaf_cfv_p0_1326: Sequence[float],
    leaf_cfv_p1_1326: Sequence[float],
    max_iters: int = 55,
    target_exploitability_pct: float = 0.25,
) -> Optional[Dict[str, Any]]:
    """Depth-Limited Flop DCFR Subgame Solver powered by exact 1,326-combo ReBeL Neural Leaf Oracle."""
    if not is_cpp_v5_available() or _ENGINE.lib is None or len(board) != 3 or len(hero_cards) != 2:
        return None

    b_arr = (ctypes.c_int * 3)(*board)
    r0_arr = (ctypes.c_float * 1326)(*hero_range_1326)
    r1_arr = (ctypes.c_float * 1326)(*opp_range_1326)
    cfv0_arr = (ctypes.c_float * 1326)(*leaf_cfv_p0_1326)
    cfv1_arr = (ctypes.c_float * 1326)(*leaf_cfv_p1_1326)
    out = CSubgameResult()

    _ENGINE.lib.cpp_solve_flop_depth_limited_1326(
        b_arr,
        3,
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
        cfv0_arr,
        cfv1_arr,
        ctypes.byref(out),
    )
    if not out.valid:
        return None

    type_names = {0: "fold", 1: "check" if to_call <= 0 else "call", 2: "bet" if to_call <= 0 else "raise", 3: "all_in"}
    actions = [
        {
            "type": type_names.get(int(out.action_types[i]), "call"),
            "added": int(out.action_amounts[i]),
            "prob": round(float(out.action_probs[i]), 4),
            "ev": round(float(out.action_evs[i]), 2),
        }
        for i in range(out.num_actions)
    ]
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


def cpp_encode_rebel_1326_features(
    board: Sequence[int],
    pot: float,
    eff_stack: float,
    hero_is_ip: bool,
    range_p0_1326: Sequence[float],
    range_p1_1326: Sequence[float],
):
    """Encode exact 2,712-float ReBeL-1326 feature vector (ZERO bucket compression)."""
    import numpy as np

    if not is_cpp_v5_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v5 engine unavailable")
    b_arr = (ctypes.c_int * len(board))(*board)
    r0_arr = (ctypes.c_float * 1326)(*range_p0_1326)
    r1_arr = (ctypes.c_float * 1326)(*range_p1_1326)
    out = np.zeros(2712, dtype=np.float32)
    _ENGINE.lib.cpp_encode_rebel_1326_features(
        b_arr,
        len(board),
        float(pot),
        float(eff_stack),
        1 if hero_is_ip else 0,
        r0_arr,
        r1_arr,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def cpp_solve_rebel_1326_batch(
    boards_4,
    pots,
    eff_stacks,
    ranges_p0,
    ranges_p1,
    dcfr_iters: int = 40,
    num_threads: int = 14,
):
    """Solve N real self-play Turn belief states with exact 1,326-combo DCFR on 14 CPU cores."""
    import numpy as np

    if not is_cpp_v5_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v5 engine unavailable")

    b_arr = np.ascontiguousarray(boards_4, dtype=np.int32)
    p_arr = np.ascontiguousarray(pots, dtype=np.float32)
    e_arr = np.ascontiguousarray(eff_stacks, dtype=np.float32)
    r0_arr = np.ascontiguousarray(ranges_p0, dtype=np.float32)
    r1_arr = np.ascontiguousarray(ranges_p1, dtype=np.float32)
    n = int(b_arr.shape[0])

    X = np.zeros((n, 2712), dtype=np.float32)
    Y = np.zeros((n, 1326), dtype=np.float32)
    M = np.zeros((n, 1326), dtype=np.float32)

    ok_count = _ENGINE.lib.cpp_solve_rebel_1326_batch(
        n,
        b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        e_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        r0_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        r1_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(dcfr_iters),
        int(num_threads),
        X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        Y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        M.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return X, Y, M, int(ok_count)


# ======================= v6 COMPACT-PRO 6-MAX SWEET-SPOT WRAPPERS =======================

_V6_CKPT_DEFAULT = os.path.join(_BACKEND_DIR, "data", "cpp_mccfr_6max_v6.bin")
_V6_LOADED = False
_V6_STATS: Dict[str, Any] = {"loaded": False, "total_iterations": 0, "infosets": 0, "avg_regret": 0.0}


def is_cpp_v6_available() -> bool:
    return _ENGINE.available and _ENGINE.version >= 6


def cpp_postflop_bucket_v6_24(c1: int, c2: int, board: Sequence[int]) -> Tuple[int, int]:
    if not is_cpp_v6_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v6 engine unavailable")
    b_arr = (ctypes.c_int * len(board))(*board)
    ob = ctypes.c_int(0)
    ot = ctypes.c_int(0)
    _ENGINE.lib.cpp_postflop_bucket_v6_24(int(c1), int(c2), b_arr, len(board), ctypes.byref(ob), ctypes.byref(ot))
    return int(ob.value), int(ot.value)


def cpp_v6_load(checkpoint_path: str = _V6_CKPT_DEFAULT) -> Dict[str, Any]:
    global _V6_LOADED, _V6_STATS
    if not is_cpp_v6_available() or _ENGINE.lib is None or not os.path.isfile(checkpoint_path):
        return dict(_V6_STATS)
    out = CMCCFRTrainStats()
    ok = _ENGINE.lib.cpp_v6_load(checkpoint_path.encode("utf-8"), ctypes.byref(out))
    if ok:
        _V6_LOADED = True
        _V6_STATS = {
            "loaded": True,
            "total_iterations": int(out.total_iterations),
            "infosets": int(out.infosets),
            "avg_regret": round(float(out.avg_regret), 6),
            "strategy_delta": round(float(out.strategy_delta), 6),
        }
    return dict(_V6_STATS)


def ensure_v6_loaded() -> bool:
    if _V6_LOADED:
        return True
    if os.path.isfile(_V6_CKPT_DEFAULT):
        cpp_v6_load(_V6_CKPT_DEFAULT)
    return _V6_LOADED


def get_v6_stats() -> Dict[str, Any]:
    ensure_v6_loaded()
    return dict(_V6_STATS)


def cpp_v6_train(
    iterations: int,
    checkpoint_path: str = _V6_CKPT_DEFAULT,
    num_threads: int = 12,
    seed: int = 42,
    reset_from_scratch: bool = False,
) -> Dict[str, Any]:
    global _V6_LOADED, _V6_STATS
    if not is_cpp_v6_available() or _ENGINE.lib is None:
        raise RuntimeError("C++ v6 engine unavailable")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    out = CMCCFRTrainStats()
    ok = _ENGINE.lib.cpp_v6_train(
        checkpoint_path.encode("utf-8"),
        int(iterations),
        int(num_threads),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        1 if reset_from_scratch else 0,
        ctypes.byref(out),
    )
    if not ok:
        raise RuntimeError("C++ v6 MCCFR training failed to save checkpoint")
    _V6_LOADED = True
    _V6_STATS = {
        "loaded": True,
        "total_iterations": int(out.total_iterations),
        "iterations_added": int(out.iterations_added),
        "infosets": int(out.infosets),
        "avg_regret": round(float(out.avg_regret), 6),
        "strategy_delta": round(float(out.strategy_delta), 6),
        "elapsed_seconds": round(float(out.elapsed_seconds), 2),
        "threads_used": int(out.threads_used),
    }
    return dict(_V6_STATS)


def cpp_v6_query(
    street: int,
    pos_or_ip: int,
    multiway: int,
    pot_3bp: int,
    bucket: int,
    tex: int,
    spr_b: int,
    facing_state: int,
    legal_mask: int,
) -> Optional[Dict[str, Any]]:
    if not is_cpp_v6_available() or _ENGINE.lib is None or not ensure_v6_loaded():
        return None
    out = CV4QueryResult()
    _ENGINE.lib.cpp_v6_query(
        int(street),
        int(pos_or_ip),
        int(multiway),
        int(pot_3bp),
        int(bucket),
        int(tex),
        int(spr_b),
        int(facing_state),
        int(legal_mask) & 31,
        ctypes.byref(out),
    )
    if out.found == 0:
        return None
    return {
        "found": int(out.found),
        "probs": {
            "fold": float(out.prob_f),
            "call": float(out.prob_c),
            "raise": float(out.prob_raise_total),
        },
        "sizing_probs": {
            "small": float(out.prob_m),
            "large": float(out.prob_l),
            "overbet": float(out.prob_a),
        },
        "best_action": int(out.best_action),
    }
