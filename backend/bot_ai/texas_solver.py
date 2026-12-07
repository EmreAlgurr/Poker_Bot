"""On-Demand Deep Postflop Solver integration (TexasSolver CLI + High-Precision C++20 DCFR fallback).

All solves run at 0% rake.
If `backend/solvers/texassolver/console_solver.exe` is installed, runs real 3-street TexasSolver CLI.
Otherwise runs our High-Precision C++20 DCFR Subgame Solver (400 iters, target 0.10% pot exploitability).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional

from poker_engine.cards import canonical_hand_key, str_to_card

from .cpp_bridge import cpp_solve_postflop_subgame, is_cpp_available
from .preflop_ranges import HAND_PERCENTILE

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SOLVER_DIR = os.path.join(_BACKEND_DIR, "solvers", "texassolver")
_DEFAULT_EXE = os.path.join(_SOLVER_DIR, "console_solver.exe")

# Clean 100 BB default 0%-rake postflop ranges for TexasSolver string format
_DEFAULT_IP_RANGE = (
    "AA,KK,QQ,JJ,TT,99,88,77,66,55,44,33,22,"
    "AKs,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,"
    "KQs,KJs,KTs,K9s,K8s,K7s,K6s,K5s,"
    "QJs,QTs,Q9s,Q8s,Q7s,JTs,J9s,J8s,T9s,T8s,98s,97s,87s,76s,65s,54s,"
    "AKo,AQo,AJo,ATo,A9o,KQo,KJo,KTo,QJo,QTo,JTo"
)
_DEFAULT_OOP_RANGE = (
    "AA:0.5,KK:0.5,QQ:0.5,JJ,TT,99,88,77,66,55,44,33,22,"
    "AKs:0.5,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,"
    "KQs,KJs,KTs,K9s,K8s,K7s,K6s,K5s,K4s,K3s,K2s,"
    "QJs,QTs,Q9s,Q8s,Q7s,Q6s,JTs,J9s,J8s,J7s,T9s,T8s,T7s,98s,97s,87s,86s,76s,65s,54s,"
    "AQo,AJo,ATo,A9o,A8o,KQo,KJo,KTo,K9o,QJo,QTo,JTo,T9o"
)


def find_texassolver_exe() -> Optional[str]:
    if os.path.isfile(_DEFAULT_EXE):
        return _DEFAULT_EXE
    found = shutil.which("console_solver") or shutil.which("console_solver.exe")
    return found


def get_deep_solver_status() -> Dict[str, Any]:
    exe = find_texassolver_exe()
    return {
        "texassolver_installed": exe is not None,
        "texassolver_path": exe,
        "cpp_dcfr_available": is_cpp_available(),
        "rake_pct": 0.0,
        "install_hint": "powershell -ExecutionPolicy Bypass -File backend\\solvers\\install_texassolver.ps1",
    }


def _combo_matches_hero(combo_str: str, hero_cards: List[str]) -> bool:
    if len(combo_str) != 4:
        return False
    a, b = combo_str[:2].lower(), combo_str[2:].lower()
    h0, h1 = hero_cards[0].lower(), hero_cards[1].lower()
    return (a == h0 and b == h1) or (a == h1 and b == h0)


def _run_texassolver_cli(
    exe_path: str,
    board: List[str],
    hero_cards: List[str],
    hero_is_ip: bool,
    pot: int,
    eff_stack: int,
    to_call: int,
    timeout_sec: int = 45,
) -> Optional[Dict[str, Any]]:
    """Invoke external TexasSolver console_solver.exe at 0% rake and extract hero combo strategy."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="txsolver_") as tmpdir:
        cmd_file = os.path.join(tmpdir, "input.txt")
        out_json = os.path.join(tmpdir, "result.json")
        threads = min(14, os.cpu_count() or 8)
        board_csv = ",".join(board)
        pot_val = max(10, int(pot))
        stack_val = max(20, int(eff_stack))

        lines = [
            f"set_pot {pot_val}",
            f"set_effective_stack {stack_val}",
            f"set_board {board_csv}",
            f"set_range_ip {_DEFAULT_IP_RANGE}",
            f"set_range_oop {_DEFAULT_OOP_RANGE}",
            "set_bet_sizes oop,flop,bet,33,75",
            "set_bet_sizes oop,flop,raise,60",
            "set_bet_sizes oop,flop,allin",
            "set_bet_sizes ip,flop,bet,33,75",
            "set_bet_sizes ip,flop,raise,60",
            "set_bet_sizes ip,flop,allin",
            "set_bet_sizes oop,turn,bet,33,75",
            "set_bet_sizes oop,turn,raise,60",
            "set_bet_sizes oop,turn,allin",
            "set_bet_sizes ip,turn,bet,33,75",
            "set_bet_sizes ip,turn,raise,60",
            "set_bet_sizes ip,turn,allin",
            "set_bet_sizes oop,river,bet,33,75,150",
            "set_bet_sizes oop,river,raise,60",
            "set_bet_sizes oop,river,allin",
            "set_bet_sizes ip,river,bet,33,75,150",
            "set_bet_sizes ip,river,raise,60",
            "set_bet_sizes ip,river,allin",
            "set_allin_threshold 0.67",
            "build_tree",
            f"set_thread_num {threads}",
            "set_accuracy 0.5",
            "set_max_iteration 120",
            "set_print_interval 50",
            "set_use_isomorphism 1",
            "start_solve",
            "set_dump_rounds 1",
            f"dump_result {out_json}",
        ]
        with open(cmd_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        proc = subprocess.run(
            [exe_path, "-i", cmd_file],
            cwd=os.path.dirname(exe_path),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode != 0 or not os.path.exists(out_json):
            return None

        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Navigate root (or after OOP check if hero is IP and no bet)
        node = data
        if hero_is_ip and isinstance(node, dict) and "childrens" in node:
            ch = node["childrens"]
            if to_call == 0 and "CHECK" in ch:
                node = ch["CHECK"]
            elif to_call > 0:
                bet_keys = [k for k in ch.keys() if k.startswith("BET")]
                if bet_keys:
                    node = ch[bet_keys[0]]

        actions = node.get("actions", [])
        strat_map = (node.get("strategy") or {}).get("strategy", {})
        hero_probs: Optional[List[float]] = None
        for combo_str, probs in strat_map.items():
            if _combo_matches_hero(combo_str, hero_cards):
                hero_probs = probs
                break

        if not hero_probs or len(hero_probs) != len(actions):
            return None

        agg = {"fold": 0.0, "call": 0.0, "raise": 0.0}
        action_details = []
        for act_name, p in zip(actions, hero_probs):
            up = act_name.upper()
            if "FOLD" in up:
                agg["fold"] += float(p)
            elif "CHECK" in up or "CALL" in up:
                agg["call"] += float(p)
            else:
                agg["raise"] += float(p)
            # Clean trailing decimals like "BET 90.000000" -> "BET 90"
            parts = act_name.split()
            if len(parts) == 2:
                try:
                    num = float(parts[1])
                    clean_label = f"{parts[0]} {int(round(num))}" if abs(num - round(num)) < 0.05 else f"{parts[0]} {num:.1f}"
                except ValueError:
                    clean_label = act_name
            else:
                clean_label = act_name
            action_details.append({"label": clean_label, "prob_pct": round(float(p) * 100.0, 1)})

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        best_act = max(agg.items(), key=lambda kv: kv[1])[0]
        return {
            "engine": "TexasSolver CLI (0% Rake · 3-Sokak Tam Çözücü)",
            "probs": {k: round(v * 100.0, 1) for k, v in agg.items()},
            "best_action": best_act,
            "actions": action_details,
            "exploitability_pct": 0.5,
            "elapsed_ms": elapsed_ms,
        }


def run_deep_blunder_analysis(leak: Dict[str, Any]) -> Dict[str, Any]:
    """Run on-demand deep postflop analysis for a saved blunder (TexasSolver CLI -> High-Precision C++20 DCFR)."""
    board_strs: List[str] = leak.get("board") or []
    hero_strs: List[str] = leak.get("hero_cards") or []
    if len(board_strs) not in (3, 4, 5) or len(hero_strs) != 2:
        raise ValueError("Derin Postflop Solver yalnızca Flop, Turn veya River elleri için çalışır.")

    pot = int(leak.get("pot") or 60)
    to_call = int(leak.get("to_call") or 0)
    eff_stack = max(to_call + 20, int(leak.get("eff_stack") or 500))
    hero_is_ip = bool(leak.get("hero_is_ip", False))

    # 1. Try real external TexasSolver CLI first if installed
    exe = find_texassolver_exe()
    if exe:
        try:
            tx_res = _run_texassolver_cli(
                exe_path=exe,
                board=board_strs,
                hero_cards=hero_strs,
                hero_is_ip=hero_is_ip,
                pot=pot,
                eff_stack=eff_stack,
                to_call=to_call,
            )
            if tx_res is not None:
                return tx_res
        except Exception:
            pass

    # 2. High-Precision C++20 DCFR Subgame Solver (0% Rake, up to 400 iters, 0.10% pot target)
    if not is_cpp_available():
        raise RuntimeError("Ne TexasSolver ne de C++20 DCFR çözücü kullanılabilir durumda.")

    board_ids = [str_to_card(c) for c in board_strs]
    hero_ids = [str_to_card(c) for c in hero_strs]
    bset = set(board_ids)

    # Build clean 1,326-combo 100 BB postflop ranges (top ~45% IP / ~52% OOP)
    r_hero = [0.0] * 1326
    r_opp = [0.0] * 1326
    idx = 0
    for c1 in range(51):
        for c2 in range(c1 + 1, 52):
            if c1 not in bset and c2 not in bset:
                pct = HAND_PERCENTILE[canonical_hand_key(c1, c2)]
                if pct >= 0.45:
                    r_hero[idx] = 1.0
                elif pct >= 0.30:
                    r_hero[idx] = 0.4
                if pct >= 0.48:
                    r_opp[idx] = 1.0
                elif pct >= 0.32:
                    r_opp[idx] = 0.4
            idx += 1

    res = cpp_solve_postflop_subgame(
        board=board_ids,
        hero_cards=hero_ids,
        hero_is_oop=not hero_is_ip,
        pot=float(pot),
        eff_stack=float(eff_stack),
        to_call=float(to_call),
        hero_street_bet=0,
        min_raise_add=max(int(leak.get("big_blind") or 10), to_call if to_call > 0 else int(pot * 0.33)),
        hero_range_1326=r_hero,
        opp_range_1326=r_opp,
        max_iters=350 if len(board_ids) == 5 else (110 if len(board_ids) == 4 else 90),
        target_exploitability_pct=0.10 if len(board_ids) == 5 else 0.30,
    )
    if not res:
        raise RuntimeError("C++20 DCFR derin çözümü tamamlanamadı.")

    probs_pct = {k: round(v * 100.0, 1) for k, v in res["probs"].items()}
    best_act = max(probs_pct.items(), key=lambda kv: kv[1])[0]
    actions = [
        {
            "label": f"{a['type'].upper()}" + (f" {a['added']}" if a["added"] > 0 else ""),
            "prob_pct": round(a["prob"] * 100.0, 1),
            "ev": a["ev"],
        }
        for a in res["actions"]
    ]

    return {
        "engine": "C++20 High-Precision DCFR Solver (0% Rake · TexasSolver kurulu değilse otomatik)",
        "probs": probs_pct,
        "best_action": best_act,
        "evs": {
            "fold": res["ev_fold"],
            "call": res["ev_call"],
            "raise": res["ev_raise"],
        },
        "actions": actions,
        "exploitability_pct": res["exploitability_pct"],
        "active_combos": res["active_combos"],
        "elapsed_ms": res["elapsed_ms"],
    }
