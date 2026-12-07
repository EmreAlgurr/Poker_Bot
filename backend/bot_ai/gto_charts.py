"""100 BB 6-Max & Heads-Up GTO Preflop 13x13 Charts and Live C++20 DCFR River Drill Generator."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from poker_engine.cards import RANKS, SUITS, canonical_hand_key, cards_to_strs
from poker_engine.evaluator import evaluate_with_description

from .cpp_bridge import (
    cpp_estimate_equity,
    cpp_fast_postflop_bucket,
    cpp_solve_postflop_subgame,
    is_cpp_available,
)
from .mccfr import BlueprintLookup

# 13x13 matrix order: A, K, Q, J, T, 9, 8, 7, 6, 5, 4, 3, 2
RANK_ORDER = "AKQJT98765432"
_R_IDX = {ch: i for i, ch in enumerate(RANK_ORDER)}  # 0=A .. 12=2


def _all_169_matrix_keys() -> List[str]:
    keys: List[str] = []
    for i, r1 in enumerate(RANK_ORDER):
        for j, r2 in enumerate(RANK_ORDER):
            if i == j:
                keys.append(r1 + r2)
            elif i < j:
                keys.append(r1 + r2 + "s")
            else:
                keys.append(r2 + r1 + "o")
    return keys


ALL_169_KEYS = _all_169_matrix_keys()


def _expand_range_spec(spec: str) -> List[str]:
    """Expand standard poker range notation like 'AA-77, AKs-ATs, A5s-A4s, KQo, 98s-65s'."""
    out: List[str] = []
    if not spec.strip():
        return out
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = [x.strip() for x in tok.split("-", 1)]
            # Pair range: e.g. AA-77
            if len(a) == 2 and a[0] == a[1] and len(b) == 2 and b[0] == b[1]:
                i1, i2 = _R_IDX[a[0]], _R_IDX[b[0]]
                lo, hi = min(i1, i2), max(i1, i2)
                for idx in range(lo, hi + 1):
                    out.append(RANK_ORDER[idx] * 2)
            # Same high card range: e.g. AKs-ATs or AQo-ATo
            elif len(a) == 3 and len(b) == 3 and a[0] == b[0] and a[2] == b[2]:
                suit = a[2]
                i1, i2 = _R_IDX[a[1]], _R_IDX[b[1]]
                lo, hi = min(i1, i2), max(i1, i2)
                for idx in range(lo, hi + 1):
                    if idx != _R_IDX[a[0]]:
                        out.append(a[0] + RANK_ORDER[idx] + suit)
            # Connector / gapper range: e.g. JTs-54s or T8s-75s
            elif len(a) == 3 and len(b) == 3 and a[2] == b[2]:
                suit = a[2]
                gap = _R_IDX[a[1]] - _R_IDX[a[0]]
                if gap == (_R_IDX[b[1]] - _R_IDX[b[0]]):
                    s1, s2 = _R_IDX[a[0]], _R_IDX[b[0]]
                    lo, hi = min(s1, s2), max(s1, s2)
                    for idx in range(lo, hi + 1):
                        if idx + gap < 13:
                            out.append(RANK_ORDER[idx] + RANK_ORDER[idx + gap] + suit)
        elif tok.endswith("+"):
            base = tok[:-1]
            if len(base) == 2 and base[0] == base[1]:
                end_i = _R_IDX[base[0]]
                for idx in range(0, end_i + 1):
                    out.append(RANK_ORDER[idx] * 2)
            elif len(base) == 3:
                hi_i = _R_IDX[base[0]]
                lo_i = _R_IDX[base[1]]
                suit = base[2]
                for idx in range(hi_i + 1, lo_i + 1):
                    out.append(base[0] + RANK_ORDER[idx] + suit)
        else:
            out.append(tok)
    return out


def _build_chart(
    raise_pure: str = "",
    raise_mix_fold: str = "",
    raise_mix_call: str = "",
    call_pure: str = "",
    call_mix_fold: str = "",
) -> Dict[str, Dict[str, int]]:
    """Build a complete 169-hand chart mapping hand_key -> {raise, call, fold} (ints summing to 100)."""
    chart: Dict[str, Dict[str, int]] = {k: {"raise": 0, "call": 0, "fold": 100} for k in ALL_169_KEYS}

    for k in _expand_range_spec(call_mix_fold):
        if k in chart:
            chart[k] = {"raise": 0, "call": 50, "fold": 50}
    for k in _expand_range_spec(call_pure):
        if k in chart:
            chart[k] = {"raise": 0, "call": 100, "fold": 0}
    for k in _expand_range_spec(raise_mix_fold):
        if k in chart:
            chart[k] = {"raise": 50, "call": 0, "fold": 50}
    for k in _expand_range_spec(raise_mix_call):
        if k in chart:
            chart[k] = {"raise": 50, "call": 50, "fold": 0}
    for k in _expand_range_spec(raise_pure):
        if k in chart:
            chart[k] = {"raise": 100, "call": 0, "fold": 0}
    return chart


def _combo_weight(hand_key: str) -> int:
    if len(hand_key) == 2:
        return 6
    return 4 if hand_key.endswith("s") else 12


def _chart_summary(chart: Dict[str, Dict[str, int]]) -> Dict[str, float]:
    total_c = 1326.0
    r_c = sum(_combo_weight(k) * (v["raise"] / 100.0) for k, v in chart.items())
    c_c = sum(_combo_weight(k) * (v["call"] / 100.0) for k, v in chart.items())
    f_c = total_c - r_c - c_c
    return {
        "raise_pct": round((r_c / total_c) * 100.0, 1),
        "call_pct": round((c_c / total_c) * 100.0, 1),
        "fold_pct": round((f_c / total_c) * 100.0, 1),
    }


# ================= 16 CALIBRATED 100 BB GTO PREFLOP SPOTS =================
STUDY_SPOTS: List[Dict[str, Any]] = [
    # --- 1. RFI (İlk Açılış — 6-Max 100 BB) ---
    {
        "id": "rfi_utg",
        "category": "rfi",
        "category_label": "İlk Açılış (RFI)",
        "title": "UTG Açılış (6-Max)",
        "hero_pos": "UTG",
        "villain_pos": None,
        "action_context": "Önünde herkes fold etti. 2.5 BB açılış veya Fold.",
        "tip_tr": "UTG en erken pozisyon olduğu için aralık sıkıdır (~%17). Güçlü çiftler, yüksek Broadway'ler ve seçili suited wheel As'lar açılır.",
        "can_call": False,
        "chart": _build_chart(
            raise_pure="AA-66, AKs-ATs, A5s-A4s, KQs-KTs, QJs-QTs, JTs, T9s, AKo-AJo, KQo",
            raise_mix_fold="55, A9s, A3s, K9s, 98s, 87s, ATo, KJo",
        ),
    },
    {
        "id": "rfi_hj",
        "category": "rfi",
        "category_label": "İlk Açılış (RFI)",
        "title": "HJ Açılış (6-Max)",
        "hero_pos": "HJ",
        "villain_pos": None,
        "action_context": "UTG fold etti. 2.5 BB açılış veya Fold.",
        "tip_tr": "HJ'de aralık ~%22'ye genişler. Tüm suited As'lar (A2s+), orta çiftler (55+) ve 76s+ suited connector'lar oyuna girer.",
        "can_call": False,
        "chart": _build_chart(
            raise_pure="AA-55, AKs-A2s, KQs-K9s, QJs-Q9s, JTs-J9s, T9s, 98s, 87s, AKo-ATo, KQo-KJo, QJo",
            raise_mix_fold="44, K8s, T8s, 76s, 65s, A9o, KTo",
        ),
    },
    {
        "id": "rfi_co",
        "category": "rfi",
        "category_label": "İlk Açılış (RFI)",
        "title": "CO Açılış (6-Max)",
        "hero_pos": "CO",
        "villain_pos": None,
        "action_context": "UTG ve HJ fold etti. 2.5 BB açılış veya Fold.",
        "tip_tr": "Cutoff'ta arkada sadece 3 oyuncu kaldığı için ~%30 açılır. Tüm çiftler (22+), çoğu suited kart ve A9o/KTo/QTo/JTo rahatça açılır.",
        "can_call": False,
        "chart": _build_chart(
            raise_pure="AA-22, AKs-A2s, KQs-K6s, QJs-Q8s, JTs-J8s, T9s-T8s, 98s-97s, 87s-86s, 76s, 65s, 54s, AKo-A9o, KQo-KTo, QJo-QTo, JTo",
            raise_mix_fold="K5s-K4s, Q7s, J7s, 75s, A8o, A5o",
        ),
    },
    {
        "id": "rfi_btn",
        "category": "rfi",
        "category_label": "İlk Açılış (RFI)",
        "title": "BTN Açılış (6-Max)",
        "hero_pos": "BTN",
        "villain_pos": None,
        "action_context": "Herkes BTN'ye kadar fold etti. 2.5 BB açılış veya Fold.",
        "tip_tr": "Button en kârlı pozisyondur (~%44 açılış). Postflopta hep son konuşacağın için geniş suited/offsuit ellerle blind çalınır.",
        "can_call": False,
        "chart": _build_chart(
            raise_pure="AA-22, AKs-A2s, KQs-K2s, QJs-Q4s, JTs-J6s, T9s-T6s, 98s-96s, 87s-85s, 76s-75s, 65s-64s, 54s, AKo-A5o, KQo-K8o, QJo-Q9o, JTo-J9o, T9o, 98o",
            raise_mix_fold="Q3s-Q2s, J5s, 53s, 43s, A4o-A2o, K7o, Q8o, 87o",
        ),
    },
    {
        "id": "rfi_sb",
        "category": "rfi",
        "category_label": "İlk Açılış (RFI)",
        "title": "SB Açılış (6-Max)",
        "hero_pos": "SB",
        "villain_pos": None,
        "action_context": "BTN'ye kadar herkes fold etti, sadece BB kaldı. 3 BB açılış veya Fold.",
        "tip_tr": "SB'de BB'ye karşı 3 BB raise-or-fold stratejisi (~%42) temiz ve güçlüdür; postflopta OOP olacağın için en zayıf offsuit çöpler atılır.",
        "can_call": False,
        "chart": _build_chart(
            raise_pure="AA-22, AKs-A2s, KQs-K2s, QJs-Q5s, JTs-J7s, T9s-T7s, 98s-96s, 87s-86s, 76s-75s, 65s, 54s, AKo-A7o, A5o, KQo-K9o, QJo-Q9o, JTo-J9o, T9o",
            raise_mix_fold="Q4s, J6s, 64s, 53s, A6o, A4o, K8o, 98o",
        ),
    },
    # --- 2. BB Savunması (BB vs Open — 6-Max 100 BB) ---
    {
        "id": "bb_vs_utg",
        "category": "bb_defense",
        "category_label": "Big Blind Savunması",
        "title": "BB vs UTG Açılış",
        "hero_pos": "BB",
        "villain_pos": "UTG",
        "action_context": "UTG 2.5 BB açtı, herkes fold etti. Sıra BB'de.",
        "tip_tr": "UTG aralığı çok güçlü olduğu için BB'de 3-bet aralığı dar ve polarize (QQ+, AK + A5s/A4s blöf), call aralığı ise iyi pot oranıyla suited/pair odaklıdır.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs, AKo",
            raise_mix_call="JJ, AQs, KQs, A5s, A4s, 76s, 65s",
            call_pure="TT-22, AJs-A2s, KJs-K8s, QJs-Q9s, JTs-J9s, T9s-T8s, 98s, 87s, 54s, AQo-AJo, KQo",
            call_mix_fold="K7s-K6s, Q8s, 97s, 86s, ATo, KJo, QJo",
        ),
    },
    {
        "id": "bb_vs_hj",
        "category": "bb_defense",
        "category_label": "Big Blind Savunması",
        "title": "BB vs HJ Açılış",
        "hero_pos": "BB",
        "villain_pos": "HJ",
        "action_context": "HJ 2.5 BB açtı, herkes fold etti. Sıra BB'de.",
        "tip_tr": "HJ'ye karşı BB savunması genişler: tüm çiftler, tüm suited As'lar, K5s+, Q7s+, J8s+ ve suited connector'lar rahatça savunulur.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-JJ, AKs-AQs, AKo",
            raise_mix_call="TT, AJs, KQs, A5s-A3s, K9s, 76s, 65s",
            call_pure="99-22, ATs-A2s, KJs-K5s, QJs-Q7s, JTs-J8s, T9s-T7s, 98s-97s, 87s-86s, 54s, AQo-ATo, KQo-KJo, QJo",
            call_mix_fold="K4s-K3s, Q6s, J7s, 75s, 64s, A9o, KTo, QTo, JTo",
        ),
    },
    {
        "id": "bb_vs_co",
        "category": "bb_defense",
        "category_label": "Big Blind Savunması",
        "title": "BB vs CO Açılış",
        "hero_pos": "BB",
        "villain_pos": "CO",
        "action_context": "CO 2.5 BB açtı, BTN & SB fold etti. Sıra BB'de.",
        "tip_tr": "CO ~%30 ile geniş açtığı için BB'de %45+ el savunulur. 3-bet aralığına TT+, AQs+, AJo/KQs karışımı ve suited king/wheel blöfleri eklenir.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-TT, AKs-AJs, KQs, AKo-AQo",
            raise_mix_call="99, ATs, KJs, QJs, A5s-A2s, K7s-K6s, 86s, 75s",
            call_pure="88-22, A9s-A6s, KTs-K2s, QTs-Q5s, JTs-J6s, T9s-T6s, 98s-96s, 87s, 76s, 65s-64s, 54s-53s, AJo-A8o, KQo-KTo, QJo-QTo, JTo",
            call_mix_fold="Q4s-Q3s, J5s, 43s, A7o, K9o, Q9o, J9o, T9o",
        ),
    },
    {
        "id": "bb_vs_btn",
        "category": "bb_defense",
        "category_label": "Big Blind Savunması",
        "title": "BB vs BTN Açılış",
        "hero_pos": "BB",
        "villain_pos": "BTN",
        "action_context": "BTN 2.5 BB açtı, SB fold etti. Sıra BB'de.",
        "tip_tr": "Pokerin en sık oynanan spotu! BTN çok geniş (~%44) açtığı için BB'de ~%55–60 savunma yapılır. Neredeyse tüm suited eller, tüm çiftler ve çoğu Broadway/As-x call veya 3-bet edilir.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-99, AKs-ATs, KQs-KJs, QJs, AKo-AJo, KQo",
            raise_mix_call="88, A9s, KTs, QTs, JTs, A5s-A2s, K5s-K4s, Q6s, J7s, T7s, 75s, 64s",
            call_pure="77-22, A8s-A6s, K9s-K2s, Q9s-Q2s, J9s-J4s, T9s-T5s, 98s-95s, 87s-85s, 76s-74s, 65s-63s, 54s-52s, 43s, ATo-A5o, KJo-K8o, QJo-Q8o, JTo-J8o, T9o-T8o, 98o, 87o",
            call_mix_fold="J3s-J2s, T4s, 94s, A4o-A2o, K7o, Q7o, 76o",
        ),
    },
    {
        "id": "bb_vs_sb",
        "category": "bb_defense",
        "category_label": "Big Blind Savunması",
        "title": "BB vs SB Açılış",
        "hero_pos": "BB",
        "villain_pos": "SB",
        "action_context": "SB 3 BB açtı. Postflopta IP (son konuşan) olacağın BB savunması.",
        "tip_tr": "BB vs SB'de postflopta pozisyon avantajı (IP) sende! Bu yüzden çok geniş (~%62) savunup, lineer + polarize 3-bet'lerle SB'ye baskı kurulur.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-88, AKs-ATs, KQs-KTs, QJs, AKo-AJo, KQo",
            raise_mix_call="77, A9s, QTs, JTs, A5s-A2s, K6s-K4s, Q7s, 86s, 75s, ATo, KJo",
            call_pure="66-22, A8s-A6s, K9s-K2s, Q9s-Q2s, J9s-J2s, T9s-T4s, 98s-94s, 87s-84s, 76s-74s, 65s-63s, 54s-52s, 43s, A9o-A4o, KTo-K7o, QJo-Q8o, JTo-J8o, T9o-T8o, 98o, 87o, 76o",
            call_mix_fold="T3s-T2s, 42s, A3o-A2o, K6o, Q7o, 97o",
        ),
    },
    # --- 3. Pozisyon 3-Bet / Call (6-Max 100 BB) ---
    {
        "id": "btn_vs_co",
        "category": "three_bet",
        "category_label": "3-Bet & Pozisyon",
        "title": "BTN vs CO Açılış",
        "hero_pos": "BTN",
        "villain_pos": "CO",
        "action_context": "CO 2.5 BB açtı. Sıra BTN'de (3-Bet 7.5 BB, Call veya Fold).",
        "tip_tr": "BTN'de CO'ya karşı hem güçlü bir 3-bet aralığın (~%11) hem de pozisyon avantajlı sağlam bir call aralığın (~%14) olur.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-TT, AKs-AJs, KQs, AKo-AQo",
            raise_mix_call="99, ATs, KJs, QJs, A5s-A4s, KTs, AJo, KQo",
            call_pure="88-55, A9s-A6s, QTs, JTs, T9s, 98s, 87s, 76s",
            call_mix_fold="44-22, A3s-A2s, K9s, Q9s, J9s, 65s, ATo, KJo",
        ),
    },
    {
        "id": "btn_vs_hj",
        "category": "three_bet",
        "category_label": "3-Bet & Pozisyon",
        "title": "BTN vs HJ Açılış",
        "hero_pos": "BTN",
        "villain_pos": "HJ",
        "action_context": "HJ 2.5 BB açtı, CO fold etti. Sıra BTN'de.",
        "tip_tr": "HJ aralığı CO'dan daha sıkı olduğu için BTN'de offsuit Broadway'lerle call etmek tehlikelidir; 3-bet veya fold + orta çift/suited connector call tercih edilir.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-JJ, AKs-AQs, AKo",
            raise_mix_call="TT, AJs, KQs, A5s-A4s, AQo",
            call_pure="99-55, ATs, KJs-KTs, QJs-QTs, JTs, T9s, 98s, 87s",
            call_mix_fold="44-33, A9s, J9s, 76s, 65s, KQo",
        ),
    },
    {
        "id": "co_vs_utg",
        "category": "three_bet",
        "category_label": "3-Bet & Pozisyon",
        "title": "CO vs UTG Açılış",
        "hero_pos": "CO",
        "villain_pos": "UTG",
        "action_context": "UTG 2.5 BB açtı, HJ fold etti. Sıra CO'da.",
        "tip_tr": "UTG'ye karşı çok disiplinli oynanır (~%12 toplam devam). Çoğunlukla 3-bet (QQ+, AK, AQs, A5s blöf) ve seçili pocket pair/suited broadway call.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs, AKo",
            raise_mix_call="JJ, AQs, AJs, KQs, A5s",
            call_pure="TT-66, ATs, KJs, QJs, JTs",
            call_mix_fold="55, KTs, QTs, T9s, 98s, AQo",
        ),
    },
    {
        "id": "sb_vs_btn",
        "category": "three_bet",
        "category_label": "3-Bet & Pozisyon",
        "title": "SB vs BTN Açılış (3-Bet/Fold)",
        "hero_pos": "SB",
        "villain_pos": "BTN",
        "action_context": "BTN 2.5 BB açtı. Sıra SB'de (GTO 3-Bet or Fold stratejisi).",
        "tip_tr": "100 BB nakit oyunlarda SB'den flat call yapmak BB'ye sıkıştırma (squeeze) fırsatı verir; bu yüzden GTO'da neredeyse saf 3-Bet or Fold (~%16) oynanır.",
        "can_call": False,
        "chart": _build_chart(
            raise_pure="AA-77, AKs-A9s, A5s-A4s, KQs-KTs, QJs-QTs, JTs, T9s, AKo-ATo, KQo-KJo",
            raise_mix_fold="66-55, A8s, A3s, K9s, Q9s, 98s, 87s, QJo",
        ),
    },
    {
        "id": "sb_vs_co",
        "category": "sb_defense",
        "category_label": "Small Blind Savunması",
        "title": "SB vs CO Açılış (3-Bet/Fold)",
        "hero_pos": "SB",
        "villain_pos": "CO",
        "action_context": "CO 2.5 BB açtı, BTN fold etti. Sıra SB'de (3-Bet veya Fold).",
        "tip_tr": "CO'ya karşı SB'de ~%13 saf 3-Bet/Fold oynanır. Güçlü lineer değer elleri + seçili suited wheel/connector blöfleri kullanılır.",
        "can_call": False,
        "chart": _build_chart(
            raise_pure="AA-88, AKs-ATs, A5s-A4s, KQs-KTs, QJs-QTs, JTs, AKo-AJo, KQo",
            raise_mix_fold="77, A9s, T9s, 98s, ATo, KJo",
        ),
    },
    {
        "id": "sb_vs_hj",
        "category": "sb_defense",
        "category_label": "Small Blind Savunması",
        "title": "SB vs HJ Açılış (3-Bet/Fold)",
        "hero_pos": "SB",
        "villain_pos": "HJ",
        "action_context": "HJ 2.5 BB açtı, CO & BTN fold etti. Sıra SB'de.",
        "tip_tr": "HJ aralığı güçlü olduğu için SB'de ~%10.5 sıkı 3-bet aralığı ile devam edilir; offsuit AJo/KQo sınır ellerdir.",
        "can_call": False,
        "chart": _build_chart(
            raise_pure="AA-99, AKs-AJs, KQs-KJs, QJs, AKo-AQo",
            raise_mix_fold="88, ATs, A5s, KTs, QTs, JTs, AJo, KQo",
        ),
    },
    {
        "id": "sb_vs_utg",
        "category": "sb_defense",
        "category_label": "Small Blind Savunması",
        "title": "SB vs UTG Açılış (3-Bet/Fold)",
        "hero_pos": "SB",
        "villain_pos": "UTG",
        "action_context": "UTG 2.5 BB açtı, herkes fold etti. Sıra SB'de.",
        "tip_tr": "UTG'ye karşı OOP oynanacağı için SB'de sadece en güçlü ~%7–8 aralıkla (TT+, AQs+, AKo, A5s) 3-bet yapılır.",
        "can_call": False,
        "chart": _build_chart(
            raise_pure="AA-TT, AKs-AQs, KQs, AKo",
            raise_mix_fold="99, AJs, A5s, KJs, QJs, AQo",
        ),
    },
    {
        "id": "btn_vs_utg",
        "category": "three_bet",
        "category_label": "3-Bet & Pozisyon",
        "title": "BTN vs UTG Açılış",
        "hero_pos": "BTN",
        "villain_pos": "UTG",
        "action_context": "UTG 2.5 BB açtı, HJ & CO fold etti. Sıra BTN'de.",
        "tip_tr": "BTN'de olsan da UTG aralığı çok sıkı. Polarize 3-bet (QQ+, AK, A5s) ve orta/yüksek çift + suited Broadway call ile disiplinli oynanır.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs, AKo",
            raise_mix_call="JJ, AQs, KQs, A5s-A4s",
            call_pure="TT-66, AJs-ATs, KJs, QJs, JTs, T9s, 98s",
            call_mix_fold="55-44, KTs, QTs, 87s, 76s, AQo",
        ),
    },
    {
        "id": "co_vs_hj",
        "category": "three_bet",
        "category_label": "3-Bet & Pozisyon",
        "title": "CO vs HJ Açılış",
        "hero_pos": "CO",
        "villain_pos": "HJ",
        "action_context": "HJ 2.5 BB açtı. Sıra CO'da.",
        "tip_tr": "CO'da HJ'ye karşı arkada BTN hâlâ varken çoğunlukla 3-bet odaklı (~%9) ve seçili pocket pair/suited Broadway call ile oynanır.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-JJ, AKs-AQs, AKo",
            raise_mix_call="TT, AJs, KQs, A5s, AQo",
            call_pure="99-66, ATs, KJs, QJs, JTs",
            call_mix_fold="55, KTs, QTs, T9s, 98s, KQo",
        ),
    },
    {
        "id": "hj_vs_utg",
        "category": "three_bet",
        "category_label": "3-Bet & Pozisyon",
        "title": "HJ vs UTG Açılış",
        "hero_pos": "HJ",
        "villain_pos": "UTG",
        "action_context": "UTG 2.5 BB açtı. Sıra HJ'de.",
        "tip_tr": "Arkada 4 oyuncu olduğu için HJ vs UTG en sıkı spotlardan biridir (~%10 devam); dominasyon riski taşıyan offsuit eller atılır.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs, AKo",
            raise_mix_call="JJ, AQs, A5s",
            call_pure="TT-77, AJs, KQs, KJs, QJs, JTs",
            call_mix_fold="66, ATs, T9s, AQo",
        ),
    },
    # --- 4. 3-Bet'e Karşı IP (Facing 3-Bets IP) ---
    {
        "id": "btn_vs_bb_3bet",
        "category": "facing_3bet_ip",
        "category_label": "3-Bet'e Karşı (IP)",
        "title": "BTN Açılış → BB 3-Bet'ine Karşı (IP)",
        "hero_pos": "BTN",
        "villain_pos": "BB",
        "action_context": "BTN'den 2.5 BB açtın, BB 10 BB'ye 3-Bet yaptı. Postflop IP olacaksın.",
        "tip_tr": "BTN vs BB 3-bet'te IP avantajı sende olduğu için geniş savunma yapılır: QQ+, AK + A5s/A4s/KJo 4-bet, orta çiftler ve suited Broadway/connector'lar call.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs, AKo",
            raise_mix_call="JJ, AQs, A5s-A4s, KQs, AQo, KQo",
            call_pure="TT-55, AJs-A8s, KJs-K9s, QJs-Q9s, JTs-J9s, T9s, 98s, 87s, 76s, AJo",
            call_mix_fold="44-33, A7s-A6s, A3s-A2s, K8s, Q8s, T8s, 65s, ATo, KJo",
        ),
    },
    {
        "id": "btn_vs_sb_3bet",
        "category": "facing_3bet_ip",
        "category_label": "3-Bet'e Karşı (IP)",
        "title": "BTN Açılış → SB 3-Bet'ine Karşı (IP)",
        "hero_pos": "BTN",
        "villain_pos": "SB",
        "action_context": "BTN'den 2.5 BB açtın, SB 10 BB'ye 3-Bet yaptı. Postflop IP olacaksın.",
        "tip_tr": "SB 3-bet aralığı lineer ve güçlü olduğu için BB'ye göre biraz daha sıkı savunulur; düşük offsuit eller kolayca fold edilir.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs, AKo",
            raise_mix_call="JJ, AQs, A5s, AQo",
            call_pure="TT-66, AJs-A9s, KQs-KTs, QJs-QTs, JTs, T9s, 98s, 87s, AJo, KQo",
            call_mix_fold="55-44, A8s, A4s, K9s, Q9s, J9s, 76s, 65s",
        ),
    },
    {
        "id": "co_vs_bb_3bet",
        "category": "facing_3bet_ip",
        "category_label": "3-Bet'e Karşı (IP)",
        "title": "CO Açılış → BB 3-Bet'ine Karşı (IP)",
        "hero_pos": "CO",
        "villain_pos": "BB",
        "action_context": "CO'dan 2.5 BB açtın, BB 10 BB'ye 3-Bet yaptı. Postflop IP olacaksın.",
        "tip_tr": "CO aralığı BTN'den daha güçlü olduğundan 4-bet değeri JJ+/AK, call aralığı ise TT-66 ve güçlü suited Broadway/connector'lardır.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs, AKo",
            raise_mix_call="JJ, AQs, A5s, AQo",
            call_pure="TT-66, AJs-ATs, KQs-KTs, QJs-QTs, JTs, T9s, 98s",
            call_mix_fold="55, A9s, A4s, K9s, 87s, 76s, AJo, KQo",
        ),
    },
    # --- 5. 3-Bet'e Karşı OOP (Facing 3-Bets OOP) ---
    {
        "id": "utg_vs_btn_3bet",
        "category": "facing_3bet_oop",
        "category_label": "3-Bet'e Karşı (OOP)",
        "title": "UTG Açılış → BTN 3-Bet'ine Karşı (OOP)",
        "hero_pos": "UTG",
        "villain_pos": "BTN",
        "action_context": "UTG'den 2.5 BB açtın, BTN 7.5 BB'ye 3-Bet yaptı. Postflop OOP olacaksın.",
        "tip_tr": "OOP 3-bet potlar en zor spotlardır. Zayıf offsuit eller (AJo, KQo) çoğunlukla fold edilir; KK+/AKs/A5s 4-bet, QQ-99 ve AQs/KQs call edilir.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-KK, AKs, AKo",
            raise_mix_call="QQ, A5s, AQs",
            call_pure="JJ-88, AJs, KQs, KJs, QJs, JTs",
            call_mix_fold="77-66, ATs, KTs, T9s, AQo",
        ),
    },
    {
        "id": "hj_vs_btn_3bet",
        "category": "facing_3bet_oop",
        "category_label": "3-Bet'e Karşı (OOP)",
        "title": "HJ Açılış → BTN 3-Bet'ine Karşı (OOP)",
        "hero_pos": "HJ",
        "villain_pos": "BTN",
        "action_context": "HJ'den 2.5 BB açtın, BTN 7.5 BB'ye 3-Bet yaptı. Postflop OOP olacaksın.",
        "tip_tr": "OOP oynayacağın için flat call aralığını güçlü suited Broadway ve 88-JJ ile sınırlı tut; QQ+/AK/A5s ile 4-bet yap.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs, AKo",
            raise_mix_call="JJ, AQs, A5s-A4s, AQo",
            call_pure="TT-77, AJs-ATs, KQs-KTs, QJs, JTs, T9s",
            call_mix_fold="66, QTs, 98s, 87s, KQo",
        ),
    },
    {
        "id": "co_vs_btn_3bet",
        "category": "facing_3bet_oop",
        "category_label": "3-Bet'e Karşı (OOP)",
        "title": "CO Açılış → BTN 3-Bet'ine Karşı (OOP)",
        "hero_pos": "CO",
        "villain_pos": "BTN",
        "action_context": "CO'dan 2.5 BB açtın, BTN 7.5 BB'ye 3-Bet yaptı. Postflop OOP olacaksın.",
        "tip_tr": "BTN, CO'ya karşı oldukça sık 3-bet yaptığı için CO OOP'ta 4-bet frekansını artırır (QQ+, AK, AQs, A5s-A4s, KQo blöf).",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs, AKo",
            raise_mix_call="JJ, AQs, A5s-A4s, KQs, AQo, KQo",
            call_pure="TT-66, AJs-ATs, KJs-KTs, QJs-QTs, JTs, T9s, 98s",
            call_mix_fold="55, A9s, 87s, 76s, AJo",
        ),
    },
    # --- 6. 4-Bet'e Karşı (Facing 4-Bets) ---
    {
        "id": "bb_vs_btn_4bet",
        "category": "facing_4bet",
        "category_label": "4-Bet'e Karşı",
        "title": "BB 3-Bet → BTN 4-Bet'ine Karşı",
        "hero_pos": "BB",
        "villain_pos": "BTN",
        "action_context": "BB'den 10 BB 3-Bet yaptın, BTN 23 BB'ye 4-Bet yaptı. (5-Bet Jam / Call / Fold).",
        "tip_tr": "4-Bet'e karşı SPR çok düşüktür. KK+/AKs ile 5-Bet Jam, QQ/JJ/AQs/KQs ile yüksek oranlı Call veya Jam, çoğu 3-bet blöfü (K5s, Q6s) net Fold edilir.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-KK, AKs",
            raise_mix_call="QQ, AKo, A5s",
            call_pure="JJ-TT, AQs, AJs, KQs",
            call_mix_fold="99, ATs, KJs, QJs, A4s, AQo",
        ),
    },
    {
        "id": "sb_vs_btn_4bet",
        "category": "facing_4bet",
        "category_label": "4-Bet'e Karşı",
        "title": "SB 3-Bet → BTN 4-Bet'ine Karşı",
        "hero_pos": "SB",
        "villain_pos": "BTN",
        "action_context": "SB'den 10 BB 3-Bet yaptın, BTN 23 BB'ye 4-Bet yaptı. (5-Bet Jam / Call / Fold).",
        "tip_tr": "OOP 4-bet potlarda call etmek zordur; bu yüzden KK+/AKs/QQ/AKo ile 5-Bet Jam ağırlıklı, JJ-TT ve AQs/KQs ile seçili call oynanır.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-KK, AKs, AKo",
            raise_mix_call="QQ, JJ, A5s",
            call_pure="TT, AQs, KQs",
            call_mix_fold="99, AJs, KJs, QJs, AQo",
        ),
    },
    {
        "id": "btn_vs_co_4bet",
        "category": "facing_4bet",
        "category_label": "4-Bet'e Karşı",
        "title": "BTN 3-Bet → CO 4-Bet'ine Karşı",
        "hero_pos": "BTN",
        "villain_pos": "CO",
        "action_context": "BTN'den 7.5 BB 3-Bet yaptın, CO 21 BB'ye 4-Bet yaptı. (IP 5-Bet / Call / Fold).",
        "tip_tr": "IP avantajın olduğu için 4-bet'e karşı QQ-99, AQs-AJs, KQs ile call etmek OOP'tan çok daha kârlıdır; AA-KK/AKs 5-Bet Jam yapılır.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-KK, AKs",
            raise_mix_call="QQ, AKo, A5s",
            call_pure="JJ-99, AQs, AJs, KQs, QJs",
            call_mix_fold="88, ATs, KJs, JTs, AQo",
        ),
    },
    # --- 7. 3-Way Çoklu Pot (Squeeze / Overcall — 6-Max 100 BB NL25/NL50 Solver Kalibrasyonu) ---
    {
        "id": "mw_bb_vs_co_btn",
        "category": "multiway_3way",
        "category_label": "3-Way Çoklu Pot (Squeeze/Call)",
        "title": "3-Way: BB vs CO Açılış + BTN Call",
        "hero_pos": "BB",
        "villain_pos": "CO+BTN",
        "action_context": "CO 2.5 BB açtı, BTN call etti. BB'de 3-Way Squeeze (14 BB) / Overcall / Fold.",
        "tip_tr": "100 BB Cash solver dengesi (~%10.6 Raise · ~%12.6 Call · ~%76.8 Fold): Değer elleri (JJ+, AQs+, KQs, AQo) + blocker Squeeze blöfleri (ATo–JTo, K6s, A5s, A3s, T9s, T8s, Q9s) ile yüksek Squeeze; domine olan K8s–K5s ve Q8s–Q5s net Fold edilir.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-TT, AKs-AQs, A5s, A3s, KQs, KTs, K6s, QJs, QTs, JTs, T9s, AKo-AQo, KQo, ATo, KTo, QTo, JTo",
            raise_mix_call="99, 66, AJs, ATs, KJs, Q9s, T8s, 76s, 54s, AJo, KJo, QJo",
            call_pure="88-77, 55-22, A9s-A6s, A4s, A2s, K9s, J9s, 98s-97s, 87s-86s, 75s, 65s-64s, 53s, 43s",
            call_mix_fold="K2s, 32s",
        ),
    },
    {
        "id": "mw_bb_vs_utg_co",
        "category": "multiway_3way",
        "category_label": "3-Way Çoklu Pot (Squeeze/Call)",
        "title": "3-Way: BB vs UTG Açılış + CO Call",
        "hero_pos": "BB",
        "villain_pos": "UTG+CO",
        "action_context": "UTG 2.5 BB açtı, CO call etti. BB'de 3-Way Squeeze (14 BB) / Overcall / Fold.",
        "tip_tr": "UTG + CO çok sıkı olduğu için Squeeze dar ve polarize (~%6.5: QQ+, AK, AQs, A5s, K6s/KTs blocker); domine offsuit'ler (AJo, KQo) ve zayıf Kx/Qx suited eller Fold, sadece 22–JJ + iyi suited connector'lar Call edilir.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs-AQs, A5s, KQs, AKo",
            raise_mix_call="JJ, AJs, KJs, KTs, QJs, AQo, ATo, KTo",
            call_pure="TT-22, ATs-A6s, A4s-A2s, QTs, JTs, T9s, 98s, 87s, 76s, 65s, 54s",
            call_mix_fold="K9s, Q9s, J9s, 97s, 86s, 43s",
        ),
    },
    {
        "id": "mw_bb_vs_hj_btn",
        "category": "multiway_3way",
        "category_label": "3-Way Çoklu Pot (Squeeze/Call)",
        "title": "3-Way: BB vs HJ Açılış + BTN Call",
        "hero_pos": "BB",
        "villain_pos": "HJ+BTN",
        "action_context": "HJ 2.5 BB açtı, BTN call etti. BB'de 3-Way Squeeze (14 BB) / Overcall / Fold.",
        "tip_tr": "HJ+BTN'ye karşı ~%8.5 Squeeze (JJ+, AQs+, KQs, A5s/A3s, KTs, ATo/KTo blocker) ve ~%13 Call (küçük-orta çiftler, suited As'lar ve 98s–54s); K8s–K5s ve Q8s–Q5s 3-way'de ters implied odds yüzünden Fold edilir.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-JJ, AKs-AQs, A5s, KQs, QJs, AKo-AQo, KQo",
            raise_mix_call="TT, AJs, A3s, KJs, KTs, QTs, JTs, T9s, ATo, KTo, QTo",
            call_pure="99-22, ATs-A6s, A4s, A2s, K9s, Q9s, J9s, 98s, 87s-86s, 76s-75s, 65s-64s, 54s, AJo",
            call_mix_fold="97s, 53s, 43s, KJo",
        ),
    },
    {
        "id": "mw_sb_vs_co_btn",
        "category": "multiway_3way",
        "category_label": "3-Way Çoklu Pot (Squeeze/Call)",
        "title": "3-Way: SB vs CO Açılış + BTN Call (Squeeze)",
        "hero_pos": "SB",
        "villain_pos": "CO+BTN",
        "action_context": "CO 2.5 BB açtı, BTN call etti. SB'de OOP 3-Way Squeeze (14 BB) veya Fold.",
        "tip_tr": "SB'den iki kişiye karşı OOP oynarken flat call neredeyse sıfırdır; güçlü lineer + blocker Squeeze (~%11: 99+, AJs+, KQs-KTs, QJs, JTs, AKo-AJo, KQo, A5s-A4s) veya net Fold oynanır.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-99, AKs-AJs, A5s-A4s, KQs-KJs, QJs, JTs, AKo-AQo, KQo",
            raise_mix_fold="88, ATs, KTs, QTs, T9s, AJo, ATo, KJo",
            call_mix_fold="77-55",
        ),
    },
    {
        "id": "mw_sb_vs_utg_co",
        "category": "multiway_3way",
        "category_label": "3-Way Çoklu Pot (Squeeze/Call)",
        "title": "3-Way: SB vs UTG Açılış + CO Call (Squeeze)",
        "hero_pos": "SB",
        "villain_pos": "UTG+CO",
        "action_context": "UTG 2.5 BB açtı, CO call etti. SB'de OOP 3-Way Squeeze veya Fold.",
        "tip_tr": "Erken pozisyon 3-way potunda SB en sıkı aralıktır (~%7): sadece QQ+, AK, AQs, KQs ve seçili JJ/AJs/A5s ile Squeeze yapılır, gerisi net Fold.",
        "can_call": False,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs-AQs, KQs, AKo",
            raise_mix_fold="JJ-TT, AJs, A5s, KJs, QJs, AQo",
        ),
    },
    {
        "id": "mw_btn_vs_utg_co",
        "category": "multiway_3way",
        "category_label": "3-Way Çoklu Pot (Squeeze/Call)",
        "title": "3-Way: BTN vs UTG Açılış + CO Call",
        "hero_pos": "BTN",
        "villain_pos": "UTG+CO",
        "action_context": "UTG 2.5 BB açtı, CO call etti. BTN'de IP Squeeze (12 BB) / Overcall / Fold.",
        "tip_tr": "BTN'de IP avantajıyla pocket pair'ler (22–99) ve güçlü suited connector/Broadway'ler overcall; QQ+, AK, AQs, A5s ve seçili AQo/KQs Squeeze yapılır.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs-AQs, A5s, AKo",
            raise_mix_call="JJ, AJs, KQs, AQo, A4s",
            call_pure="TT-22, ATs, KJs-KTs, QJs-QTs, JTs, T9s, 98s, 87s, 76s, 65s",
            call_mix_fold="A9s, K9s, Q9s, J9s, 54s",
        ),
    },
    {
        "id": "mw_btn_vs_hj_co",
        "category": "multiway_3way",
        "category_label": "3-Way Çoklu Pot (Squeeze/Call)",
        "title": "3-Way: BTN vs HJ Açılış + CO Call",
        "hero_pos": "BTN",
        "villain_pos": "HJ+CO",
        "action_context": "HJ 2.5 BB açtı, CO call etti. BTN'de IP Squeeze (12 BB) / Overcall / Fold.",
        "tip_tr": "HJ+CO'ya karşı BTN'de ~%9 Squeeze (JJ+, AQs+, KQs, A5s-A4s, AQo, KQo) ve ~%13 IP overcall (22–TT, suited Broadway ve 98s–54s).",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-JJ, AKs-AQs, A5s, KQs, AKo-AQo",
            raise_mix_call="TT, AJs, A4s, KJs, QJs, KQo, AJo",
            call_pure="99-22, ATs-A8s, KTs, QTs, JTs, T9s, 98s, 87s, 76s, 65s, 54s",
            call_mix_fold="A7s, K9s, Q9s, J9s, T8s",
        ),
    },
    {
        "id": "mw_co_vs_utg_hj",
        "category": "multiway_3way",
        "category_label": "3-Way Çoklu Pot (Squeeze/Call)",
        "title": "3-Way: CO vs UTG Açılış + HJ Call",
        "hero_pos": "CO",
        "villain_pos": "UTG+HJ",
        "action_context": "UTG 2.5 BB açtı, HJ call etti. CO'da 3-Way Squeeze / Overcall / Fold.",
        "tip_tr": "Arkada BTN/SB/BB varken UTG+HJ'ye karşı sıkı Squeeze (~%6.5: QQ+, AK, AQs, A5s) ve sadece 55–JJ + en güçlü suited Broadway'lerle Call.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-QQ, AKs-AQs, AKo",
            raise_mix_call="JJ, AJs, KQs, A5s, AQo",
            call_pure="TT-55, ATs, KJs, QJs, JTs, T9s",
            call_mix_fold="44-22, KTs, QTs, 98s, 87s",
        ),
    },
    # --- 8. 1v1 Heads-Up (100 BB) ---
    {
        "id": "hu_btn_open",
        "category": "heads_up",
        "category_label": "1v1 Heads-Up",
        "title": "HU BTN (SB) Açılış",
        "hero_pos": "BTN",
        "villain_pos": "BB",
        "action_context": "1v1 Heads-Up 100 BB. BTN/SB ilk konuşan (2.2 BB açılış veya Fold).",
        "tip_tr": "1v1'de BTN hem pozisyon avantajlı hem tek rakibe karşı olduğu için ellerin ~%80'i açılır; sadece en zayıf bağlantısız offsuit çöpler fold edilir.",
        "can_call": False,
        "chart": _build_chart(
            raise_pure="AA-22, AKs-A2s, KQs-K2s, QJs-Q2s, JTs-J2s, T9s-T2s, 98s-92s, 87s-83s, 76s-73s, 65s-63s, 54s-52s, 43s-42s, 32s, AKo-A2o, KQo-K2o, QJo-Q4o, JTo-J6o, T9o-T6o, 98o-96o, 87o-86o, 76o-75o, 65o, 54o",
            raise_mix_fold="82s, 72s, 62s, Q3o-Q2o, J5o, T5o, 95o, 85o, 64o",
        ),
    },
    {
        "id": "hu_bb_vs_btn",
        "category": "heads_up",
        "category_label": "1v1 Heads-Up",
        "title": "HU BB vs BTN Açılış",
        "hero_pos": "BB",
        "villain_pos": "BTN",
        "action_context": "1v1 Heads-Up 100 BB. BTN 2.2 BB açtı. Sıra BB'de.",
        "tip_tr": "BTN %80 açtığı için BB'de ellerin ~%75'i savunulur (3-Bet ~%18, Call ~%57). Sadece en zayıf offsuit 72o–93o çöpler atılır.",
        "can_call": True,
        "chart": _build_chart(
            raise_pure="AA-77, AKs-A9s, KQs-KTs, QJs-QTs, JTs, AKo-ATo, KQo-KJo",
            raise_mix_call="66, A8s, A5s-A2s, K9s, K5s-K4s, Q9s, J9s, T9s, 98s, 75s, 64s, QJo, A9o",
            call_pure="55-22, A7s-A6s, K8s-K2s, Q8s-Q2s, J8s-J2s, T8s-T2s, 97s-92s, 87s-83s, 76s-73s, 65s-63s, 54s-52s, 43s-42s, 32s, A8o-A2o, KTo-K4o, QTo-Q6o, JTo-J6o, T9o-T6o, 98o-96o, 87o-85o, 76o-75o, 65o-64o, 54o",
            call_mix_fold="82s, 72s, 62s, K3o-K2o, Q5o-Q4o, J5o, T5o, 95o, 53o",
        ),
    },
]

STUDY_SPOTS_BY_ID: Dict[str, Dict[str, Any]] = {s["id"]: s for s in STUDY_SPOTS}


def list_study_spots() -> List[Dict[str, Any]]:
    out = []
    for s in STUDY_SPOTS:
        out.append(
            {
                "id": s["id"],
                "category": s["category"],
                "category_label": s["category_label"],
                "title": s["title"],
                "hero_pos": s["hero_pos"],
                "villain_pos": s["villain_pos"],
                "action_context": s["action_context"],
                "tip_tr": s["tip_tr"],
                "can_call": s["can_call"],
                "summary": _chart_summary(s["chart"]),
            }
        )
    return out


def get_study_chart(spot_id: str) -> Optional[Dict[str, Any]]:
    s = STUDY_SPOTS_BY_ID.get(spot_id)
    if not s:
        return None
    return {
        "id": s["id"],
        "category": s["category"],
        "category_label": s["category_label"],
        "title": s["title"],
        "hero_pos": s["hero_pos"],
        "villain_pos": s["villain_pos"],
        "action_context": s["action_context"],
        "tip_tr": s["tip_tr"],
        "can_call": s["can_call"],
        "rank_order": list(RANK_ORDER),
        "summary": _chart_summary(s["chart"]),
        "chart": s["chart"],
    }


def _sample_two_cards_for_key(hand_key: str, rng: random.Random) -> List[str]:
    r1 = hand_key[0]
    r2 = hand_key[1]
    if len(hand_key) == 2:
        s1, s2 = rng.sample(list(SUITS), 2)
        return [r1 + s1, r2 + s2]
    if hand_key[2] == "s":
        su = rng.choice(list(SUITS))
        return [r1 + su, r2 + su]
    s1, s2 = rng.sample(list(SUITS), 2)
    return [r1 + s1, r2 + s2]


def generate_preflop_drill(spot_id: str, seed: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Sample a smart, educational preflop drill hand (weighted toward active/borderline hands)."""
    s = STUDY_SPOTS_BY_ID.get(spot_id)
    if not s:
        return None
    rng = random.Random(seed)
    chart = s["chart"]

    # Weight borderline/playable hands higher so user learns decisions instead of folding 72o endlessly
    keys = list(chart.keys())
    weights: List[float] = []
    for k in keys:
        v = chart[k]
        if 0 < v["raise"] < 100 or 0 < v["call"] < 100:
            weights.append(4.5)  # mixed / borderline hands are highest learning value
        elif v["fold"] == 0:
            weights.append(2.2)  # playable value/defend hands
        else:
            # Pure fold: give slightly more weight to tricky folds (like K7o, Q9o, A4o) than 72o
            r1_i = _R_IDX[k[0]]
            weights.append(1.2 if r1_i <= 4 else 0.35)

    chosen_key = rng.choices(keys, weights=weights, k=1)[0]
    probs = chart[chosen_key]
    cards = _sample_two_cards_for_key(chosen_key, rng)
    best_action = max(("raise", "call", "fold"), key=lambda a: probs[a])

    return {
        "mode": "preflop",
        "spot_id": s["id"],
        "title": s["title"],
        "hero_pos": s["hero_pos"],
        "villain_pos": s["villain_pos"],
        "action_context": s["action_context"],
        "tip_tr": s["tip_tr"],
        "can_call": s["can_call"],
        "hand_key": chosen_key,
        "hero_cards": cards,
        "probs": probs,
        "best_action": best_action,
    }


def _range_from_chart_for_1326(chart: Dict[str, Dict[str, int]], mode: str = "continue") -> List[float]:
    """Convert a 169-hand chart to a 1,326-combo float range vector."""
    weights = [0.0] * 1326
    idx = 0
    for c1 in range(51):
        for c2 in range(c1 + 1, 52):
            key = canonical_hand_key(c1, c2)
            v = chart.get(key)
            if v:
                if mode == "raise":
                    w = v["raise"] / 100.0
                else:
                    w = (v["raise"] + v["call"]) / 100.0
                weights[idx] = w
            idx += 1
    return weights


def generate_river_drill(seed: Optional[int] = None) -> Dict[str, Any]:
    """Generate a live C++20 DCFR-solved River spot (BB vs BTN) for postflop GTO training."""
    if not is_cpp_available():
        raise RuntimeError("C++20 DCFR Solver kullanılamıyor.")

    rng = random.Random(seed)
    bb_chart = STUDY_SPOTS_BY_ID["bb_vs_btn"]["chart"]
    btn_chart = STUDY_SPOTS_BY_ID["rfi_btn"]["chart"]
    bb_range = _range_from_chart_for_1326(bb_chart, mode="continue")
    btn_range = _range_from_chart_for_1326(btn_chart, mode="raise")

    # Pick a realistic River scenario (facing a 75% pot bet as BB, or acting first as OOP/IP)
    facing_bet = rng.random() < 0.60
    pot = rng.choice([80, 120, 180, 240])
    eff_stack = int(round(pot * rng.choice([0.9, 1.3, 1.8])))
    to_call = int(round(pot * rng.choice([0.50, 0.75, 1.00]))) if facing_bet else 0
    if to_call > eff_stack:
        to_call = eff_stack
    total_pot = pot + to_call

    deck = list(range(52))
    # Try a few deals until we pick a hero hand that is actually in BB's preflop range
    board: List[int] = []
    hero: List[int] = []
    for _ in range(30):
        sample = rng.sample(deck, 7)
        h = sample[:2]
        b = sample[2:7]
        hk = canonical_hand_key(h[0], h[1])
        if bb_chart[hk]["call"] + bb_chart[hk]["raise"] >= 50:
            hero = h
            board = b
            break
    if not hero:
        sample = rng.sample(deck, 7)
        hero, board = sample[:2], sample[2:7]

    # Prune ranges to top 280 combos for ultra-fast < 30ms exact solving
    def _prune(rvec: List[float], bset: set[int], limit: int = 280) -> List[float]:
        out = [0.0] * 1326
        active = []
        idx = 0
        for c1 in range(51):
            for c2 in range(c1 + 1, 52):
                if c1 not in bset and c2 not in bset and rvec[idx] > 0.0:
                    active.append((rvec[idx], idx))
                idx += 1
        active.sort(reverse=True)
        for w, i in active[:limit]:
            out[i] = w
        return out

    bset = set(board)
    hero_r = _prune(bb_range, bset, 260)
    opp_r = _prune(btn_range, bset, 260)

    res = cpp_solve_postflop_subgame(
        board=board,
        hero_cards=hero,
        hero_is_oop=not facing_bet,
        pot=float(total_pot),
        eff_stack=float(eff_stack),
        to_call=float(to_call),
        hero_street_bet=0,
        min_raise_add=max(10, to_call if to_call > 0 else int(pot * 0.33)),
        hero_range_1326=hero_r,
        opp_range_1326=opp_r,
        max_iters=160,
        target_exploitability_pct=0.25,
    )
    if not res:
        raise RuntimeError("River DCFR çözümü başarısız oldu.")

    _, _, hand_detail, _ = evaluate_with_description(hero + board)
    probs_int = {
        "raise": int(round(res["probs"]["raise"] * 100)),
        "call": int(round(res["probs"]["call"] * 100)),
        "fold": int(round(res["probs"]["fold"] * 100)),
    }
    diff = 100 - sum(probs_int.values())
    top_k = max(probs_int.items(), key=lambda kv: kv[1])[0]
    probs_int[top_k] = max(0, probs_int[top_k] + diff)

    context_txt = (
        f"BB vs BTN River · Pot {total_pot} çip · BTN {to_call} çip bahis yaptı. Fold, Call veya Raise seç."
        if facing_bet
        else f"BB vs BTN River · Pot {total_pot} çip · Sıra sende (Check veya Value/Blöf Bet seç)."
    )

    return {
        "mode": "river",
        "spot_id": "cpp_river_dcfr",
        "title": "River Blöf Yakalama & Value (C++20 DCFR)",
        "hero_pos": "BB",
        "villain_pos": "BTN",
        "action_context": context_txt,
        "can_call": True,
        "facing_bet": facing_bet,
        "pot": total_pot,
        "to_call": to_call,
        "eff_stack": eff_stack,
        "hero_cards": cards_to_strs(hero),
        "board": cards_to_strs(board),
        "hand_detail": hand_detail,
        "probs": probs_int,
        "best_action": top_k,
        "evs": {
            "fold": res["ev_fold"],
            "call": res["ev_call"],
            "raise": res["ev_raise"],
        },
        "best_raise_to": res["best_raise_to"],
        "exploitability_pct": res["exploitability_pct"],
        "active_combos": res["active_combos"],
        "elapsed_ms": res["elapsed_ms"],
    }



# ================= 18-MODULE STRUCTURED CURRICULUM (GTO WIZARD STYLE) =================
STUDY_CURRICULUM: List[Dict[str, Any]] = [
    # --- Preflop (1..8) ---
    {
        "num": 1,
        "id": "mod_rfi",
        "section": "Preflop",
        "title": "İlk Açılış (RFI)",
        "subtitle": "UTG, HJ, CO, BTN ve SB'den 100 BB açılış aralıkları",
        "kind": "preflop",
        "spot_ids": ["rfi_utg", "rfi_hj", "rfi_co", "rfi_btn", "rfi_sb"],
        "default_hero": "BTN",
        "default_villain": None,
        "action_type": "rfi",
    },
    {
        "num": 2,
        "id": "mod_bb_defence",
        "section": "Preflop",
        "title": "BB Savunması (BB Defence)",
        "subtitle": "UTG, HJ, CO ve BTN açılışlarına karşı BB Call / 3-Bet / Fold",
        "kind": "preflop",
        "spot_ids": ["bb_vs_utg", "bb_vs_hj", "bb_vs_co", "bb_vs_btn"],
        "default_hero": "BB",
        "default_villain": "BTN",
        "action_type": "vs_open",
    },
    {
        "num": 3,
        "id": "mod_sb_defence",
        "section": "Preflop",
        "title": "SB Savunması (SB Defence)",
        "subtitle": "UTG, HJ, CO ve BTN açılışlarına karşı SB 3-Bet veya Fold",
        "kind": "preflop",
        "spot_ids": ["sb_vs_utg", "sb_vs_hj", "sb_vs_co", "sb_vs_btn"],
        "default_hero": "SB",
        "default_villain": "BTN",
        "action_type": "vs_open",
    },
    {
        "num": 4,
        "id": "mod_btn_vs_rfi",
        "section": "Preflop",
        "title": "BTN vs RFI",
        "subtitle": "UTG, HJ ve CO açılışlarına karşı Button'dan 3-Bet / Call",
        "kind": "preflop",
        "spot_ids": ["btn_vs_utg", "btn_vs_hj", "btn_vs_co"],
        "default_hero": "BTN",
        "default_villain": "CO",
        "action_type": "vs_open",
    },
    {
        "num": 5,
        "id": "mod_bvb_preflop",
        "section": "Preflop",
        "title": "Blind vs Blind Preflop",
        "subtitle": "SB açılışı ve BB vs SB geniş savunma / 3-Bet dengesi",
        "kind": "preflop",
        "spot_ids": ["rfi_sb", "bb_vs_sb"],
        "default_hero": "BB",
        "default_villain": "SB",
        "action_type": "vs_open",
    },
    {
        "num": 6,
        "id": "mod_facing_3bet_ip",
        "section": "Preflop",
        "title": "3-Bet'e Karşı IP (Facing 3-Bets IP)",
        "subtitle": "BTN/CO açılışı sonrası SB/BB 3-Bet'ine karşı pozisyonlu savunma",
        "kind": "preflop",
        "spot_ids": ["btn_vs_bb_3bet", "btn_vs_sb_3bet", "co_vs_bb_3bet"],
        "default_hero": "BTN",
        "default_villain": "BB",
        "action_type": "vs_3bet",
    },
    {
        "num": 7,
        "id": "mod_facing_3bet_oop",
        "section": "Preflop",
        "title": "3-Bet'e Karşı OOP (Facing 3-Bets OOP)",
        "subtitle": "UTG/HJ/CO açılışı sonrası BTN 3-Bet'ine karşı pozisyonsuz savunma",
        "kind": "preflop",
        "spot_ids": ["utg_vs_btn_3bet", "hj_vs_btn_3bet", "co_vs_btn_3bet"],
        "default_hero": "CO",
        "default_villain": "BTN",
        "action_type": "vs_3bet",
    },
    {
        "num": 8,
        "id": "mod_facing_4bet",
        "section": "Preflop",
        "title": "4-Bet'e Karşı (Facing 4-Bets)",
        "subtitle": "3-Bet sonrası 4-Bet karşısında 5-Bet Jam / Call / Fold kararları",
        "kind": "preflop",
        "spot_ids": ["bb_vs_btn_4bet", "sb_vs_btn_4bet", "btn_vs_co_4bet"],
        "default_hero": "BB",
        "default_villain": "BTN",
        "action_type": "vs_4bet",
    },
    # --- Postflop SRP (9..14) ---
    {
        "num": 9,
        "id": "mod_cbet_flops_ip",
        "section": "Postflop SRP",
        "title": "C-Betting Flops IP (SRP)",
        "subtitle": "BTN/CO açılışından sonra BB check'ine karşı Flop C-Bet kararları",
        "kind": "postflop",
        "pot_type": "srp",
        "streets": ["flop"],
        "hero_role": "ip_pfr",
        "default_hero": "BTN",
        "default_villain": "BB",
        "facing_bet_prob": 0.0,
    },
    {
        "num": 10,
        "id": "mod_ip_vs_bb_srp",
        "section": "Postflop SRP",
        "title": "IP vs BB (SRP)",
        "subtitle": "Single Raised Pot'ta BTN/CO IP olarak Flop, Turn ve River kararları",
        "kind": "postflop",
        "pot_type": "srp",
        "streets": ["flop", "turn", "river"],
        "hero_role": "ip_pfr",
        "default_hero": "BTN",
        "default_villain": "BB",
        "facing_bet_prob": 0.35,
    },
    {
        "num": 11,
        "id": "mod_bb_vs_ip_srp",
        "section": "Postflop SRP",
        "title": "BB vs IP (SRP)",
        "subtitle": "BB'de call ettikten sonra IP'nin C-Bet ve Turn/River bahislerine savunma",
        "kind": "postflop",
        "pot_type": "srp",
        "streets": ["flop", "turn", "river"],
        "hero_role": "oop_caller",
        "default_hero": "BB",
        "default_villain": "BTN",
        "facing_bet_prob": 0.70,
    },
    {
        "num": 12,
        "id": "mod_bvb_srp",
        "section": "Postflop SRP",
        "title": "Blind vs Blind (SRP)",
        "subtitle": "SB vs BB geniş aralıklı Single Raised Pot postflop oyunu",
        "kind": "postflop",
        "pot_type": "srp",
        "streets": ["flop", "turn", "river"],
        "hero_role": "bvb",
        "default_hero": "BB",
        "default_villain": "SB",
        "facing_bet_prob": 0.55,
    },
    {
        "num": 13,
        "id": "mod_vs_cold_callers_oop",
        "section": "Postflop SRP",
        "title": "Playing vs Cold-Callers OOP",
        "subtitle": "UTG/CO açılışına BTN call ettikten sonra OOP postflop oyunu",
        "kind": "postflop",
        "pot_type": "srp",
        "streets": ["flop", "turn", "river"],
        "hero_role": "oop_pfr",
        "default_hero": "CO",
        "default_villain": "BTN",
        "facing_bet_prob": 0.30,
    },
    {
        "num": 14,
        "id": "mod_random_srp",
        "section": "Postflop SRP",
        "title": "Random SRP",
        "subtitle": "Tüm pozisyon ve sokaklardan karışık Single Raised Pot antrenmanı",
        "kind": "postflop",
        "pot_type": "srp",
        "streets": ["flop", "turn", "river"],
        "hero_role": "random",
        "default_hero": "BTN",
        "default_villain": "BB",
        "facing_bet_prob": 0.50,
    },
    # --- Postflop 3BP (15..18) ---
    {
        "num": 15,
        "id": "mod_3bp_oop_caller",
        "section": "Postflop 3BP",
        "title": "3BP OOP as Preflop Caller",
        "subtitle": "3-Bet'i OOP call ettikten sonra (CO vs BTN) düşük SPR postflop savunması",
        "kind": "postflop",
        "pot_type": "3bp",
        "streets": ["flop", "turn", "river"],
        "hero_role": "oop_caller",
        "default_hero": "CO",
        "default_villain": "BTN",
        "facing_bet_prob": 0.65,
    },
    {
        "num": 16,
        "id": "mod_3bp_oop_raiser",
        "section": "Postflop 3BP",
        "title": "3BP OOP as Preflop Raiser",
        "subtitle": "SB/BB'den 3-Bet yaptıktan sonra IP call'a karşı OOP agresyonu",
        "kind": "postflop",
        "pot_type": "3bp",
        "streets": ["flop", "turn", "river"],
        "hero_role": "oop_pfr",
        "default_hero": "BB",
        "default_villain": "BTN",
        "facing_bet_prob": 0.25,
    },
    {
        "num": 17,
        "id": "mod_3bp_ip_caller",
        "section": "Postflop 3BP",
        "title": "3BP IP as Preflop Caller",
        "subtitle": "BTN'den SB/BB 3-Bet'ini IP call ettikten sonra postflop kontrolü",
        "kind": "postflop",
        "pot_type": "3bp",
        "streets": ["flop", "turn", "river"],
        "hero_role": "ip_caller",
        "default_hero": "BTN",
        "default_villain": "BB",
        "facing_bet_prob": 0.60,
    },
    {
        "num": 18,
        "id": "mod_3bp_ip_raiser",
        "section": "Postflop 3BP",
        "title": "3BP IP as Preflop Raiser",
        "subtitle": "BTN'den CO/HJ'ye 3-Bet yaptıktan sonra IP C-Bet & Turn/River baskısı",
        "kind": "postflop",
        "pot_type": "3bp",
        "streets": ["flop", "turn", "river"],
        "hero_role": "ip_pfr",
        "default_hero": "BTN",
        "default_villain": "CO",
        "facing_bet_prob": 0.20,
    },
]

CURRICULUM_BY_ID: Dict[str, Dict[str, Any]] = {m["id"]: m for m in STUDY_CURRICULUM}

_POS_ORDER_POSTFLOP = {"SB": 0, "BB": 1, "UTG": 2, "HJ": 3, "CO": 4, "BTN": 5}


def list_curriculum() -> List[Dict[str, Any]]:
    return [
        {
            "num": m["num"],
            "id": m["id"],
            "section": m["section"],
            "title": m["title"],
            "subtitle": m["subtitle"],
            "kind": m["kind"],
            "spot_ids": m.get("spot_ids", []),
            "default_hero": m["default_hero"],
            "default_villain": m["default_villain"],
        }
        for m in STUDY_CURRICULUM
    ]


def _pick_ranges_for_postflop(
    hero_pos: str, villain_pos: str, pot_type: str, hero_is_pfr: bool
) -> Tuple[Dict[str, Dict[str, int]], str, Dict[str, Dict[str, int]], str]:
    """Return (hero_chart, hero_mode, villain_chart, villain_mode) matching the preflop history."""
    if pot_type == "3bp":
        if hero_is_pfr:
            # Hero 3-bet, Villain called 3-bet
            h_id = "bb_vs_btn" if hero_pos in ("BB", "SB") else "btn_vs_co"
            v_id = "btn_vs_bb_3bet" if villain_pos == "BTN" else "co_vs_btn_3bet"
            return STUDY_SPOTS_BY_ID[h_id]["chart"], "raise", STUDY_SPOTS_BY_ID[v_id]["chart"], "continue"
        else:
            # Villain 3-bet, Hero called 3-bet
            h_id = "btn_vs_bb_3bet" if hero_pos == "BTN" else "co_vs_btn_3bet"
            v_id = "bb_vs_btn" if villain_pos in ("BB", "SB") else "btn_vs_co"
            return STUDY_SPOTS_BY_ID[h_id]["chart"], "continue", STUDY_SPOTS_BY_ID[v_id]["chart"], "raise"

    # Single Raised Pot (SRP)
    pfr_pos = hero_pos if hero_is_pfr else villain_pos
    rfi_id = f"rfi_{pfr_pos.lower()}" if f"rfi_{pfr_pos.lower()}" in STUDY_SPOTS_BY_ID else "rfi_btn"
    caller_pos = villain_pos if hero_is_pfr else hero_pos
    def_id = f"{caller_pos.lower()}_vs_{pfr_pos.lower()}"
    if def_id not in STUDY_SPOTS_BY_ID:
        def_id = "bb_vs_btn" if caller_pos == "BB" else "btn_vs_co"

    if hero_is_pfr:
        return STUDY_SPOTS_BY_ID[rfi_id]["chart"], "raise", STUDY_SPOTS_BY_ID[def_id]["chart"], "continue"
    return STUDY_SPOTS_BY_ID[def_id]["chart"], "continue", STUDY_SPOTS_BY_ID[rfi_id]["chart"], "raise"


def generate_postflop_drill(
    blueprint: BlueprintLookup,
    module_id: Optional[str] = None,
    hero_pos: Optional[str] = None,
    villain_pos: Optional[str] = None,
    pot_type: str = "srp",
    street: Optional[str] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate a Postflop (Flop/Turn/River) SRP or 3BP drill solved with C++20 DCFR / Blueprint."""
    rng = random.Random(seed)
    mod = CURRICULUM_BY_ID.get(module_id or "")

    if mod and mod["kind"] == "postflop":
        pot_type = mod["pot_type"]
        role = mod["hero_role"]
        if role == "random":
            pair = rng.choice([("BTN", "BB", True), ("BB", "BTN", False), ("CO", "BB", True), ("BB", "SB", False)])
            h_pos, v_pos, hero_is_pfr = pair
        elif role == "bvb":
            if rng.random() < 0.5:
                h_pos, v_pos, hero_is_pfr = "BB", "SB", False
            else:
                h_pos, v_pos, hero_is_pfr = "SB", "BB", True
        else:
            h_pos = hero_pos or mod["default_hero"]
            v_pos = villain_pos or mod["default_villain"]
            hero_is_pfr = role in ("ip_pfr", "oop_pfr")
        chosen_street = street or rng.choice(mod["streets"])
        facing_bet = rng.random() < mod.get("facing_bet_prob", 0.5)
        title = mod["title"]
    else:
        h_pos = hero_pos or "BTN"
        v_pos = villain_pos or ("BB" if h_pos != "BB" else "BTN")
        hero_is_pfr = _POS_ORDER_POSTFLOP.get(h_pos, 5) > _POS_ORDER_POSTFLOP.get(v_pos, 1)
        chosen_street = street or rng.choice(["flop", "turn", "river"])
        facing_bet = rng.random() < 0.5
        title = f"{h_pos} vs {v_pos} · {'3-Bet Pot' if pot_type == '3bp' else 'SRP'} ({chosen_street.title()})"

    hero_is_ip = _POS_ORDER_POSTFLOP.get(h_pos, 0) > _POS_ORDER_POSTFLOP.get(v_pos, 0)
    board_len = {"flop": 3, "turn": 4, "river": 5}.get(chosen_street, 5)

    h_chart, h_mode, v_chart, v_mode = _pick_ranges_for_postflop(h_pos, v_pos, pot_type, hero_is_pfr)
    h_range_full = _range_from_chart_for_1326(h_chart, mode=h_mode)
    v_range_full = _range_from_chart_for_1326(v_chart, mode=v_mode)

    # Realistic 100 BB pot & stack sizes (1 BB = 10 chips, starting stack = 1000)
    if pot_type == "3bp":
        base_pot = {"flop": 205, "turn": 340, "river": 520}[chosen_street]
        eff_stack = {"flop": 900, "turn": 760, "river": 580}[chosen_street]
    else:
        base_pot = {"flop": 55, "turn": 115, "river": 210}[chosen_street]
        eff_stack = {"flop": 975, "turn": 910, "river": 815}[chosen_street]

    to_call = int(round(base_pot * rng.choice([0.33, 0.66, 0.75]))) if facing_bet else 0
    to_call = min(to_call, eff_stack)
    total_pot = base_pot + to_call

    deck = list(range(52))
    hero: List[int] = []
    board: List[int] = []
    for _ in range(40):
        sample = rng.sample(deck, 2 + board_len)
        h, b = sample[:2], sample[2:]
        hk = canonical_hand_key(h[0], h[1])
        v = h_chart.get(hk, {"raise": 0, "call": 0, "fold": 100})
        score = v["raise"] if h_mode == "raise" else (v["raise"] + v["call"])
        if score >= 50:
            hero, board = h, b
            break
    if not hero:
        sample = rng.sample(deck, 2 + board_len)
        hero, board = sample[:2], sample[2:]

    _, _, hand_detail, _ = evaluate_with_description(hero + board)
    bset = set(board)

    def _prune(rvec: List[float], limit: int = 240) -> List[float]:
        out = [0.0] * 1326
        active = []
        idx = 0
        for c1 in range(51):
            for c2 in range(c1 + 1, 52):
                if c1 not in bset and c2 not in bset and rvec[idx] > 0.0:
                    active.append((rvec[idx], idx))
                idx += 1
        active.sort(reverse=True)
        for w, i in active[:limit]:
            out[i] = w
        return out

    hero_r = _prune(h_range_full, 240)
    opp_r = _prune(v_range_full, 240)

    evs: Optional[Dict[str, float]] = None
    exploitability_pct: Optional[float] = None
    active_combos: Optional[int] = None
    elapsed_ms: Optional[float] = None
    best_raise_to = int(round(base_pot * 0.66))

    if board_len in (4, 5) and is_cpp_available():
        sg = cpp_solve_postflop_subgame(
            board=board,
            hero_cards=hero,
            hero_is_oop=not hero_is_ip,
            pot=float(total_pot),
            eff_stack=float(eff_stack),
            to_call=float(to_call),
            hero_street_bet=0,
            min_raise_add=max(10, to_call if to_call > 0 else int(base_pot * 0.33)),
            hero_range_1326=hero_r,
            opp_range_1326=opp_r,
            max_iters=140 if board_len == 5 else 70,
            target_exploitability_pct=0.25 if board_len == 5 else 0.50,
        )
        if sg:
            probs_raw = sg["probs"]
            evs = {"fold": sg["ev_fold"], "call": sg["ev_call"], "raise": sg["ev_raise"]}
            exploitability_pct = sg["exploitability_pct"]
            active_combos = sg["active_combos"]
            elapsed_ms = sg["elapsed_ms"]
            best_raise_to = sg["best_raise_to"]
        else:
            probs_raw = {"fold": 0.25 if facing_bet else 0.0, "call": 0.45, "raise": 0.30}
    else:
        # Flop: instant C++20 5M-hand Blueprint + 1326-range C++ Monte Carlo Equity EV blend
        eq = (
            cpp_estimate_equity(hero, board, 1, opp_r, 600, rng.randint(1, 2_000_000))
            if is_cpp_available()
            else 0.5
        )
        bucket, tex = cpp_fast_postflop_bucket(hero, board) if is_cpp_available() else (5, 0)
        role_i = 0 if hero_is_ip else 1
        bp_raw = blueprint.query(1, role_i, bucket, tex, 1 if pot_type == "3bp" else 0, "m" if facing_bet else "", facing_bet)
        bp_p = {
            "fold": bp_raw.get("f", 0.0),
            "call": bp_raw.get("c", 0.0),
            "raise": bp_raw.get("m", 0.0) + bp_raw.get("l", 0.0) + bp_raw.get("a", 0.0),
        }
        s_bp = sum(bp_p.values()) or 1.0
        bp_p = {k: v / s_bp for k, v in bp_p.items()}

        pot_odds = to_call / max(1.0, total_pot + to_call) if facing_bet else 0.0
        if not facing_bet:
            if eq >= 0.62:
                eq_p = {"fold": 0.0, "call": 0.22, "raise": 0.78}
            elif eq >= 0.46:
                eq_p = {"fold": 0.0, "call": 0.55, "raise": 0.45}
            else:
                eq_p = {"fold": 0.0, "call": 0.72, "raise": 0.28}
        else:
            if eq >= pot_odds + 0.18:
                eq_p = {"fold": 0.0, "call": 0.65, "raise": 0.35}
            elif eq >= pot_odds - 0.03:
                eq_p = {"fold": 0.15, "call": 0.78, "raise": 0.07}
            else:
                eq_p = {"fold": 0.85, "call": 0.10, "raise": 0.05}

        probs_raw = {k: 0.55 * bp_p[k] + 0.45 * eq_p[k] for k in ("fold", "call", "raise")}
        if not facing_bet:
            probs_raw["call"] += probs_raw["fold"]
            probs_raw["fold"] = 0.0
        s_f = sum(probs_raw.values()) or 1.0
        probs_raw = {k: v / s_f for k, v in probs_raw.items()}
        evs = {
            "fold": 0.0,
            "call": round((eq * (total_pot + to_call) - to_call) if facing_bet else (eq * total_pot), 1),
            "raise": round(eq * (total_pot + base_pot * 0.66) - base_pot * 0.33, 1),
        }

    probs_int = {k: int(round(probs_raw[k] * 100)) for k in ("raise", "call", "fold")}
    diff = 100 - sum(probs_int.values())
    top_k = max(probs_int.items(), key=lambda kv: kv[1])[0]
    probs_int[top_k] = max(0, probs_int[top_k] + diff)

    pot_label = "3-Bet Pot" if pot_type == "3bp" else "SRP"
    street_tr = {"flop": "Flop", "turn": "Turn", "river": "River"}[chosen_street]
    if facing_bet:
        ctx = f"{h_pos} vs {v_pos} · {pot_label} {street_tr} · {v_pos} {to_call} çip bahis yaptı (Pot: {total_pot})."
    else:
        ctx = f"{h_pos} vs {v_pos} · {pot_label} {street_tr} · Sıra sende (Pot: {total_pot})."

    return {
        "mode": chosen_street,
        "spot_id": module_id or f"postflop_{pot_type}_{chosen_street}",
        "title": title,
        "hero_pos": h_pos,
        "villain_pos": v_pos,
        "pot_type": pot_type,
        "action_context": ctx,
        "can_call": True,
        "facing_bet": facing_bet,
        "pot": total_pot,
        "to_call": to_call,
        "eff_stack": eff_stack,
        "hero_cards": cards_to_strs(hero),
        "board": cards_to_strs(board),
        "hand_detail": hand_detail,
        "probs": probs_int,
        "best_action": top_k,
        "evs": evs,
        "best_raise_to": best_raise_to,
        "exploitability_pct": exploitability_pct,
        "active_combos": active_combos,
        "elapsed_ms": elapsed_ms,
    }


def resolve_visual_preflop_spot(
    hero_pos: str,
    villain_pos: Optional[str],
    action_type: str,
    players_mode: str = "2way",
) -> str:
    """Map visual 6-Max table clicks (hero_pos, villain_pos, action_type, players_mode) to best matching GTO chart ID."""
    h = hero_pos.lower()
    v = (villain_pos or "").lower()

    # Dedicated 3-Way Multiway Squeeze / Overcall charts when 3-Way mode is selected
    if players_mode == "3way" and action_type in ("vs_open", "rfi", "srp"):
        if hero_pos == "BB":
            if v == "utg":
                return "mw_bb_vs_utg_co"
            if v == "hj":
                return "mw_bb_vs_hj_btn"
            return "mw_bb_vs_co_btn"
        if hero_pos == "SB":
            if v == "utg":
                return "mw_sb_vs_utg_co"
            return "mw_sb_vs_co_btn"
        if hero_pos == "BTN":
            if v == "utg":
                return "mw_btn_vs_utg_co"
            return "mw_btn_vs_hj_co"
        if hero_pos == "CO":
            return "mw_co_vs_utg_hj"
        if hero_pos == "HJ":
            return "hj_vs_utg"
        return "rfi_utg"

    if action_type == "rfi":
        cand = f"rfi_{h}"
        return cand if cand in STUDY_SPOTS_BY_ID else "rfi_btn"

    if action_type == "vs_open":
        if v and f"{h}_vs_{v}" in STUDY_SPOTS_BY_ID:
            return f"{h}_vs_{v}"
        # Pick any matching chart for hero_pos facing an open
        for s in STUDY_SPOTS:
            if s["hero_pos"] == hero_pos and s["category"] in ("bb_defense", "sb_defense", "three_bet"):
                return s["id"]
        return "bb_vs_btn"

    if action_type == "vs_3bet":
        if v and f"{h}_vs_{v}_3bet" in STUDY_SPOTS_BY_ID:
            return f"{h}_vs_{v}_3bet"
        for s in STUDY_SPOTS:
            if s["hero_pos"] == hero_pos and s["category"] in ("facing_3bet_ip", "facing_3bet_oop"):
                return s["id"]
        return "btn_vs_bb_3bet" if hero_pos in ("BTN", "CO") else "utg_vs_btn_3bet"

    if action_type == "vs_4bet":
        if v and f"{h}_vs_{v}_4bet" in STUDY_SPOTS_BY_ID:
            return f"{h}_vs_{v}_4bet"
        for s in STUDY_SPOTS:
            if s["hero_pos"] == hero_pos and s["category"] == "facing_4bet":
                return s["id"]
        return "bb_vs_btn_4bet"

    return "bb_vs_btn"
