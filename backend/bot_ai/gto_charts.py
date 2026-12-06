"""100 BB 6-Max & Heads-Up GTO Preflop 13x13 Charts and Live C++20 DCFR River Drill Generator."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from poker_engine.cards import RANKS, SUITS, canonical_hand_key, cards_to_strs
from poker_engine.evaluator import evaluate_with_description

from .cpp_bridge import cpp_solve_postflop_subgame, is_cpp_available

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
    # --- 4. 1v1 Heads-Up (100 BB) ---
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
