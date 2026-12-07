"""Live GTO Coach and Post-Hand Analysis engine."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from poker_engine.cards import canonical_hand_key
from poker_engine.evaluator import evaluate_with_description
from poker_engine.game import PokerTable

from .cpp_bridge import (
    cpp_estimate_equity,
    cpp_fast_postflop_bucket,
    cpp_preflop_bucket,
    cpp_solve_postflop_subgame,
    is_cpp_available,
)
from .equity import (
    analyze_board_texture,
    build_opponent_range,
    calculate_exact_outs,
    detect_draws,
    estimate_equity,
)
from .hybrid_bot import _extract_street_context, _get_primary_opponent, _normalize_probs
from .mccfr import BlueprintLookup, fast_postflop_bucket
from .opponent_model import OpponentModel
from .preflop_ranges import get_preflop_gto_probs, hand_preflop_bucket, hand_strength_percentile
from .range_tracker import build_1326_range


def _hand_tier_label(pct: float) -> str:
    if pct >= 0.90:
        return "Premium El (İlk %10)"
    if pct >= 0.72:
        return "Güçlü El (İlk %28)"
    if pct >= 0.48:
        return "Oynanabilir Orta El"
    return "Spekülatif / Zayıf El"


def _spr_explanation(spr: float) -> str:
    if spr < 3.0:
        return (
            f"SPR {spr} (Düşük/Kısa Stack): Pot, kalan çiplere göre büyümüş durumda. "
            "Top pair veya güçlü çekilişlerle tüm çipleri ortaya koymaya (all-in) daha yatkın olunur."
        )
    if spr <= 7.0:
        return (
            f"SPR {spr} (Orta Derinlik): Tek çift (Top Pair) güçlüdür ancak çok büyük bahislere karşı "
            "dikkatli olup rakiplerin iki çift/set ihtimalini hesaba katmak gerekir."
        )
    return (
        f"SPR {spr} (Derin Stack): Kalan çipler potun {spr} katı. "
        "Tek çiftle tüm çipleri riske atmak yerine set, iki çift, floş ve kent gibi güçlü ellere oynanır."
    )


def _build_metrics_explained(
    equity: float,
    pot_odds: float,
    spr: float,
    pot_chips: int,
    call_chips: int,
) -> Dict[str, Dict[str, Any]]:
    eq_pct = round(equity * 100, 1)
    po_pct = round(pot_odds * 100, 1)
    approx_wins = max(1, min(99, round(eq_pct)))

    equity_exp = (
        f"Rakiplerin olası ellerine karşı bu eli 100 kez oynasan yaklaşık {approx_wins} kez kazanırsın."
    )

    if call_chips > 0:
        total_after = pot_chips + call_chips
        verdict_txt = (
            f"Sende %{eq_pct} kazanma ihtimali var — yani matematiksel olarak kârlı (+EV)."
            if eq_pct >= po_pct
            else f"Sende %{eq_pct} kazanma ihtimali var — yani tek başına kârlı değil (-EV)."
        )
        pot_odds_exp = (
            f"Pot şu an {pot_chips} çip. Devam etmek için {call_chips} çip koymalısın "
            f"({call_chips} ÷ {total_after} = %{po_pct}). Başabaş kalmak için en az %{po_pct} şans gerekir. {verdict_txt}"
        )
    else:
        pot_odds_exp = (
            "Karşında bahis yok, Check yapmak ücretsiz (%0 maliyet). "
            "Buradaki soru para kaybetmek değil: değer almak için bahis mi yapalım, yoksa ücretsiz kart mı görelim?"
        )

    return {
        "equity": {
            "value_pct": eq_pct,
            "title": "Kazanma İhtimalin (Equity)",
            "explanation": equity_exp,
        },
        "pot_odds": {
            "value_pct": po_pct,
            "title": "Pot Oranı (Pot Odds)",
            "explanation": pot_odds_exp,
        },
        "spr": {
            "value": spr,
            "title": "Stack / Pot Oranı (SPR)",
            "explanation": _spr_explanation(spr),
        },
    }


def _build_math_and_strategy_education(
    table: PokerTable,
    hero_seat: int,
    legal: Any,
    equity: float,
    pot_odds: float,
    is_ip: bool,
    is_dry: bool,
    texture_tags: List[str],
    has_draw: bool,
    primary_opp: Optional[OpponentModel],
    mccfr_pcts: Dict[str, float],
    best_bot_act: str,
    headline_action: str,
    raise_size_bb: float = 2.5,
    subgame_info: Optional[Dict[str, Any]] = None,
    blueprint_iters: int = 0,
) -> Dict[str, Any]:
    """Build educational Pure Math EV, Sizing Options, GTO Strategy Factors, and Comparison."""
    pot = max(1, table.pot)
    eq_pct = round(equity * 100, 1)
    hero_street_bet = table.seats[hero_seat].street_bet
    opp_ftb = primary_opp.fold_to_bet if primary_opp else 0.42

    # 1. Base Check / Call EV
    if legal.can_check:
        check_call_ev = round(equity * pot, 1)
        check_call_label = "Check (Ücretsiz)"
        check_call_formula = f"%{eq_pct} × {pot} çip = +{check_call_ev} çip beklenen değer"
        fold_ev = None
    else:
        call_amt = legal.call_amount
        total_pot = pot + call_amt
        check_call_ev = round(equity * total_pot - call_amt, 1)
        check_call_label = f"Call ({call_amt} çip)"
        sign = "+" if check_call_ev >= 0 else ""
        check_call_formula = f"(%{eq_pct} × {total_pot} çip) − {call_amt} çip = {sign}{check_call_ev} çip"
        fold_ev = 0.0

    # 2. Bet / Raise Sizing Options + Analytical Chip EV
    sizing_options: List[Dict[str, Any]] = []
    if legal.can_bet or legal.can_raise:
        if table.phase == "preflop":
            raw_specs = [
                (
                    f"Standart ({raise_size_bb:.1f} BB)",
                    int(round(raise_size_bb * table.big_blind)),
                    "Standart GTO açılış / 3-bet boyutu; rakipten değer alırken riski dengeler.",
                ),
                (
                    f"Büyük ({raise_size_bb * 1.4:.1f} BB)",
                    int(round(raise_size_bb * 1.4 * table.big_blind)),
                    "Çok güçlü ellerle potu hızlı büyütmek veya çoklu çağrıları caydırmak için.",
                ),
            ]
        elif legal.can_bet:
            raw_specs = [
                (
                    "1/3 Pot (Küçük)",
                    int(round(pot * 0.33)),
                    "Kuru tahtalarda yüksek frekanslı c-bet veya zayıf ellerden ince değer almak için.",
                ),
                (
                    "2/3 Pot (Standart)",
                    int(round(pot * 0.66)),
                    "Orta-ıslak tahtalarda çekilişlere pahalı fiyat vermek ve sağlam değer almak için.",
                ),
                (
                    "Tam Pot (Büyük)",
                    int(round(pot * 1.0)),
                    "Çok güçlü ellerle maksimum değer almak veya kutuplaşmış (polarize) güçlü blöf için.",
                ),
            ]
        else:
            pot_after = pot + legal.call_amount
            raw_specs = [
                (
                    "Standart Raise (~%55 Pot)",
                    legal.current_bet + max(table.big_blind, int(round(pot_after * 0.55))),
                    "Hem değer eliyle pot büyütmek hem de çekilişlerle yarı-blöf baskısı kurmak için.",
                ),
                (
                    "Büyük Raise (~Tam Pot)",
                    legal.current_bet + max(table.big_blind, int(round(pot_after * 1.0))),
                    "Rakibi zor karara sokmak (yüksek fold equity) veya güçlü elle stack oynamak için.",
                ),
            ]

        seen_amounts = set()
        call_pen = 0.04 if equity >= 0.76 else (0.08 if has_draw else 0.14)
        if not legal.can_bet:
            call_pen += 0.06

        for label, raw_amt, when_use in raw_specs:
            amt = max(legal.min_raise_to, min(legal.max_raise_to, raw_amt))
            if amt in seen_amounts:
                continue
            seen_amounts.add(amt)
            added = max(1, amt - hero_street_bet)

            mdf_fe = added / max(1.0, pot + legal.call_amount + added)
            fe = 0.55 * mdf_fe + 0.45 * opp_ftb * (added / max(1.0, pot + added))
            if not legal.can_bet:
                fe = min(0.38, fe * 0.8)
            else:
                fe = min(0.68, max(0.10, fe))

            eq_called = max(0.05, equity - call_pen)
            pot_if_called = pot + added + max(0, added - legal.call_amount)
            ev_val = round(fe * pot + (1.0 - fe) * (eq_called * pot_if_called - added), 1)
            fe_pct = round(fe * 100, 1)
            ev_sign = "+" if ev_val >= 0 else ""

            sizing_options.append(
                {
                    "label": label,
                    "amount_chips": amt,
                    "ev_chips": ev_val,
                    "fold_equity_pct": fe_pct,
                    "formula_tr": (
                        f"%{fe_pct} fold × {pot} + %{round(100-fe_pct,1)} call × "
                        f"(%{round(eq_called*100,0)} × {pot_if_called} − {added}) = {ev_sign}{ev_val} çip"
                    ),
                    "when_to_use_tr": when_use,
                }
            )

    # Determine Best Pure Math Action
    best_math_key = "call"
    best_math_ev = check_call_ev
    best_math_label = f"{check_call_label} ({best_math_ev:+.1f} çip)"

    if fold_ev is not None and fold_ev > best_math_ev:
        best_math_key = "fold"
        best_math_ev = 0.0
        best_math_label = "Fold (0.0 çip)"

    if sizing_options:
        top_size = max(sizing_options, key=lambda s: s["ev_chips"])
        if top_size["ev_chips"] > best_math_ev + 0.5:
            best_math_key = "raise"
            best_math_ev = top_size["ev_chips"]
            verb = "Bet" if legal.can_bet else "Raise"
            best_math_label = f"{verb} {top_size['amount_chips']} çip ({best_math_ev:+.1f} çip)"

    if table.phase == "preflop":
        sizing_guide = f"Preflopta standart açılış/artırım boyutu ~{raise_size_bb:.1f} BB ({int(round(raise_size_bb * table.big_blind))} çip) civarındadır."
    elif not (legal.can_bet or legal.can_raise):
        sizing_guide = "Bu noktada sadece Check/Call veya Fold seçenekleri açık."
    elif is_dry:
        sizing_guide = "Kuru tahtada küçük bahisler (%33 Pot) rakipleri ucuza sıkıştırmak için yeterlidir."
    else:
        sizing_guide = "Islak/çekilişli tahtada büyük bahisler (%66–%100 Pot) rakibin çekilişlerine pahalı fiyat biçer."

    math_ev_breakdown = {
        "fold_ev": fold_ev,
        "check_call_label": check_call_label,
        "check_call_ev": check_call_ev,
        "check_call_formula": check_call_formula,
        "sizing_options": sizing_options,
        "best_math_key": best_math_key,
        "best_math_label": best_math_label,
        "sizing_guide_tr": sizing_guide,
    }

    # 3. What else does the Bot look at beyond raw EV?
    if legal.call_amount > 0:
        mdf_pct = round((pot / max(1, pot + legal.call_amount)) * 100, 1)
        mdf_desc = (
            f"Rakip {legal.call_amount} bahis yaptığında, blöflerine karşı sömürülmemek için "
            f"ellerinin en az %{mdf_pct}'i ile devam (Call/Raise) etmen gerekir."
        )
    else:
        ref_bet = max(1, int(round(pot * 0.66)))
        mdf_pct = round((pot / (pot + ref_bet)) * 100, 1)
        mdf_desc = (
            f"Sen %66 pot ({ref_bet} çip) bahis yaptığında rakibin teorik olarak ellerinin "
            f"%{mdf_pct}'ini savunması gerekir; geri kalan %{round(100 - mdf_pct, 1)}'ini fold eder."
        )

    if primary_opp and primary_opp.hands >= 3:
        hud = primary_opp.to_hud_dict()
        exp_badge = f"{hud['archetype']} ({hud['hands']} el)"
        exp_desc = (
            f"Rakip istatistikleri: VPIP %{hud['vpip']}, PFR %{hud['pfr']}, "
            f"Fold-to-Bet %{hud['fold_to_bet']}. {primary_opp.get_exploit_modifiers()['note']}."
        )
    else:
        exp_badge = "Veri Toplanıyor"
        exp_desc = "Henüz az el oynandığı için rakip hakkında varsayılan dengeli GTO varsayımı kullanılıyor."

    bp_label = f"{blueprint_iters:,}" if blueprint_iters > 0 else "600,000+"
    bot_strategy_factors = []
    if subgame_info is not None:
        sg_p = subgame_info["probs"]
        bot_strategy_factors.append(
            {
                "key": "cpp_subgame",
                "title": "C++20 DCFR Canlı Subgame Solver",
                "badge": f"Exploitability %{subgame_info['exploitability_pct']:.2f} Pot · {subgame_info['elapsed_ms']:.0f}ms",
                "explanation": (
                    f"Bu masa kartları ve {subgame_info['active_combos']} aktif kombinasyon için blocker'ları "
                    f"(kart eksiltme) tam hesaplayarak canlı Nash Dengesi çözdü "
                    f"(R %{sg_p['raise']*100:.0f} · C %{sg_p['call']*100:.0f} · F %{sg_p['fold']*100:.0f})."
                ),
            }
        )
    bot_strategy_factors.extend([
        {
            "key": "mccfr",
            "title": "C++ MCCFR+ GTO Blueprint",
            "badge": f"R %{mccfr_pcts['raise']:.0f} · C %{mccfr_pcts['call']:.0f} · F %{mccfr_pcts['fold']:.0f}",
            "explanation": (
                f"{bp_label} el kendini eğitmiş blueprint, rakiplerin seni okuyamaması için güçlü ellerle blöfleri "
                "belirli yüzdelerle karıştırır (tek elde en yüksek EV yerine uzun vadede yenilmezlik hedefler)."
            ),
        },
        {
            "key": "mdf",
            "title": "MDF (Minimum Savunma)",
            "badge": f"%{mdf_pct}",
            "explanation": mdf_desc,
        },
        {
            "key": "position_texture",
            "title": "Pozisyon & Tahta Dokusu",
            "badge": f"{'IP (Son Konuşan)' if is_ip else 'OOP (İlk Konuşan)'} · {texture_tags[0] if texture_tags else 'Preflop'}",
            "explanation": (
                "Sonradan konuşmak (IP) bilgi avantajı sağladığı için daha fazla elin potansiyelini gerçekleştirmene izin verir; "
                "tahtanın kuru veya ıslak oluşu ise bahis boyutunu belirler."
            ),
        },
        {
            "key": "exploit",
            "title": "Rakip Adaptasyonu (Exploit)",
            "badge": exp_badge,
            "explanation": exp_desc,
        },
    ])

    # 4. Comparison: Pure Math EV vs Bot GTO Output
    aligned = best_math_key == best_bot_act
    if aligned:
        comp_exp = (
            "Hem saf matematiksel EV hesabı hem de GTO bot stratejisi aynı hamlede birleşiyor — "
            "bu noktada karar hem matematiksel olarak kârlı hem de oyun teorisi açısından dengelidir."
        )
    else:
        comp_exp = (
            f"Saf tek-turluk matematik '{best_math_label}' diyor; ancak GTO botu '{headline_action}' yönünü tercih ediyor. "
            "Sebebi: GTO yalnızca bu elin anlık EV'sine değil, aralığını (range) dengeli tutmaya, çoklu sokak yarı-blöf "
            "potansiyeline ve rakibin fold/call eğilimlerine de bakar."
        )

    math_vs_bot_comparison = {
        "math_pick": best_math_label,
        "bot_pick": headline_action,
        "aligned": aligned,
        "explanation_tr": comp_exp,
    }

    return {
        "math_ev_breakdown": math_ev_breakdown,
        "bot_strategy_factors": bot_strategy_factors,
        "math_vs_bot_comparison": math_vs_bot_comparison,
    }


def get_live_coach_advice(
    table: PokerTable,
    hero_seat: int,
    opponent_models: Dict[int, OpponentModel],
    blueprint: BlueprintLookup,
) -> Dict[str, Any]:
    """Compute real-time GTO/equity/pot-odds advice with plain-Turkish explanations."""
    seat = table.seats[hero_seat]
    if table.phase in ("idle", "showdown") or len(seat.hole_cards) < 2:
        return {
            "available": False,
            "message": "Aktif el bekleniyor.",
        }

    legal = table.get_legal_actions(hero_seat)
    active_opponents = [
        s for s in table.seats if s.seat_idx != hero_seat and s.in_hand and not s.folded
    ]
    num_opp = max(1, len(active_opponents))
    eff_stack = min(
        seat.chips + seat.street_bet,
        max((s.chips + s.street_bet for s in active_opponents), default=seat.chips),
    )
    effective_bb = eff_stack / max(1, table.big_blind)
    pot_bb = table.pot / max(1, table.big_blind)
    to_call_bb = legal.call_amount / max(1, table.big_blind)
    spr = round(eff_stack / max(1, table.pot), 2)
    pot_odds = (legal.call_amount / (table.pot + legal.call_amount)) if legal.call_amount > 0 else 0.0

    facing_raises_pre, street_hist, prior_agg, role, is_ip = _extract_street_context(table, hero_seat)
    primary_opp = _get_primary_opponent(table, hero_seat, opponent_models)
    hand_key = canonical_hand_key(seat.hole_cards[0], seat.hole_cards[1])
    position = table.hand_positions.get(hero_seat, "BTN")
    pos_note = (
        "Avantajlı pozisyondasın (rakiplerden sonra konuşuyorsun)"
        if is_ip
        else "Erken/pozisyonsuz durumdasın (rakipler senden sonra konuşacak)"
    )

    gto_mix_note = (
        "GTO yüzdeleri, rakiplerin oyununu çözememesi için bu durumu 100 kez oynadığında her hamleyi "
        "ne sıklıkla seçmen gerektiğini gösterir; en yüksek yüzdeli hamle temel öneridir."
    )

    opp_vpip = primary_opp.vpip if primary_opp else 0.30
    opp_range = build_opponent_range(
        was_preflop_raiser=(table.preflop_aggressor is not None and table.preflop_aggressor != hero_seat),
        vpip_est=opp_vpip,
        is_heads_up=(len(table.seats) == 2),
    )

    # ================= PREFLOP =================
    if table.phase == "preflop":
        pct = hand_strength_percentile(hand_key)
        hand_tier = _hand_tier_label(pct)

        # True Monte Carlo preflop equity against opponent range(s)
        equity = estimate_equity(
            hero_cards=seat.hole_cards,
            board=[],
            num_opponents=num_opp,
            opponent_range=opp_range,
            iterations=220,
            rng=random.Random(),
        )

        gto_probs, raise_size_bb = get_preflop_gto_probs(
            hand_key=hand_key,
            position=position,
            facing_raises=facing_raises_pre,
            num_active=len([s for s in table.seats if s.in_hand]),
            effective_bb=effective_bb,
            pot_bb=pot_bb,
            to_call_bb=to_call_bb,
        )
        mccfr_raw = blueprint.query(0, role, hand_preflop_bucket(hand_key), 0, 0, street_hist, not legal.can_check)
        mccfr_3 = _normalize_probs(
            {
                "fold": mccfr_raw.get("f", 0.0),
                "call": mccfr_raw.get("c", 0.0),
                "raise": mccfr_raw.get("m", 0.0) + mccfr_raw.get("l", 0.0) + mccfr_raw.get("a", 0.0),
            }
        )
        rec = _normalize_probs({k: 0.6 * gto_probs[k] + 0.4 * mccfr_3[k] for k in ("fold", "call", "raise")})
        if legal.can_check:
            rec["call"] += rec["fold"]
            rec["fold"] = 0.0
        if not (legal.can_bet or legal.can_raise):
            rec["call"] += rec["raise"]
            rec["raise"] = 0.0
        rec = _normalize_probs(rec)

        gto_pcts = {k: round(v * 100, 1) for k, v in rec.items()}
        best_act = max(rec.items(), key=lambda kv: kv[1])[0]
        confidence_label = "Net Karar" if rec[best_act] >= 0.65 else "GTO Karma Strateji"

        suggested_bet = 0
        if legal.can_bet or legal.can_raise:
            raw_bet = int(round(raise_size_bb * table.big_blind))
            suggested_bet = max(legal.min_raise_to, min(legal.max_raise_to, raw_bet))

        if best_act == "raise":
            headline_action = f"RAISE (Yaklaşık {suggested_bet} çip)"
            tip = f"{position} pozisyonunda {hand_key} ({hand_tier}) açılış/artırım aralığında. {suggested_bet} çipe raise önerilir."
        elif best_act == "call":
            if legal.can_check:
                headline_action = "CHECK (Ücretsiz flop gör)"
                tip = f"Önünde ekstra bahis yok; {hand_key} ile ücretsiz flop görmek en doğru hamle."
            else:
                headline_action = f"CALL ({legal.call_amount} çip gör)"
                tip = f"{hand_key} ile {legal.call_amount} çip görmek kârlı; pot oranları ve pozisyon devam etmeyi destekliyor."
        else:
            headline_action = "FOLD (Çekil)"
            tip = f"{position} pozisyonunda bu bahse karşı {hand_key} yeterince güçlü değil; çip korumak için fold daha kârlı."

        facing_txt = (
            f"Karşında {legal.call_amount} çip görme maliyeti var (Pot: {table.pot} çip)."
            if legal.call_amount > 0
            else f"Karşında ekstra bahis yok (Pot: {table.pot} çip)."
        )
        if facing_raises_pre == 0:
            raise_ctx = "Henüz kimse raise yapmadı; potu açma fırsatın var."
        elif facing_raises_pre == 1:
            raise_ctx = "Masada 1 açılış raise'i var (3-Bet veya Call/Fold kararı)."
        else:
            raise_ctx = f"Masada {facing_raises_pre} kez raise yapılmış agresif bir preflop aksiyonu var."

        decision_steps = [
            {
                "step": 1,
                "title": "Durum & Pozisyon",
                "detail": f"Preflop · {position} koltuğundasın ({pos_note}). {facing_txt} {raise_ctx}",
            },
            {
                "step": 2,
                "title": "El Gücü",
                "detail": f"Başlangıç elin {hand_key} — {hand_tier}. Rakiplere karşı tahmini kazanma şansın %{equity*100:.1f}.",
            },
            {
                "step": 3,
                "title": "Matematiksel Kıyas",
                "detail": (
                    f"Görmek için potun %{pot_odds*100:.1f}'i kadar şans gerekiyor; elinin gerçek equity'si %{equity*100:.1f}."
                    if legal.call_amount > 0
                    else f"Check ücretsiz (%0 maliyet); ancak {hand_key} yeterince güçlü ise raise ile potu büyütüp zayıf elleri elemek gerekir."
                ),
            },
            {
                "step": 4,
                "title": "Sonuç",
                "detail": tip,
            },
        ]

        def _verdict(k: str) -> str:
            if k == best_act:
                return "En İyi"
            if gto_pcts[k] >= 20.0:
                return "Alternatif"
            return "Önerilmez"

        call_label = "Check (Ücretsiz)" if legal.can_check else f"Call ({legal.call_amount} çip)"
        raise_why = (
            f"{hand_key} ({hand_tier}) ile değeri almak ve zayıf elleri pot dışı bırakmak için {suggested_bet} çipe raise güçlü bir hamledir."
            if gto_pcts["raise"] >= 30
            else f"{hand_key} bu pozisyonda agresif raise/3-bet yapmak için fazla kırılgan; güçlü ellere karşı büyük pot kurmak riskli."
        )
        if not (legal.can_bet or legal.can_raise):
            raise_why = "Mevcut kural/stack durumu nedeniyle şu an raise yapılamıyor."

        call_why = (
            f"Ekstra ödeme yok; {hand_key} ile ücretsiz flop görerek el geliştirme şansını kullanabilirsin."
            if legal.can_check
            else (
                f"{legal.call_amount} çip ödeyerek pota %{pot_odds*100:.1f} oranla giriyorsun; %{equity*100:.1f} equity ile flop görmek mantıklı."
                if equity >= pot_odds
                else f"{legal.call_amount} çip ödemek için elin (%{equity*100:.1f}) bu pozisyondaki maliyete göre zayıf kalıyor."
            )
        )
        fold_why = (
            "Check ücretsiz olduğu için Fold yapmaya gerek yoktur."
            if legal.can_check
            else (
                f"Masadaki aksiyona karşı {hand_key} kârlı kalmıyor; uzun vadede çip korumak için çekilmek en doğrusu."
                if best_act == "fold"
                else f"{hand_key} bu fiyata çöpe atılmayacak kadar güçlü veya oynanabilir bir el; fold fazla pasif olur."
            )
        )

        action_reasons = [
            {
                "key": "raise",
                "label": f"Raise → {suggested_bet}" if suggested_bet > 0 else "Raise",
                "pct": gto_pcts["raise"],
                "verdict": _verdict("raise"),
                "why": raise_why,
                "disabled": not (legal.can_bet or legal.can_raise),
            },
            {
                "key": "call",
                "label": call_label,
                "pct": gto_pcts["call"],
                "verdict": _verdict("call"),
                "why": call_why,
                "disabled": False,
            },
            {
                "key": "fold",
                "label": "Fold",
                "pct": gto_pcts["fold"],
                "verdict": "Gereksiz" if legal.can_check else _verdict("fold"),
                "why": fold_why,
                "disabled": legal.can_check,
            },
        ]

        outs_info = calculate_exact_outs(seat.hole_cards, [])
        edu = _build_math_and_strategy_education(
            table=table,
            hero_seat=hero_seat,
            legal=legal,
            equity=equity,
            pot_odds=pot_odds,
            is_ip=is_ip,
            is_dry=True,
            texture_tags=["Preflop"],
            has_draw=False,
            primary_opp=primary_opp,
            mccfr_pcts={k: round(v * 100, 1) for k, v in mccfr_3.items()},
            best_bot_act=best_act,
            headline_action=headline_action,
            raise_size_bb=raise_size_bb,
        )

        return {
            "available": True,
            "street": "preflop",
            "hand_label": hand_key,
            "hand_tier": hand_tier,
            "equity_pct": round(equity * 100, 1),
            "pot_odds_pct": round(pot_odds * 100, 1),
            "spr": spr,
            "pot_chips": table.pot,
            "call_chips": legal.call_amount,
            "suggested_bet_chips": suggested_bet if best_act == "raise" else 0,
            "ev_verdict": "+EV Devam" if (legal.can_check or equity >= pot_odds) else "Sınırda / Fold",
            "headline_action": headline_action,
            "confidence_label": confidence_label,
            "board_texture": ["Preflop"],
            "draws": [],
            "gto_probs": gto_pcts,
            "gto_mix_note": gto_mix_note,
            "recommended_action": best_act,
            "tip": tip,
            "metrics_explained": _build_metrics_explained(equity, pot_odds, spr, table.pot, legal.call_amount),
            "decision_steps": decision_steps,
            "action_reasons": action_reasons,
            "outs_analysis": outs_info,
            **edu,
        }

    # ================= POSTFLOP (FLOP / TURN / RIVER) =================
    _, _, hand_detail, _ = evaluate_with_description(seat.hole_cards + table.board)
    texture = analyze_board_texture(table.board)
    draws = detect_draws(seat.hole_cards, table.board)
    cpp_ok = is_cpp_available()

    opp_range_1326 = None
    hero_range_1326 = None
    if cpp_ok and num_opp == 1 and active_opponents:
        opp_range_1326 = build_1326_range(table, active_opponents[0].seat_idx, primary_opp, max_active_combos=320)
        if len(table.board) in (3, 4, 5):
            hero_range_1326 = build_1326_range(table, hero_seat, None, max_active_combos=320)

    if cpp_ok:
        equity = cpp_estimate_equity(
            hero_cards=seat.hole_cards,
            board=table.board,
            num_opponents=num_opp,
            range_weights_1326=opp_range_1326,
            iterations=650,
            seed=random.randint(1, 2_000_000_000),
        )
    else:
        equity = estimate_equity(
            hero_cards=seat.hole_cards,
            board=table.board,
            num_opponents=num_opp,
            opponent_range=opp_range,
            iterations=420,
            rng=random.Random(),
        )

    street_idx = {"flop": 1, "turn": 2, "river": 3}.get(table.phase, 1)
    if blueprint.version >= 3 and cpp_ok:
        bucket, tex_bucket = cpp_fast_postflop_bucket(seat.hole_cards, table.board)
    else:
        bucket, tex_bucket = fast_postflop_bucket(seat.hole_cards, table.board)
    mccfr_raw = blueprint.query(street_idx, role, bucket, tex_bucket, prior_agg, street_hist, not legal.can_check)
    rec = _normalize_probs(
        {
            "fold": mccfr_raw.get("f", 0.0),
            "call": mccfr_raw.get("c", 0.0),
            "raise": mccfr_raw.get("m", 0.0) + mccfr_raw.get("l", 0.0) + mccfr_raw.get("a", 0.0),
        }
    )

    subgame_info = None
    if cpp_ok and num_opp == 1 and len(table.board) in (3, 4, 5) and hero_range_1326 and opp_range_1326:
        blen = len(table.board)
        min_r_add = max(table.big_blind, legal.min_raise_to - seat.street_bet) if (legal.can_bet or legal.can_raise) else table.big_blind
        subgame_info = cpp_solve_postflop_subgame(
            board=table.board,
            hero_cards=seat.hole_cards,
            hero_is_oop=not is_ip,
            pot=float(table.pot),
            eff_stack=float(eff_stack - seat.street_bet),
            to_call=float(legal.call_amount),
            hero_street_bet=int(seat.street_bet),
            min_raise_add=int(min_r_add),
            hero_range_1326=hero_range_1326,
            opp_range_1326=opp_range_1326,
            max_iters=150 if blen == 5 else (80 if blen == 4 else 70),
            target_exploitability_pct=0.25 if blen == 5 else 0.45,
        )

    if legal.can_check:
        if equity >= 0.62:
            eq_probs = {"fold": 0.0, "call": 0.25, "raise": 0.75}
        elif draws["draw_labels"]:
            eq_probs = {"fold": 0.0, "call": 0.55, "raise": 0.45}
        else:
            eq_probs = {"fold": 0.0, "call": 0.80, "raise": 0.20}
    else:
        if equity >= pot_odds + 0.14:
            eq_probs = {"fold": 0.0, "call": 0.68, "raise": 0.32}
        elif equity >= pot_odds - 0.02:
            eq_probs = {"fold": 0.20, "call": 0.72, "raise": 0.08}
        else:
            eq_probs = {"fold": 0.84, "call": 0.12, "raise": 0.04}

    if subgame_info is not None:
        rec = _normalize_probs(subgame_info["probs"])
    else:
        rec = _normalize_probs({k: 0.55 * eq_probs[k] + 0.45 * rec[k] for k in ("fold", "call", "raise")})
    if legal.can_check:
        rec["call"] += rec["fold"]
        rec["fold"] = 0.0
    if not (legal.can_bet or legal.can_raise):
        rec["call"] += rec["raise"]
        rec["raise"] = 0.0
    rec = _normalize_probs(rec)

    gto_pcts = {k: round(v * 100, 1) for k, v in rec.items()}
    best_act = max(rec.items(), key=lambda kv: kv[1])[0]
    confidence_label = "Net Karar" if rec[best_act] >= 0.65 else "GTO Karma Strateji"

    suggested_bet = 0
    if legal.can_bet or legal.can_raise:
        if subgame_info is not None and subgame_info["best_raise_to"] > 0:
            raw_bet = int(subgame_info["best_raise_to"])
        elif legal.can_bet:
            frac = 0.35 if texture["is_dry"] else 0.66
            raw_bet = int(round(table.pot * frac))
        else:
            pot_after = table.pot + legal.call_amount
            raw_bet = legal.current_bet + max(table.big_blind, int(round(pot_after * 0.6)))
        suggested_bet = max(legal.min_raise_to, min(legal.max_raise_to, raw_bet))

    if legal.call_amount > 0:
        if equity >= pot_odds + 0.04:
            ev_verdict = "+EV Call"
        elif equity >= pot_odds - 0.04:
            ev_verdict = "Başabaş (Marginal)"
        else:
            ev_verdict = "-EV Call (Fold Düşün)"
    else:
        ev_verdict = "Value Bet Fırsatı" if equity >= 0.58 else ("Yarı-Blöf Adayı" if draws["draw_labels"] else "Check / Kontrol")

    if best_act == "raise":
        verb = "BET" if legal.can_bet else "RAISE"
        headline_action = f"{verb} (Yaklaşık {suggested_bet} çip)"
    elif best_act == "call":
        headline_action = "CHECK (Ücretsiz pas geç)" if legal.can_check else f"CALL ({legal.call_amount} çip gör)"
    else:
        headline_action = "FOLD (Çekil)"

    if legal.call_amount > 0:
        tip = (
            f"Kazanma şansın %{equity*100:.1f}, pot oranı %{pot_odds*100:.1f}. "
            + ("Matematiksel olarak çağrı kârlı (+EV)." if equity >= pot_odds else "Pot oranı equity'den yüksek; uzun vadede fold daha kârlı.")
        )
    else:
        if equity >= 0.62:
            tip = f"Güçlü el ({hand_detail}) ile %{equity*100:.1f} equity'ye sahipsin; potun %50-%75'i kadar value bet düşünebilirsin."
        elif draws["draw_labels"]:
            tip = f"{', '.join(draws['draw_labels'])} var (%{equity*100:.1f} equity). Yarı-blöf bet veya ucuz kart görmek için check uygun."
        else:
            tip = f"El: {hand_detail} (%{equity*100:.1f} equity). Potu küçük tutmak için check çoğu zaman en güvenli seçenek."

    draw_txt = f" Aktif çekilişler: {', '.join(draws['draw_labels'])}." if draws["draw_labels"] else " Ekstra çekiliş yok."
    tex_txt = ", ".join(texture["tags"])
    facing_txt = (
        f"Rakibin {legal.call_amount} çiplik bahsine yanıt veriyorsun (Pot: {table.pot})."
        if legal.call_amount > 0
        else f"Önünde bahis yok; kontrol sende (Pot: {table.pot})."
    )
    math_txt = (
        f"Görmek için en az %{pot_odds*100:.1f} şans gerekiyor, sende %{equity*100:.1f} var "
        f"({'+EV avantajlısın' if equity >= pot_odds else '-EV geridesin'})."
        if legal.call_amount > 0
        else (
            f"%{equity*100:.1f} equity ile çoğu rakip elinin önündesin; değer bahsi (value bet) kârlı."
            if equity >= 0.58
            else f"%{equity*100:.1f} equity ile orta/zayıf bölgedesin; büyük pot kurmaktan kaçınmak mantıklı."
        )
    )

    decision_steps = [
        {
            "step": 1,
            "title": "Durum & Pozisyon",
            "detail": f"{table.phase.upper()} · {position} ({pos_note}). {facing_txt}",
        },
        {
            "step": 2,
            "title": "El & Tahta Analizi",
            "detail": f"Mevcut elin: {hand_detail}. Tahta yapısı: {tex_txt}.{draw_txt}",
        },
        {
            "step": 3,
            "title": "Matematiksel Kıyas",
            "detail": math_txt,
        },
        {
            "step": 4,
            "title": "Sonuç",
            "detail": tip,
        },
    ]

    def _verdict(k: str) -> str:
        if k == best_act:
            return "En İyi"
        if gto_pcts[k] >= 20.0:
            return "Alternatif"
        return "Önerilmez"

    agg_verb = "Bet" if legal.can_bet else "Raise"
    if not (legal.can_bet or legal.can_raise):
        raise_why = "Mevcut kurallar veya stack nedeniyle şu an Bet/Raise seçeneği kapalı."
    elif equity >= 0.60:
        raise_why = f"{hand_detail} (%{equity*100:.1f} equity) çok güçlü; zayıf ellerden değer almak için {suggested_bet} çipe {agg_verb} kârlı."
    elif draws["draw_labels"]:
        raise_why = f"{', '.join(draws['draw_labels'])} ile elin gelişme şansı yüksek; {agg_verb} yaparak rakibi şimdi fold ettirme (yarı-blöf) şansı kazanırsın."
    else:
        raise_why = f"%{equity*100:.1f} equity ile {agg_verb} yapmak yalnızca blöf amaçlı olur; rakip güçlü bir elle çağrı yaparsa zor durumda kalırsın."

    if legal.can_check:
        call_label = "Check (Ücretsiz)"
        call_why = (
            f"Ücretsiz bir sonraki kartı görmeni sağlar ve potu küçük tutar. {hand_detail} ile pot kontrolü için güvenli bir seçimdir."
            if equity < 0.65
            else f"Güçlü elinle tuzak (slowplay) kurmak için ara sıra Check yapılabilir, ancak genellikle bahis yaparak değer almak daha iyidir."
        )
    else:
        call_label = f"Call ({legal.call_amount} çip)"
        if equity >= pot_odds + 0.04:
            call_why = f"%{equity*100:.1f} kazanma ihtimalin %{pot_odds*100:.1f} pot oranından yüksek; çağrı matematiksel olarak kârlıdır."
        elif equity >= pot_odds - 0.04:
            call_why = f"Equity (%{equity*100:.1f}) pot oranına (%{pot_odds*100:.1f}) çok yakın; pozisyon veya çekiliş varsa çağrı kabul edilebilir."
        else:
            call_why = f"%{equity*100:.1f} şans, {legal.call_amount} çip ödemek için gereken %{pot_odds*100:.1f} oranının altında kalıyor."

    if legal.can_check:
        fold_why = "Check ücretsiz olduğu için Fold yapmaya gerek yoktur."
    elif equity < pot_odds - 0.04:
        fold_why = f"Görmek için gereken %{pot_odds*100:.1f} şansa ulaşamıyorsun (%{equity*100:.1f}); çiplerini daha iyi bir ele saklamak uzun vadede kazandırır."
    else:
        fold_why = f"Elinin kazanma şansı (%{equity*100:.1f}) pot oranını karşılıyor veya geçiyor; burada Fold yapmak gereksiz çip bırakmak olur."

    action_reasons = [
        {
            "key": "raise",
            "label": f"{agg_verb} → {suggested_bet}" if suggested_bet > 0 else agg_verb,
            "pct": gto_pcts["raise"],
            "verdict": _verdict("raise"),
            "why": raise_why,
            "disabled": not (legal.can_bet or legal.can_raise),
        },
        {
            "key": "call",
            "label": call_label,
            "pct": gto_pcts["call"],
            "verdict": _verdict("call"),
            "why": call_why,
            "disabled": False,
        },
        {
            "key": "fold",
            "label": "Fold",
            "pct": gto_pcts["fold"],
            "verdict": "Gereksiz" if legal.can_check else _verdict("fold"),
            "why": fold_why,
            "disabled": legal.can_check,
        },
    ]

    outs_info = calculate_exact_outs(seat.hole_cards, table.board)
    mccfr_pcts = {
        k: round(v * 100, 1)
        for k, v in _normalize_probs(
            {
                "fold": mccfr_raw.get("f", 0.0),
                "call": mccfr_raw.get("c", 0.0),
                "raise": mccfr_raw.get("m", 0.0) + mccfr_raw.get("l", 0.0) + mccfr_raw.get("a", 0.0),
            }
        ).items()
    }
    edu = _build_math_and_strategy_education(
        table=table,
        hero_seat=hero_seat,
        legal=legal,
        equity=equity,
        pot_odds=pot_odds,
        is_ip=is_ip,
        is_dry=texture["is_dry"],
        texture_tags=texture["tags"],
        has_draw=bool(draws["draw_labels"]),
        primary_opp=primary_opp,
        mccfr_pcts=mccfr_pcts,
        best_bot_act=best_act,
        headline_action=headline_action,
        subgame_info=subgame_info,
        blueprint_iters=blueprint.total_iterations,
    )

    return {
        "available": True,
        "street": table.phase,
        "hand_label": hand_detail,
        "hand_tier": f"%{equity*100:.0f} Equity",
        "equity_pct": round(equity * 100, 1),
        "pot_odds_pct": round(pot_odds * 100, 1),
        "spr": spr,
        "pot_chips": table.pot,
        "call_chips": legal.call_amount,
        "suggested_bet_chips": suggested_bet if best_act == "raise" else 0,
        "ev_verdict": ev_verdict,
        "headline_action": headline_action,
        "confidence_label": confidence_label,
        "board_texture": texture["tags"],
        "draws": draws["draw_labels"],
        "gto_probs": gto_pcts,
        "gto_mix_note": gto_mix_note,
        "recommended_action": best_act,
        "tip": tip,
        "metrics_explained": _build_metrics_explained(equity, pot_odds, spr, table.pot, legal.call_amount),
        "decision_steps": decision_steps,
        "action_reasons": action_reasons,
        "outs_analysis": outs_info,
        **edu,
    }


def analyze_completed_hand(
    table: PokerTable,
    hero_decisions: List[Dict[str, Any]],
    bot_thoughts: List[Dict[str, Any]],
    hero_seat: int = 0,
) -> Dict[str, Any]:
    """Generate post-hand analysis for hero decisions and reveal all bot thoughts."""
    hero = table.seats[hero_seat]
    hero_delta = hero.chips - hero.starting_stack_hand

    graded_decisions: List[Dict[str, Any]] = []
    for dec in hero_decisions:
        eq = float(dec.get("equity_pct", 50.0))
        po = float(dec.get("pot_odds_pct", 0.0))
        act = dec.get("action", "")
        if act == "fold":
            if po > 0 and eq < po - 3:
                grade = "+EV İyi Fold"
                note = f"Equity (%{eq:.1f}) pot oranının (%{po:.1f}) altındaydı."
            elif po > 0 and eq > po + 8:
                grade = "-EV Fazla Sıkı Fold"
                note = f"%{eq:.1f} equity ile %{po:.1f} pot oranına karşı devam edilebilirdi."
            else:
                grade = "Nötr Karar"
                note = "Yakın bir kararda güvenli fold tercih edildi."
        elif act == "call":
            if eq >= po:
                grade = "+EV Doğru Call"
                note = f"Equity (%{eq:.1f}) >= Pot Oranı (%{po:.1f})."
            else:
                grade = "Riskli Call"
                note = f"Equity (%{eq:.1f}) pot oranının (%{po:.1f}) biraz altındaydı."
        elif act in ("bet", "raise", "all_in"):
            if eq >= 55.0:
                grade = "+EV Değer Bahsi"
                note = f"Güçlü equity (%{eq:.1f}) ile pot büyütüldü."
            elif dec.get("draws"):
                grade = "+EV Yarı-Blöf"
                note = "Çekiliş potansiyeli + fold equity ile agresif oyun."
            else:
                grade = "Agresif Blöf"
                note = f"Düşük equity (%{eq:.1f}) ile fold equity hedeflendi."
        else:
            grade = "Kontrol (Check)"
            note = "Ücretsiz kart görerek pot kontrolü sağlandı."

        graded_decisions.append(
            {
                "street": dec.get("street", ""),
                "action": act,
                "amount": dec.get("amount", 0),
                "equity_pct": eq,
                "pot_odds_pct": po,
                "grade": grade,
                "note": note,
            }
        )

    return {
        "hand_number": table.hand_number,
        "hero_net": hero_delta,
        "won_without_showdown": table.won_without_showdown,
        "winners": table.last_winners,
        "hero_decisions": graded_decisions,
        "bot_thoughts": bot_thoughts,
    }
