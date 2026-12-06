"""Tests for 31 100 BB GTO Preflop Charts, 18-Module Curriculum, and Visual SRP/3BP Drills."""

from __future__ import annotations

from fastapi.testclient import TestClient

from main import app


def test_study_spots_charts_and_drills():
    client = TestClient(app)

    r_spots = client.get("/api/study/spots")
    assert r_spots.status_code == 200
    spots = r_spots.json()["spots"]
    assert len(spots) >= 30

    # Verify full 169-hand matrix for BB vs BTN & Facing 3-Bet / 4-Bet
    for sid in ("bb_vs_btn", "sb_vs_btn", "btn_vs_bb_3bet", "utg_vs_btn_3bet", "bb_vs_btn_4bet"):
        r_chart = client.get(f"/api/study/chart/{sid}")
        assert r_chart.status_code == 200
        chart = r_chart.json()
        assert len(chart["chart"]) == 169
        for hk, probs in chart["chart"].items():
            assert probs["raise"] + probs["call"] + probs["fold"] == 100, f"Invalid sum for {sid}:{hk}"
        assert chart["chart"]["AA"]["raise"] == 100

    # Verify 18-module curriculum
    r_cur = client.get("/api/study/curriculum")
    assert r_cur.status_code == 200
    mods = r_cur.json()["modules"]
    assert len(mods) == 18

    # Verify module drills across Preflop, Postflop SRP, and Postflop 3BP
    for mod_id in ("mod_bb_defence", "mod_facing_3bet_ip", "mod_cbet_flops_ip", "mod_bb_vs_ip_srp", "mod_3bp_ip_raiser"):
        r_m = client.get(f"/api/study/drill/module/{mod_id}")
        assert r_m.status_code == 200
        d = r_m.json()
        assert len(d["hero_cards"]) == 2
        assert sum(d["probs"].values()) == 100

    # Verify Visual Table Drill endpoint (Preflop vs 3-Bet + Postflop 3BP Turn/River)
    r_v1 = client.post(
        "/api/study/drill/visual",
        json={"hero_pos": "BTN", "villain_pos": "BB", "starting_spot": "preflop", "action_type": "vs_3bet"},
    )
    assert r_v1.status_code == 200
    assert r_v1.json()["mode"] == "preflop"

    r_v2 = client.post(
        "/api/study/drill/visual",
        json={"hero_pos": "BB", "villain_pos": "BTN", "starting_spot": "river", "action_type": "3bp"},
    )
    assert r_v2.status_code == 200
    d_v2 = r_v2.json()
    assert len(d_v2["board"]) == 5
    assert d_v2["exploitability_pct"] < 1.0



def test_study_mistake_persistence_and_resolution(tmp_path):
    from storage.study_store import StudyMistakeStore

    store_path = tmp_path / "study_mistakes.json"
    st = StudyMistakeStore(str(store_path))

    # 1. Record a wrong drill attempt -> creates unresolved mistake
    res1 = st.record_drill_attempt(
        spot_id="bb_vs_btn",
        title="BB vs BTN Açılış",
        mode="preflop",
        hero_pos="BB",
        villain_pos="BTN",
        user_action="fold",
        best_action="call",
        probs={"raise": 0, "call": 100, "fold": 0},
        is_correct=False,
        hero_cards=["Ks", "9s"],
        hand_key="K9s",
    )
    mid = res1["created_mistake_id"]
    assert mid is not None

    # 2. Record a live table mistake
    gmid = st.record_game_mistake(
        hand_number=7,
        street="river",
        hero_pos="BB",
        villain_pos="BTN",
        hero_cards=["As", "Kh"],
        board=["Kd", "9c", "4s", "2h", "7d"],
        hand_label="Top Pair",
        pot=120,
        to_call=60,
        can_call=True,
        user_action="fold",
        best_action="call",
        probs={"raise": 10.0, "call": 88.0, "fold": 2.0},
        action_context="Canlı Masa El #7",
    )
    assert gmid

    # 3. Reload from disk and verify persistence
    st2 = StudyMistakeStore(str(store_path))
    summary = st2.get_summary_and_mistakes("unresolved")
    assert summary["stats"]["unresolved_count"] == 2
    assert summary["stats"]["game_mistakes_count"] == 1
    assert summary["stats"]["drill_mistakes_count"] == 1

    # 4. Review the drill mistake correctly -> resolves it
    res2 = st2.record_drill_attempt(
        spot_id="bb_vs_btn",
        title="BB vs BTN Açılış",
        mode="preflop",
        hero_pos="BB",
        villain_pos="BTN",
        user_action="call",
        best_action="call",
        probs={"raise": 0, "call": 100, "fold": 0},
        is_correct=True,
        hero_cards=["Ks", "9s"],
        hand_key="K9s",
        review_mistake_id=mid,
    )
    assert res2["resolved_mistake_id"] == mid
    summary2 = st2.get_summary_and_mistakes("all")
    assert summary2["stats"]["unresolved_count"] == 1
    assert summary2["stats"]["resolved_count"] == 1
