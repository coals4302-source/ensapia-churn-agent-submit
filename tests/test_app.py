"""규칙 단위 테스트 + 화면이 오류 없이 도는지, 승인까지 이어지는지."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from churn_agent import agent, arena, config, evidence, llm, memory, policy, risk_rules, rewards  # noqa: E402
from churn_agent.checks import rule_check  # noqa: E402
from churn_agent.crisis import find_crisis  # noqa: E402


def _demo_user():
    """위험도가 높고 위기 신호가 없는 이용자 (데이터를 다시 만들어도 테스트가 유지되게)."""
    import pandas as pd

    ranked = pd.read_csv(ROOT / "artifacts" / "predictions.csv").sort_values("risk", ascending=False)
    skip = agent.crisis_users()
    return next(u for u in ranked.user_id if u not in skip and not risk_rules.flags_of(u) & set(risk_rules.TAGS))


DEMO_USER = _demo_user()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """기록·규칙·기억은 임시 폴더에, API 키는 없는 상태로."""
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def test_crisis_text_never_reaches_llm(monkeypatch):
    monkeypatch.setattr(llm, "is_live", lambda: True)
    monkeypatch.setattr(llm, "_call", lambda *a: pytest.fail("위기 글이 LLM으로 전달됨"))
    assert llm.analyze_text("요즘 죽고 싶다는 생각이 들어요")["source"] == "crisis"


def test_ordinary_complaint_is_not_crisis():
    assert find_crisis("뽑기에서 같은 것만 나와서 속상해요") == []


@pytest.mark.parametrize(
    "text, category",
    [
        ("지금 결제하면 두 배로 드려요", "과금 유도"),
        ("오늘까지만! 놓치면 후회해요", "압박 표현"),
        ("요즘 접속이 뜸하셔서 연락드려요", "개인 상황 노출"),
        ("부모님 카드로 결제해 보세요", "아동 안전"),
        ("대박 아이템에 당첨될 기회예요", "아동 안전"),
        ("카톡으로 연락처 알려 주세요", "아동 안전"),
    ],
)
def test_rule_check_flags(text, category):
    assert category in {i["category"] for i in rule_check(text)}


def test_saved_drafts_pass_rule_check():
    for drafts in llm.examples()["drafts"].values():
        for d in drafts:
            assert rule_check(f"{d['title']}\n{d['body']}") == [], d


def test_child_safety_cannot_be_overridden():
    at = run_page("from views import agent_run\nagent_run.render()")
    at.selectbox[0].select(DEMO_USER).run()
    click(at, "▶ 에이전트 실행")
    at.text_area[0].input("부모님 폰으로 결제해 보세요").run()
    assert next(b for b in at.button if b.label == "✅ 수정 후 승인").disabled
    assert not [c for c in at.checkbox if "그대로 승인" in c.label]


def test_rejection_changes_next_suggestion():
    method = agent.default_method()
    user_id = DEMO_USER
    first = agent.recommend(user_id, method)["default"][0]
    agent.write_log(user_id, "반려", first, reason=agent.WRONG_SUPPORT)
    ranked_after = agent.recommend(user_id, method, agent.excluded_supports(user_id))
    assert ranked_after["default"] is None or ranked_after["default"][0] != first

    agent.write_log(user_id, "반려", "friend_rec", reason="내용이 너무 김")
    draft = llm.draft_message("friend_rec", "관계", agent.feedback_for(user_id))
    assert draft["style"] == "짧게" and draft["source"] == "example"


def run_page(script):
    at = AppTest.from_string(f"import sys; sys.path.insert(0, r'{ROOT}')\n{script}", default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize(
    "module", ["risk_list", "detail", "agent_run", "text_analysis", "history",
               "retrospective", "performance", "fairness_view", "user_screen"]
)
def test_page_renders(module):
    run_page(f"from views import {module}\n{module}.render()")


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, [e.value for e in at.exception]


def test_agent_run_to_approval():
    at = run_page("from views import agent_run\nagent_run.render()")
    at.selectbox[0].select(DEMO_USER).run()
    click(at, "▶ 에이전트 실행")
    assert "④ 메시지 초안" in [s.value for s in at.subheader]
    for box in at.checkbox:
        box.check().run()
    click(at, "✅ 승인")
    assert [e["decision"] for e in agent.read_log()] == ["승인"]


def _user_with_experiment(weak=False):
    """톰슨 샘플링이 기본 추천과 다른 지원을 뽑는 이용자. weak: 기본 추천의 근거가 약한 이용자."""
    import pandas as pd

    method = agent.default_method()
    skip = agent.crisis_users()
    ranked = pd.read_csv(ROOT / "artifacts" / "predictions.csv").sort_values("risk", ascending=False)
    for user_id in ranked.user_id.head(1500):
        if user_id in skip or risk_rules.TAG_INQUIRY in risk_rules.flags_of(user_id):
            continue
        rec = agent.recommend(user_id, method)
        if rec["experiment"] and rec["weak"] == weak:
            return user_id
    pytest.fail("조건에 맞는 이용자를 찾지 못함")


def test_default_is_highest_effect_and_experiment_is_separate():
    user_id = _user_with_experiment()
    method = agent.default_method()
    rec = agent.recommend(user_id, method)
    effects = agent.effects_for(user_id, method)
    assert rec["default"][0] == max(effects, key=effects.get)
    assert rec["experiment"][0] != rec["default"][0]


@pytest.mark.parametrize("kind", [agent.KIND_DEFAULT, agent.KIND_EXPERIMENT])
def test_approve_records_which_kind(kind):
    user_id = _user_with_experiment()
    rec = agent.recommend(user_id, agent.default_method())
    at = run_page("from views import agent_run\nagent_run.render()")
    at.selectbox[0].select(user_id).run()
    click(at, "▶ 에이전트 실행")
    # 처음에는 항상 기본 추천이 선택돼 있다.
    assert any(f"[{agent.KIND_DEFAULT}]" in m.value for m in at.markdown)
    if kind == agent.KIND_EXPERIMENT:
        click(at, f"{kind}로 초안 작성")
    for box in at.checkbox:
        box.check().run()
    click(at, "✅ 승인")
    entry = agent.read_log()[-1]
    expected = rec["default"] if kind == agent.KIND_DEFAULT else rec["experiment"]
    assert (entry["decision"], entry["kind"], entry["support"]) == ("승인", kind, expected[0])
    assert entry["summary"].startswith(f"{kind} 승인: ")
    assert entry["evidence"] in (agent.EVIDENCE_OK, agent.EVIDENCE_WEAK)
    assert entry["effect_low"] is not None and entry["effect_low"] <= entry["effect_high"]


@pytest.mark.parametrize("kind", [agent.KIND_DEFAULT, agent.KIND_EXPERIMENT])
def test_exclude_records_which_kind(kind):
    user_id = _user_with_experiment()
    rec = agent.recommend(user_id, agent.default_method())
    excluded = (rec["default"] if kind == agent.KIND_DEFAULT else rec["experiment"])[0]
    at = run_page("from views import agent_run\nagent_run.render()")
    at.selectbox[0].select(user_id).run()
    click(at, "▶ 에이전트 실행")
    click(at, f"{kind} 제외")
    entry = agent.read_log()[-1]
    assert (entry["decision"], entry["kind"], entry["support"]) == ("제외", kind, excluded)
    assert entry["summary"].startswith(f"{kind} 제외: ")
    after = agent.recommend(user_id, agent.default_method(), agent.excluded_supports(user_id))
    for pick in (after["default"], after["experiment"]):
        assert pick is None or pick[0] != excluded


def test_evidence_is_weak_when_interval_includes_zero():
    table = agent._intervals_table()
    weak_row = table[table["outfit_rec__low"] <= 0].index[0]
    ok_row = table[table["outfit_rec__low"] > 0].index[0]
    assert agent.evidence_for(weak_row, "outfit_rec")["level"] == agent.EVIDENCE_WEAK
    assert "0을 포함" in agent.evidence_for(weak_row, "outfit_rec")["reason"]
    assert agent.evidence_for(ok_row, "outfit_rec")["level"] == agent.EVIDENCE_OK


def test_confident_user_gets_default_preselected():
    user_id = _user_with_experiment(weak=False)
    at = run_page("from views import agent_run\nagent_run.render()")
    at.selectbox[0].select(user_id).run()
    click(at, "▶ 에이전트 실행")
    assert any("근거 충분" in m.value for m in at.markdown)
    assert any(f"[{agent.KIND_DEFAULT}]" in m.value for m in at.markdown)
    assert not [b for b in at.button if b.label.startswith("보류군에 넣기")]


def test_weak_user_is_routed_to_experiment_or_holdout():
    user_id = _user_with_experiment(weak=True)
    rec = agent.recommend(user_id, agent.default_method())
    at = run_page("from views import agent_run\nagent_run.render()")
    at.selectbox[0].select(user_id).run()
    click(at, "▶ 에이전트 실행")
    assert any("근거 약함" in w.value for w in at.warning)
    # 기본 추천이 확정으로 미리 골라져 있지 않다: 초안과 승인 버튼이 없다
    assert not [b for b in at.button if b.label == "✅ 승인"]
    click(at, "보류군에 넣기 (지원하지 않고 관찰)")
    entry = agent.read_log()[-1]
    assert (entry["decision"], entry["support"], entry["evidence"]) == (
        agent.DECISION_HOLDOUT, rec["default"][0], agent.EVIDENCE_WEAK)
    assert entry["summary"].startswith("보류군 배정: ")


def test_weak_default_approved_is_recorded_as_weak():
    user_id = _user_with_experiment(weak=True)
    at = run_page("from views import agent_run\nagent_run.render()")
    at.selectbox[0].select(user_id).run()
    click(at, "▶ 에이전트 실행")
    click(at, "실험으로 알고 기본 추천 초안 작성")
    for box in at.checkbox:
        box.check().run()
    click(at, "✅ 승인")
    entry = agent.read_log()[-1]
    assert entry["evidence"] == agent.EVIDENCE_WEAK and "[근거 약함" in entry["summary"]


def test_three_decisions_have_distinct_wording():
    base = {"support": "free_ticket", "support_label": "무료 뽑기티켓"}
    texts = [
        agent.describe({**base, "decision": "승인", "kind": agent.KIND_DEFAULT}),
        agent.describe({**base, "decision": "승인", "kind": agent.KIND_EXPERIMENT}),
        agent.describe({**base, "decision": "제외", "kind": agent.KIND_EXPERIMENT}),
    ]
    assert len(set(texts)) == 3
    assert "실험 아님" in texts[0] and "실험" in texts[1] and "실험하지 않음" in texts[2]


def test_history_page_shows_summary():
    agent.write_log(DEMO_USER, "제외", "free_ticket", kind=agent.KIND_EXPERIMENT)
    at = run_page("from views import history\nhistory.render()")
    assert not at.exception
    assert "처리 내용" in at.dataframe[0].value.columns


def test_crisis_user_stops_before_recommendation():
    inquiries = __import__("pandas").read_csv(ROOT / "data" / "sample_inquiries.csv")
    user_id = inquiries[inquiries.template_id.str.startswith("crisis")].user_id.iloc[0]
    at = run_page("from views import agent_run\nagent_run.render()")
    at.selectbox[0].select(user_id).run()
    click(at, "▶ 에이전트 실행")
    headings = [s.value for s in at.subheader]
    assert "③ 지원 추천" not in headings and "④ 메시지 초안" not in headings
    assert any("위기 신호" in e.value for e in at.error)


def test_arena_changes_apply_only_after_approval():
    rules = policy.load()
    debate = arena.run(1, rules, [])
    assert debate["source"] == "example"
    assert policy.load() == rules  # 토론만으로는 아무것도 바뀌지 않는다
    adopted = [p for p in debate["proposals"] if debate["results"][p["id"]]["adopted"]]
    assert adopted
    new = policy.apply_changes(rules, [p["change"] for p in adopted])
    assert new["version"] == rules["version"] + 1
    result = agent.compare_rules(rules, new, sample=100)
    table = result["table"]
    assert ((table.support_before != table.support_after) | (table.grade_before != table.grade_after)).any()


def test_retrospective_screen_flow():
    at = run_page("from views import retrospective\nretrospective.render()")
    click(at, "🏟️ AI 토론 시작")
    assert policy.load()["version"] == 1
    for box in [b for b in at.checkbox if b.label == "이 수정안을 승인"]:
        box.check().run()
    next(b for b in at.button if b.label.endswith("바로 대응에 반영")).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert policy.load()["version"] == 2 and len(memory.retros()) == 1
    click(at, "⏩ 다음 14일이 지난 것으로 치고 결과 만들기 (가상)")
    assert memory.latest_cycle() == 2


def test_evidence_level():
    inquiries = {"U00001"}
    assert evidence.level_of("U00002", [], inquiries) == "낮음"
    assert evidence.level_of("U00001", [], inquiries) == "보통"
    assert evidence.level_of("U00001", [{"user_id": "U00001", "decision": "승인"}], inquiries) == "높음"


def test_demo_risk_rules():
    import pandas as pd

    def weeks(user, login, gacha, earned, spent, friend, unresolved):
        return pd.DataFrame({"user_id": user, "week": range(1, 9), "login_days": login, "gacha_count": gacha,
                             "happy_earned": earned, "happy_spent": spent, "friend_visits": friend,
                             "unresolved_inquiries": unresolved})

    flagged = weeks("A", [6] * 6 + [3, 3], [2] * 6 + [0, 0], [100] * 8, [100] * 8, [3] * 8, [0] * 7 + [1])
    steady = weeks("B", [6] * 8, [2] * 8, [500] * 8, [100] * 8, [3] * 8, [0] * 8)
    result = risk_rules.evaluate(pd.concat([flagged, steady], ignore_index=True))
    # A: 접속 6 -> 3 (정확히 절반), 잔액 0·뽑기 0회, 문의 있고 접속 감소
    assert result.loc["A", ["r1", "r2", "r3"]].tolist() == [True, True, True]
    assert result.loc["B", ["r1", "r2", "r3"]].tolist() == [False, False, False]
    assert result.loc["B", "happy_balance"] == 3200


def test_user_screen_hides_risk():
    agent.write_log("U00001", "승인", "friend_rec", "새 친구를 만나 보세요", "친구 추천에 담아 두었어요.")
    at = run_page(
        "import streamlit as st\nst.session_state['user_id']='U00001'\n"
        "from views import user_screen\nuser_screen.render()"
    )
    shown = " ".join(str(m.value) for m in at.markdown)
    assert "새 친구를 만나 보세요" in shown
    for word in ["위험", "등급", "이탈", "심각", "경고"]:
        assert word not in shown
    assert len(at.metric) == 0


def _open_run(user_id):
    at = run_page("from views import agent_run\nagent_run.render()")
    at.selectbox[0].select(user_id).run()
    click(at, "▶ 에이전트 실행")
    return at


CONFIRM = "✅ 문의 답변 확인 (후속 지원 보기)"


def test_inquiry_tag_answers_inquiry_before_support():
    assert risk_rules.TAG_INQUIRY in risk_rules.flags_of("U01303")
    at = _open_run("U01303")
    headings = [s.value for s in at.subheader]
    assert "③ 문의 먼저 답변" in headings and "③ 지원 추천" not in headings
    follow = config.SUPPORT_LABELS[agent.recommend("U01303", agent.default_method())["default"][0]]
    assert any("문의 먼저 답변" in w.value and follow in w.value and "답변 대기일" in w.value for w in at.warning)
    assert at.text_area[0].value == llm.inquiry_reply_for(agent.inquiry_wait_days("U01303"))["body"]
    assert not [b for b in at.button if b.label in ("✅ 승인", "기본 추천 제외")]
    click(at, CONFIRM)
    entry = agent.read_log()[-1]
    assert (entry["decision"], entry["support"], entry["kind"]) == (agent.DECISION_INQUIRY, None, agent.KIND_INQUIRY)
    assert entry["summary"].startswith("문의 먼저 답변: ")
    assert "③ 후속 지원 추천" in [s.value for s in at.subheader]
    click(at, "✅ 승인")
    assert [e["decision"] for e in agent.read_log()] == [agent.DECISION_INQUIRY, "승인"]
    assert agent.read_log()[-1]["support"] == agent.recommend("U01303", agent.default_method())["default"][0]


def test_inquiry_reply_passes_checks_and_unsafe_edit_is_blocked():
    for reply in (llm.INQUIRY_REPLY, llm.INQUIRY_REPLY_LATE):
        assert rule_check(f"{reply['title']}\n{reply['body']}") == []
        for word in ["보상", "오늘", "내일", "시간 안", "일 안"]:
            assert word not in reply["body"]
    at = _open_run("U01303")
    at.text_area[0].input("부모님 폰으로 결제해 보세요").run()
    assert next(b for b in at.button if b.label == CONFIRM).disabled


def _gacha_tag_user():
    """뽑기 멈춤 태그만 있고 확정 추천(근거 충분)이 있는 이용자. 가상 데이터를 다시 만들면 달라지므로 찾아서 쓴다."""
    table = risk_rules.table()
    method = agent.default_method()
    for user_id in table[table.r1 & table.r2 & ~table.r3].index:
        rec = agent.recommend(user_id, method)
        if rec["default"] and not rec["weak"]:
            return user_id
    raise AssertionError("시험에 쓸 이용자가 없음")


def test_gacha_tag_shows_basis_and_keeps_effect():
    user_id = _gacha_tag_user()
    assert risk_rules.flags_of(user_id) == {"r1", "r2"}
    at = _open_run(user_id)
    shown = " ".join(m.value for m in at.markdown)
    effect = agent.recommend(user_id, agent.default_method())["default"][1]
    assert "함께 본 근거" in shown and f"{effect * 100:.1f}%p" in shown
    assert at.text_area[0].value.endswith(llm.NO_SPEND_LINE)


def test_untagged_user_behaves_as_before():
    at = _open_run(DEMO_USER)
    assert "③ 지원 추천" in [s.value for s in at.subheader]
    assert "함께 본 근거" not in " ".join(m.value for m in at.markdown)
    assert llm.NO_SPEND_LINE not in at.text_area[0].value


@pytest.mark.parametrize("support", config.SUPPORTS)
def test_gacha_drafts_pass_rule_check(support):
    for variant in range(3):
        draft = llm.draft_message(support, "뽑기 불만", [], variant=variant, gacha_stopped=True)
        assert rule_check(f"{draft['title']}\n{draft['body']}") == []


def test_tag_without_detection_is_not_shown_as_detected():
    t = risk_rules.table()
    user_id = t[~t.r1 & (t.r2 | t.r3)].index[0]
    assert risk_rules.detection_labels([user_id]) == ["-"]
    assert risk_rules.tag_labels([user_id]) != ["-"]


def test_reapproval_needs_explicit_redo():
    agent.write_log(DEMO_USER, "승인", "friend_rec", "t", "b")
    at = _open_run(DEMO_USER)
    assert any("이미 처리한 이용자" in w.value for w in at.warning)
    assert next(b for b in at.button if b.label == "✅ 승인").disabled
    assert next(b for b in at.button if b.label == "반려").disabled
    next(c for c in at.checkbox if "다시 결정합니다" in c.label).check().run()
    for box in [c for c in at.checkbox if "그대로 승인" in c.label]:
        box.check().run()
    click(at, "✅ 승인")
    assert [e["decision"] for e in agent.read_log()] == ["승인", "승인"]


def test_held_weak_user_cannot_be_held_again_without_redo():
    user_id = _user_with_experiment(weak=True)
    agent.write_log(user_id, agent.DECISION_HOLDOUT)
    at = _open_run(user_id)
    assert next(b for b in at.button if b.label.startswith("보류군에 넣기")).disabled


def test_inquiry_draft_follows_wait_days_and_is_not_a_reward():
    table = risk_rules.table()
    tagged = table[table.r3].index
    waits = {u: agent.inquiry_wait_days(u) for u in tagged}
    late = next(u for u, w in waits.items() if w >= rewards.LATE_REPLY_DAYS)
    early = next(u for u, w in waits.items() if w < rewards.LATE_REPLY_DAYS)
    for user_id, reply in ((late, llm.INQUIRY_REPLY_LATE), (early, llm.INQUIRY_REPLY)):
        at = _open_run(user_id)
        assert at.text_area[0].value == reply["body"]
        warning = " ".join(w.value for w in at.warning)
        assert f"답변 대기일 **{waits[user_id]:.0f}일**" in warning and "보상이 아니라 **대응**" in warning
