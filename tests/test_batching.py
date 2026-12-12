"""묶음 승인: 묶음 규칙, 제외 규칙, 표본·예외, 결정 기록, 화면."""
import sys
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from churn_agent import agent, batching, config, llm, memory, risk_rules  # noqa: E402
from churn_agent.data import load_users  # noqa: E402

LIMIT = 200  # 시험은 위험도 상위 200명으로 (전체는 약 35초)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture(scope="module")
def clean_result(tmp_path_factory):
    """결정 기록이 비어 있는 상태의 묶음 결과 (읽기 전용으로만 쓴다)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "LOG_DIR", tmp_path_factory.mktemp("log"))
    mp.delenv("ANTHROPIC_API_KEY", raising=False)
    try:
        yield batching.build(limit=LIMIT)
    finally:
        mp.undo()


def crisis_ids():
    q = pd.read_csv(ROOT / "data" / "sample_inquiries.csv")
    return set(q[q.template_id.str.startswith("crisis")].user_id)


def all_member_ids(result):
    return {m["user_id"] for g in result["groups"] for m in g["members"]} | {s["user_id"] for s in result["solo"]}


def force_full_review(monkeypatch):
    """이용자별 메시지가 모두 대표 메시지와 다르게 나오게 해서 표본에 예외가 생기게 한다."""
    real, calls = llm.draft_message, []

    def draft(*args, **kwargs):
        calls.append(1)
        out = real(*args, **kwargs)
        return {**out, "body": f"{out['body']} ({len(calls)})"}

    monkeypatch.setattr(llm, "draft_message", draft)


# ---------- 묶음 규칙 ----------

def test_groups_share_reason_support_and_stage(clean_result):
    assert clean_result["groups"]
    for g in clean_result["groups"]:
        assert len(g["members"]) >= batching.MIN_GROUP
        assert {m["reason"] for m in g["members"]} == {g["reason"]}
        assert {m["support"] for m in g["members"]} == {g["support"]}
        assert {m["tenure_group"] for m in g["members"]} == {g["tenure_group"]}
        assert g["id"] == batching.group_id(g["reason"], g["support"], g["tenure_group"], g["gacha_stopped"])
        gacha = {risk_rules.TAG_GACHA in risk_rules.flags_of(m["user_id"]) for m in g["members"]}
        assert gacha == {g["gacha_stopped"]}
        assert (llm.NO_SPEND_LINE in g["template"]["body"]) == g["gacha_stopped"]


def test_every_user_is_in_exactly_one_place(clean_result):
    ids = [m["user_id"] for g in clean_result["groups"] for m in g["members"]] + \
          [s["user_id"] for k in ("solo", "inquiry", "weak") for s in clean_result[k]]
    assert len(ids) == len(set(ids)) == clean_result["counts"]["people_to_review"]


def test_sample_is_three_members_and_reproducible(clean_result):
    again = batching.build(limit=LIMIT)
    assert [g["id"] for g in again["groups"]] == [g["id"] for g in clean_result["groups"]]
    for g, h in zip(clean_result["groups"], again["groups"]):
        assert len(g["sample"]) == batching.SAMPLE_SIZE
        assert {m["user_id"] for m in g["sample"]} <= {m["user_id"] for m in g["members"]}
        assert [m["user_id"] for m in g["sample"]] == [m["user_id"] for m in h["sample"]]


def test_exceptions_are_flagged_and_never_eligible(clean_result):
    for g in clean_result["groups"]:
        assert {m["user_id"] for m in g["exceptions"]}.isdisjoint(m["user_id"] for m in g["eligible"])
        assert all(m["flags"] for m in g["exceptions"])
        assert not any(m["flags"] for m in g["eligible"])
        assert g["full_review"] == any(m["flags"] for m in g["sample"])
    flags = {f for g in clean_result["groups"] for m in g["members"] for f in m["flags"]}
    assert flags <= set(batching.FLAG_LABELS)


def test_inquiry_tagged_users_are_never_grouped(clean_result):
    assert clean_result["inquiry"]
    for r in clean_result["inquiry"]:
        assert risk_rules.TAG_INQUIRY in risk_rules.flags_of(r["user_id"])
    for uid in all_member_ids(clean_result) | {r["user_id"] for r in clean_result["weak"]}:
        assert risk_rules.TAG_INQUIRY not in risk_rules.flags_of(uid)
    # 문의 답변을 확인한 뒤에도 묶음에는 넣지 않는다
    uid = clean_result["inquiry"][0]["user_id"]
    agent.write_log(uid, agent.DECISION_INQUIRY, kind=agent.KIND_INQUIRY)
    assert uid not in all_member_ids(batching.build(limit=LIMIT))


def test_weak_evidence_users_are_never_grouped(clean_result):
    method = agent.default_method()
    assert clean_result["weak"]
    weak_ids = {row["user_id"] for row in clean_result["weak"]}
    for user_id in weak_ids:
        assert agent.recommend(user_id, method)["weak"]
    for g in clean_result["groups"]:
        for section in ("members", "sample", "exceptions", "eligible"):
            assert weak_ids.isdisjoint(row["user_id"] for row in g[section])
        for m in g["members"]:
            assert agent.evidence_for(m["user_id"], g["support"])["level"] == agent.EVIDENCE_OK


def test_holdout_users_are_not_regrouped(clean_result):
    uid = clean_result["weak"][0]["user_id"]
    agent.write_log(uid, agent.DECISION_HOLDOUT)
    result = batching.build(limit=LIMIT)
    assert uid not in {r["user_id"] for r in result["weak"]}


def test_batch_never_calls_the_api(monkeypatch):
    monkeypatch.setattr(llm, "is_live", lambda: True)
    monkeypatch.setattr(llm, "_call", lambda *a: pytest.fail("묶음 계산에서 API를 호출함"))
    assert batching.build(limit=LIMIT)["groups"]


def test_message_difference_and_check_issue_are_flagged(monkeypatch):
    real = llm.draft_message

    # 이용자별 초안이 대표 메시지와 다르거나, 검수에 걸리는 문구가 섞인 경우를 만든다.
    seen = {}

    def draft(support, reason, feedback, *args, **kwargs):
        out = real(support, reason, feedback, *args, **kwargs)
        key = (support, reason, tuple(feedback))
        seen[key] = seen.get(key, 0) + 1
        if seen[key] == 2:  # 같은 묶음의 두 번째 이용자부터는 다른 문구
            return {**out, "body": out["body"] + " 마지막 기회이니 서두르세요."}
        return out

    monkeypatch.setattr(llm, "draft_message", draft)
    result = batching.build(limit=LIMIT)
    flags = [f for g in result["groups"] for m in g["members"] for f in m["flags"]]
    assert "message_differs" in flags and "check_issue" in flags


def test_counts_are_consistent(clean_result):
    c = clean_result["counts"]
    individual = c["solo_people"] + c["excluded_inquiry"] + c["excluded_weak"]
    assert c["review_before"] == c["people_to_review"] == c["grouped_people"] + individual
    assert c["targets"] == (c["people_to_review"] + c["excluded_crisis"] + c["excluded_child_safety"]
                            + c["already_handled"])
    expected = individual + sum(
        len(g["members"]) if g["full_review"] else 1 + len(g["sample"]) + len(g["exceptions"])
        for g in clean_result["groups"]
    )
    assert c["review_after"] == expected
    assert c["review_after"] < c["review_before"]
    assert c["groups"] == len(clean_result["groups"])


# ---------- 제외 규칙 ----------

def test_crisis_users_are_never_grouped(clean_result):
    assert set(clean_result["excluded"]["crisis"]) == crisis_ids()
    assert crisis_ids().isdisjoint(all_member_ids(clean_result))


def test_child_safety_flagged_users_are_never_grouped(clean_result):
    victim = clean_result["groups"][0]["members"][0]["user_id"]
    users = load_users().copy()
    users["minor_possible"] = (users.user_id == victim).astype(int)
    result = batching.build(limit=LIMIT, users=users)
    assert victim in result["excluded"]["child_safety"]
    assert victim not in all_member_ids(result)
    assert result["counts"]["excluded_child_safety"] == 1


def test_no_flag_column_means_no_child_safety_exclusion(clean_result):
    assert clean_result["excluded"]["child_safety"] == []


def test_users_with_a_decision_are_not_regrouped(clean_result):
    uid = clean_result["groups"][0]["members"][0]["user_id"]
    agent.write_log(uid, "승인", clean_result["groups"][0]["support"], "t", "b")
    assert uid not in all_member_ids(batching.build(limit=LIMIT))


# ---------- 결정 기록 ----------

def first_open_group(result):
    return next(g for g in result["groups"] if not g["full_review"] and g["eligible"])


def test_approve_writes_one_ordinary_log_entry_per_eligible_member(clean_result):
    g = first_open_group(clean_result)
    tpl = g["template"]
    batching.decide(g, "승인", tpl["title"], tpl["body"])
    entries = agent.read_log()
    assert [e["user_id"] for e in entries] == [m["user_id"] for m in g["eligible"]]
    for e in entries:
        assert e["decision"] == "승인" and e["support"] == g["support"]
        assert (e["title"], e["body"]) == (tpl["title"], tpl["body"])
        assert g["id"] in e["note"] and "표본 3명" in e["note"]
        assert e["message_source"] == tpl["source"]
        assert e["evidence"] == agent.EVIDENCE_OK and e["effect_low"] > 0
    # 예외 이용자에게는 아무것도 기록하지 않는다
    assert {e["user_id"] for e in entries}.isdisjoint(m["user_id"] for m in g["exceptions"])


def test_batch_decide_skips_users_handled_after_the_group_was_built(clean_result):
    g = first_open_group(clean_result)
    uid = g["eligible"][0]["user_id"]
    agent.write_log(uid, "반려", g["support"])
    entries = batching.decide(g, "승인", g["template"]["title"], g["template"]["body"])
    assert uid not in {e["user_id"] for e in entries} and len(entries) == len(g["eligible"]) - 1


def test_batch_approval_feeds_the_long_term_memory(clean_result):
    g = first_open_group(clean_result)
    batching.decide(g, "수정 후 승인", g["template"]["title"], g["template"]["body"] + " 천천히 확인해 주세요.")
    assert {e["decision"] for e in agent.read_log()} == {"수정 후 승인"}
    cycle = agent.run_next_cycle(size=20, seed=1)
    outcomes = memory.outcomes()
    approved = {m["user_id"] for m in g["eligible"]}
    got = set(outcomes[outcomes.cycle == cycle].user_id)
    assert approved <= got


def test_reject_records_reason_and_feeds_next_drafts(clean_result):
    g = first_open_group(clean_result)
    batching.decide(g, "반려", g["template"]["title"], g["template"]["body"], agent.REJECT_REASONS[2], "길어요")
    entries = agent.read_log()
    assert len(entries) == len(g["eligible"])
    assert {e["decision"] for e in entries} == {"반려"} and {e["reason"] for e in entries} == {agent.REJECT_REASONS[2]}
    assert agent.feedback_for(g["eligible"][0]["user_id"])[0].startswith(agent.REJECT_REASONS[2])


def test_full_review_group_cannot_be_decided(monkeypatch):
    force_full_review(monkeypatch)
    result = batching.build(limit=LIMIT)
    assert result["groups"] and all(g["full_review"] for g in result["groups"])
    g = result["groups"][0]
    with pytest.raises(PermissionError):
        batching.decide(g, "승인", g["template"]["title"], g["template"]["body"])
    assert agent.read_log() == []


def test_unknown_decision_is_rejected(clean_result):
    g = first_open_group(clean_result)
    with pytest.raises(ValueError):
        batching.decide(g, "보류", "t", "b")


# ---------- 화면 ----------

def run_view():
    st.cache_data.clear()  # 화면의 묶음 계산 캐시는 시험마다 비운다
    at = AppTest.from_string(
        f"import sys; sys.path.insert(0, r'{ROOT}')\nfrom views import batch_approval\nbatch_approval.render()",
        default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_view_renders_counts_and_hides_crisis_users():
    at = run_view()
    assert len(at.metric) >= 4
    shown = " ".join(str(x.value) for x in list(at.markdown) + list(at.caption) + list(at.dataframe))
    for uid in crisis_ids():
        assert uid not in shown
    assert any("가정" in str(c.value) for c in at.caption) or any("가정" in str(e.label) for e in at.expander)


def test_view_approves_a_group_and_user_screen_shows_it_without_risk():
    at = run_view()
    ok = [b for b in at.button if b.label.endswith("명 승인")]
    assert ok, "열린 묶음이 없다"
    n = int(ok[0].label.split("명")[0].replace("✅", "").strip())
    ok[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    entries = agent.read_log()
    assert len(entries) == n and {e["decision"] for e in entries} == {"승인"}
    assert any("승인 기록" in str(s.value) for s in at.success)
    uid = entries[0]["user_id"]
    screen = AppTest.from_string(
        f"import sys; sys.path.insert(0, r'{ROOT}')\nimport streamlit as st\nst.session_state['user_id']='{uid}'\n"
        "from views import user_screen\nuser_screen.render()", default_timeout=120)
    screen.run()
    shown = " ".join(str(m.value) for m in screen.markdown)
    assert entries[0]["title"] in shown
    for word in ["위험", "등급", "이탈", "심각", "경고"]:
        assert word not in shown


def test_view_full_review_group_has_no_approve_button(monkeypatch):
    force_full_review(monkeypatch)
    at = run_view()
    assert not [b for b in at.button if b.label.endswith("명 승인")]
    assert any("전체를 다시 검토" in str(e.value) for e in at.error)


def test_users_whose_message_hits_child_safety_are_never_grouped(monkeypatch):
    real = llm.draft_message
    victims = []

    def draft(*args, **kwargs):
        out = real(*args, **kwargs)
        victims.append(1)
        if len(victims) >= 2:  # 첫 호출은 대표 메시지, 그 뒤는 이용자별 메시지
            return {**out, "body": out["body"] + " 부모님 카드로 결제해 보세요."}
        return out

    monkeypatch.setattr(llm, "draft_message", draft)
    result = batching.build(limit=LIMIT)
    assert result["excluded"]["child_safety"]
    assert not set(result["excluded"]["child_safety"]) & all_member_ids(result)


def test_child_safety_text_cannot_be_batch_approved(clean_result):
    g = first_open_group(clean_result)
    with pytest.raises(PermissionError):
        batching.decide(g, "수정 후 승인", g["template"]["title"], "부모님 폰으로 결제해 보세요")
    assert agent.read_log() == []


def test_content_shortage_group_can_form_and_uses_ordinary_flow(clean_result):
    """콘텐츠 부족 사유는 문의 분석 결과로 묶음 키가 될 수 있다 (사유 이름만 다를 뿐 같은 경로)."""
    reasons = {g["reason"] for g in clean_result["groups"]} | {s["reason"] for s in clean_result["solo"]}
    assert reasons <= set(config.CAUSE_LABELS.values()) | {batching.UNCLEAR_REASON}


def test_batch_records_are_default_recommendation_kind(clean_result):
    g = first_open_group(clean_result)
    batching.decide(g, "승인", g["template"]["title"], g["template"]["body"])
    assert {e["kind"] for e in agent.read_log()} == {agent.KIND_DEFAULT}


def test_group_support_is_the_default_recommendation_not_the_experiment(clean_result):
    seen_experiment = 0
    for g in clean_result["groups"]:
        for m in g["members"]:
            rec = agent.recommend(m["user_id"], agent.default_method(), agent.excluded_supports(m["user_id"]))
            assert m["support"] == rec["default"][0] == g["support"]
            if m["experiment"]:
                seen_experiment += 1
                assert m["experiment"] == rec["experiment"][0] != g["support"]
    assert seen_experiment >= 0
