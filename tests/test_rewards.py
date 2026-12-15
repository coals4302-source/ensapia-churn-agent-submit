"""보상 확장: 카탈로그 정합성, 대상 조건, 복귀 해피 수량 정책, 추천이 대상 조건을 지키는지, 가상 데이터의 구조.

시험에 쓰는 문장은 모두 지어낸 것이다. 효과·금액은 가정값이다.
"""
import json

import numpy as np
import pandas as pd
import pytest

from churn_agent import agent, config, llm, rewards
from churn_agent.checks import rule_check

NEW = ["birthday_reward", "maintenance_comp", "happy_mission", "returning_happy",
       "veteran_reward", "newbie_reward", "ad_free_pass", "event_gacha_comp"]


def row(**kw):
    base = {"birthday_in_14d": 0, "maint_hours_recent": 0, "idle_gap_max": 0, "tenure_days": 200,
            "notice_popups_recent": 0, "event_gacha_drop": 0.0, "event_rate_drop": 0.0}
    base.update(kw)
    return pd.Series(base)


def test_catalog_covers_every_support_and_no_operator_reward():
    assert set(rewards.CATALOG) == set(config.SUPPORTS) == set(rewards.ELIGIBLE)
    assert set(config.SUPPORT_LABELS) == set(config.ARMS)
    assert len(config.SUPPORTS) == 12 and all(s in config.SUPPORTS for s in NEW)
    assert not any("operator" in s or "운영자" in config.SUPPORT_LABELS[s] for s in config.SUPPORTS)
    assert all(v["cost"] > 0 and v["complaint"] and v["target"] for v in rewards.CATALOG.values())
    assert "inquiry_reply" in rewards.RESPONSES and "notice_dismiss" in rewards.FEATURE_PROPOSALS


@pytest.mark.parametrize("gap,amount,tier", [(0, 0, None), (6, 0, None), (7, 300, "소"), (13, 300, "소"),
                                             (14, 600, "중"), (29, 600, "중"), (30, 1200, "대"), (55, 1200, "대")])
def test_returning_happy_amount_follows_idle_gap(gap, amount, tier):
    assert rewards.returning_happy_amount(gap) == amount
    assert rewards.returning_happy_tier(gap) == tier
    assert rewards.eligible("returning_happy", row(idle_gap_max=gap)) == (amount > 0)


def test_eligibility_rules():
    assert not rewards.eligible("birthday_reward", row()) and rewards.eligible("birthday_reward", row(birthday_in_14d=1))
    assert not rewards.eligible("maintenance_comp", row()) and rewards.eligible("maintenance_comp", row(maint_hours_recent=1))
    assert rewards.eligible("veteran_reward", row(tenure_days=365)) and not rewards.eligible("veteran_reward", row(tenure_days=364))
    assert rewards.eligible("newbie_reward", row(tenure_days=90)) and not rewards.eligible("newbie_reward", row(tenure_days=91))
    assert rewards.eligible("ad_free_pass", row(notice_popups_recent=rewards.POPUP_HEAVY))
    assert not rewards.eligible("ad_free_pass", row(notice_popups_recent=rewards.POPUP_HEAVY - 1))
    assert rewards.eligible("event_gacha_comp", row(event_gacha_drop=rewards.EVENT_COUNT_DROP))
    assert rewards.eligible("event_gacha_comp", row(event_rate_drop=rewards.EVENT_RATE_DROP))
    assert not rewards.eligible("event_gacha_comp", row())
    for s in ["exchange_ticket", "free_ticket", "outfit_rec", "friend_rec", "happy_mission"]:
        assert rewards.eligible(s, row())


@pytest.mark.parametrize("support", NEW)
def test_new_drafts_pass_rule_check_and_say_nothing_about_money(support):
    from churn_agent.data import DATA_DIR  # noqa: F401  (경로 확인용)
    drafts = json.loads((config.DATA_DIR / "example_outputs.json").read_text(encoding="utf-8"))["drafts"][support]
    assert [d["style"] for d in drafts] == ["기본", "부드럽게", "짧게"]
    for d in drafts:
        assert rule_check(f"{d['title']}\n{d['body']}") == []


def test_late_inquiry_reply_is_fixed_text_without_promises():
    for reply in (llm.INQUIRY_REPLY, llm.INQUIRY_REPLY_LATE):
        assert reply["source"] == "fixed" and rule_check(f"{reply['title']}\n{reply['body']}") == []
    assert llm.INQUIRY_REPLY_LATE["body"] != llm.INQUIRY_REPLY["body"] and "죄송" in llm.INQUIRY_REPLY_LATE["body"]
    assert llm.inquiry_reply_for(0) is llm.INQUIRY_REPLY
    assert llm.inquiry_reply_for(rewards.LATE_REPLY_DAYS) is llm.INQUIRY_REPLY_LATE


# ---------- 저장된 가상 데이터·학습 결과 ----------

def test_synthetic_data_has_new_columns_and_balanced_arms():
    users = pd.read_csv(config.SYNTH_DIR / "users.csv")
    weekly = pd.read_csv(config.SYNTH_DIR / "weekly_logs.csv")
    for col in ["idle_days", "idle_gap_max", "notice_popups", "event_gacha_count", "event_rate", "mission_days",
                "maintenance_hours", "inquiry_wait_days", "birthday_in_14d"]:
        assert col in weekly.columns
    share = users.campaign.value_counts(normalize=True)
    assert set(share.index) == set(config.ARMS)
    assert abs(share["none"] - config.CONTROL_SHARE) < 0.03
    assert share.drop("none").between(0.04, 0.09).all()
    assert (weekly.event_gacha_count <= weekly.gacha_count).all()
    assert (weekly.mission_days <= weekly.login_days).all()
    assert (weekly.idle_gap_max >= weekly.idle_days).all()


def test_truth_effect_is_zero_for_users_who_are_not_eligible():
    from ml.features import build_features, load
    weekly, users = load()
    feats = build_features(weekly).loc[users.user_id]
    truth = pd.read_csv(config.SYNTH_DIR / "truth.csv").set_index("user_id").loc[users.user_id]
    for s in NEW:
        ok = feats.apply(lambda r: rewards.eligible(s, r), axis=1).to_numpy()
        tau = truth[f"tau_{s}"].to_numpy()
        if (~ok).any():
            assert np.abs(tau[~ok]).max() < 1e-4, s
    assert truth.filter(like="tau_").shape[1] == len(config.SUPPORTS)


def test_effects_and_intervals_cover_every_support():
    effects = pd.read_csv(config.ARTIFACT_DIR / "effects.csv", nrows=1)
    intervals = pd.read_csv(config.ARTIFACT_DIR / "effect_intervals.csv", nrows=1)
    for s in config.SUPPORTS:
        assert f"causal_forest__{s}" in effects.columns and f"dr_learner__{s}" in effects.columns
        assert {f"{s}__effect", f"{s}__low", f"{s}__high"} <= set(intervals.columns)


def test_shap_explains_churn_prediction_not_reward_effects():
    shap = pd.read_csv(config.ARTIFACT_DIR / "shap_values.csv", nrows=1)
    assert not set(config.SUPPORTS) & set(shap.columns)  # 열 이름이 지원(보상) 이름이 아니라 이탈 예측 변수
    assert "inquiry_wait_days" in shap.columns  # 답변 대기일은 위험 입력으로 남아 있다


# ---------- 앱 추천은 대상 조건을 지킨다 ----------

def test_recommendation_never_picks_an_ineligible_reward():
    from churn_agent.data import load_features
    feats = load_features()
    method = agent.default_method()
    checked = 0
    for user_id in feats.index[:300]:
        rec = agent.recommend(user_id, method)
        allowed = set(agent.eligible_supports(user_id))
        for pick in (rec["default"], rec["experiment"]):
            if pick:
                assert pick[0] in allowed
                checked += 1
    assert checked > 100


def test_eligible_supports_matches_feature_rows():
    from churn_agent.data import load_features
    feats = load_features()
    uid = feats.index[0]
    assert agent.eligible_supports(uid) == [s for s in config.SUPPORTS if rewards.eligible(s, feats.loc[uid])]


def test_inquiry_wait_days_is_shown_as_a_response_not_a_reward():
    from churn_agent.data import load_features
    feats = load_features()
    waiting = feats[feats.inquiry_wait_days >= rewards.LATE_REPLY_DAYS].index
    assert len(waiting) > 0
    uid = waiting[0]
    assert agent.inquiry_wait_days(uid) == feats.loc[uid, "inquiry_wait_days"]
    assert "inquiry_wait_days" not in {k for k in rewards.ELIGIBLE}


def test_inquiry_flow_uses_late_reply_only_after_two_weeks():
    """문의 먼저 답변(보상 아님): 대기일이 14일 이상이면 사과 문구 초안, 아니면 기본 초안."""
    from churn_agent import risk_rules
    table = risk_rules.table()
    waits = pd.Series({u: agent.inquiry_wait_days(u) for u in table[table.r3].index})
    assert (waits >= rewards.LATE_REPLY_DAYS).any() and (waits < rewards.LATE_REPLY_DAYS).any()
    assert llm.inquiry_reply_for(waits.min()) is llm.INQUIRY_REPLY
    assert llm.inquiry_reply_for(waits.max()) is llm.INQUIRY_REPLY_LATE
