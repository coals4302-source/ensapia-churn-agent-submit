"""대상 조건 안에서 비교한 보완 추정(ml/train_groups.py) 산출물 점검. 가상 데이터, 실제 효과 아님.

산출물이 없으면(학습 전) 건너뛴다. 방법을 쉬운 것으로 바꾸지 않았는지(Causal Forest·DR-Learner 둘 다 있음),
구간이 0을 포함하는 보상도 지워지지 않았는지, 가상 데이터 문구가 남아 있는지 본다.
"""
import json

import numpy as np
import pandas as pd
import pytest

from churn_agent import config, memory, rewards

ART = config.ARTIFACT_DIR
needs = pytest.mark.skipif(not (ART / "group_effects.csv").exists(), reason="ml.train_groups 산출물 없음")


@needs
def test_every_reward_has_group_rows_and_zero_intervals_are_kept():
    g = pd.read_csv(ART / "group_effects.csv")
    assert set(g.support) == set(config.SUPPORTS)
    assert (g.group == "전체").sum() == len(config.SUPPORTS)
    assert {"cf_ate", "cf_low", "cf_high", "dr_ate", "dr_low", "dr_high"} <= set(g.columns)
    ok = g[g.cf_low.notna()]
    assert ((ok.cf_low <= ok.cf_ate) & (ok.cf_ate <= ok.cf_high)).all()
    # 0을 포함하는 구간도 지우지 않고 남겨 둔다 (전체 대상 행 수가 대상 이용자 수와 같다)
    m = json.loads((ART / "within_metrics.json").read_text(encoding="utf-8"))
    for s in config.SUPPORTS:
        assert int(g[(g.support == s) & (g.group == "전체")].n_eligible.iloc[0]) == m["per_reward"][s]["n_eligible"]


@needs
def test_groups_are_shap_reasons_not_login_variables():
    g = pd.read_csv(ART / "group_effects.csv")
    names = {x.replace("이유: ", "") for x in g.group if x != "전체"}
    assert names <= set(memory.segments().unique())
    assert not any("login" in n or "idle" in n for n in names)


@needs
def test_within_metrics_report_weak_share_and_width_both_ways():
    m = json.loads((ART / "within_metrics.json").read_text(encoding="utf-8"))
    assert "가상 데이터" in m["note"] and "실제 효과가 아니다" in m["note"]
    for s in config.SUPPORTS:
        r = m["per_reward"][s]
        assert set(r["weak_share"]) == {"main", "within"} and set(r["width"]) == {"main", "within"}
        assert set(r["within"]) == {"causal_forest", "dr_learner"}
        assert r["n_treated"] > 0 and r["n_control"] > 0
    assert 0 <= m["weak_share_weighted"]["within"] <= 1


@needs
def test_bundles_cover_all_rewards_once():
    from ml.train_groups import BUNDLES
    flat = [s for v in BUNDLES.values() for s in v]
    assert sorted(flat) == sorted(config.SUPPORTS)


def test_main_eligibility_masks_are_nonempty_for_new_rewards():
    f = pd.read_csv(ART / "features.csv").set_index("user_id")
    for s in config.SUPPORTS:
        n = int(f.apply(lambda r: rewards.eligible(s, r), axis=1).sum())
        assert n >= 100, (s, n)
