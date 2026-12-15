"""저장해 둔 학습 결과를 불러온다. 앱에서는 학습하지 않는다."""
import json

import pandas as pd
import streamlit as st

from churn_agent import policy
from churn_agent.config import (
    ARTIFACT_DIR,
    DATA_DIR,
    SPEND_TIERS,
    SYNTH_DIR,
    tenure_group,
)

# 특징값 -> 값을 사람이 읽는 형식으로
VALUE_FORMATS = {
    "tenure_days": "{:.0f}일",
    "login_recent": "주 {:.1f}일",
    "login_mean": "주 {:.1f}일",
    "login_drop_rate": "{:+.0%}",
    "gacha_recent": "{:.0f}회",
    "gacha_change": "주 {:+.1f}회",
    "dup_rate": "{:.0%}",
    "happy_earned_recent": "{:,.0f}해피",
    "happy_spent_recent": "{:,.0f}해피",
    "happy_balance": "{:.2f}배",
    "spend_recent": "{:,.0f}원",
    "spend_change": "주 {:+,.0f}원",
    "friend_recent": "{:.0f}회",
    "friend_change": "주 {:+.1f}회",
    "flea_recent": "{:.0f}회",
    "flea_change": "주 {:+.1f}회",
    "unresolved_inquiries": "{:.0f}건",
    "idle_days_now": "{:.0f}일",
    "idle_gap_max": "{:.0f}일",
    "notice_popups_recent": "{:.0f}회",
    "event_gacha_recent": "{:.0f}회",
    "event_gacha_drop": "{:+.0%}",
    "event_rate_drop": "{:+.2f}",
    "mission_days_recent": "{:.0f}일",
    "maint_hours_recent": "{:.0f}시간",
    "inquiry_wait_days": "{:.0f}일",
    "birthday_in_14d": "{:.0f}",
}


def format_value(feature, value):
    return VALUE_FORMATS.get(feature, "{:.2f}").format(value)


def _csv(path):
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_json(name):
    path = ARTIFACT_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_artifact(name):
    return _csv(ARTIFACT_DIR / name)


@st.cache_data
def load_weekly():
    return pd.read_csv(SYNTH_DIR / "weekly_logs.csv")


def load_users():
    """이용자 기본 정보 + 위험도 + 등급(현재 운영 규칙 기준) + 이용 시기 + 과금 구간."""
    rules = policy.load()
    users = _load_users().copy()
    users["grade"] = users.risk.map(lambda r: policy.grade_of(r, rules))
    return users


@st.cache_data
def _load_users():
    users = pd.read_csv(SYNTH_DIR / "users.csv")
    users = users.merge(pd.read_csv(ARTIFACT_DIR / "predictions.csv"), on="user_id")
    users["tenure_group"] = users.tenure_days.map(tenure_group)
    paid = users.spend_total_8w[users.spend_total_8w > 0]
    cut = paid.quantile(0.70)
    users["spend_tier"] = SPEND_TIERS[1]
    users.loc[users.spend_total_8w <= 0, "spend_tier"] = SPEND_TIERS[0]
    users.loc[users.spend_total_8w > cut, "spend_tier"] = SPEND_TIERS[2]
    return users


@st.cache_data
def load_shap():
    return load_artifact("shap_values.csv").set_index("user_id")


@st.cache_data
def load_features():
    return load_artifact("features.csv").set_index("user_id")


@st.cache_data
def load_feature_labels():
    g = load_artifact("shap_global.csv")
    return dict(zip(g.feature, g.label))


@st.cache_data
def load_inquiries():
    path = DATA_DIR / "sample_inquiries.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(
        columns=["inquiry_id", "user_id", "date", "text_ja", "text_ko", "source"]
    )


def reasons_for(user_id, top=3):
    """위험도를 높이는 방향의 SHAP 상위 요인."""
    shap_row = load_shap().loc[user_id].drop("base_value")
    features = load_features().loc[user_id]
    labels = load_feature_labels()
    up = shap_row[shap_row > 0.02].sort_values(ascending=False).head(top)
    return [
        {"feature": f, "label": labels[f], "value": format_value(f, features[f]), "shap": float(v)}
        for f, v in up.items()
    ]


@st.cache_data
def reason_summaries():
    """목록 화면용: 이용자별 주요 이유 한 줄."""
    shap_df = load_shap().drop(columns="base_value")
    features = load_features().loc[shap_df.index]
    labels = load_feature_labels()
    cols = list(shap_df.columns)
    values = shap_df.to_numpy()
    out = {}
    for i, uid in enumerate(shap_df.index):
        order = values[i].argsort()[::-1][:2]
        parts = [
            f"{labels[cols[j]]} {format_value(cols[j], features.iat[i, features.columns.get_loc(cols[j])])}"
            for j in order
            if values[i, j] > 0.02
        ]
        out[uid] = " · ".join(parts) if parts else "뚜렷한 위험 요인 없음"
    return out
