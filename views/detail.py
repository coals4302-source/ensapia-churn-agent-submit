import altair as alt
import pandas as pd
import streamlit as st

from churn_agent import evidence, risk_rules
from churn_agent.agent import analyze_user, read_log, write_log
from churn_agent.data import (
    format_value,
    load_artifact,
    load_feature_labels,
    load_features,
    load_shap,
    load_weekly,
)
from views.common import go, grade_badge, header, pick_user
from views.widgets import analysis_result, what_if_panel

WEEKLY_METRICS = {
    "login_days": "접속일 (일/주)",
    "gacha_count": "뽑기 횟수",
    "dup_rate": "중복 획득률",
    "happy_earned": "해피 획득량",
    "happy_spent": "해피 사용량",
    "spend_krw": "과금액 (원)",
    "friend_visits": "친구 방문",
    "flea_uses": "플리마켓 이용",
    "unresolved_inquiries": "미해결 문의",
}


def shap_chart(user_id):
    row = load_shap().loc[user_id].drop("base_value")
    features = load_features().loc[user_id]
    labels = load_feature_labels()
    top = row.reindex(row.abs().sort_values(ascending=False).index).head(8)
    df = pd.DataFrame(
        {
            "요인": [f"{labels[f]} ({format_value(f, features[f])})" for f in top.index],
            "기여": top.values,
        }
    )
    df["방향"] = df["기여"].map(lambda v: "위험 높임" if v > 0 else "위험 낮춤")
    bars = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("요인:N", sort=None, title=None, axis=alt.Axis(labelLimit=280, labelOverlap=False)),
            x=alt.X("기여:Q", title="SHAP 기여 (로그 오즈)"),
            color=alt.Color(
                "방향:N",
                scale=alt.Scale(domain=["위험 높임", "위험 낮춤"], range=["#9B1B1B", "#0F5C5A"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["요인", alt.Tooltip("기여:Q", format="+.3f")],
        )
    )
    # 막대 끝에 값을 직접 적는다 (양수는 오른쪽, 음수는 왼쪽)
    labels = [
        bars.transform_filter(cond).mark_text(align=align, dx=dx, color="#17202F", fontSize=12)
        .encode(text=alt.Text("기여:Q", format="+.2f"))
        for cond, align, dx in [("datum['기여'] >= 0", "left", 4), ("datum['기여'] < 0", "right", -4)]
    ]
    return alt.layer(bars, *labels).properties(height=alt.Step(34))


def lstm_chart(user_id):
    row = load_artifact("lstm_weekly_risk.csv").set_index("user_id").loc[user_id]
    df = pd.DataFrame({"주차": range(1, len(row) + 1), "위험도": row.to_numpy() * 100})
    return (
        alt.Chart(df)
        .mark_line(point=alt.OverlayMarkDef(color="#9B1B1B", filled=True), color="#9B1B1B")
        .encode(x=alt.X("주차:O", axis=alt.Axis(labelAngle=0)), y=alt.Y("위험도:Q", title="LSTM 위험도 (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["주차", alt.Tooltip("위험도:Q", format=".0f")])
        .properties(height=220)
    )


def rules_section(user_id):
    st.subheader("1차 탐지 기준과 원인 태그 (가설)")
    st.caption(risk_rules.HYPOTHESIS_NOTE)
    row = risk_rules.table().loc[user_id]

    def card(rule_id, mark):
        rule = risk_rules.RULES[rule_id]
        with st.container(border=True, key=f"rule_{'hit' if row[rule_id] else 'off'}_{rule_id}"):
            st.markdown(f"{mark} · **{rule['short']}** {rule['name']}")
            st.caption(f"{risk_rules.values_text(rule_id, row)}  \n{rule['why']}")

    detected = row[risk_rules.DETECTION]
    st.markdown("**1차 탐지 기준**")
    card(risk_rules.DETECTION, ":material/flag: **해당**" if detected else ":material/remove: 해당 안 됨")
    st.markdown("**원인 태그** (위험 판정 기준이 아니라 이유와 지원 안내에 씁니다)")
    if not detected and any(row[t] for t in risk_rules.TAGS):
        st.caption("원인 태그만 있고 1차 탐지 기준에는 해당하지 않습니다.")
    for tag in risk_rules.TAGS:
        card(tag, ":material/label: **태그 있음**" if row[tag] else ":material/remove: 태그 없음")


def render():
    header("이용자 상세", "한 명의 위험 이유와 지원 후 변화를 한곳에서 확인")
    user, user_id = pick_user()

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"<div class='tw-label'>등급</div>{grade_badge(user.grade)}", unsafe_allow_html=True)
    c2.metric("위험도", f"{user.risk:.0%}")
    c3.metric("이용 시기", user.tenure_group, f"가입 {user.tenure_days}일", delta_color="off", delta_arrow="off")
    c4.metric("과금 구간", user.spend_tier, f"8주 {user.spend_total_8w:,}원", delta_color="off", delta_arrow="off")

    level = evidence.level_of(user_id, read_log())
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    c1.markdown(f"**근거 확신도 {evidence.label(level)}** — {evidence.LEVELS[level]} "
                "(위험 등급과 별개입니다)")
    if level != "높음" and c2.button("담당자 확인 기록", help="내용을 직접 확인했다면 눌러 주세요."):
        write_log(user_id, "담당자 확인")
        st.rerun()

    if st.button("이 이용자에게 에이전트 실행 →", type="primary", icon=":material/smart_toy:"):
        go("agent", user_id)

    rules_section(user_id)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("왜 위험한가 (SHAP)")
        st.altair_chart(shap_chart(user_id), width="stretch")
    with right:
        st.subheader("주차별 조기 신호 (LSTM)")
        st.altair_chart(lstm_chart(user_id), width="stretch")
        st.caption("각 주차의 값은 그 주까지의 기록만 보고 계산한 위험도입니다.")

    st.subheader("문의 글")
    info = analyze_user(user_id)
    if not info["inquiries"]:
        st.write("이 이용자의 문의 글은 없습니다.")
    for q in info["inquiries"]:
        with st.container(border=True):
            st.caption(f"{q['source']} · {q['date']} (실제 이용자의 글이 아닙니다)")
            st.write(f"“{q['text']}”")
            analysis_result(q["analysis"])

    st.subheader("What-if: 지원을 바꾸면 등급이 어떻게 달라지나")
    if info["crisis"]:
        st.warning("위기 신호가 있는 이용자는 지원 비교 대상이 아닙니다. 담당자가 먼저 직접 확인해 주세요.")
    else:
        what_if_panel(user_id, user.risk, user.grade, key="detail")

    st.subheader("최근 8주 행동")
    weekly = load_weekly()
    mine = weekly[weekly.user_id == user_id]
    cols = st.columns(4)
    for i, (key, label) in enumerate(WEEKLY_METRICS.items()):
        chart = (
            alt.Chart(mine)
            .mark_line(point=True)
            .encode(
                x=alt.X("week:O", title="주차", axis=alt.Axis(labelAngle=0)),
                y=alt.Y(f"{key}:Q", title=None,
                        axis=alt.Axis(format=".0%" if key == "dup_rate" else ",d", tickMinStep=1 if key != "dup_rate" else 0.1)),
            )
            .properties(height=150, title=label)
        )
        cols[i % 4].altair_chart(chart, width="stretch")
