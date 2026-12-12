import streamlit as st

from churn_agent import evidence, policy, risk_rules
from churn_agent.agent import read_log
from churn_agent.config import GRADE_ORDER, SPEND_TIERS, TENURE_GROUPS
from churn_agent.data import load_users, reason_summaries
from views.common import go, header
from views.style import TABLE_GRADE, grade_ramp


def rules_overview():
    with st.expander("1차 탐지 기준과 원인 태그 (가설, 검증 전)"):
        st.markdown(risk_rules.HYPOTHESIS_NOTE)
        for rule_id, rule in risk_rules.RULES.items():
            kind = "1차 탐지 기준" if rule_id == risk_rules.DETECTION else "원인 태그"
            st.markdown(f"{kind}: **{rule['short']}** — {rule['name']}  \n{rule['why']}")
        summary = risk_rules.summary()
        percent = {c: st.column_config.NumberColumn(c, format="percent")
                   for c in ["비율", "해당자 이탈률", "지원 없음 집단 이탈률"]}
        st.dataframe(summary, hide_index=True, width="stretch", column_config=percent)
        st.caption("이탈률은 가상 데이터의 값입니다. 해피 잔액은 로그에 없어 주간 (획득 − 사용)을 누적해 "
                   "만들었습니다 (1주차 시작 잔액 0, 음수는 0).")


def render():
    header("위험 이용자 목록", "위험도 = 아무 지원도 하지 않을 때 앞으로 14일간 접속하지 않을 확률")
    users = load_users()

    counts = users.grade.value_counts()
    with st.container(key="kpi_grades"):
        for col, grade in zip(st.columns(4), reversed(GRADE_ORDER)):
            col.metric(f"{grade}", f"{counts.get(grade, 0):,}명")
    st.html(grade_ramp(counts, list(reversed(GRADE_ORDER))))
    rules = policy.load()
    w, c, s = (rules["grades"][g] for g in ["주의", "경고", "심각"])
    st.caption(f"등급 기준(위험도, 운영 규칙 v{rules['version']}): 관심 0~{w:.0%} · 주의 {w:.0%}~{c:.0%} · "
               f"경고 {c:.0%}~{s:.0%} · 심각 {s:.0%} 이상 · 근거 확신도는 등급과 별개입니다")

    rules_overview()

    with st.container(key="risk_filters"):
        f1, f2, f3, f4 = st.columns([1, 2, 2, 1])
        grades = f1.multiselect("등급", list(reversed(GRADE_ORDER)), default=["심각", "경고"])
        tenures = f2.multiselect("이용 시기", TENURE_GROUPS, default=TENURE_GROUPS)
        tiers = f3.multiselect("과금 구간", SPEND_TIERS, default=SPEND_TIERS)
        limit = f4.number_input("표시 인원", 10, 500, 50, step=10)
        only_detected = st.checkbox("1차 탐지 기준(접속 반토막, 가설)에 해당하는 이용자만")
        picked_tags = st.multiselect(
            "원인 태그 (가설) — 고른 태그가 하나라도 있는 이용자만",
            list(risk_rules.TAGS), format_func=lambda k: risk_rules.RULES[k]["short"],
        )

    view = users[
        users.grade.isin(grades) & users.tenure_group.isin(tenures) & users.spend_tier.isin(tiers)
    ].sort_values("risk", ascending=False)
    if only_detected:
        hit = risk_rules.table()[risk_rules.DETECTION]
        view = view[view.user_id.isin(hit[hit].index)]
    if picked_tags:
        hit = risk_rules.table()[picked_tags].any(axis=1)
        view = view[view.user_id.isin(hit[hit].index)]
    st.write(f"조건에 맞는 이용자 **{len(view):,}명** (위험도 높은 순)")
    if view.empty:
        st.info("조건에 맞는 이용자가 없습니다.")
        return

    shown = view.head(int(limit))
    reasons = reason_summaries()
    table = shown[["user_id", "grade", "risk", "tenure_group", "spend_tier"]].copy()
    table["risk"] = (table.risk * 100).round(1)
    table["reasons"] = table.user_id.map(reasons)
    table.insert(3, "evidence", [evidence.label(x) for x in evidence.levels_for(table.user_id, read_log())])
    table.insert(4, "detection", risk_rules.detection_labels(table.user_id))
    table.insert(5, "tags", risk_rules.tag_labels(table.user_id))

    def grade_cell(grade):
        # 표에서는 같은 등급이 여러 줄 이어지므로 카드보다 옅은 단계 색을 쓴다 (글자는 그대로 병기)
        color, bg = TABLE_GRADE[grade]
        return f"color: {color}; background-color: {bg}; font-weight: 700"

    st.caption("표는 좌우로 스크롤할 수 있습니다. 선택한 이용자의 원인 태그와 주요 이유는 표 아래에서도 확인할 수 있습니다.")
    event = st.dataframe(
        table.style.map(grade_cell, subset=["grade"]),
        hide_index=True,
        width="stretch",
        height=460,
        row_height=40,
        on_select="rerun",
        selection_mode="single-row",
        key="risk_table",
        column_config={
            "user_id": st.column_config.TextColumn("이용자", width=70),
            "grade": st.column_config.TextColumn("등급", width=50),
            "risk": st.column_config.ProgressColumn("위험도", format="%.1f%%", min_value=0, max_value=100, width=120),
            "evidence": st.column_config.TextColumn(
                "근거 확신도", help="●○○ 모델 신호만 · ●●○ 문의 글도 있음 · ●●● 담당자 확인", width=95),
            "detection": st.column_config.TextColumn("1차 탐지 (가설)", width=120),
            "tags": st.column_config.TextColumn(
                "원인 태그 (가설)", width=230, help="한 이용자에게 해당하는 원인 태그를 함께 표시합니다."
            ),
            "tenure_group": st.column_config.TextColumn("이용 시기", width=75),
            "spend_tier": st.column_config.TextColumn("과금 구간", width=75),
            "reasons": st.column_config.TextColumn(
                "주요 이유 (SHAP 상위)", width=520, help="모델의 위험도에 기여한 상위 요인입니다."
            ),
        },
    )
    rows = event.selection.rows
    selected = table.user_id.iloc[rows[0]] if rows else table.user_id.iloc[0]
    c1, c2 = st.columns([1, 3])
    pick = c1.selectbox("살펴볼 이용자", table.user_id.tolist(),
                        index=table.user_id.tolist().index(selected))
    c2.write("")
    c2.write("")
    if c2.button(f"{pick} 상세 보기 →", type="primary"):
        go("detail", pick)

    row = table.loc[table.user_id == pick].iloc[0]
    st.markdown(f"**원인 태그 (가설)** · {row.tags}  \n**주요 이유 (SHAP 상위)** · {row.reasons}")
