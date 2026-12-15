"""여러 화면에서 쓰는 블록: 문의 분석 결과, What-if 비교."""
import altair as alt
import pandas as pd
import streamlit as st

from churn_agent.agent import METHOD_LABELS, default_method, effects_for, eligible_supports, what_if
from churn_agent.config import SUPPORT_LABELS, SUPPORTS
from views.common import grade_badge
from views.style import status_tag

EXAMPLE_BADGE = f"{status_tag('예시')} **미리 저장한 예시 출력** (API 키가 없어 실시간 AI 분석이 아닙니다)"


def analysis_result(analysis):
    source = analysis["source"]
    if source == "crisis":
        st.error(
            "**위기 신호 — AI 판단 없이 담당자에게 바로 전달합니다.**\n\n"
            f"걸린 표현: {', '.join(analysis['hits'])}\n\n"
            "이 글은 AI에게 보내지 않았습니다. 담당자가 직접 읽고 사내 위기 대응 절차에 따라 주세요.",
            icon=":material/emergency_home:",
        )
        return
    if source == "unavailable":
        st.info("API 키가 없어 이 글은 분석할 수 없습니다. 위기 신호 규칙에는 걸리지 않았습니다."
                + (f" ({analysis['note']})" if analysis.get("note") else ""))
        return
    if source == "example":
        st.caption(EXAMPLE_BADGE + (f" · {analysis['note']}" if analysis.get("note") else ""),
                   unsafe_allow_html=True)
    else:
        st.caption(":material/smart_toy: AI 실시간 분석")
    st.markdown(f"**이탈 사유** {analysis['reason']} · **심각도** {analysis['severity']} · "
                f"**정서 신호** {analysis['emotion']}")
    st.write(f"**요약** {analysis['summary']}")
    st.write(f"**근거 구절** “{analysis['evidence']}”")


def what_if_panel(user_id, risk, grade, key):
    """지원을 바꿔 가며 위험도·등급 변화를 비교."""
    methods = list(METHOD_LABELS)
    method = st.radio(
        "효과 추정 방법", methods, index=methods.index(default_method()), horizontal=True,
        format_func=METHOD_LABELS.get, key=f"{key}_method",
    )
    effects = effects_for(user_id, method)
    options = eligible_supports(user_id)  # 대상 조건을 만족하는 지원만 (churn_agent/rewards.py)
    best = max(options, key=effects.get)
    chosen = st.radio(
        "지원을 바꿔 보기", options, index=options.index(best), horizontal=True,
        format_func=SUPPORT_LABELS.get, key=f"{key}_support_{user_id}",
    )
    st.caption("대상 조건을 만족하는 지원만 보여 줍니다. 효과는 **가상 데이터에서 가정한 값**이며 실제 효과가 아닙니다.")
    after, after_grade = what_if(risk, effects[chosen])
    c1, c2, c3 = st.columns([2, 1, 2])
    c1.markdown(f"**지원 없음**<br>{grade_badge(grade)} 위험도 {risk:.0%}", unsafe_allow_html=True)
    c2.markdown("<div style='font-size:1.5rem;text-align:center;color:#4B5565'>→</div>", unsafe_allow_html=True)
    c3.markdown(
        f"**{SUPPORT_LABELS[chosen]}**<br>{grade_badge(after_grade)} 위험도 {after:.0%} "
        f"({(after - risk) * 100:+.1f}%p)",
        unsafe_allow_html=True,
    )

    rows = []
    for m in methods:
        for s, e in effects_for(user_id, m).items():
            if s not in options:
                continue
            rows.append({"지원": SUPPORT_LABELS[s], "방법": METHOD_LABELS[m], "이탈 확률 감소(%p)": e * 100})
    chart = (
        alt.Chart(pd.DataFrame(rows))
        .mark_bar()
        .encode(
            y=alt.Y("지원:N", sort=[SUPPORT_LABELS[s] for s in options], title=None,
                    axis=alt.Axis(labelLimit=200)),
            yOffset="방법:N",
            x=alt.X("이탈 확률 감소(%p):Q", title="추정 효과: 이탈 확률 감소 (%p, 음수는 역효과)"),
            color=alt.Color("방법:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["지원", "방법", alt.Tooltip("이탈 확률 감소(%p):Q", format="+.1f")],
        )
        .properties(height=230)
    )
    st.altair_chart(chart, width="stretch")
    st.caption("효과는 가상의 과거 캠페인(무작위 배정)에서 추정한 값입니다. 개인별 추정은 오차가 크니 참고로만 보세요.")
