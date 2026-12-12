import altair as alt
import streamlit as st

from churn_agent import policy
from churn_agent.data import load_users
from churn_agent.fairness import GROUPINGS, group_table
from views.common import header


def render():
    header("공정성 점검", "특정 집단을 더 많이 놓치거나 더 많이 잘못 지목하는지")
    c1, c2 = st.columns([2, 3])
    current = float(policy.load()["grades"]["경고"])
    threshold = c1.slider("위험하다고 지목하는 기준 (위험도)", 0.10, 0.80, current, 0.05,
                          help=f"기본값은 지금 운영 규칙의 '경고' 기준({current:.0%})")
    population = c2.radio(
        "비교 대상", ["지원 없음 집단", "전체"], horizontal=True,
        help="위험도는 '지원이 없을 때'의 값이므로, 실제로 지원을 받지 않은 집단과 비교하는 것이 정확합니다.",
    )
    users = load_users()
    if population == "지원 없음 집단":
        users = users[users.campaign == "none"]

    for grouping in GROUPINGS:
        st.subheader(f"{grouping}별")
        table = group_table(users, grouping, threshold)
        percent = {c: st.column_config.NumberColumn(c, format="percent")
                   for c in table.columns if c not in ("집단", "인원")}
        st.dataframe(table, hide_index=True, width="stretch", column_config=percent)

        long = table[table["집단"] != "전체"].melt(
            id_vars="집단", value_vars=["놓친 비율", "잘못 지목한 비율"], var_name="지표", value_name="비율"
        )
        bars = (
            alt.Chart(long)
            .mark_bar()
            .encode(
                x=alt.X("집단:N", sort=GROUPINGS[grouping][1], title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="지표:N",
                y=alt.Y("비율:Q", axis=alt.Axis(format="%"), title=None),
                color=alt.Color("지표:N", legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["집단", "지표", alt.Tooltip("비율:Q", format=".1%")],
            )
        )
        # 막대 위에 값을 직접 적는다
        chart = (bars + bars.mark_text(dy=-6, color="#17202F", fontSize=11).encode(text=alt.Text("비율:Q", format=".0%"))
                 ).properties(height=240)
        st.altair_chart(chart, width="stretch")

        groups = table[table["집단"] != "전체"]
        gap = groups["놓친 비율"].max() - groups["놓친 비율"].min()
        worst = groups.loc[groups["놓친 비율"].idxmax(), "집단"]
        if gap > 0.10:
            st.warning(f"놓친 비율 차이 {gap:.0%}p — **{worst}** 집단을 더 많이 놓칩니다. "
                       "이 집단은 낮은 등급도 함께 확인하는 것이 좋습니다.")
        else:
            st.success(f"놓친 비율의 집단 간 차이는 {gap:.0%}p입니다.")
