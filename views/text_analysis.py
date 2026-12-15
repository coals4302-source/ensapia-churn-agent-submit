"""문의·리뷰 분석: 가상 문의, 직접 입력, 팀이 모은 리뷰 CSV."""
import altair as alt
import pandas as pd
import streamlit as st

from churn_agent import llm
from churn_agent.crisis import find_crisis
from churn_agent.review_rules import CATEGORIES, CORE
from churn_agent.data import load_inquiries, load_json
from views.common import go, header
from views.widgets import analysis_result

MAX_BATCH = 100
TEMPLATE = "review_id,source,collected_date,rating,text,label_reason,label_severity\n"


def crisis_inbox(inquiries):
    flagged = inquiries[inquiries.text.map(lambda t: bool(find_crisis(t)))]
    if flagged.empty:
        return
    st.error(f"**위기 신호 {len(flagged)}건** — AI 판단 없이 담당자 확인이 필요합니다", icon=":material/emergency_home:")
    for q in flagged.itertuples():
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        c1.write(f"**{q.user_id}** · {q.date} · “{q.text}” _(시연용 가상 글)_")
        if c2.button("확인하기", key=f"crisis_{q.inquiry_id}"):
            go("agent", q.user_id)


def sample_tab(inquiries):
    st.caption("아래 글은 시연을 위해 **만든 가상 문의**입니다. 실제 이용자의 글이 아닙니다.")
    options = inquiries.drop_duplicates("template_id").sort_values("template_id")
    idx = st.selectbox("문의 선택", options.index, format_func=lambda i: options.text[i][:60] + "…")
    q = options.loc[idx]
    with st.container(border=True):
        st.write(f"“{q.text}”")
    analysis_result(llm.analyze_text(q.text, q.template_id))


def input_tab():
    text = st.text_area("분석할 글 (작성자 이름 등 개인정보는 빼고 붙여 넣으세요)", height=120)
    if not llm.is_live():
        st.caption("API 키가 없으면 직접 입력한 글은 위기 신호 감지만 합니다.")
    if st.button("분석", disabled=not text.strip()):
        analysis_result(llm.analyze_text(text))


# 계획서(docs/PLAN.md 1장)에 적은 Google Play 불만 요약. 리뷰 원문은 저장소에 두지 않는다.
PLAN_COMPLAINTS = [
    "현질 유도가 심해졌고, 재화를 쓰는 이벤트에 비해 재화(해피)를 얻을 방법이 부족하다",
    "해피 수급은 나아졌지만 여전히 부족하고, 뽑기에서 원하지 않는 아이템이 많이 나온다",
    "한 달 차에는 만족했지만 1년이 가까워지며 과금 유도와 운영에 실망했다",
    "문의에 대한 답변이 성의 없거나 늦다",
    "선물·판매 조건이 까다롭다",
    "이용자가 부족하니 이용자를 모으고 재화를 얻을 수 있는 이벤트가 필요하다",
]


def mention_share(cells):
    n = sum(c["n"] for c in cells)
    counts = [sum(c["mentions"][name] for c in cells) for name in CATEGORIES]
    return pd.DataFrame(
        {
            "항목": CATEGORIES,
            "구분": ["이탈 사유" if name in CORE else "추가 확인" for name in CATEGORIES],
            "건수": counts,
            "비율": [x / max(n, 1) for x in counts],
        }
    )


def real_tab():
    data = load_json("review_aggregates.json")
    if not data:
        st.info("집계 파일이 없습니다. `python -m ml.build_review_aggregates` 를 실행하면 표시됩니다.")
        return
    names = [s["source"] for s in data["sources"]]
    chosen = st.multiselect("출처", names, default=names)
    sources = [s for s in data["sources"] if s["source"] in chosen]
    if not sources:
        st.info("출처를 하나 이상 골라 주세요.")
        return
    total = sum(s["n"] for s in sources)
    st.markdown(
        f"**수집 리뷰 기록 {total:,}건의 집계** · {min(s['first_date'] for s in sources)} ~ "
        f"{max(s['last_date'] for s in sources)} · 평균 별점 {sum(s['rating_sum'] for s in sources) / total:.1f}"
    )
    st.dataframe(
        [{"출처": s["source"], "수집": s["how"], "수집 기록": s["n"], "별점 1~3점": s["low_n"],
          "평균 별점": round(s["rating_sum"] / s["n"], 2),
          "기간": f"{s['first_date']} ~ {s['last_date']}"} for s in sources],
        hide_index=True, width="stretch",
    )
    st.caption("같은 문구도 별도 게시 기록일 수 있어 문구만으로 제외하지 않았습니다. 리뷰·작성자 ID가 없어 "
               "고유 작성 건수는 확인할 수 없습니다. 분류는 **키워드 규칙**(AI·사람 검수 라벨 아님)이며 "
               "한 기록이 여러 항목에 들어가거나 돌려 말한 불만을 놓칠 수 있습니다. 원문은 앱에 두지 않습니다.")

    low_only = st.checkbox("별점 1~3점 리뷰만 보기")
    cells = [c for c in data["cells"] if c["source"] in chosen and (c["low"] or not low_only)]
    n = sum(c["n"] for c in cells)
    st.subheader(f"어떤 불만이 많은가 (수집 기록 {n:,}건 중)")
    base = alt.Chart(mention_share(cells)).encode(
        y=alt.Y("항목:N", sort="-x", title=None, axis=alt.Axis(labelLimit=160)),
        x=alt.X("비율:Q", axis=alt.Axis(format="%"), title="언급한 리뷰 비율"),
    )
    bars = base.mark_bar().encode(color=alt.Color("구분:N", legend=alt.Legend(orient="bottom", title=None)),
                                  tooltip=["항목", "건수", alt.Tooltip("비율:Q", format=".1%")])
    st.altair_chart(bars + base.mark_text(align="left", dx=4).encode(text="건수:Q"), width="stretch")

    st.subheader("분기별 추이")
    quarters = sorted({c["quarter"] for c in cells if c["quarter"] != "날짜 없음"})
    rows, sizes = [], {}
    for quarter in quarters:
        group = [c for c in cells if c["quarter"] == quarter]
        sizes[quarter] = sum(c["n"] for c in group)
        for name in CATEGORIES:
            rows.append({"분기": quarter, "항목": name, "리뷰 수": sizes[quarter],
                         "비율": sum(c["mentions"][name] for c in group) / sizes[quarter]})
    picked = st.multiselect("추이를 볼 항목", CATEGORIES, default=["과금 부담", "재화 부족", "콘텐츠 부족", "버그·렉"])
    trend = pd.DataFrame(rows)
    st.altair_chart(
        alt.Chart(trend[trend["항목"].isin(picked)]).mark_line(point=True).encode(
            x=alt.X("분기:O", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("비율:Q", axis=alt.Axis(format="%"), title="그 분기 리뷰 중 비율"),
            color=alt.Color("항목:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["분기", "항목", alt.Tooltip("비율:Q", format=".1%"), "리뷰 수"],
        ).properties(height=300),
        width="stretch",
    )
    st.caption("분기별 리뷰 수: " + " · ".join(f"{q} {k}건" for q, k in sizes.items())
               + " (건수가 적은 분기는 비율이 크게 흔들립니다)")

    st.subheader("별점 1~2점 비율 추이")
    all_cells = [c for c in data["cells"] if c["source"] in chosen and c["quarter"] != "날짜 없음"]
    low12 = pd.DataFrame(
        [{"분기": q, "별점 1~2점 비율": sum(c["low12_n"] for c in g) / sum(c["n"] for c in g), "리뷰 수": sum(c["n"] for c in g)}
         for q in sorted({c["quarter"] for c in all_cells})
         for g in [[c for c in all_cells if c["quarter"] == q]]]
    )
    if not low12.empty:
        st.altair_chart(
            alt.Chart(low12).mark_line(point=True).encode(
                x=alt.X("분기:O", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("별점 1~2점 비율:Q", axis=alt.Axis(format="%"), title="그 분기 리뷰 중 별점 1~2점 비율"),
                tooltip=["분기", alt.Tooltip("별점 1~2점 비율:Q", format=".1%"), "리뷰 수"],
            ).properties(height=240),
            width="stretch",
        )
        st.caption("선택한 출처 전체 기준입니다 (위 '별점 1~3점만 보기'와 무관). 출처를 Google Play 하나만 고르면 "
                   "Google Play만의 추이입니다.")

    with st.expander("계획서에 정리한 Google Play 불만 (2026-12-11 앱 페이지에 노출된 일부 의견)"):
        for line in PLAN_COMPLAINTS:
            st.markdown(f"- {line}")


def review_tab():
    st.markdown(
        "`text` 열이 있는 리뷰 CSV를 올리면 분류합니다. 작성자 이름은 넣지 마세요. "
        "올린 파일은 저장하지 않습니다."
    )
    st.download_button("CSV 양식 받기", TEMPLATE.encode("utf-8-sig"), "reviews_template.csv")
    uploaded = st.file_uploader("리뷰 CSV", type="csv")
    if not uploaded:
        return
    try:
        df = pd.read_csv(uploaded, encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        st.error("CSV를 읽지 못했습니다. UTF-8로 저장했는지 확인해 주세요.")
        return
    if "text" not in df.columns:
        st.error("`text` 열이 필요합니다.")
        return
    df = df.dropna(subset=["text"]).head(MAX_BATCH)
    st.write(f"{len(df)}건")
    if not llm.is_live():
        st.info("API 키가 없어 이유 분류는 할 수 없습니다. 위기 신호만 점검합니다.")
    if not st.button("리뷰 분석 실행", type="primary", disabled=df.empty):
        return
    rows, bar = [], st.progress(0.0)
    for n, text in enumerate(df.text.astype(str), 1):
        a = llm.analyze_text(text)
        rows.append(
            {
                "글": text,
                "위기 신호": "있음 (담당자 확인)" if a["source"] == "crisis" else "",
                "사유": a.get("reason", ""),
                "심각도": a.get("severity", ""),
                "정서": a.get("emotion", ""),
                "비고": a.get("note") or "",
            }
        )
        bar.progress(n / len(df))
    result = pd.DataFrame(rows)
    st.dataframe(result, hide_index=True, width="stretch")
    if (result["사유"] != "").any():
        st.bar_chart(result[result["사유"] != ""]["사유"].value_counts())
    st.download_button("결과 받기", result.to_csv(index=False).encode("utf-8-sig"), "review_analysis.csv")


def render():
    header("문의·리뷰 분석", "이탈 사유 · 심각도 · 정서 신호")
    if llm.is_live():
        st.success("AI API 연결됨")
    else:
        st.info("API 키가 없어 가상 문의에는 **미리 저장한 예시 분석**을 보여줍니다.")
    inquiries = load_inquiries()
    crisis_inbox(inquiries)
    t0, t1, t2, t3 = st.tabs(["실제 리뷰 집계", "가상 문의", "직접 입력", "리뷰 CSV 올리기"])
    with t0:
        real_tab()
    with t1:
        sample_tab(inquiries)
    with t2:
        input_tab()
    with t3:
        review_tab()
