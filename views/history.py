import json

import pandas as pd
import streamlit as st

from churn_agent.agent import describe, read_log
from views.common import header


def render():
    header("처리 기록", "담당자의 승인·수정·반려와 사유")
    log = read_log()
    if not log:
        st.info("아직 기록이 없습니다. '에이전트 실행'에서 결정을 내리면 여기에 쌓입니다.")
        return
    counts = pd.Series([e["decision"] for e in log]).value_counts()
    with st.container(key="kpi_history"):
        for row in (("승인", "수정 후 승인", "반려", "제외"), ("보류군", "문의 답변 확인", "위기 확인", "담당자 확인")):
            for col, name in zip(st.columns(4), row):
                col.metric(name, int(counts.get(name, 0)))
    df = pd.DataFrame([{**e, "summary": describe(e)} for e in log]).reindex(
        columns=["time", "user_id", "summary", "decision", "kind", "support_label", "evidence", "reason", "note",
                 "title", "body"]
    ).fillna("").iloc[::-1]
    df.columns = ["시각", "이용자", "처리 내용", "결정", "추천 종류", "지원", "근거 수준", "반려 사유", "메모", "제목", "본문"]
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"처리 내용": st.column_config.TextColumn(width="large")})
    st.download_button(
        "기록 내려받기 (JSON)", json.dumps(log, ensure_ascii=False, indent=2).encode("utf-8"), "decisions.json"
    )
    st.caption("배포 환경에서는 앱이 재시작되면 기록이 지워집니다.")
