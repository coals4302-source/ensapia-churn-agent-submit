"""포켓트윈 이탈 조기경보·복귀 지원 에이전트 (Streamlit)."""
import streamlit as st

from churn_agent.config import DATA_NOTICE
from views import style
from views import (
    agent_run,
    batch_approval,
    detail,
    fairness_view,
    history,
    performance,
    retrospective,
    risk_list,
    text_analysis,
    user_screen,
)

st.set_page_config(page_title="포켓트윈 이탈 조기경보", page_icon=":material/notifications_active:", layout="wide")


style.inject_css()


def page(module, key, title, icon, **kwargs):
    return key, st.Page(module.render, title=title, icon=icon, url_path=key, **kwargs)


STAFF = dict(
    [
        page(risk_list, "list", "위험 이용자 목록", ":material/list_alt:", default=True),
        page(detail, "detail", "이용자 상세", ":material/person_search:"),
        page(agent_run, "agent", "에이전트 실행", ":material/smart_toy:"),
        page(batch_approval, "batch", "묶음 승인", ":material/inventory_2:"),
        page(text_analysis, "texts", "문의·리뷰 분석", ":material/forum:"),
        page(history, "log", "처리 기록", ":material/history:"),
    ]
)
SLOW = dict([page(retrospective, "arena", "AI 토론", ":material/groups:")])
REPORTS = dict(
    [
        page(performance, "performance", "모델 성능", ":material/monitoring:"),
        page(fairness_view, "fairness", "공정성 점검", ":material/balance:"),
    ]
)
END_USER = dict([page(user_screen, "user", "이용자 화면", ":material/smartphone:")])
st.session_state["_pages"] = {**STAFF, **SLOW, **REPORTS, **END_USER}

current = st.navigation(
    {
        "바로 대응": list(STAFF.values()),
        "되돌아보기": list(SLOW.values()),
        "점검": list(REPORTS.values()),
        "이용자": list(END_USER.values()),
    }
)
st.sidebar.warning(f"**{DATA_NOTICE}**입니다. 모델 점수는 파이프라인이 동작한다는 확인이며 실제 서비스의 정확도가 아닙니다.")
current.run()
