"""화면 공용 요소."""
import streamlit as st

from churn_agent.config import DATA_NOTICE
from churn_agent.data import load_users
from views.style import chip, grade_tag


# 페이지 머리의 상태 칩. 이미 화면에 쓰여 있는 사실만 요약한다. (가상)은 호박색 칩.
CHIPS = {
    "위험 이용자 목록": ["SHAP 상위 이유 표시", "근거 확신도는 등급과 별개"],
    "이용자 상세": ["1차 탐지·원인 태그는 가설", "What-if는 추정"],
    "에이전트 실행": ["담당자 결정 필수", "실제 발송 없음"],
    "묶음 승인": ["위기·아동 안전은 제외", "실제 발송 없음"],
    "문의·리뷰 분석": ["위기 신호는 AI 없이 전달"],
    "처리 기록": ["재시작하면 초기화"],
    "AI 토론": ["되돌아보기", "담당자 승인 후 반영"],
    "모델 성능": ["정확도 주장 아님"],
    "공정성 점검": ["참고용 점검"],
    "이용자 화면": ["미리보기", "실제 발송 없음"],
}


def header(title, caption=None):
    """페이지 머리: 제목, 한 줄 목적, 상태 칩. 모든 화면이 같은 모양으로 시작한다."""
    st.title(title)
    chips = chip(DATA_NOTICE, virtual=True) + "".join(chip(c) for c in CHIPS.get(title, []))
    st.html("<div class='tw-pagehead'>" + (f"<p class='tw-purpose'>{caption}</p>" if caption else "")
            + f"<div class='tw-chips'>{chips}</div></div>")


FLOW_ASSUMPTION_NOTE = ("운영 흐름(지표로 확인 → 문의 먼저 → 승인 → 14일 뒤 재접속 기록)은 "
                        "팀의 가정이며 실제 운영 방식은 확인하지 못했습니다.")


def grade_badge(grade):
    return grade_tag(grade)


def go(page_key, user_id=None):
    if user_id:
        st.session_state["user_id"] = user_id
    st.switch_page(st.session_state["_pages"][page_key])


def pick_user():
    """현재 선택한 이용자. 없으면 위험도가 가장 높은 이용자."""
    users = load_users().sort_values("risk", ascending=False)
    ids = users.user_id.tolist()
    current = st.session_state.get("user_id", ids[0])
    chosen = st.selectbox("이용자 선택", ids, index=ids.index(current) if current in ids else 0)
    st.session_state["user_id"] = chosen
    return users.set_index("user_id").loc[chosen], chosen
