"""이용자에게 보이는 화면. 위험 점수, 등급, 판단 이유는 어떤 것도 보여주지 않는다."""
import html

import streamlit as st

from churn_agent.agent import read_log
from churn_agent.config import SUPPORT_LABELS
from views.common import header

ICONS = {"exchange_ticket": "swap_horiz", "free_ticket": "confirmation_number", "outfit_rec": "checkroom",
         "friend_rec": "group", "birthday_reward": "cake", "maintenance_comp": "build_circle",
         "happy_mission": "task_alt", "returning_happy": "waving_hand", "veteran_reward": "military_tech",
         "newbie_reward": "emoji_events", "ad_free_pass": "notifications_off", "event_gacha_comp": "event"}
APPROVED = ("승인", "수정 후 승인")


def render():
    header("이용자 화면", "승인된 안내가 이용자에게 어떻게 보이는지 미리 확인")
    st.caption("▼ 이용자에게 보이는 화면의 미리보기 (시연용, 실제 발송 없음 · 행동 데이터는 가상 데이터)")
    approved = [e for e in read_log() if e["decision"] in APPROVED]
    ids = list(dict.fromkeys(e["user_id"] for e in reversed(approved)))
    current = st.session_state.get("user_id")
    if current and current not in ids:
        ids.insert(0, current)
    if not ids:
        st.info("아직 승인된 안내가 없습니다. 담당자가 '에이전트 실행'에서 승인하면 여기에 표시됩니다.")
        return
    user_id = st.selectbox("미리 볼 이용자", ids, index=ids.index(current) if current in ids else 0)

    _, phone, _ = st.columns([1, 2, 1])
    with phone, st.container(border=True):
        st.markdown("### :material/mail: 포켓트윈 알림")
        mine = [e for e in reversed(approved) if e["user_id"] == user_id]
        if not mine:
            st.write("새로운 소식이 아직 없어요.")
            return
        entry = mine[0]
        icon = ICONS.get(entry["support"], "redeem")
        st.markdown(f"## :material/{icon}:")
        st.markdown(
            f"<div style='background:#fff1f4;border-radius:16px;padding:20px;color:#333'>"
                        f"<h4 style='margin:4px 0'>{html.escape(entry['title'])}</h4>"
            f"<p>{html.escape(entry['body'])}</p>"
            f"<div style='font-weight:600'>혜택: {SUPPORT_LABELS.get(entry['support'], '')}</div>"
            f"<div style='margin-top:8px;font-size:0.85rem;color:#666'>"
            f"무료 선물이에요. 돈을 내지 않아도 받을 수 있어요.</div></div>",
            unsafe_allow_html=True,
        )
        if st.button("선물함 확인하기", type="primary", width="stretch"):
            st.toast("미리보기라서 실제로 받아지지는 않아요.")
