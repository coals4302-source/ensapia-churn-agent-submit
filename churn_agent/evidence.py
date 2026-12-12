"""근거 확신도: 위험 등급과 별개로, 판단의 근거가 얼마나 있는지.

자동 점수는 확인 순서를 정할 뿐이고, 확정은 사람이 한다.
"""
from churn_agent.data import load_inquiries

LEVELS = {
    "낮음": "모델 신호만 있음",
    "보통": "모델 신호 + 이용자의 문의 글",
    "높음": "담당자가 확인함",
}
ICONS = {"낮음": "●○○", "보통": "●●○", "높음": "●●●"}
# 이 결정들은 담당자가 내용을 직접 보고 인정한 것
CONFIRMING = {"승인", "수정 후 승인", "위기 확인", "담당자 확인", "문의 답변 확인"}


def level_of(user_id, log, inquiry_users=None):
    if inquiry_users is None:
        inquiry_users = set(load_inquiries().user_id)
    if any(e["user_id"] == user_id and e["decision"] in CONFIRMING for e in log):
        return "높음"
    return "보통" if user_id in inquiry_users else "낮음"


def levels_for(user_ids, log):
    inquiry_users = set(load_inquiries().user_id)
    confirmed = {e["user_id"] for e in log if e["decision"] in CONFIRMING}
    return [
        "높음" if u in confirmed else ("보통" if u in inquiry_users else "낮음") for u in user_ids
    ]


def label(level):
    return f"{ICONS[level]} {level}"
