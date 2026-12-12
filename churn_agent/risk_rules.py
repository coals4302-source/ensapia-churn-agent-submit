"""1차 탐지 기준 1개와 원인 태그 2개 (데모). 모델과 별개이며 모델 점수에 영향을 주지 않는다.

- 1차 탐지 기준: 접속 반토막. 먼저 살펴볼 이용자를 가리는 기준은 이것 하나다.
- 원인 태그: 뽑기 멈춤, 문의 후 이탈 조짐. 위험 판정 기준이 아니라 이유와 지원 안내에 쓴다.
  태그만 있고 1차 탐지에 해당하지 않으면 '탐지'로 보이지 않는다.

**가설이다.** 포켓트윈에서 검증하지 않았다.

해피 잔액은 로그에 없어서 주간 (획득량 - 사용량)을 1주차부터 누적해 만든다.
1주차 시작 잔액은 0으로 두고, 누적이 음수가 되면 0으로 둔다. 그래서 8주 전부터
가지고 있던 해피는 반영되지 않는다.
"""
import pandas as pd
import streamlit as st

from churn_agent.config import N_WEEKS
from churn_agent.data import load_users, load_weekly

PULL_COST = 900  # 뽑기 1회. 이용자 리뷰에 적힌 값이며 공식 확인이 아니다.
HYPOTHESIS_NOTE = (
    "1차 탐지 기준과 원인 태그는 모두 **검증되지 않은 가설**입니다 (포켓트윈 데이터로 확인하지 않음). "
    f"해피 {PULL_COST}은 이용자 리뷰에 적힌 값이며 공식 확인이 아닙니다. 모델 위험도와는 별개입니다."
)

DETECTION = "r1"
TAGS = ("r2", "r3")
TAG_GACHA = "r2"
TAG_INQUIRY = "r3"

RULES = {
    "r1": {
        "short": "접속 반토막",
        "name": "최근 2주 접속일이 그전 4주 평균의 절반 이하",
        "why": "전체 접속자 수는 신규 유입에 가려지지만, 개인별로 보면 완전히 끊기기 전에 잡힙니다.",
    },
    "r2": {
        "short": "뽑기 멈춤",
        "name": f"해피 잔액이 뽑기 1회({PULL_COST}) 미만이고 최근 2주 뽑기 0회",
        "why": "지원 추천의 근거로 함께 보여주고, 안내 문구에는 뽑기나 해피 사용을 권하지 않습니다.",
    },
    "r3": {
        "short": "문의 후 이탈 조짐",
        "name": "미해결 문의가 있고 접속 또는 친구 방문이 감소",
        "why": "추천 지원보다 문의 확인·해결 안내를 먼저 합니다.",
    },
}


def happy_balance_by_week(weekly: pd.DataFrame) -> pd.Series:
    """weekly(user_id, week 순 정렬)와 같은 index의 주말 해피 잔액."""
    net = (weekly.happy_earned - weekly.happy_spent).to_numpy()
    users = weekly.user_id.to_numpy()
    out, balance, current = [], 0, None
    for user, change in zip(users, net):
        if user != current:
            current, balance = user, 0
        balance = max(0, balance + change)
        out.append(balance)
    return pd.Series(out, index=weekly.index)


def evaluate(weekly: pd.DataFrame) -> pd.DataFrame:
    """이용자별 규칙 해당 여부와 근거 값. index = user_id."""
    w = weekly.sort_values(["user_id", "week"]).copy()
    w["happy_balance"] = happy_balance_by_week(w)
    recent = w[w.week > N_WEEKS - 2].groupby("user_id")
    before = w[(w.week > N_WEEKS - 6) & (w.week <= N_WEEKS - 2)].groupby("user_id")
    last = w[w.week == N_WEEKS].set_index("user_id")

    out = pd.DataFrame(index=last.index)
    out["login_recent"] = recent.login_days.mean()
    out["login_before"] = before.login_days.mean()
    out["friend_recent"] = recent.friend_visits.mean()
    out["friend_before"] = before.friend_visits.mean()
    out["gacha_recent"] = recent.gacha_count.sum()
    out["happy_balance"] = last.happy_balance
    out["unresolved"] = last.unresolved_inquiries

    out["r1"] = (out.login_before > 0) & (out.login_recent <= out.login_before / 2)
    out["r2"] = (out.happy_balance < PULL_COST) & (out.gacha_recent == 0)
    out["r3"] = (out.unresolved > 0) & (
        (out.login_recent < out.login_before) | (out.friend_recent < out.friend_before)
    )
    return out


@st.cache_data
def table() -> pd.DataFrame:
    return evaluate(load_weekly())


def flags_of(user_id):
    """해당하는 항목의 id 집합."""
    row = table().loc[user_id]
    return {r for r in RULES if row[r]}


def detection_labels(user_ids):
    """목록 화면용: 1차 탐지 기준에 해당하면 그 이름, 아니면 '-'."""
    t = table()
    return [RULES[DETECTION]["short"] if t.at[u, DETECTION] else "-" for u in user_ids]


def tag_labels(user_ids):
    """목록 화면용: 원인 태그."""
    t = table()
    return [" · ".join(RULES[r]["short"] for r in TAGS if t.at[u, r]) or "-" for u in user_ids]


def values_text(rule_id, row):
    """이용자의 실제 값."""
    if rule_id == "r1":
        return f"접속일 그전 4주 평균 주 {row.login_before:.1f}일 → 최근 2주 주 {row.login_recent:.1f}일"
    if rule_id == "r2":
        return f"해피 잔액 {row.happy_balance:,.0f} · 최근 2주 뽑기 {row.gacha_recent:.0f}회"
    return (f"미해결 문의 {row.unresolved:.0f}건 · 접속 주 {row.login_before:.1f} → {row.login_recent:.1f}일 · "
            f"친구 방문 주 {row.friend_before:.1f} → {row.friend_recent:.1f}회")


def summary() -> pd.DataFrame:
    """구분별 해당 인원과 실제 이탈률 (가상 데이터)."""
    users = load_users().set_index("user_id")
    t = table().reindex(users.index)
    control = users.campaign == "none"
    detected = t[DETECTION]
    flags = {f"1차 탐지 기준: {RULES[DETECTION]['short']}": detected, "1차 탐지 해당 없음": ~detected}
    flags.update({f"원인 태그: {RULES[r]['short']}": t[r] for r in TAGS})
    flags["원인 태그만 있음 (1차 탐지 아님)"] = ~detected & (t.r2 | t.r3)
    rows = []
    for name, f in flags.items():
        rows.append(
            {
                "구분": name,
                "해당 인원": int(f.sum()),
                "비율": float(f.mean()),
                "해당자 이탈률": float(users.churned[f].mean()),
                "지원 없음 집단 해당 인원": int((f & control).sum()),
                "지원 없음 집단 이탈률": float(users.churned[f & control].mean()),
            }
        )
    rows.append({"구분": "(전체 이용자)", "해당 인원": len(users), "비율": 1.0,
                 "해당자 이탈률": float(users.churned.mean()), "지원 없음 집단 해당 인원": int(control.sum()),
                 "지원 없음 집단 이탈률": float(users.churned[control].mean())})
    return pd.DataFrame(rows)
