"""1~t주차 로그만으로 특징값을 만든다. 결과 구간(8주차 이후) 정보는 쓰지 않는다."""
import numpy as np
import pandas as pd

from churn_agent.config import N_WEEKS, SYNTH_DIR

# 특징값 이름 -> 화면에 보여줄 한국어 이름
FEATURE_LABELS = {
    "tenure_days": "가입 후 일수",
    "login_recent": "최근 2주 주간 접속일",
    "login_mean": "전체 기간 주간 접속일",
    "login_drop_rate": "접속 감소율",
    "gacha_recent": "최근 2주 뽑기 횟수",
    "gacha_change": "뽑기 횟수 변화",
    "dup_rate": "뽑기 중복 획득률",
    "happy_earned_recent": "최근 2주 해피 획득량",
    "happy_spent_recent": "최근 2주 해피 사용량",
    "happy_balance": "해피 획득/사용 비율",
    "spend_recent": "최근 2주 과금액",
    "spend_change": "과금액 변화",
    "friend_recent": "최근 2주 친구 방문 수",
    "friend_change": "친구 방문 변화",
    "flea_recent": "최근 2주 플리마켓 이용",
    "flea_change": "플리마켓 이용 변화",
    "unresolved_inquiries": "미해결 문의 수",
}
FEATURES = list(FEATURE_LABELS)

SEQUENCE_COLUMNS = [
    "tenure_days",
    "login_days",
    "login_drop_rate",
    "gacha_count",
    "dup_rate",
    "happy_earned",
    "happy_spent",
    "spend_krw",
    "spend_change_krw",
    "friend_visits",
    "flea_uses",
    "unresolved_inquiries",
]


def load():
    weekly = pd.read_csv(SYNTH_DIR / "weekly_logs.csv").sort_values(["user_id", "week"])
    users = pd.read_csv(SYNTH_DIR / "users.csv").sort_values("user_id").reset_index(drop=True)
    return weekly, users


def build_features(weekly: pd.DataFrame, upto: int = N_WEEKS) -> pd.DataFrame:
    """1..upto 주차만 사용한 이용자별 특징표 (index = user_id)."""
    w = weekly[weekly.week <= upto]
    recent = w[w.week > upto - 2]
    earlier = w[w.week <= max(upto - 2, 1)]
    r = recent.groupby("user_id")
    e = earlier.groupby("user_id")
    a = w.groupby("user_id")
    last = w[w.week == upto].set_index("user_id")

    out = pd.DataFrame(index=last.index)
    out["tenure_days"] = last.tenure_days
    out["login_recent"] = r.login_days.mean()
    out["login_mean"] = a.login_days.mean()
    early_login = e.login_days.mean()
    out["login_drop_rate"] = (early_login - out.login_recent) / early_login.clip(lower=1)
    out["gacha_recent"] = r.gacha_count.sum()
    out["gacha_change"] = r.gacha_count.mean() - e.gacha_count.mean()
    # 중복률은 뽑은 횟수로 가중 평균
    dup = (w.dup_rate * w.gacha_count).groupby(w.user_id).sum()
    out["dup_rate"] = dup / a.gacha_count.sum().clip(lower=1)
    out["happy_earned_recent"] = r.happy_earned.sum()
    out["happy_spent_recent"] = r.happy_spent.sum()
    out["happy_balance"] = a.happy_earned.sum() / a.happy_spent.sum().clip(lower=1)
    out["spend_recent"] = r.spend_krw.sum()
    out["spend_change"] = r.spend_krw.mean() - e.spend_krw.mean()
    out["friend_recent"] = r.friend_visits.sum()
    out["friend_change"] = r.friend_visits.mean() - e.friend_visits.mean()
    out["flea_recent"] = r.flea_uses.sum()
    out["flea_change"] = r.flea_uses.mean() - e.flea_uses.mean()
    out["unresolved_inquiries"] = last.unresolved_inquiries
    return out[FEATURES].astype(float).sort_index()


def sequences(weekly: pd.DataFrame):
    """(이용자 수, 8주, 변수 수) 배열과 user_id 순서."""
    w = weekly.sort_values(["user_id", "week"])
    ids = w.user_id.unique()
    arr = w[SEQUENCE_COLUMNS].to_numpy(dtype=np.float32).reshape(len(ids), N_WEEKS, len(SEQUENCE_COLUMNS))
    return arr, ids
