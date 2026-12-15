"""장기 기억: 추천 → (담당자 결정) → 14일 뒤 결과 → 회고록.

실제 발송을 하지 않으므로 14일 뒤 결과는 가상 데이터의 정답 확률에서 뽑은 **가상 결과**다.
추천 대상의 일부는 무작위로 보류군(지원 안 함)에 두어 비교한다.
"""
import json

import numpy as np
import pandas as pd
import streamlit as st

from churn_agent import config
from churn_agent.config import DATA_DIR, SUPPORTS, SYNTH_DIR
from churn_agent.data import load_artifact, load_shap

SEED_PATH = DATA_DIR / "memory_seed.csv"
HOLDOUT_SHARE = 0.25
CYCLE_SIZE = 800
COLUMNS = ["cycle", "user_id", "segment", "support", "group", "returned", "origin"]

# SHAP 요인 -> 이탈 사유. 접속 관련 요인은 원인이 아니라 결과라서 넣지 않는다.
FEATURE_CAUSE = {
    "spend_recent": "billing",
    "spend_change": "billing",
    "happy_balance": "currency",
    "happy_earned_recent": "currency",
    "happy_spent_recent": "content",
    "flea_recent": "content",
    "flea_change": "content",
    "dup_rate": "gacha",
    "gacha_recent": "gacha",
    "gacha_change": "gacha",
    "friend_recent": "relationship",
    "friend_change": "relationship",
    "unresolved_inquiries": "operation",
    # 보상 확장 특징값. 접속·비접속 기간(idle_*)과 생일은 원인이 아니라 결과·속성이라 넣지 않는다.
    "inquiry_wait_days": "operation",
    "maint_hours_recent": "operation",
    "event_gacha_drop": "gacha",
    "event_rate_drop": "gacha",
    "event_gacha_recent": "gacha",
    "mission_days_recent": "currency",
}
OTHER_SEGMENT = "접속 감소만"


@st.cache_data
def segments():
    """이용자별 사유 집단: SHAP에서 위험을 가장 많이 높인 원인."""
    shap_df = load_shap()
    by_cause = pd.DataFrame(
        {
            config.CAUSE_LABELS[c]: shap_df[[f for f, fc in FEATURE_CAUSE.items() if fc == c]]
            .clip(lower=0)
            .sum(axis=1)
            for c in config.CAUSE_LABELS
        }
    )
    return by_cause.idxmax(axis=1).where(by_cause.max(axis=1) > 0.05, OTHER_SEGMENT)


def segment_of(user_id):
    return segments().loc[user_id]


# ---------- 저장 ----------

def outcomes_path():
    return config.LOG_DIR / "outcomes.csv"


def retros_path():
    return config.LOG_DIR / "retros.jsonl"


def outcomes():
    """누적 결과: 저장소에 포함한 1주기(가상) + 앱에서 진행한 주기."""
    frames = [pd.read_csv(SEED_PATH)] if SEED_PATH.exists() else []
    if outcomes_path().exists():
        frames.append(pd.read_csv(outcomes_path()))
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)


def append_outcomes(df):
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    exists = outcomes_path().exists()
    df[COLUMNS].to_csv(outcomes_path(), mode="a", header=not exists, index=False)


def counts(cycles):
    """{(세그먼트, 지원): (초과 복귀 합, 인원)} — 지원을 받은 사람만.

    초과 복귀 = 실제 복귀(0/1) - 지원 없이 돌아올 예측 확률(1 - 위험도).
    """
    if not cycles:
        return {}
    df = outcomes()
    df = df[df.cycle.isin(cycles) & (df.group == "지원")]
    risk = load_artifact("predictions.csv").set_index("user_id").risk
    df = df.assign(excess=df.returned - (1 - risk.reindex(df.user_id).to_numpy()))
    g = df.groupby(["segment", "support"]).excess.agg(["sum", "count"])
    return {key: (float(row["sum"]), int(row["count"])) for key, row in g.iterrows()}


def retros():
    if not retros_path().exists():
        return []
    return [json.loads(line) for line in retros_path().read_text(encoding="utf-8").splitlines() if line.strip()]


def save_retro(record):
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(retros_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def reset():
    outcomes_path().unlink(missing_ok=True)
    retros_path().unlink(missing_ok=True)


# ---------- 14일 뒤 결과 만들기 ----------

@st.cache_data
def _truth():
    return pd.read_csv(SYNTH_DIR / "truth.csv").set_index("user_id")


def simulate_outcomes(assignments: pd.DataFrame, cycle: int, seed: int) -> pd.DataFrame:
    """assignments: user_id, support, origin. 보류군을 무작위로 정하고 결과를 뽑는다."""
    rng = np.random.default_rng(seed)
    truth = _truth()
    out = assignments.reset_index(drop=True).copy()
    out["cycle"] = cycle
    out["segment"] = segments().loc[out.user_id].to_numpy()
    holdout = rng.random(len(out)) < HOLDOUT_SHARE
    out["group"] = np.where(holdout, "보류", "지원")
    p_churn = np.array(
        [truth.at[u, "p_none" if h else f"p_{s}"] for u, s, h in zip(out.user_id, out.support, holdout)]
    )
    out["returned"] = (rng.random(len(out)) >= p_churn).astype(int)
    return out[COLUMNS]


# ---------- 주기 요약 ----------

def diff_ci(treated, held):
    """복귀율 차이와 95% 신뢰구간."""
    n1, n0 = len(treated), len(held)
    if n1 == 0 or n0 == 0:
        return {"n_treated": n1, "n_holdout": n0, "rate_treated": None, "rate_holdout": None,
                "diff": None, "low": None, "high": None}
    p1, p0 = float(treated.mean()), float(held.mean())
    se = float(np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0))
    return {"n_treated": n1, "n_holdout": n0, "rate_treated": p1, "rate_holdout": p0,
            "diff": p1 - p0, "low": p1 - p0 - 1.96 * se, "high": p1 - p0 + 1.96 * se}


def cycle_summary(cycle):
    df = outcomes()
    df = df[df.cycle == cycle]
    overall = diff_ci(df[df.group == "지원"].returned, df[df.group == "보류"].returned)
    by_support = {}
    for s in SUPPORTS:
        g = df[df.support == s]
        # 같은 지원이 추천된 사람 중 보류된 사람과 비교한다.
        by_support[s] = diff_ci(g[g.group == "지원"].returned, g[g.group == "보류"].returned)
    return {"cycle": int(cycle), "n": int(len(df)), "overall": overall, "by_support": by_support}


def latest_cycle():
    df = outcomes()
    return int(df.cycle.max()) if len(df) else 0
