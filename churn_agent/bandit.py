"""지원 선택: 톰슨 샘플링.

이용자 사유 집단(세그먼트)마다 지원별 "효과(지원이 없을 때보다 더 돌아오는 정도)"의 분포를 둔다.
- 처음에는 인과 모델 추정값이 사전분포다 (관측 PRIOR_STRENGTH건만큼의 무게).
- 회고에서 승인된 주기의 결과(장기 기억)가 쌓이면 분포가 갱신된다. 관측값은
  "실제 복귀(0/1) - 그 이용자가 지원 없이 돌아올 예측 확률"이라, 원래 위험도가 다른
  이용자들의 결과가 섞여도 비교할 수 있다.
- 분포에서 값을 하나씩 뽑고, 이 이용자의 개인별 추정 효과 차이를 더해 가장 큰 지원을 고른다.
  불확실한 지원도 가끔 뽑히므로 같은 선택만 반복하지 않는다.
"""
import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from churn_agent import memory
from churn_agent.config import FLAG_THRESHOLD, SUPPORTS
from churn_agent.data import load_artifact

PRIOR_STRENGTH = 40
OUTCOME_VARIANCE = 0.25  # 0/1 결과의 최대 분산
N_SAMPLES = 4000


@st.cache_data
def priors(method):
    """세그먼트별 지원 대상(위험도가 높은 이용자)의 평균 추정 효과."""
    effects = load_artifact("effects.csv").set_index("user_id")
    risk = load_artifact("predictions.csv").set_index("user_id").risk
    tau = pd.DataFrame({s: effects[f"{method}__{s}"] for s in SUPPORTS})
    segment = memory.segments().reindex(tau.index)
    targeted = risk.reindex(tau.index) >= FLAG_THRESHOLD
    out = {}
    for name, ids in segment.groupby(segment).groups.items():
        chosen = [u for u in ids if targeted[u]] or list(ids)
        mean = tau.loc[chosen].mean()
        out[name] = {s: float(mean[s]) for s in SUPPORTS}
    return out


def posterior(segment, support, method, counts):
    """효과의 (평균, 표준편차). counts: {(세그먼트, 지원): (초과 복귀 합, 인원)}."""
    prior = priors(method)[segment][support]
    excess, n = counts.get((segment, support), (0.0, 0))
    weight = PRIOR_STRENGTH + n
    return (PRIOR_STRENGTH * prior + excess) / weight, float(np.sqrt(OUTCOME_VARIANCE / weight))


def _scores(user_id, effects, candidates, method, counts, rng, size):
    segment = memory.segment_of(user_id)
    columns = []
    for s in candidates:
        mean, sd = posterior(segment, s, method, counts)
        offset = effects[s] - priors(method)[segment][s]
        columns.append(rng.normal(mean, sd, size) + offset)
    return np.column_stack(columns)


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def selection_probs(user_id, effects, candidates, method, counts):
    """각 지원이 뽑힐 확률."""
    rng = np.random.default_rng(_seed(user_id, "probs"))
    scores = _scores(user_id, effects, candidates, method, counts, rng, N_SAMPLES)
    share = np.bincount(scores.argmax(axis=1), minlength=len(candidates)) / N_SAMPLES
    return {s: float(p) for s, p in zip(candidates, share)}


def draw(user_id, effects, candidates, method, counts, version, salt=0):
    """톰슨 샘플링 한 번. 같은 이용자·규칙 버전·salt면 같은 결과."""
    rng = np.random.default_rng(_seed(user_id, version, salt))
    scores = _scores(user_id, effects, candidates, method, counts, rng, 1)
    return candidates[int(scores[0].argmax())]
