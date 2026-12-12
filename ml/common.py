"""학습 스크립트 공용: 폴드 나누기, JSON 저장, 지표."""
import json

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from churn_agent.config import ARMS, ARTIFACT_DIR, SEED

N_FOLDS = 5


def folds(users):
    """모든 모델이 같은 5-fold를 쓴다. 배정 x 결과로 층화."""
    strata = users.campaign + "_" + users.churned.astype(str)
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    return list(skf.split(users, strata))


def campaign_onehot(campaign):
    campaign = np.asarray(campaign)
    return np.column_stack([(campaign == a).astype(float) for a in ARMS[1:]])


def recall_at_share(y, score, share):
    """위험도 상위 share 비율을 지목했을 때의 재현율·정밀도. 동점은 무작위로 나눈다."""
    y = np.asarray(y)
    k = int(round(len(y) * share))
    jitter = np.random.default_rng(SEED).random(len(y))
    order = np.lexsort((jitter, -np.asarray(score)))[:k]
    return float(y[order].sum() / y.sum()), float(y[order].mean())


def summarize_scores(y, score, share):
    recall, precision = recall_at_share(y, score, share)
    return {"auc": float(roc_auc_score(y, score)), "recall": recall, "precision": precision}


def save_json(name, obj):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACT_DIR / name, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_csv(name, df):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ARTIFACT_DIR / name, index=False, lineterminator="\n", float_format="%.5f")
