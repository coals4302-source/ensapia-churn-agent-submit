"""이용자별 지원 효과의 불확실성 구간 (Causal Forest, 95%).

train_causal 과 같은 특징·분할·시드로 Causal Forest를 다시 적합해 구간만 더한다(추정 방법은 그대로).
구간이 0을 포함하면 에이전트는 그 추천을 '근거 약함'으로 표시한다.

실행: python -m ml.train_intervals
"""
import numpy as np
import pandas as pd

from churn_agent.config import ARMS, SUPPORTS
from ml.causal import crossfit_intervals
from ml.common import folds, save_csv
from ml.features import FEATURES, build_features, load


def main():
    weekly, users = load()
    X = build_features(weekly).loc[users.user_id].reset_index(drop=True)[FEATURES]
    tau, low, high = crossfit_intervals(X, users.campaign, users.churned, ARMS, folds(users))
    out = pd.DataFrame({"user_id": users.user_id})
    for j, s in enumerate(SUPPORTS):
        out[f"{s}__effect"] = tau[:, j]
        out[f"{s}__low"] = low[:, j]
        out[f"{s}__high"] = high[:, j]
    save_csv("effect_intervals.csv", out)

    saved = pd.read_csv("artifacts/effects.csv").set_index("user_id").loc[users.user_id]
    gap = max(float(np.abs(saved[f"causal_forest__{s}"].to_numpy() - tau[:, j]).max()) for j, s in enumerate(SUPPORTS))
    print(f"effects.csv 와의 최대 차이 {gap:.5f} (0이면 같은 추정)")
    for j, s in enumerate(SUPPORTS):
        print(s, f"구간이 0 포함 {(low[:, j] <= 0).mean():.1%}", f"평균 폭 {(high[:, j] - low[:, j]).mean():.3f}")


if __name__ == "__main__":
    main()
