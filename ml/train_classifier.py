"""LightGBM 이탈 분류 모델 + SHAP.

- 5-fold 교차검증: 모든 이용자의 위험도는 그 이용자를 학습에 쓰지 않은 모델이 계산한다.
- 과거 캠페인 배정을 입력에 넣고, 위험도는 "지원 없음"으로 바꿔 계산한다.
- 단순 기준: 최근 2주 접속일만으로 만든 로지스틱 회귀.

실행: python -m ml.train_classifier
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from churn_agent.config import FLAG_THRESHOLD, SEED, SUPPORTS, grade_of
from ml import calibrate
from ml.common import campaign_onehot, folds, save_csv, save_json, summarize_scores
from ml.features import FEATURE_LABELS, FEATURES, build_features, load

PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.015,
    num_leaves=15,
    min_child_samples=60,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=3.0,
    random_state=SEED,
    verbose=-1,
)


def fit_lgbm(X, y):
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.15, stratify=y, random_state=SEED)
    model = lgb.LGBMClassifier(**PARAMS)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def with_campaign(X, campaign):
    cols = [f"campaign_{a}" for a in SUPPORTS]
    return pd.concat([X.reset_index(drop=True), pd.DataFrame(campaign_onehot(campaign), columns=cols)], axis=1)


def oof_predict(X, users):
    """(지원 없음 위험도, SHAP 값, 기준값)을 out-of-fold로 계산."""
    y = users.churned.to_numpy()
    full = with_campaign(X, users.campaign)
    no_support = with_campaign(X, np.repeat("none", len(users)))
    risk = np.zeros(len(users))
    shap_values = np.zeros((len(users), len(FEATURES)))
    base = np.zeros(len(users))
    for train_idx, test_idx in folds(users):
        model = fit_lgbm(full.iloc[train_idx], y[train_idx])
        X_test = no_support.iloc[test_idx]
        risk[test_idx] = model.predict_proba(X_test)[:, 1]
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_test)
        if isinstance(sv, list):
            sv = sv[1]
        shap_values[test_idx] = sv[:, : len(FEATURES)]
        base[test_idx] = np.ravel(explainer.expected_value)[-1]
    return risk, shap_values, base


def baseline_predict(X_login, users):
    y = users.churned.to_numpy()
    score = np.zeros(len(users))
    for train_idx, test_idx in folds(users):
        model = LogisticRegression(max_iter=1000).fit(X_login.iloc[train_idx], y[train_idx])
        score[test_idx] = model.predict_proba(X_login.iloc[test_idx])[:, 1]
    return score


def main():
    weekly, users = load()
    X = build_features(weekly).loc[users.user_id]
    y = users.churned.to_numpy()

    risk, shap_values, base = oof_predict(X, users)
    baseline = baseline_predict(X[["login_recent"]], users)

    # 재현율은 두 방법이 같은 인원(모델이 '경고 이상'으로 지목한 비율)을 지목하게 해서 비교한다.
    share = float((risk >= FLAG_THRESHOLD).mean())
    control = (users.campaign == "none").to_numpy()
    metrics = {
        "n_users": int(len(users)),
        "churn_rate": float(y.mean()),
        "flag_share": share,
        "all": {
            "model": summarize_scores(y, risk, share),
            "baseline": summarize_scores(y, baseline, share),
        },
        "control_only": {
            "n": int(control.sum()),
            "model": summarize_scores(y[control], risk[control], share),
            "baseline": summarize_scores(y[control], baseline[control], share),
        },
        "calibration": [],
    }
    bins = np.clip((risk * 10).astype(int), 0, 9)
    for b in range(10):
        mask = control & (bins == b)
        if mask.sum() >= 10:
            metrics["calibration"].append(
                {"predicted": float(risk[mask].mean()), "actual": float(y[mask].mean()), "n": int(mask.sum())}
            )
    save_json("classifier_metrics.json", metrics)

    predictions = pd.DataFrame({"user_id": users.user_id, "risk": risk, "baseline_score": baseline})
    predictions["grade"] = predictions.risk.map(grade_of)
    save_csv("predictions.csv", predictions)

    shap_df = pd.DataFrame(shap_values, columns=FEATURES)
    shap_df.insert(0, "user_id", users.user_id)
    shap_df["base_value"] = base
    save_csv("shap_values.csv", shap_df)

    features = X.reset_index()
    save_csv("features.csv", features)

    importance = pd.DataFrame(
        {"feature": FEATURES, "label": [FEATURE_LABELS[f] for f in FEATURES],
         "mean_abs_shap": np.abs(shap_values).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    save_csv("shap_global.csv", importance)

    print("전체:", metrics["all"])
    print("지원 없음 집단:", metrics["control_only"])
    print("지목 비율:", round(share, 3))
    print(predictions.grade.value_counts())
    print(importance.head(8).to_string(index=False))

    # 위의 점수는 보정 전 값. 앱에 보이는 위험도는 확률 보정 뒤의 값이다 (predictions.csv, 지표를 다시 쓴다).
    calibrate.main()


if __name__ == "__main__":
    main()
