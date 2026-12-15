"""이탈 위험도의 확률 보정 (Platt). 모델과 데이터는 바꾸지 않는다.

- 대상: 앱에 보이는 LightGBM "지원 없음" 위험도.
- 정답: 지원 없음 집단(무작위 배정)의 실제 이탈. 지원을 받은 이용자의 결과는 "지원 없음" 위험의 정답이 아니다.
- 누수 방지: out-of-fold 예측 위에서 다시 5-fold 교차 적합한다. 어떤 이용자의 값도 그 이용자의
  결과로 맞춘 보정기가 만들지 않는다.
- predictions.csv 의 risk_raw 는 보정 전 값, risk 는 보정 후 값. 여러 번 실행해도 결과가 같다.

실행: python -m ml.calibrate   (ml.train_classifier 가 마지막에 자동으로 부른다)
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from churn_agent.config import ARTIFACT_DIR, FLAG_THRESHOLD, SYNTH_DIR, grade_of
from ml.common import folds, save_csv, save_json, summarize_scores

METHOD = "platt"  # 지원 없음 집단(1,000명)의 held-out Brier: 보정 전 0.1886, Platt 0.1891, isotonic 0.1916 (보상 확장 후, 개선 없음). 이전 데이터: Platt 0.1920, isotonic 0.1934, 보정 전 0.1933


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def cross_fit(raw, users, method=METHOD):
    y = users.churned.to_numpy()
    control = (users.campaign == "none").to_numpy()
    out = np.zeros(len(raw))
    for train_idx, test_idx in folds(users):
        fit = train_idx[control[train_idx]]
        if method == "platt":
            model = LogisticRegression(C=np.inf, max_iter=1000).fit(_logit(raw[fit]), y[fit])
            out[test_idx] = model.predict_proba(_logit(raw[test_idx]))[:, 1]
        else:
            model = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(raw[fit], y[fit])
            out[test_idx] = model.predict(raw[test_idx])
    return out


def _brier_and_mid_bin(score, y):
    mid = (score >= 0.4) & (score < 0.6)
    return {
        "brier": float(np.mean((score - y) ** 2)),
        "mid_bin": {"n": int(mid.sum()), "predicted": float(score[mid].mean()), "actual": float(y[mid].mean())},
    }


def _bins(risk, y, control):
    bins = np.clip((risk * 10).astype(int), 0, 9)
    out = []
    for b in range(10):
        mask = control & (bins == b)
        if mask.sum() >= 10:
            out.append({"predicted": float(risk[mask].mean()), "actual": float(y[mask].mean()), "n": int(mask.sum())})
    return out


def main():
    users = pd.read_csv(SYNTH_DIR / "users.csv")
    predictions = pd.read_csv(ARTIFACT_DIR / "predictions.csv")
    assert (users.user_id == predictions.user_id).all()
    raw = predictions["risk_raw" if "risk_raw" in predictions else "risk"].to_numpy()
    baseline = predictions.baseline_score.to_numpy()
    y = users.churned.to_numpy()
    control = (users.campaign == "none").to_numpy()

    # 저장하는 값(소수 5자리)으로 지표를 계산해야 앱의 숫자와 같다.
    risk = np.round(cross_fit(raw, users), 5)
    share = float((risk >= FLAG_THRESHOLD).mean())
    metrics = {
        "n_users": int(len(users)),
        "churn_rate": float(y.mean()),
        "flag_share": share,
        "all": {"model": summarize_scores(y, risk, share), "baseline": summarize_scores(y, baseline, share)},
        "control_only": {
            "n": int(control.sum()),
            "model": summarize_scores(y[control], risk[control], share),
            "baseline": summarize_scores(y[control], baseline[control], share),
        },
        "calibration": _bins(risk, y, control),
        "calibrator": {
            "method": METHOD,
            "population": "지원 없음 집단",
            "before": _brier_and_mid_bin(raw[control], y[control]),
            "after": _brier_and_mid_bin(risk[control], y[control]),
        },
    }
    save_json("classifier_metrics.json", metrics)
    save_csv("predictions.csv", pd.DataFrame({
        "user_id": predictions.user_id, "risk": risk, "baseline_score": baseline,
        "grade": [grade_of(r) for r in risk], "risk_raw": raw,
    }))
    print(metrics["calibrator"])


if __name__ == "__main__":
    main()
