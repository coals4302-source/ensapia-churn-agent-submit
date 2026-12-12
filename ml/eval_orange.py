"""실제 실험 데이터 검증: Orange Belgium 이탈 방지 캠페인 (OpenML id 45580).

라이선스 CC BY-NC-ND (비상업, 변경 금지). 데이터는 실행할 때 내려받아 data/external/ 에만
두고 저장소에는 올리지 않는다. 저장하는 것은 집계 지표와 곡선뿐이다.
출처: churn-uplift-mlg, Machine Learning Group (ULB), https://www.openml.org/d/45580

실행: python -m ml.eval_orange
"""
import urllib.request

import pandas as pd

from churn_agent.config import EXTERNAL_DIR
from ml.common import save_json
from ml.uplift_eval import assignment_auc, average_effect, evaluate_targeting

URL = "https://data.openml.org/datasets/0004/45580/dataset_45580.pq"


def load():
    path = EXTERNAL_DIR / "orange" / "dataset_45580.pq"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("OpenML에서 내려받는 중...")
        urllib.request.urlretrieve(URL, path)
    d = pd.read_parquet(path)
    y = d.pop("y").astype(int).to_numpy()
    t = d.pop("t").astype(int).to_numpy()
    for col in d.columns:
        if not pd.api.types.is_numeric_dtype(d[col]):
            d[col] = d[col].astype("category").cat.codes
    return d.to_numpy(dtype=float), t, y


def main():
    X, t, y = load()
    print(f"{len(y)}명, 변수 {X.shape[1]}개, 지원 비율 {t.mean():.3f}, 이탈률 {y.mean():.4f}")
    auc = assignment_auc(X, t)
    randomized = abs(auc - 0.5) < 0.05
    print(f"배정 예측 AUC {auc:.3f} -> {'무작위로 간주' if randomized else '성향 모델 사용'}")

    ate = average_effect(X, t, y)
    for k in ("difference_in_means", "aipw"):
        a = ate[k]
        print(f"평균 효과({k}) {a['estimate']:+.4f} [{a['low']:+.4f}, {a['high']:+.4f}] p={a['p_value']:.3f}")

    result = {
        "n": int(len(y)),
        "n_features": int(X.shape[1]),
        "treated_share": float(t.mean()),
        "churn_treated": float(y[t == 1].mean()),
        "churn_control": float(y[t == 0].mean()),
        "assignment_auc": auc,
        "average_effect": ate,
        **evaluate_targeting(X, t, y, EXTERNAL_DIR / "orange", randomized, "Orange"),
    }
    save_json("orange_metrics.json", result)
    print({m: (round(r["auuc"], 5), round(r["qini"], 5)) for m, r in result["methods"].items()})
    print("무작위:", result["random"])


if __name__ == "__main__":
    main()
