"""두 번째 실제 무작위 실험 검증: Hillstrom MineThatData 이메일 실험 (2008).

이탈 데이터가 아니라 **이메일 마케팅** 데이터다. 고객 64,000명을 무작위로
남성 상품 이메일 / 여성 상품 이메일 / 이메일 없음에 나눴고, 2주 동안 방문·구매를 기록했다.
여기서는 '여성 상품 이메일' 대 '이메일 없음'(약 42,700명)만 쓰고, 결과는 방문(visit)이다. 구매(conversion)는 평균 효과만 보고한다.

출처: Kevin Hillstrom, "MineThatData E-Mail Analytics And Data Mining Challenge" (2008),
https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html
라이선스: 명시된 라이선스가 없다. 저자가 분석용으로 공개한 데이터이며, 실행할 때 내려받아
data/external/ 에만 두고 저장소에는 올리지 않는다. 저장하는 것은 집계 지표와 곡선뿐이다.

실행: python -m ml.eval_hillstrom
"""
import urllib.request

import pandas as pd

from churn_agent.config import EXTERNAL_DIR
from ml.common import save_json
from ml.uplift_eval import assignment_auc, average_effect, evaluate_targeting

URL = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
FEATURES = ["recency", "history_segment", "history", "mens", "womens", "zip_code", "newbie", "channel"]


def load():
    path = EXTERNAL_DIR / "hillstrom" / "hillstrom.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("MineThatData에서 내려받는 중...")
        urllib.request.urlretrieve(URL, path)
    d = pd.read_csv(path)
    d = d[d.segment.isin(["Womens E-Mail", "No E-Mail"])].reset_index(drop=True)
    X = d[FEATURES].copy()
    for col in ["history_segment", "zip_code", "channel"]:
        X[col] = X[col].astype("category").cat.codes
    t = (d.segment == "Womens E-Mail").astype(int).to_numpy()
    return X.to_numpy(dtype=float), t, d.visit.to_numpy(), d.conversion.to_numpy()


def main():
    X, t, visit, conversion = load()
    print(f"{len(t)}명, 변수 {X.shape[1]}개, 이메일 비율 {t.mean():.3f}, 방문률 {visit.mean():.4f}")
    auc = assignment_auc(X, t)
    randomized = abs(auc - 0.5) < 0.05
    print(f"배정 예측 AUC {auc:.3f}")

    # 평균 효과는 '증가' 방향 그대로 (지원군 - 대조군, 양수면 이메일이 방문·구매를 늘림)
    effects = {"visit": average_effect(X, t, visit), "conversion": average_effect(X, t, conversion)}
    for name, e in effects.items():
        for k in ("difference_in_means", "aipw"):
            a = e[k]
            print(f"{name} {k} {a['estimate']:+.4f} [{a['low']:+.4f}, {a['high']:+.4f}]")

    # 대상 선정 평가는 Orange와 같은 코드. '나쁜 결과' = 방문하지 않음
    result = {
        "n": int(len(t)),
        "n_features": int(X.shape[1]),
        "treated_share": float(t.mean()),
        "visit_treated": float(visit[t == 1].mean()),
        "visit_control": float(visit[t == 0].mean()),
        "assignment_auc": auc,
        "average_effect": effects,
        **evaluate_targeting(X, t, 1 - visit, EXTERNAL_DIR / "hillstrom", randomized, "Hillstrom"),
    }
    save_json("hillstrom_metrics.json", result)
    print({m: (round(r["auuc"], 5), round(r["qini"], 5)) for m, r in result["methods"].items()})
    print("무작위:", result["random"])


if __name__ == "__main__":
    main()
