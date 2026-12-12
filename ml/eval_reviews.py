"""팀이 직접 라벨을 붙인 리뷰로 LLM 분류 정확도를 잰다. ANTHROPIC_API_KEY 필요.

data/reviews.csv 의 text, label_reason 을 읽는다. 원문 파일은 저장소에 올리지 않는다.
실행: python -m ml.eval_reviews
"""
import sys

import pandas as pd

from churn_agent import llm
from churn_agent.config import DATA_DIR
from ml.common import save_json


def main():
    path = DATA_DIR / "reviews.csv"
    if not path.exists():
        sys.exit("data/reviews.csv 가 없습니다. python -m ml.build_review_aggregates --label-sample 로 30건을 만들어 라벨을 채워 주세요.")
    if not llm.is_live():
        sys.exit("ANTHROPIC_API_KEY 가 없습니다.")
    df = pd.read_csv(path, encoding="utf-8-sig").dropna(subset=["text", "label_reason"])
    unknown = sorted(set(df.label_reason) - set(llm.REASONS))
    if unknown:
        sys.exit(f"label_reason 은 {llm.REASONS} 중 하나여야 합니다. 잘못된 값: {unknown}")
    if df.empty:
        sys.exit("라벨이 있는 리뷰가 없습니다.")

    rows, crisis, failed = [], 0, 0
    for text, label in zip(df.text.astype(str), df.label_reason):
        a = llm.analyze_text(text)
        if a["source"] == "crisis":
            crisis += 1
        elif a["source"] != "live":
            failed += 1
        else:
            rows.append((label, a["reason"]))
    if not rows:
        sys.exit(f"분류된 리뷰가 없습니다. (위기 신호 {crisis}건, 실패 {failed}건)")
    result = pd.DataFrame(rows, columns=["사람", "AI"])
    accuracy = float((result["사람"] == result["AI"]).mean())
    save_json("review_eval.json", {"n": len(result), "accuracy": accuracy, "crisis": crisis, "failed": failed})
    print(f"{len(result)}건 일치율 {accuracy:.1%} (위기 신호 {crisis}건, 실패 {failed}건 제외)")
    print(pd.crosstab(result["사람"], result["AI"]))


if __name__ == "__main__":
    main()
