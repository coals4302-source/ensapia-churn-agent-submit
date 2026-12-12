"""실제 리뷰 원문(로컬 CSV)에서 집계만 뽑아 artifacts/review_aggregates.json 을 만든다.

원문은 저장소에 올리지 않는다(.gitignore). 앱은 이 집계 파일만 읽는다.
집계에는 리뷰 글, 인용, 작성자 정보가 들어가지 않는다.

필요한 로컬 파일 (rating, date, text 열, title 열은 있으면 함께 봄):
  googleplay_reviews.csv, appstore_kr_reviews.csv, appstore_reviews.csv

실행: python -m ml.build_review_aggregates [원문 폴더, 기본 data/]
      --label-sample 을 붙이면 사람이 라벨을 붙일 30건(data/reviews_label_sample30.csv)도 만든다.
"""
import sys
from pathlib import Path

import pandas as pd

from churn_agent.config import DATA_DIR, SEED
from churn_agent.review_rules import CATEGORIES, classify
from ml.common import save_json

SOURCES = {
    "Google Play": ("googleplay_reviews.csv", "팀이 손으로 수집"),
    "App Store 한국": ("appstore_kr_reviews.csv", "팀이 수집"),
    "App Store 미국": ("appstore_reviews.csv", "Apple 공개 RSS"),
}


def load(raw_dir: Path) -> pd.DataFrame:
    frames = []
    for source, (name, _) in SOURCES.items():
        path = raw_dir / name
        if not path.exists():
            sys.exit(f"{path} 가 없습니다. 원문 CSV는 저장소에 없으므로 팀이 가진 파일을 넣어 주세요.")
        df = pd.read_csv(path, encoding="utf-8-sig")
        if "title" in df.columns:
            df["text"] = df.title.fillna("") + "\n" + df.text
        df["source"] = source
        frames.append(df[["source", "rating", "date", "text"]])
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df.date, errors="coerce")
    return df


def aggregate(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["categories"] = df.text.map(classify)
    df["quarter"] = df.date.dt.to_period("Q").astype(str).where(df.date.notna(), "날짜 없음")
    df["low"] = df.rating <= 3

    sources = []
    for source, g in df.groupby("source", sort=False):
        sources.append(
            {
                "source": source,
                "how": SOURCES[source][1],
                "n": int(len(g)),
                "low_n": int(g.low.sum()),
                "rating_sum": int(g.rating.sum()),
                "first_date": g.date.min().strftime("%Y-%m-%d"),
                "last_date": g.date.max().strftime("%Y-%m-%d"),
            }
        )
    cells = []
    for (source, quarter, low), g in df.groupby(["source", "quarter", "low"]):
        cells.append(
            {
                "source": source,
                "quarter": quarter,
                "low": bool(low),
                "n": int(len(g)),
                "mentions": {c: int(g.categories.map(lambda x: c in x).sum()) for c in CATEGORIES},
            }
        )
    return {"method": "키워드 규칙 분류 (AI 아님, 사람 검증 전)", "sources": sources, "cells": cells}


def label_sample(df: pd.DataFrame):
    sample = df[(df.source == "Google Play") & (df.rating <= 3)].sample(30, random_state=SEED)
    out = pd.DataFrame(
        {"review_id": [f"GP{i:04d}" for i in sample.index], "source": "Google Play",
         "rating": sample.rating, "text": sample.text, "label_reason": "", "label_severity": ""}
    )
    out.to_csv(DATA_DIR / "reviews_label_sample30.csv", index=False, lineterminator="\n", encoding="utf-8-sig")
    print("data/reviews_label_sample30.csv 작성 (저장소에 올리지 않음)")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    df = load(Path(args[0]) if args else DATA_DIR)
    result = aggregate(df)
    save_json("review_aggregates.json", result)
    print(f"{len(df)}건 집계 -> artifacts/review_aggregates.json")
    for s in result["sources"]:
        print(f"  {s['source']}: {s['n']}건")
    for c in CATEGORIES:
        print(f"  {c}: {sum(cell['mentions'][c] for cell in result['cells'])}")
    if "--label-sample" in sys.argv:
        label_sample(df)


if __name__ == "__main__":
    main()
