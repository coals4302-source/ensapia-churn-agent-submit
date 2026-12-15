"""수집 리뷰 기록(로컬 CSV)에서 집계만 뽑아 artifacts/review_aggregates.json 을 만든다.

원문은 저장소에 올리지 않는다(.gitignore). 앱은 이 집계 파일만 읽는다.
집계에는 리뷰 글, 인용, 작성자 정보가 들어가지 않는다.

필요한 로컬 파일 (rating, date, text 열, title 열은 있으면 함께 봄):
  googleplay_reviews.csv, appstore_kr_reviews.csv, appstore_kr_rss.csv(선택), appstore_reviews.csv

같은 문구도 게시 날짜가 다르면 별개의 리뷰 기록일 수 있다. 안정적인 리뷰 ID가
없으므로 문구 일치만으로 행을 지우지 않는다. 수집 기록 수는 고유 작성자 수가 아니다.

실행: python -m ml.build_review_aggregates [원문 폴더 또는 병합 CSV, 기본 data/]
      --label-sample 을 붙이면 사람이 라벨을 붙일 30건(data/reviews_label_sample30.csv)도 만든다.
"""
import sys
from pathlib import Path

import pandas as pd

from churn_agent.config import DATA_DIR, SEED
from churn_agent.review_rules import CATEGORIES, classify
from ml.common import save_json

# 출처: ([파일 이름...], 수집 방법). 필수 파일 뒤에 오는 OPTIONAL 파일은 없으면 건너뛴다.
SOURCES = {
    "Google Play": (["googleplay_reviews.csv"], "팀이 손으로 수집"),
    "App Store 한국": (["appstore_kr_reviews.csv", "appstore_kr_rss.csv"], "팀이 수집 + Apple 공개 RSS"),
    "App Store 미국": (["appstore_reviews.csv"], "Apple 공개 RSS"),
}
OPTIONAL = {"appstore_kr_rss.csv"}


def load(raw_dir: Path) -> pd.DataFrame:
    if raw_dir.is_file():
        return load_merged(raw_dir)
    frames = []
    for source, (names, _) in SOURCES.items():
        for name in names:
            path = raw_dir / name
            if not path.exists():
                if name in OPTIONAL:
                    continue
                sys.exit(f"{path} 가 없습니다. 원문 CSV는 저장소에 없으므로 팀이 가진 파일을 넣어 주세요.")
            df = pd.read_csv(path, encoding="utf-8-sig")
            if "title" in df.columns:
                df["text"] = df.title.fillna("") + "\n" + df.text.fillna("")
            df["source"] = source
            frames.append(df[["source", "rating", "date", "text"]])
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df.date, errors="coerce")
    return df


def load_merged(path: Path) -> pd.DataFrame:
    """Read the team's combined CSV without using its unverified duplicate flag."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    required = {"store", "country", "rating", "date", "text"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"병합 리뷰 CSV에 필요한 열이 없습니다: {sorted(missing)}")
    source = raw.apply(
        lambda r: "Google Play" if r["store"] == "Google Play"
        else ("App Store 한국" if r["store"] == "App Store" and r["country"] == "kr"
              else "App Store 미국" if r["store"] == "App Store" and r["country"] == "us"
              else None), axis=1,
    )
    if source.isna().any():
        raise ValueError("병합 리뷰 CSV에 알 수 없는 스토어·국가 조합이 있습니다")
    text = raw["text"].fillna("").astype(str)
    if "title" in raw:
        text = raw["title"].fillna("").astype(str) + "\n" + text
    return pd.DataFrame({
        "source": source, "rating": pd.to_numeric(raw["rating"], errors="raise"),
        "date": pd.to_datetime(raw["date"], errors="coerce"), "text": text,
    })


def aggregate(df: pd.DataFrame, raw_n: int | None = None) -> dict:
    df = df.copy()
    df["categories"] = df.text.map(classify)
    df["quarter"] = df.date.dt.to_period("Q").astype(str).where(df.date.notna(), "날짜 없음")
    df["low"] = df.rating <= 3
    df["low12"] = df.rating <= 2

    sources = []
    for source, g in df.groupby("source", sort=False):
        sources.append(
            {
                "source": source,
                "how": SOURCES[source][1],
                "n": int(len(g)),
                "low_n": int(g.low.sum()),
                "low12_n": int(g.low12.sum()),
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
                "low12_n": int(g.low12.sum()),
                "mentions": {c: int(g.categories.map(lambda x: c in x).sum()) for c in CATEGORIES},
            }
        )
    return {
        "method": "수집 리뷰 기록 전체의 키워드 규칙 분류 (AI 아님, 사람 검증 전). 같은 문구도 별개 기록일 수 있어 문구만으로 제외하지 않음",
        "raw_rows": int(raw_n if raw_n is not None else len(df)),
        "collected_rows": int(len(df)),
        "sources": sources,
        "cells": cells,
    }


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
    print(f"수집 리뷰 기록 {len(df)}행 전체 집계 -> artifacts/review_aggregates.json")
    for s in result["sources"]:
        print(f"  {s['source']}: {s['n']}건")
    for c in CATEGORIES:
        print(f"  {c}: {sum(cell['mentions'][c] for cell in result['cells'])}")
    if "--label-sample" in sys.argv:
        label_sample(df)


if __name__ == "__main__":
    main()
