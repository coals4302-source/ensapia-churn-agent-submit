"""Compare W13's primary labels with the current rules. Print aggregates only."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from churn_agent.review_rules import CATEGORIES, classify


NO_MATCH = "해당 없음"
LABELS = [*CATEGORIES, NO_MATCH]


def read_column(path, column):
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not {"review_id", column}.issubset(rows.fieldnames or ()):
            raise ValueError
        for row in rows:
            key, value = row["review_id"], row[column]
            if not key or not value or key in values:
                raise ValueError
            values[key] = value
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("reviews", type=Path)
    args = parser.parse_args()
    try:
        labels = read_column(args.labels, "label_reason")
        reviews = read_column(args.reviews, "text")
        labels = {
            key: "콘텐츠 부족" if value == "할 것 부족" else value
            for key, value in labels.items()
        }
        if len(labels) != 30 or not labels.keys() <= reviews.keys():
            raise ValueError
        if not set(labels.values()) <= set(LABELS):
            raise ValueError
    except (OSError, ValueError, csv.Error):
        parser.exit(2, "W13 라벨과 로컬 리뷰 파일의 형식, 범주 및 ID를 확인하세요.\n")

    pairs = Counter(
        (label, (classify(reviews[key]) or [NO_MATCH])[0])
        for key, label in labels.items()
    )
    n = len(labels)
    agreed = sum(pairs[label, label] for label in LABELS)
    print(f"실제 스토어 리뷰 고정 표본 n={n} | 일치 {agreed}/{n} ({agreed / n:.1%})")
    print("| AI 주 라벨 | 지지 | 규칙 예측 | 일치 | 불일치 규칙 예측 | 정밀도 | 재현율 |")
    print("| --- | ---: | ---: | ---: | --- | ---: | ---: |")
    for label in LABELS:
        support = sum(pairs[label, pred] for pred in LABELS)
        predicted = sum(pairs[actual, label] for actual in LABELS)
        agreed = pairs[label, label]
        confusion = ", ".join(
            f"{pred} {pairs[label, pred]}" for pred in LABELS
            if pred != label and pairs[label, pred]
        )
        precision = recall = "—"
        if support >= 5:
            precision = f"{agreed / predicted:.1%} (n={predicted})" if predicted else "— (n=0)"
            recall = f"{agreed / support:.1%} (n={support})"
        print(
            f"| {label} | {support} | {predicted} | {agreed} | {confusion or '—'} "
            f"| {precision} | {recall} |"
        )


if __name__ == "__main__":
    main()
