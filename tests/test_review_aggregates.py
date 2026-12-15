"""리뷰 집계: 반복 문구 보존과 집계 파일 정합성. 시험용 문장은 모두 지어낸 것이다."""
from collections import defaultdict

import pandas as pd

from churn_agent.data import load_json
from ml.build_review_aggregates import aggregate, load_merged


def test_merged_loader_keeps_same_text_as_separate_records(tmp_path):
    path = tmp_path / "reviews.csv"
    pd.DataFrame({
        "store": ["Google Play", "Google Play", "App Store"],
        "country": ["kr", "kr", "us"],
        "rating": [1, 1, 5],
        "date": ["2026-01-01", "2026-02-01", "2026-03-01"],
        "title": ["", "", ""],
        "text": ["가짜 글 하나", "가짜 글 하나", "가짜 글 둘"],
        "duplicate": ["N", "Y", "N"],
    }).to_csv(path, index=False)
    out = load_merged(path)
    assert len(out) == 3
    assert list(out.source) == ["Google Play", "Google Play", "App Store 미국"]
    assert out.text.iloc[0] == out.text.iloc[1]


def test_aggregate_counts_low_and_low12():
    df = pd.DataFrame({
        "source": ["Google Play"] * 3,
        "rating": [1, 3, 5],
        "date": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01"]),
        "text": ["가짜 하나", "가짜 둘", "가짜 셋"],
    })
    agg = aggregate(df)
    s = agg["sources"][0]
    assert (s["n"], s["low_n"], s["low12_n"]) == (3, 2, 1)
    assert agg["raw_rows"] == agg["collected_rows"] == 3


def test_committed_aggregate_is_consistent():
    data = load_json("review_aggregates.json")
    assert data["collected_rows"] == sum(s["n"] for s in data["sources"]) == sum(c["n"] for c in data["cells"])
    assert data["raw_rows"] == data["collected_rows"]
    assert sum(s["low12_n"] for s in data["sources"]) == sum(c["low12_n"] for c in data["cells"])
    per_source = defaultdict(int)
    for c in data["cells"]:
        per_source[c["source"]] += c["n"]
    assert per_source == {s["source"]: s["n"] for s in data["sources"]}
    assert data["collected_rows"] == 1334
    assert {s["source"]: s["n"] for s in data["sources"]} == {"Google Play": 958, "App Store 한국": 348, "App Store 미국": 28}
    low = [c for c in data["cells"] if c["low"]]
    n = sum(c["n"] for c in low)
    assert n == 431
    share = {k: sum(c["mentions"][k] for c in low) / n for k in low[0]["mentions"]}
    assert round(share["재화 부족"], 3) == 0.230 and round(share["콘텐츠 부족"], 3) == 0.179
    assert round(share["과금 부담"], 3) == 0.167
