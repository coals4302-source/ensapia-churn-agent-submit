"""리뷰 집계: 중복 제거 규칙과 저장소에 들어 있는 집계 파일의 정합성. 시험용 문장은 모두 지어낸 것이다."""
from collections import defaultdict

import pandas as pd

from churn_agent.data import load_json
from ml.build_review_aggregates import aggregate, dedupe, dedupe_key


def test_dedupe_key_ignores_case_width_punctuation_and_spaces():
    assert dedupe_key("Hello,  World!") == dedupe_key("ＨＥＬＬＯ world")
    assert dedupe_key("해피가 부족해요!!") == dedupe_key("해피가  부족해요 ㅠ".replace("ㅠ", ""))


def test_dedupe_keeps_first_occurrence_across_sources():
    df = pd.DataFrame({
        "source": ["Google Play", "App Store 한국", "Google Play", "App Store 한국"],
        "rating": [1, 5, 2, 4],
        "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]),
        "text": ["가짜 글 하나", "가짜 글 하나!", "가짜 글 둘", "다른 가짜 글"],
    })
    out = dedupe(df)
    assert list(out.text) == ["가짜 글 하나", "가짜 글 둘", "다른 가짜 글"]
    assert list(out.source) == ["Google Play", "Google Play", "App Store 한국"]


def test_aggregate_counts_low_and_low12():
    df = pd.DataFrame({
        "source": ["Google Play"] * 3,
        "rating": [1, 3, 5],
        "date": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01"]),
        "text": ["가짜 하나", "가짜 둘", "가짜 셋"],
    })
    agg = aggregate(df, raw_n=4)
    s = agg["sources"][0]
    assert (s["n"], s["low_n"], s["low12_n"]) == (3, 2, 1)
    assert agg["raw_rows"] == 4 and agg["unique_rows"] == 3


def test_committed_aggregate_is_consistent():
    data = load_json("review_aggregates.json")
    assert data["unique_rows"] == sum(s["n"] for s in data["sources"]) == sum(c["n"] for c in data["cells"])
    assert data["raw_rows"] >= data["unique_rows"]
    assert sum(s["low12_n"] for s in data["sources"]) == sum(c["low12_n"] for c in data["cells"])
    per_source = defaultdict(int)
    for c in data["cells"]:
        per_source[c["source"]] += c["n"]
    assert per_source == {s["source"]: s["n"] for s in data["sources"]}
    assert (data["unique_rows"], data["raw_rows"]) == (1280, 1334)
    assert {s["source"]: s["n"] for s in data["sources"]} == {"Google Play": 914, "App Store 한국": 338, "App Store 미국": 28}
    low = [c for c in data["cells"] if c["low"]]
    n = sum(c["n"] for c in low)
    assert n == 430
    share = {k: sum(c["mentions"][k] for c in low) / n for k in low[0]["mentions"]}
    assert round(share["재화 부족"], 3) == 0.230 and round(share["콘텐츠 부족"], 3) == 0.179
    assert round(share["과금 부담"], 3) == 0.167
