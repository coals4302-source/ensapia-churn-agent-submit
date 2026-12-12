"""제출용 새 저장소 만들기: 기록을 가져오지 않고, 원문·키·경로·개인정보가 있으면 검증이 실패한다."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("export_clean_repo", ROOT / "scripts" / "export_clean_repo.py")
exp = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(ROOT))
spec.loader.exec_module(exp)

SECRET_REVIEW = "비밀리뷰문장입니다 현질 유도가 너무 심해서 정말 그만두려고 합니다 끝까지"


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.com", *args], cwd=cwd,
                          capture_output=True, text=True, encoding="utf-8", check=True).stdout


@pytest.fixture
def src(tmp_path):
    repo = tmp_path / "src"
    (repo / "data").mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    (repo / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (repo / ".gitignore").write_text("data/logs/\n", encoding="utf-8")
    (repo / "data" / "inquiries.csv").write_text("id,text,source\n1,가상 문의입니다,가상 예시 문의\n", encoding="utf-8")
    pd.DataFrame({"store": "gp", "device": "p", "rating": [1], "date": ["2026-01-01"], "helpful": [0],
                  "text": [SECRET_REVIEW]}).to_csv(repo / "data" / "googleplay_reviews.csv", index=False)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "old history with raw review")
    (repo / "data" / "logs").mkdir()
    (repo / "data" / "logs" / "decisions.jsonl").write_text("{}\n", encoding="utf-8")  # .gitignore 대상
    return repo


def do_export(src, tmp_path, **kw):
    return exp.export(src, tmp_path / "out", "ENSAPIA Team", "noreply@example.com", "Initial commit", **kw)


def test_clean_export_has_one_commit_no_raw_reviews_and_passes(src, tmp_path):
    r = do_export(src, tmp_path)
    out = tmp_path / "out"
    assert r["findings"] == [], r["findings"]
    assert r["commits"] == "1" and r["fingerprint"] > 0
    assert not (out / "data" / "googleplay_reviews.csv").exists()
    assert not (out / "data" / "logs").exists()
    assert (out / "app.py").exists() and (out / "data" / "inquiries.csv").exists()
    assert git(out, "remote").strip() == ""
    assert git(out, "log", "--format=%ae").strip() == "noreply@example.com"
    assert SECRET_REVIEW[:12] not in git(out, "log", "--all", "-p")


def test_export_does_not_reuse_old_history(src, tmp_path):
    do_export(src, tmp_path)
    assert "old history" not in git(tmp_path / "out", "log", "--all", "--format=%B")


@pytest.mark.parametrize("name, content, expect", [
    ("docs.md", "리뷰 인용: " + SECRET_REVIEW + "\n", "리뷰 원문"),
    ("cfg.py", "KEY = '" + "sk-ant-" + "api03-abcdefghijklmnopqrstuv'\n", "키 패턴"),
    ("notes.md", "경로 C:/" + "Users/someone/x 에서 실행" + chr(10), "로컬 절대경로"),
    ("who.md", "문의: someone.private@" + "gmail.com\n", "개인 이메일"),
    ("tel.md", "연락처 010-" + "1234-5678\n", "전화번호"),
])
def test_verification_fails_on_leaks(src, tmp_path, name, content, expect):
    (src / name).write_text(content, encoding="utf-8")
    r = do_export(src, tmp_path)
    assert any(expect in what for _, what in r["findings"]), r["findings"]


def test_verification_fails_on_review_csv_with_author_column(src, tmp_path):
    pd.DataFrame({"userName": ["홍길동"], "rating": [5], "text": ["좋아요"]}).to_csv(src / "data" / "other.csv", index=False)
    r = do_export(src, tmp_path)
    assert any("작성자 열" in what for _, what in r["findings"])
    assert any("리뷰 형태의 CSV" in what for _, what in r["findings"])


def test_verification_fails_on_notebook_outputs_and_non_synthetic_inquiries(src, tmp_path):
    (src / "nb.ipynb").write_text('{"cells": [{"outputs": [{"text": "x"}]}]}', encoding="utf-8")
    (src / "data" / "sample_inquiries.csv").write_text("id,text,source\n1,x,실제\n", encoding="utf-8")
    r = do_export(src, tmp_path)
    reasons = " ".join(what for _, what in r["findings"])
    assert "노트북" in reasons and "가상" in reasons


def test_allow_marks_a_reviewed_file(src, tmp_path, capsys):
    (src / "docs.md").write_text("인용: " + SECRET_REVIEW + "\n", encoding="utf-8")
    exp.ALLOW["docs.md"] = "사람이 확인함"
    try:
        r = do_export(src, tmp_path)
    finally:
        exp.ALLOW.clear()
    assert not [f for f in r["findings"] if f[0] == "docs.md"]


def test_refuses_destination_inside_source_or_non_empty(src, tmp_path):
    with pytest.raises(SystemExit):
        exp.export(src, src / "inside", "a", "noreply@example.com", "m")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x").write_text("x")
    with pytest.raises(SystemExit):
        do_export(src, tmp_path)


def test_script_never_touches_a_remote():
    code = (ROOT / "scripts" / "export_clean_repo.py").read_text(encoding="utf-8")
    for banned in ['"push"', '"remote", "add"', "'push'", "clone"]:
        assert banned not in code
