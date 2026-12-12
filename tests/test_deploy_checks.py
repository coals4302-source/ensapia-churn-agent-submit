"""배포 점검(preflight)과 재현성 점검 스크립트."""
import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def test_preflight_passes_without_any_api_key():
    rows = load_script("preflight").run_checks(ROOT)
    assert not [r for r in rows if r[0] == "FAIL"], [r for r in rows if r[0] == "FAIL"]
    assert any(r[1].startswith("views.batch_approval") for r in rows)


def test_requirements_stay_installable_on_korean_windows():
    """requirements.txt 에 ASCII 가 아닌 글자가 있으면 Windows(cp949)에서 pip install -r 가 실패한다."""
    (ROOT / "requirements.txt").read_bytes().decode("ascii")


def test_preflight_detects_missing_files_heavy_requirements_and_keys(tmp_path):
    pre = load_script("preflight")
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    (tmp_path / "requirements.txt").write_text("streamlit\ntorch>=2\n", encoding="utf-8")
    rows = pre.run_checks(tmp_path)
    failed = {r[1] for r in rows if r[0] == "FAIL"}
    assert "artifacts/predictions.csv" in failed
    assert "requirements.txt 가볍게 유지" in failed
    assert pre.main.__name__ == "main"


def test_preflight_key_pattern_catches_real_looking_keys():
    pre = load_script("preflight")
    assert pre.KEY_PATTERN.search("key = '" + "sk-ant-" + "api03-abcdefghijklmnop" + "'")  # 저장소에 키 모양 문자열을 남기지 않는다
    assert not pre.KEY_PATTERN.search("ANTHROPIC_API_KEY = ''")


def test_synthetic_data_generator_is_deterministic_and_matches_committed_files():
    rows = load_script("check_reproducibility").check_generator(ROOT)
    assert all(ok for _, ok in rows), [t for t, ok in rows if not ok]


def test_artifacts_are_consistent_with_the_data():
    rows = load_script("check_reproducibility").check_artifacts(ROOT)
    assert all(ok for _, ok in rows), [t for t, ok in rows if not ok]
