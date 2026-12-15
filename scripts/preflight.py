"""배포 전 점검. API 키 없이 돈다. 실행: python scripts/preflight.py [--smoke]

필수 파일, 가벼운 requirements, 화면 모듈 import, 저장소에 키·비밀 파일이 없는지를 본다.
--smoke 를 주면 화면 9개 + 묶음 승인을 Streamlit AppTest 로 한 번씩 열어 본다(약 1분).
마지막 줄이 "배포 가능"이면 통과(종료 코드 0), 아니면 FAIL 항목을 고친다(종료 코드 1).
"""
import importlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "app.py", "requirements.txt", ".streamlit/config.toml",
    "data/example_outputs.json", "data/inquiry_templates.json", "data/sample_inquiries.csv", "data/memory_seed.csv",
    "data/synthetic/users.csv", "data/synthetic/weekly_logs.csv", "data/synthetic/truth.csv",
    "artifacts/predictions.csv", "artifacts/features.csv", "artifacts/shap_values.csv", "artifacts/shap_global.csv",
    "artifacts/effects.csv", "artifacts/effect_intervals.csv", "artifacts/lstm_weekly_risk.csv", "artifacts/lstm_curve.json",
    "artifacts/orange_metrics.json", "artifacts/hillstrom_metrics.json",
    "artifacts/review_aggregates.json", "artifacts/classifier_metrics.json", "artifacts/causal_metrics.json", "artifacts/sensitivity.csv",
]
IMPORTS = ["streamlit", "pandas", "numpy", "altair"]
FORBIDDEN_IN_REQUIREMENTS = ["torch", "econml", "lightgbm", "shap", "scikit-learn", "scipy"]  # 학습용: requirements-train.txt
VIEWS = ["risk_list", "detail", "agent_run", "batch_approval", "text_analysis", "history", "retrospective",
         "performance", "fairness_view", "user_screen"]
KEY_PATTERN = re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}|AIza[0-9A-Za-z_-]{30,}|sk-[A-Za-z0-9]{32,}")


def _tracked_files(root):
    out = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True, encoding="utf-8")
    if out.returncode != 0:
        return None
    return [line for line in out.stdout.splitlines() if line]


def run_checks(root=ROOT, smoke=False):
    """[(상태, 항목, 설명)] 상태: OK | WARN | FAIL"""
    root = Path(root)
    rows = []

    def add(status, name, detail=""):
        rows.append((status, name, detail))

    for m in IMPORTS:
        try:
            importlib.import_module(m)
            add("OK", f"import {m}")
        except Exception as e:  # noqa: BLE001
            add("FAIL", f"import {m}", str(e))
    try:
        importlib.import_module("anthropic")
        add("OK", "import anthropic", "키가 있으면 실시간 AI, 없으면 저장된 예시")
    except Exception:  # noqa: BLE001
        add("WARN", "import anthropic", "없어도 저장된 예시로 동작")

    try:
        importlib.import_module("google.genai")
        add("OK", "import google.genai", "GEMINI_API_KEY 가 있으면 실시간 AI 토론, 없으면 저장된 예시")
    except Exception:  # noqa: BLE001
        add("WARN", "import google.genai", "없어도 저장된 예시 토론으로 동작")

    for rel in REQUIRED_FILES:
        add("OK" if (root / rel).exists() else "FAIL", rel)

    req = root / "requirements.txt"
    if req.exists():
        raw = req.read_bytes()
        names = [re.split(r"[<>=!~\[ ]", l.strip(), 1)[0].lower() for l in raw.decode("utf-8").splitlines()
                 if l.strip() and not l.strip().startswith("#")]
        bad = [n for n in names if n in FORBIDDEN_IN_REQUIREMENTS]
        add("FAIL" if bad else "OK", "requirements.txt 가볍게 유지", f"학습용 패키지가 들어 있음: {bad}" if bad else "")
        try:
            raw.decode("ascii")
            add("OK", "requirements.txt ASCII", "")
        except UnicodeDecodeError:
            add("WARN", "requirements.txt 에 ASCII 가 아닌 글자",
                "Windows 한국어 환경에서 pip install -r 가 cp949 오류로 실패할 수 있음 (PYTHONUTF8=1 로 우회)")

    if (root / ".streamlit" / "secrets.toml").exists():
        tracked = _tracked_files(root)
        if tracked is not None and ".streamlit/secrets.toml" in tracked:
            add("FAIL", "secrets.toml 이 저장소에 올라가 있음")
        else:
            add("OK", "secrets.toml 은 로컬에만 있음 (.gitignore)")
    tracked = _tracked_files(root)
    if tracked is None:
        add("WARN", "git 추적 파일 검사", "git 저장소가 아니어서 키 패턴 검사를 건너뜀")
    else:
        leaked = []
        for rel in tracked:
            p = root / rel
            if p.suffix in {".png", ".jpg", ".pkl", ".pt", ".gif"} or not p.exists() or p.stat().st_size > 5_000_000:
                continue
            try:
                if KEY_PATTERN.search(p.read_text(encoding="utf-8", errors="ignore")):
                    leaked.append(rel)
            except OSError:
                pass
        add("FAIL" if leaked else "OK", "저장소에 API 키 형태의 문자열 없음", ", ".join(leaked))

    sys.path.insert(0, str(root))
    for v in VIEWS:
        try:
            importlib.import_module(f"views.{v}")
            add("OK", f"views.{v} import")
        except Exception as e:  # noqa: BLE001
            add("FAIL", f"views.{v} import", f"{type(e).__name__}: {e}")

    if smoke:
        from streamlit.testing.v1 import AppTest
        for v in VIEWS:
            at = AppTest.from_string(f"import sys; sys.path.insert(0, r'{root}')\nfrom views import {v}\n{v}.render()",
                                     default_timeout=180)
            at.run()
            add("FAIL" if at.exception else "OK", f"화면 열기 {v}",
                str(at.exception[0].value) if at.exception else "")
    return rows


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    argv = sys.argv[1:] if argv is None else argv
    rows = run_checks(smoke="--smoke" in argv)
    for status, name, detail in rows:
        print(f"[{status:<4}] {name}" + (f" — {detail}" if detail else ""))
    failed = [r for r in rows if r[0] == "FAIL"]
    print("\n결과:", "배포 가능" if not failed else f"필수 항목 {len(failed)}개 실패 - 위 FAIL 확인")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
