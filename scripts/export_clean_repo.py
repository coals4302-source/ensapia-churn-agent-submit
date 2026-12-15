"""제출용 새 저장소 폴더를 만든다. 이전 기록(history)을 가져오지 않는다. 아무 곳에도 push 하지 않는다.

순서
1. 원본 작업 트리에서 추적 파일 + .gitignore 대상이 아닌 새 파일만 .git 없이 복사한다. 리뷰 원문 파일은 뺀다.
2. 새 폴더에서 git init (원본의 remote, 설정, history 를 어떤 형태로도 가져오지 않는다).
3. 첫 커밋 하나를 만든다.
4. 검증한다: 파일과 새 git 기록 모두에서 리뷰 원문, 작성자 필드가 있는 리뷰 CSV, 키 패턴, 로컬 절대경로,
   개인 이메일·전화번호를 찾는다. 하나라도 나오면 실패(종료 코드 1)이고 새 폴더는 올리면 안 된다.
5. push 는 이 스크립트가 하지 않는다. 소유자 확인 뒤 사람이 직접 한다.

실행 (임시 폴더에서 드라이런):
  python scripts/export_clean_repo.py --dest C:/Temp/ensapia-submit-dryrun
리뷰 원문이 이미 원본에서 지워졌다면 원문 일치 검사를 하려고 원문이 남은 체크아웃을 알려 준다:
  python scripts/export_clean_repo.py --dest ... --fingerprint-source C:/path/to/checkout-with-raw-reviews
  (그 체크아웃의 data/ 에서 읽기만 하고, 해시만 메모리에 둔다)
"""
import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 복사하지 않는 것: 리뷰 원문 파일과 실행 중 생기는 것
EXCLUDE = [
    "data/googleplay_reviews.csv", "data/appstore*.csv", "data/reviews_label_sample30.csv", "data/reviews.csv",
    "data/logs/*", "data/external/*", ".streamlit/secrets.toml", ".env", "*.pyc", "*__pycache__*", ".pytest_cache/*",
    ".venv*", ".ipynb_checkpoints/*", "*.log",
]
RAW_REVIEW_FILES = ["data/googleplay_reviews.csv", "data/appstore_reviews.csv", "data/appstore_kr_reviews.csv", "data/appstore_kr_rss.csv"]
TEXT_SUFFIXES = {".md", ".json", ".py", ".txt", ".csv", ".toml", ".ipynb", ".html", ".yml", ".yaml", ".sh", ".cfg", ".gitignore"}
WINDOW = 25
MAX_SCAN_BYTES = 6_000_000

AUTHOR_COLUMNS = {"author", "authorname", "author_name", "username", "user_name", "nickname", "reviewer", "reviewername",
                  "profile", "작성자", "닉네임", "userName".lower()}
KEY_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"), re.compile(r"AIza[0-9A-Za-z_-]{30,}"), re.compile(r"sk-[A-Za-z0-9]{32,}"),
    re.compile(r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*[\"'][A-Za-z0-9_\-]{24,}[\"']"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
]
PATH_PATTERNS = [re.compile(r"[A-Za-z]:[\\/]+(Users|Projects|Documents)[\\/]"), re.compile(r"/(Users|home)/[A-Za-z0-9._-]+/")]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ALLOWED_EMAIL = re.compile(r"(@example\.|noreply@|@users\.noreply\.github\.com$|@(st|pytest)\.|^partner@seeso\.kr$)")  # partner@seeso.kr: 주최 측 계정(계획서에 적힘)
PHONE = re.compile(r"(?<!\d)(01[016789][-\s]?\d{3,4}[-\s]?\d{4}|\+82[-\s]?\d{1,2}[-\s]?\d{3,4}[-\s]?\d{4})(?!\d)")


def run(cmd, cwd, **kw):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", **kw)


def excluded(rel):
    rel = rel.replace("\\", "/")
    return any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(Path(rel).name, p) for p in EXCLUDE)


def source_files(src):
    out = run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], src)
    if out.returncode != 0:
        raise SystemExit(f"{src} 는 git 작업 트리여야 합니다: {out.stderr.strip()}")
    return sorted({p for p in out.stdout.split("\0") if p and (Path(src) / p).is_file()})


def norm(text):
    return " ".join(str(text).split())


def fingerprint_from(data_dir):
    """원문 리뷰에서 25자 구간의 해시 집합. 원문 자체는 메모리에서도 바로 버린다."""
    import pandas as pd
    hashes = set()
    for name in ["googleplay_reviews.csv", "appstore_kr_reviews.csv", "appstore_kr_rss.csv", "appstore_reviews.csv"]:
        p = Path(data_dir) / name
        if not p.exists():
            continue
        df = pd.read_csv(p)
        texts = df["text"].fillna("").astype(str)
        if "title" in df.columns:
            texts = pd.concat([texts, df["title"].fillna("").astype(str)])
        for t in texts:
            t = norm(t)
            for i in range(0, max(len(t) - WINDOW + 1, 0)):
                hashes.add(hashlib.sha1(t[i:i + WINDOW].encode()).digest()[:8])
    return hashes


def has_fingerprint_hit(text, hashes):
    t = norm(text)
    return any(hashlib.sha1(t[i:i + WINDOW].encode()).digest()[:8] in hashes for i in range(0, max(len(t) - WINDOW + 1, 0)))


ALLOW = {}  # {경로: 이유}  --allow 로 받은, 사람이 확인하고 넘긴 파일


def scan_text(label, text, findings, hashes):
    for pat in KEY_PATTERNS:
        if pat.search(text):
            findings.append((label, "키 패턴"))
            break
    for pat in PATH_PATTERNS:
        if pat.search(text):
            findings.append((label, "로컬 절대경로"))
            break
    for m in EMAIL.finditer(text):
        if not ALLOWED_EMAIL.search(m.group(0)):
            findings.append((label, f"개인 이메일로 보이는 주소 ({m.group(0).split('@')[1]})"))
            break
    if PHONE.search(text):
        findings.append((label, "전화번호 형태"))
    if hashes and has_fingerprint_hit(text, hashes):
        if label.replace("\\", "/") in ALLOW:
            print(f"[허용] {label}: 리뷰 원문과 25자 이상 일치 — 사유: {ALLOW[label.replace(chr(92), '/')]}")
        else:
            findings.append((label, "리뷰 원문과 25자 이상 일치"))


def scan_structure(rel, path, findings):
    """파일 이름·구조로 보는 검사: 리뷰 CSV, 작성자 열, 노트북 출력, 캐시."""
    name = rel.replace("\\", "/")
    if any(fnmatch.fnmatch(name, p) for p in EXCLUDE[:4]):
        findings.append((rel, "제외 대상 리뷰 원문 파일이 들어 있음"))
    if "__pycache__" in name or name.startswith((".pytest_cache", ".venv")):
        findings.append((rel, "캐시·가상환경"))
    if path.suffix == ".csv" and path.stat().st_size < MAX_SCAN_BYTES:
        import pandas as pd
        try:
            header = pd.read_csv(path, nrows=0).columns
        except Exception:  # noqa: BLE001
            return
        lowered = {c.lower().replace(" ", "") for c in header}
        if lowered & AUTHOR_COLUMNS:
            findings.append((rel, f"작성자 열: {sorted(lowered & AUTHOR_COLUMNS)}"))
        if {"text", "rating"} <= lowered:
            rows = sum(1 for _ in open(path, encoding="utf-8", errors="ignore")) - 1
            if rows > 0:
                findings.append((rel, f"리뷰 형태의 CSV(text+rating 열, {rows}행)"))
        # 문장 길이의 문자열이 든 열: 원문이 숨어 있을 수 있는 곳 (경고가 아니라 확인용으로만 기록)
    if path.suffix == ".ipynb":
        try:
            nb = json.loads(path.read_text(encoding="utf-8"))
            if any(c.get("outputs") for c in nb.get("cells", [])):
                findings.append((rel, "노트북 실행 결과(outputs)가 들어 있음"))
        except json.JSONDecodeError:
            findings.append((rel, "읽을 수 없는 노트북"))


def check_synthetic_inquiries(dest, findings):
    p = Path(dest) / "data" / "sample_inquiries.csv"
    if p.exists():
        import pandas as pd
        df = pd.read_csv(p)
        if "source" not in df.columns or df.source.nunique() != 1 or "가상" not in str(df.source.iloc[0]):
            findings.append(("data/sample_inquiries.csv", "모든 행이 '가상' 문의로 표시되어 있지 않음"))


def verify(dest, hashes=None, expect_author_email=None):
    """(findings, info). findings 가 비어 있어야 통과."""
    dest = Path(dest)
    findings, info = [], {}
    files = [p for p in dest.rglob("*") if p.is_file() and ".git" not in p.relative_to(dest).parts]
    info["files"] = len(files)
    for p in files:
        rel = str(p.relative_to(dest))
        scan_structure(rel, p, findings)
        if (p.suffix in TEXT_SUFFIXES or p.name.startswith(".")) and p.stat().st_size < MAX_SCAN_BYTES:
            scan_text(rel, p.read_text(encoding="utf-8", errors="ignore"), findings, hashes)
        elif p.stat().st_size >= MAX_SCAN_BYTES:
            info.setdefault("skipped_large", []).append(rel)
    check_synthetic_inquiries(dest, findings)

    # 새 git 기록: 커밋 하나, remote 없음, 작성자 이메일, 기록 안의 내용
    commits = run(["git", "rev-list", "--all", "--count"], dest).stdout.strip()
    info["commits"] = commits
    if commits != "1":
        findings.append(("git", f"커밋이 {commits}개 (1개여야 함)"))
    if run(["git", "remote"], dest).stdout.strip():
        findings.append(("git", "remote 가 설정되어 있음"))
    emails = set(run(["git", "log", "--all", "--format=%ae%n%ce"], dest).stdout.split())
    if expect_author_email and emails != {expect_author_email}:
        findings.append(("git", f"커밋 작성자 이메일이 예상과 다름: {sorted(emails)}"))
    for e in emails:
        if not ALLOWED_EMAIL.search(e):
            findings.append(("git", f"커밋 작성자가 개인 이메일로 보임: {e.split('@')[1]}"))
    history = run(["git", "log", "--all", "-p", "--no-color", "--format=%B"], dest).stdout
    scan_text("git 기록", history[:60_000_000], findings, hashes)
    names = run(["git", "log", "--all", "--name-only", "--format="], dest).stdout.split("\n")
    for n in set(names):
        if n and any(fnmatch.fnmatch(n, p) for p in EXCLUDE[:4]):
            findings.append(("git 기록", f"리뷰 원문 파일 이름이 기록에 있음: {n}"))
    return findings, info


def export(src, dest, author_name, author_email, message, fingerprint_source=None):
    src, dest = Path(src).resolve(), Path(dest).resolve()
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} 가 비어 있지 않습니다. 새 폴더 이름을 주세요.")
    if src in dest.parents or dest == src:
        raise SystemExit("대상 폴더는 원본 작업 트리 밖에 있어야 합니다.")
    copied, skipped = 0, []
    for rel in source_files(src):
        if excluded(rel):
            skipped.append(rel)
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, target)
        copied += 1
    env_user = ["-c", f"user.name={author_name}", "-c", f"user.email={author_email}", "-c", "commit.gpgsign=false"]
    for cmd in (["git", "init", "-q", "-b", "main"], ["git", "add", "-A"]):
        r = run(cmd, dest)
        if r.returncode:
            raise SystemExit(r.stderr)
    # 사용자 환경의 GIT_AUTHOR_* 가 -c 설정을 덮어쓰지 못하게 같은 값으로 맞춘다 (개인 이름·이메일이 기록에 남지 않게)
    env = {**os.environ, "GIT_AUTHOR_NAME": author_name, "GIT_AUTHOR_EMAIL": author_email,
           "GIT_COMMITTER_NAME": author_name, "GIT_COMMITTER_EMAIL": author_email}
    r = run(["git", *env_user, "commit", "-q", "-m", message], dest, env=env)
    if r.returncode:
        raise SystemExit(r.stderr)

    fp_dir = Path(fingerprint_source) / "data" if fingerprint_source else src / "data"
    hashes = fingerprint_from(fp_dir)
    findings, info = verify(dest, hashes or None, author_email)
    return {"dest": dest, "copied": copied, "skipped": skipped, "fingerprint": len(hashes), "findings": findings, **info}


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT))
    ap.add_argument("--dest", required=True, help="새로 만들 폴더 (원본 밖, 비어 있어야 함)")
    ap.add_argument("--author-name", default="ENSAPIA Team")
    ap.add_argument("--author-email", default="noreply@example.com", help="개인 이메일을 쓰지 않는다")
    ap.add_argument("--message", default="Initial commit")
    ap.add_argument("--allow", action="append", default=[], metavar="경로=사유",
                    help="사람이 확인하고 넘기는 원문 일치 파일 (여러 번 가능). 사유가 출력에 남는다")
    ap.add_argument("--fingerprint-source", help="리뷰 원문 CSV가 남아 있는 체크아웃 (원문 일치 검사용, 읽기만 함)")
    args = ap.parse_args(argv)
    for item in args.allow:
        path, _, why = item.partition("=")
        if not why:
            raise SystemExit("--allow 는 경로=사유 형식이어야 합니다")
        ALLOW[path] = why
    result = export(args.src, args.dest, args.author_name, args.author_email, args.message, args.fingerprint_source)
    print(f"복사 {result['copied']}개, 제외 {len(result['skipped'])}개: {', '.join(result['skipped'][:12])}")
    print(f"원문 일치 검사용 지문 {result['fingerprint']:,}개" + ("" if result["fingerprint"] else
          " (원문 파일이 없어 건너뜀: --fingerprint-source 로 알려 주세요)"))
    print(f"새 폴더: {result['dest']} · 파일 {result['files']}개 · 커밋 {result['commits']}개")
    if result.get("skipped_large"):
        print("크기가 커서 내용 검사를 건너뜀(구조 검사만):", ", ".join(result["skipped_large"]))
    for where, what in result["findings"]:
        print(f"[FAIL] {where}: {what}")
    print("\n검증:", "통과 — push 는 소유자 확인 뒤 사람이 직접 합니다 (이 스크립트는 push 하지 않음)"
          if not result["findings"] else f"실패 {len(result['findings'])}건 — 이 폴더를 올리지 마세요")
    return 1 if result["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
