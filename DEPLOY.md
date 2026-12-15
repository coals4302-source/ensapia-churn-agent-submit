# 배포 안내 (Streamlit Community Cloud)

화면은 모델을 학습하지 않고 `artifacts/`, `data/`에 저장된 결과만 읽습니다. 학습용 패키지(torch, econml, lightgbm, shap)는
`requirements-train.txt`에만 있고 배포용 `requirements.txt`에는 없습니다 (메모리 제한 약 1GB).
API 키가 없어도 모든 화면이 동작하며, 이때 글 분석과 메시지는 "미리 저장한 예시"라고 화면에 표시됩니다.

## 1. 배포 전 점검 (로컬, 새로 받은 폴더에서)

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
python scripts/preflight.py            # 필수 파일·패키지·키 유출 점검. 마지막 줄이 "배포 가능"이어야 함
python scripts/preflight.py --smoke    # (선택) 화면 10개를 한 번씩 열어 봄, 약 1분
python scripts/check_reproducibility.py  # (선택) 가상 데이터가 재현되는지, 저장된 결과가 데이터와 맞는지 (보고만 함)
python -m pytest -q                    # 전체 시험, API 키 불필요
streamlit run app.py                   # http://localhost:8501
```

- Windows 한국어 환경에서 `pip install -r`가 `cp949` 오류로 실패하면 `requirements.txt`에 한글이 들어간 것입니다
  (이 저장소는 ASCII만 쓰도록 고쳐 두었고 `tests/test_deploy_checks.py`가 지킵니다). 임시 우회: `PYTHONUTF8=1`.
- `preflight.py`의 FAIL은 반드시 고치고, WARN은 읽어 보고 넘어갑니다.

## 2. 제출용 저장소 만들기 (이전 기록을 가져오지 않음)

개발에 쓴 저장소의 과거 기록에 리뷰 원문이 있어, 그 저장소를 push하거나 clone해서 옮기지 않습니다. 최신 파일만 새 폴더로 복사해 첫 커밋 하나로 만듭니다. 이 제출용 저장소도 그렇게 만들었고, 아래는 다시 만들 때의 절차입니다.

```bash
# 1) 임시 폴더에서 드라이런 (아무 곳에도 올리지 않음)
python scripts/export_clean_repo.py --dest ../ensapia-submit-dryrun
# 리뷰 원문이 원본에서 이미 지워졌다면, 원문 일치 검사를 위해 원문이 남은 체크아웃을 알려 줍니다 (읽기만 함)
python scripts/export_clean_repo.py --dest ../ensapia-submit-dryrun --fingerprint-source ../checkout-with-raw-reviews
```

마지막 줄이 "검증: 통과"여야 합니다. 실패하면 어느 파일의 무엇인지 출력됩니다. 통과한 폴더에서만, 소유자가 신호를 준 뒤에 사람이 직접:

```bash
cd ../ensapia-submit-dryrun
git remote add origin <제출용 저장소 주소>
git push -u origin main
```

그다음 `partner@seeso.kr`를 협업자로 초대합니다. 스크립트는 push하지 않습니다.

## 3. Streamlit Community Cloud에서 배포

1. https://share.streamlit.io 에 GitHub 계정으로 로그인 → **Create app** → **Deploy a public app from GitHub**.
2. 입력값: Repository `<계정>/<저장소>`, Branch `main`, **Main file path: `app.py`**, Python **3.12** (Advanced settings).
3. (선택) **Advanced settings → Secrets**에 아래를 넣습니다. 없어도 저장된 예시로 동작합니다.
   ```toml
   ANTHROPIC_API_KEY = "여기에 키"   # Claude: 문의·리뷰 분석, 메시지 초안, 문구 검수
   GEMINI_API_KEY = "여기에 키"      # Gemini(gemini-3.5-flash-lite): AI 토론
   ```
   키는 저장소에 올리지 않고 채팅에도 붙여 넣지 않습니다. 로컬에서는 환경변수 `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` 또는 `.streamlit/secrets.toml`(`.gitignore` 대상)에 둡니다.
4. **Deploy**를 누르고 첫 빌드(1~3분)를 기다립니다.

## 4. 배포 후 확인 (휴대폰 포함)

- [ ] 모든 화면 위나 옆에 "행동 데이터는 가상 데이터" 문구가 보인다
- [ ] 목록 → 상세 → 에이전트 실행 → 승인 → 이용자 화면(위험 점수·등급이 안 보임)이 끝까지 된다
- [ ] 위기 신호 이용자(문의·리뷰 분석 화면 맨 위 빨간 상자)는 에이전트 실행에서 추천·메시지·승인 버튼 없이 멈춘다
- [ ] **묶음 승인**: 처음 열 때 몇 초 걸린 뒤 묶음이 보이고, 위기 이용자가 묶음에 없다. 승인하면 처리 기록에 이용자별로 남는다
- [ ] API 키가 없으면 글 분석·메시지·AI 토론에 "미리 저장한 예시" 표시가 있다
- [ ] 휴대폰 브라우저에서 같은 주소가 열리고 가로 스크롤이 없다 (**아직 확인하지 않음**)

## 알아둘 점

- Community Cloud의 파일 시스템은 임시라서, 담당자 결정 기록과 회고 기록(`data/logs/`)은 앱이 재시작되면 사라질 수 있습니다.
  데모에는 충분합니다. 영구 보관이 필요하면 외부 저장소 연동이 필요합니다.
- 묶음 승인은 처음 열 때 이용자를 하나씩 분석해 묶습니다. 기본 규칙에서 경고 이상 전체는 1,832명입니다. 같은 조건으로 다시 열면 캐시를 사용합니다.
  앱이 느려지면 **Manage app → Reboot**.
- 실제 API 키는 배포 앱에서 Claude 메시지 초안 작성과 문의·리뷰 분석 화면의 연결 표시를 확인했습니다. 그 밖의 실시간 AI 기능은 확인하지 않았습니다.
  AI 토론은 Gemini로 바꿨고(키 없이 시험으로 확인: 키 없음·오류·하루 한도(프로세스당 30회)·세션 30초 대기 시 저장된 예시로 동작), 실제 호출은 키를 넣은 뒤 화면에서 확인해야 합니다.
  AI 토론에는 가상 데이터를 집계한 수치만 보내고 이용자 정보·리뷰 원문은 보내지 않습니다.
  발표 전에 글 분석, 메시지 검수, AI 토론을 키를 넣고 한 번씩 확인하세요.
