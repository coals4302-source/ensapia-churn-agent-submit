"""앱과 학습 코드가 함께 쓰는 상수. 무거운 패키지를 import 하지 않는다."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SYNTH_DIR = DATA_DIR / "synthetic"
EXTERNAL_DIR = DATA_DIR / "external"
LOG_DIR = DATA_DIR / "logs"
ARTIFACT_DIR = ROOT / "artifacts"

SEED = 42
N_USERS = 5000
N_WEEKS = 8
CHURN_WINDOW_DAYS = 14

DATA_NOTICE = "행동 데이터는 가상 데이터"

# 지원 수단. "none"은 아무것도 하지 않는 기준.
CONTROL = "none"
SUPPORTS = ["exchange_ticket", "free_ticket", "outfit_rec", "friend_rec"]
ARMS = [CONTROL] + SUPPORTS
SUPPORT_LABELS = {
    "none": "지원 없음",
    "exchange_ticket": "중복 아이템 교환권",
    "free_ticket": "무료 뽑기티켓",
    "outfit_rec": "코디 추천",
    "friend_rec": "친구 추천",
}

# 조기경보 등급: (이름, 위험도 하한)
GRADES = [("심각", 0.60), ("경고", 0.40), ("주의", 0.20), ("관심", 0.0)]
GRADE_ORDER = ["관심", "주의", "경고", "심각"]
GRADE_COLORS = {"관심": "#4c9a63", "주의": "#d3a21a", "경고": "#e0722b", "심각": "#c8362f"}
# 공정성 점검 등에서 "위험하다고 지목"한 것으로 보는 기준 (경고 이상)
FLAG_THRESHOLD = 0.40

CAUSE_LABELS = {
    "billing": "과금 부담",
    "currency": "재화 부족",
    "gacha": "뽑기 불만",
    "content": "콘텐츠 부족",
    "relationship": "관계",
    "operation": "운영 불만",
}

TENURE_GROUPS = ["가입 초기", "정착기", "장기 이용"]
SPEND_TIERS = ["무과금", "소액 과금", "고액 과금"]

LLM_MODEL = "claude-sonnet-5-5"


def grade_of(risk: float) -> str:
    for name, low in GRADES:
        if risk >= low:
            return name
    return "관심"


def tenure_group(days: float) -> str:
    if days <= 90:
        return TENURE_GROUPS[0]
    if days <= 365:
        return TENURE_GROUPS[1]
    return TENURE_GROUPS[2]
