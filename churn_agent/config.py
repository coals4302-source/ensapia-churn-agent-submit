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

# 지원 수단(보상·혜택). "none"은 아무것도 하지 않는 기준.
# 앞 네 가지는 처음부터 있던 지원이고, 뒤 여덟 가지는 리뷰 불만에 맞춰 추가한 것이다 (churn_agent/rewards.py).
# 운영자 소통은 보상이 아니라 문의 답변 승인 흐름(agent.KIND_INQUIRY)이라 여기에 넣지 않는다.
CONTROL = "none"
SUPPORTS = [
    "exchange_ticket", "free_ticket", "outfit_rec", "friend_rec",
    "birthday_reward", "maintenance_comp", "happy_mission", "returning_happy",
    "veteran_reward", "newbie_reward", "ad_free_pass", "event_gacha_comp",
]
ARMS = [CONTROL] + SUPPORTS
SUPPORT_LABELS = {
    "none": "지원 없음",
    "exchange_ticket": "중복 아이템 교환권",
    "free_ticket": "무료 뽑기티켓",
    "outfit_rec": "코디 추천",
    "friend_rec": "친구 추천",
    "birthday_reward": "생일 해피 보상",
    "maintenance_comp": "점검 보상",
    "happy_mission": "일일 미션 해피",
    "returning_happy": "복귀 해피",
    "veteran_reward": "고인물 보상",
    "newbie_reward": "신규 유저 보상",
    "ad_free_pass": "광고·공지 팝업 제외권",
    "event_gacha_comp": "이벤트 가챠 보전",
}
# 과거 캠페인을 무작위로 배정할 때 '지원 없음'에 두는 비율 (나머지는 지원 12종이 똑같이 나눔)
CONTROL_SHARE = 0.20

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
# AI 토론 전용. Gemini API 공식 문서의 안정(Stable) 모델 코드. 화면·환경 변수로 바꿀 수 없다.
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODEL = "gemini-3.1-flash-lite"   # 주 모델이 500·503·504·404일 때 한 번만 쓰는 대체 모델 (둘 다 공식 문서 Stable, 구조화 출력·무료 등급 지원). 사용자가 고르지 못함
DEBATE_COOLDOWN_SECONDS = 30   # 한 세션에서 'AI 토론 시작'을 다시 누를 수 있기까지
DEBATE_DAILY_CAP = 30          # 서버 한 프로세스가 하루에 하는 실시간 토론 수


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
