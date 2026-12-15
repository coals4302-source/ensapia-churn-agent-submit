"""지원(보상) 카탈로그: 대응 불만, 타깃 원인, 대상 조건, 비용 가정.

**모든 금액과 효과는 가정값이다.** 가상 데이터에서 정한 값이며 실제 효과가 아니다.
해피 1 = 약 0.55원 (뽑기 900해피 = 티켓 500원 가정). 실제 비용·수량은 운영팀이 확인해야 한다.

- 대상 조건은 행동 로그에서 만든 특징값(ml/features.py)으로만 판단한다. 앱은 대상이 아닌 이용자에게 추천하지 않는다.
- 운영자 소통은 보상이 아니라 문의 답변 승인 흐름이다. 답변 대기일은 위험 입력이자 '대응' 항목이다.
"""
HAPPY_WON = 0.55
POPUP_HEAVY = 16          # 최근 2주 공지·광고 팝업 노출이 이 이상이면 제외권 대상
EVENT_COUNT_DROP = 0.50   # 이벤트 뽑기 횟수가 직전 4주 평균보다 이 비율 이상 줄면 보전 대상
EVENT_RATE_DROP = 0.15    # 이벤트 확률 체감이 직전 4주 평균보다 이만큼 이상 낮아져도 대상
LATE_REPLY_DAYS = 14      # 문의 답변 대기가 이 일수 이상이면 사과 문구가 들어간 기본 답변 초안을 쓴다
VETERAN_DAYS = 365
NEWBIE_DAYS = 90
# 복귀 해피: 관측 기간 중 가장 길었던 비접속 일수 -> 해피 수량 (수량 정책, 아래 returning_happy_amount)
RETURN_TIERS = [(30, 1200, "대"), (14, 600, "중"), (7, 300, "소")]


def returning_happy_amount(gap_days):
    """비접속 기간에 비례하는 해피 수량. 7일 미만은 대상이 아니다 (0)."""
    for days, amount, _ in RETURN_TIERS:
        if gap_days >= days:
            return amount
    return 0


def returning_happy_tier(gap_days):
    for days, _, name in RETURN_TIERS:
        if gap_days >= days:
            return name
    return None


def _g(row, key):
    return float(row[key])


ELIGIBLE = {
    "exchange_ticket": lambda r: True,
    "free_ticket": lambda r: True,
    "outfit_rec": lambda r: True,
    "friend_rec": lambda r: True,
    "birthday_reward": lambda r: _g(r, "birthday_in_14d") >= 1,
    "maintenance_comp": lambda r: _g(r, "maint_hours_recent") >= 1,
    "happy_mission": lambda r: True,
    "returning_happy": lambda r: _g(r, "idle_gap_max") >= RETURN_TIERS[-1][0],
    "veteran_reward": lambda r: _g(r, "tenure_days") >= VETERAN_DAYS,
    "newbie_reward": lambda r: _g(r, "tenure_days") <= NEWBIE_DAYS,
    "ad_free_pass": lambda r: _g(r, "notice_popups_recent") >= POPUP_HEAVY,
    "event_gacha_comp": lambda r: (_g(r, "event_gacha_drop") >= EVENT_COUNT_DROP
                                   or _g(r, "event_rate_drop") >= EVENT_RATE_DROP),
}


def eligible(support, features_row):
    """features_row: ml/features.py 특징값 한 행(Series 또는 dict)."""
    return bool(ELIGIBLE[support](features_row))


def eligible_supports(features_row, supports):
    return [s for s in supports if eligible(s, features_row)]


# 카탈로그: 앱·문서·시험이 함께 쓴다. cost는 1명에게 줄 때의 비용 가정(원).
CATALOG = {
    "exchange_ticket": dict(
        content="중복 아이템 교환권", complaint="뽑기 중복이 많다", cause="gacha",
        target="누구나 (효과는 뽑기 불만이 클수록 큼)", cost=300, cost_note="가정값"),
    "free_ticket": dict(
        content="무료 뽑기티켓", complaint="과금 유도·재화 부족", cause="billing",
        target="누구나 (뽑기에 지친 이용자에게는 역효과 가능)", cost=500, cost_note="가정값"),
    "outfit_rec": dict(
        content="가진 아이템으로 꾸미는 코디 추천 (안내)", complaint="재화 부족·할 것 부족", cause="currency",
        target="누구나", cost=50, cost_note="가정값"),
    "friend_rec": dict(
        content="취향이 비슷한 이웃 방 추천 (안내)", complaint="친구가 없다·교류 부족", cause="relationship",
        target="누구나 (신규에게 효과 큼)", cost=50, cost_note="가정값"),
    "birthday_reward": dict(
        content="생일 주간 접속 시 해피 600 (약 330원)", complaint="운영진이 이용자에게 관심이 없다·재화 부족",
        cause="operation", target="생일 등록 이용자 중 생일이 2주 이내 (birthday_in_14d)", cost=330,
        cost_note="600해피 x 0.55"),
    "maintenance_comp": dict(
        content="점검 1시간당 해피 100, 최대 500 (약 55~280원)", complaint="점검이 잦고 보상이 적다",
        cause="operation", target="최근 4주에 점검 시간을 겪은 이용자 (maint_hours_recent >= 1)", cost=165,
        cost_note="평균 3시간 가정, 300해피"),
    "happy_mission": dict(
        content="일일 미션(출석·친구 방문 3회·플리마켓 1회) 완료 시 해피 50/일, 주간 상한 300 (최대 약 165원/주)",
        complaint="해피를 얻을 방법이 부족하다", cause="currency", target="누구나 (미션을 이미 많이 하면 효과 작음)",
        cost=165, cost_note="주간 상한 300해피"),
    "returning_happy": dict(
        content="복귀 해피(비접속 기간 비례): 7~13일 300 / 14~29일 600 / 30일+ 1,200해피 (약 165/330/660원)",
        complaint="오래 쉬었다 돌아오면 따라잡기 힘들다·재화 부족", cause="currency",
        target="관측 8주 중 7일 이상 접속하지 않은 구간이 있던 이용자 (idle_gap_max >= 7)", cost=330,
        cost_note="중간 구간 600해피. 실제 비용은 구간별로 계산 (returning_happy_amount)"),
    "veteran_reward": dict(
        content="월 1회 슈퍼레어 티켓 1장 + 한정 코디 (티켓 800원 가정)", complaint="오래 해서 할 것이 없다·뽑기 불만",
        cause="content", target="가입 365일 이상", cost=800, cost_note="한정 코디 비용은 0으로 가정"),
    "newbie_reward": dict(
        content="가입 90일 이하, 7일 출석 시 뽑기 티켓 2장 + 확률UP 티켓 1장 (약 1,600원)",
        complaint="초반에 재화가 부족하고 뽑기가 안 나온다", cause="currency",
        target="가입 90일 이하", cost=1600, cost_note="확률UP 티켓 600원 가정"),
    "ad_free_pass": dict(
        content="24시간 광고·공지 팝업 제외권 1장 (20원 가정)", complaint="팝업·광고가 많고 과금 유도처럼 느껴진다",
        cause="billing", target="최근 2주 팝업 노출이 많은 이용자 (notice_popups_recent >= 16)", cost=20,
        cost_note="가정값"),
    "event_gacha_comp": dict(
        content="이벤트 뽑기 티켓 1~2장 (장당 500원)", complaint="이벤트 가챠 횟수·확률이 줄었다", cause="gacha",
        target="이벤트 뽑기 횟수가 직전 4주 평균보다 50% 이상 줄었거나 체감 확률이 0.15 이상 낮아진 이용자",
        cost=750, cost_note="평균 1.5장"),
}
UNIT_COST = {k: v["cost"] for k, v in CATALOG.items()}

# 보상이 아닌 '대응'과 앱 기능 제안
RESPONSES = {
    "inquiry_reply": "문의 먼저 답변: 기본 답변 초안을 운영자가 확인·승인하면 바로 답변 (agent.KIND_INQUIRY). "
                     "답변 대기일(inquiry_wait_days)이 길수록 사과 문구가 들어간 초안을 쓴다.",
}
FEATURE_PROPOSALS = {
    "notice_dismiss": "공지 '오늘 하루 안 보기' 버튼 (앱 기능 제안, 보상이 아님. 이 프로토타입에서는 구현·측정하지 않음)",
}
