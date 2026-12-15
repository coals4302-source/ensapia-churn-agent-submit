"""포켓트윈을 가정한 가상 주차별 행동 로그 생성기 (5,000명 x 8주, 시드 고정).

구조
- 이용자마다 숨은 이탈 원인(과금 부담·재화 부족·뽑기 불만·콘텐츠 부족·관계·운영 불만)의 세기를 정한다.
- 원인과 참여도 하락이 1~8주차 행동 로그에 잡음과 함께 드러난다.
- 8주차가 끝난 시점에 과거 캠페인(없음 + 지원 4종)을 무작위 배정한다.
- 이후 14일 동안 한 번도 접속하지 않으면 이탈. 특징값은 1~8주차에서만 만들므로
  결과 구간의 정보가 섞이지 않는다.
- 지원별 진짜 효과(이탈 확률 감소폭)는 truth.csv에 따로 저장한다. 학습에는 쓰지 않고
  평가에만 쓴다.

실행: python -m ml.generate_data
"""
import numpy as np
import pandas as pd

from churn_agent import rewards
from churn_agent.config import ARMS, CHURN_WINDOW_DAYS, CONTROL_SHARE, N_USERS, N_WEEKS, SEED, SUPPORTS, SYNTH_DIR
from ml.features import build_features

# 처음 만든 지원 4종. 새 지원을 더해도 아래 난수 흐름은 그대로 두어 기존 로그와 이탈 잡음이 같게 한다.
OLD_ARMS = ["none", "exchange_ticket", "free_ticket", "outfit_rec", "friend_rec"]
# 새 로그 열과 새 지원 배정은 따로 만든 난수 흐름을 쓴다 (기존 열의 값을 바꾸지 않기 위해).
NEW_SEED_OFFSET = 101
MAINTENANCE_HOURS = {2: 2, 5: 4, 7: 3}  # 주차 -> 점검 시간 (가정)
BIRTHDAY_SHARE = 0.10  # 가상 분포 가정. 실제로는 2주 안에 생일인 비율이 이보다 훨씬 낮다(약 4%).

CAUSES = ["billing", "currency", "gacha", "content", "relationship", "operation"]
CAUSE_PREVALENCE = [0.21, 0.26, 0.20, 0.22, 0.20, 0.12]
NOISE_SD = 0.6


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def draw_users(rng, n):
    kind = rng.choice(3, size=n, p=[0.25, 0.35, 0.40])
    tenure = np.where(
        kind == 0,
        rng.integers(56, 91, n),
        np.where(kind == 1, rng.integers(91, 366, n), rng.integers(366, 2200, n)),
    )
    payer = rng.choice(3, size=n, p=[0.55, 0.32, 0.13])  # 무과금, 소액, 고액
    causes = {}
    for name, prev in zip(CAUSES, CAUSE_PREVALENCE):
        present = rng.random(n) < prev
        causes[name] = np.where(present, rng.uniform(0.55, 1.0, n), rng.beta(1.2, 8.0, n))
    # 무과금 이용자는 과금 부담이 약하게 나타난다.
    causes["billing"] = np.where(payer == 0, causes["billing"] * 0.5, causes["billing"])
    # 무과금 이용자는 재화(해피) 부족을 더 크게 느낀다.
    causes["currency"] = np.clip(causes["currency"] * np.where(payer == 0, 1.1, 0.9), 0, 1)
    # 장기 이용자일수록 할 것이 떨어졌다고 느끼는 경우가 조금 더 흔하다.
    causes["content"] = np.clip(causes["content"] * np.where(kind == 2, 1.1, 0.95), 0, 1)
    return tenure, payer, causes


def churn_logit(causes, engagement, decline, tenure):
    """지원이 없을 때의 이탈 로짓 (개인 잡음 제외)."""
    new_user = (tenure <= 90).astype(float)
    return (
        -3.30
        + 1.35 * causes["billing"]
        + 1.30 * causes["currency"]
        + 1.30 * causes["gacha"]
        + 1.30 * causes["content"]
        + 1.35 * causes["relationship"]
        + 1.20 * causes["operation"]
        - 1.8 * (engagement - 0.55)
        + 2.0 * decline
        + 0.35 * new_user
    )


def _dose(gap):
    """복귀 해피 수량이 클수록 효과가 커지되 수확 체감 (300 -> 0.7, 600 -> 1.0, 1200 -> 1.35)."""
    amount = np.array([rewards.returning_happy_amount(g) for g in gap], dtype=float)
    return np.where(amount > 0, np.sqrt(np.maximum(amount, 1) / 600.0), 0.0)


def support_shift(arm, causes, tenure, feat=None):
    """지원이 이탈 로짓을 바꾸는 양 (음수 = 이탈이 줄어듦). 이것이 '진짜 효과'의 원천.

    새 지원 8종의 대상 조건(feat)은 churn_agent/rewards.py 와 같다. 대상이 아닌 이용자의 효과는 0이다
    (실제로는 대상이 아니라 줄 수 없는 것). 모든 계수는 가정값이다.
    """
    n = len(tenure)
    new_user = tenure <= 90
    if arm == "none":
        return np.zeros(n)
    if arm == "exchange_ticket":
        return -0.05 - 2.3 * causes["gacha"] ** 2
    if arm == "free_ticket":
        # 과금 부담·재화 부족에는 도움이 되지만, 뽑기에 지친 이용자에게는 역효과가 날 수 있다.
        return -0.08 - 1.8 * causes["billing"] ** 2 - 0.7 * causes["currency"] ** 2 + 0.7 * causes["gacha"] ** 2
    if arm == "outfit_rec":
        # 가진 아이템으로 꾸미는 법을 알려 주면 재화를 쓰지 않고도 즐길 수 있다.
        # 할 것이 없던 이용자에게는 새로 해 볼 거리가 된다.
        return -0.05 - 1.7 * causes["currency"] ** 2 - 0.4 * causes["billing"] ** 2 - 1.6 * causes["content"] ** 2
    if arm == "friend_rec":
        return (-0.05 - 2.2 * causes["relationship"] ** 2 * np.where(new_user, 1.25, 0.85)
                - 0.6 * causes["content"] ** 2)
    c = causes
    f = feat
    if arm == "birthday_reward":
        ok = f["birthday_in_14d"].to_numpy() >= 1
        return np.where(ok, -0.15 - 1.0 * c["operation"] ** 2 - 0.8 * c["currency"] ** 2, 0.0)
    if arm == "maintenance_comp":
        hours = np.minimum(f["maint_hours_recent"].to_numpy(), 5) / 5.0
        return np.where(hours > 0, -0.04 - hours * (1.5 * c["operation"] ** 2 + 0.5 * c["currency"] ** 2), 0.0)
    if arm == "happy_mission":
        # 이미 미션을 많이 하는 이용자는 새로 얻는 해피가 적다.
        done = np.clip(f["mission_days_recent"].to_numpy() / 14.0, 0, 1)
        return -0.05 - (1 - 0.5 * done) * (1.9 * c["currency"] ** 2 + 0.5 * c["content"] ** 2)
    if arm == "returning_happy":
        gap = f["idle_gap_max"].to_numpy()
        dose = _dose(gap)
        return np.where(dose > 0, -0.05 - dose * (1.7 * c["currency"] ** 2 + 0.5 * c["content"] ** 2), 0.0)
    if arm == "veteran_reward":
        ok = tenure >= rewards.VETERAN_DAYS
        return np.where(ok, -0.06 - 1.7 * c["content"] ** 2 - 0.7 * c["gacha"] ** 2, 0.0)
    if arm == "newbie_reward":
        ok = tenure <= rewards.NEWBIE_DAYS
        return np.where(ok, -0.10 - 1.1 * c["currency"] ** 2 - 1.0 * c["gacha"] ** 2 - 0.6 * c["billing"] ** 2, 0.0)
    if arm == "ad_free_pass":
        ok = f["notice_popups_recent"].to_numpy() >= rewards.POPUP_HEAVY
        return np.where(ok, -0.04 - 1.4 * c["billing"] ** 2 - 0.6 * c["operation"] ** 2, 0.0)
    if arm == "event_gacha_comp":
        ok = ((f["event_gacha_drop"].to_numpy() >= rewards.EVENT_COUNT_DROP)
              | (f["event_rate_drop"].to_numpy() >= rewards.EVENT_RATE_DROP))
        return np.where(ok, -0.05 - 1.7 * c["gacha"] ** 2 - 0.8 * c["currency"] ** 2, 0.0)
    raise ValueError(arm)


def day_level_logins(login_days, rng):
    """주별 접속일수 (n, 8)에서 일 단위 접속 여부 (n, 56)을 무작위 배치로 만든다."""
    n, weeks = login_days.shape
    rank = rng.random((n, weeks, 7)).argsort(axis=2).argsort(axis=2)
    return (rank < login_days[:, :, None]).reshape(n, weeks * 7)


def longest_gap(mask):
    """(n, d) 접속 여부에서 행마다 가장 긴 연속 미접속 일수."""
    run = np.zeros(len(mask), dtype=int)
    best = np.zeros(len(mask), dtype=int)
    for d in range(mask.shape[1]):
        run = np.where(mask[:, d], 0, run + 1)
        best = np.maximum(best, run)
    return best


def expected_prob(logit):
    """개인 잡음 N(0, NOISE_SD^2)에 대해 평균 낸 이탈 확률."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(31)
    weights = weights / weights.sum()
    return (sigmoid(logit[:, None] + NOISE_SD * nodes[None, :]) * weights).sum(axis=1)


def generate(seed=SEED, n=N_USERS):
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + NEW_SEED_OFFSET)  # 새 로그 열·새 지원 배정 전용
    tenure, payer, causes = draw_users(rng, n)
    user_id = np.array([f"U{i:05d}" for i in range(1, n + 1)])
    total_cause = sum(causes[c] for c in CAUSES)

    base_engagement = rng.beta(5.0, 2.5, n)
    # 원인이 강할수록 어느 주차부터 참여도가 떨어진다. 일부는 이유 없이도 떨어진다(잡음).
    has_decline = rng.random(n) < np.clip(0.10 + 0.30 * total_cause, 0, 0.85)
    onset = rng.integers(2, N_WEEKS + 1, n)
    slope = np.where(has_decline, rng.uniform(0.05, 0.20, n) * np.clip(0.5 + 0.4 * total_cause, 0.5, 1.6), 0)

    base_gacha = rng.gamma(4.0, 0.75, n) + payer * 2.5
    base_spend = np.where(payer == 0, 0, np.where(payer == 1, rng.gamma(3.0, 2500, n), rng.gamma(4.0, 9000, n)))
    base_friend = rng.gamma(6.0, 0.75, n)
    base_flea = rng.gamma(6.0, 0.4, n)
    base_happy = rng.gamma(8.0, 40.0, n)  # 주간 해피(앱 내 재화) 획득 규모
    happy_use = rng.uniform(0.75, 1.05, n)  # 획득량 대비 사용 성향
    unresolved = np.zeros(n, dtype=int)
    # --- 새 로그 열의 이용자별 성향 (rng2) ---
    base_popup = rng2.gamma(5.0, 1.2, n)            # 공지·광고 팝업 노출 규모
    event_share = rng2.beta(3.0, 3.0, n)            # 뽑기 중 이벤트 뽑기 비중
    mission_p = rng2.beta(2.5, 2.5, n)              # 일일 미션을 하는 성향
    birthday = (rng2.random(n) < BIRTHDAY_SHARE).astype(int)
    wait_weeks = np.zeros(n, dtype=int)

    rows = []
    engagement_by_week = []
    for week in range(1, N_WEEKS + 1):
        elapsed = np.maximum(0, week - onset + 1) * has_decline
        progress = np.minimum(1.0, elapsed / 3.0)  # 원인이 행동에 드러나는 정도
        engagement = np.clip(base_engagement - slope * elapsed + rng.normal(0, 0.07, n), 0.03, 0.98)
        engagement_by_week.append(engagement)
        login_days = rng.binomial(7, engagement)
        activity = login_days / 7.0

        gacha = rng.poisson(
            np.clip(base_gacha * (0.3 + activity) * (1 - 0.55 * causes["billing"] * (0.4 + 0.6 * progress)), 0.05, None)
        )
        dup_p = np.clip(0.18 + 0.52 * causes["gacha"] + rng.normal(0, 0.05, n), 0.02, 0.95)
        duplicates = rng.binomial(gacha, dup_p)
        dup_rate = np.where(gacha > 0, duplicates / np.maximum(gacha, 1), 0.0)

        spend = base_spend * (0.4 + 0.9 * activity) * (1 - 0.8 * causes["billing"] * progress)
        spend = np.where(rng.random(n) < 0.8, spend * rng.lognormal(0, 0.35, n), spend * 0.3)
        spend = np.round(spend, -2)

        friend = rng.poisson(
            np.clip(base_friend * (0.3 + activity) * (1 - 0.80 * causes["relationship"] * (0.6 + 0.4 * progress)), 0.02, None)
        )
        flea = rng.poisson(
            np.clip(
                base_flea * (0.3 + activity)
                * (1 - 0.30 * causes["currency"] * (0.5 + 0.5 * progress))
                * (1 - 0.65 * causes["content"] * (0.5 + 0.5 * progress)),
                0.02, None,
            )
        )
        # 재화 부족: 이벤트에서 쓰고 싶은 만큼 해피를 얻지 못한다.
        demand = base_happy * (0.3 + activity) * rng.lognormal(0, 0.15, n)
        happy_earned = demand * (1 - 0.45 * causes["currency"] * (0.6 + 0.4 * progress))
        happy_spent = np.minimum(demand * happy_use, happy_earned * rng.uniform(0.9, 1.25, n))
        # 콘텐츠 부족: 해피가 있어도 쓸 곳을 찾지 못한다.
        happy_spent = happy_spent * (1 - 0.45 * causes["content"] * (0.5 + 0.5 * progress))
        new_inquiry = rng.random(n) < (0.008 + 0.17 * causes["operation"])
        resolved = (rng.random(n) < np.where(causes["operation"] > 0.5, 0.15, 0.7)) & (unresolved > 0)
        unresolved = unresolved + new_inquiry.astype(int) - resolved.astype(int)

        # 새 로그 열 (모두 가상). 원인이 행동에 드러나는 방식은 기존 열과 같은 틀이다.
        popups = rng2.poisson(np.clip(base_popup * (0.4 + activity) * (1 + 0.5 * causes["billing"] * progress), 0.1, None))
        event_gacha = rng2.binomial(gacha, np.clip(event_share * (1 - 0.6 * causes["gacha"] * progress), 0, 1))
        event_rate = np.clip(1.0 + rng2.normal(0, 0.08, n) - 0.40 * causes["gacha"] * progress, 0.3, 1.5)
        missions = rng2.binomial(login_days, np.clip(mission_p * (1 - 0.4 * causes["content"] * progress), 0, 1))
        affected = rng2.random(n) < (0.35 + 0.6 * activity)
        maint = np.where(affected, MAINTENANCE_HOURS.get(week, 0), 0)
        wait_weeks = np.where(unresolved > 0, wait_weeks + 1, 0)

        rows.append(
            pd.DataFrame(
                {
                    "user_id": user_id,
                    "week": week,
                    "tenure_days": tenure - 7 * (N_WEEKS - week),
                    "login_days": login_days,
                    "gacha_count": gacha,
                    "dup_rate": dup_rate.round(3),
                    "spend_krw": spend.astype(int),
                    "happy_earned": np.round(happy_earned).astype(int),
                    "happy_spent": np.round(happy_spent).astype(int),
                    "friend_visits": friend,
                    "flea_uses": flea,
                    "unresolved_inquiries": unresolved.copy(),
                    "notice_popups": popups,
                    "event_gacha_count": event_gacha,
                    "event_rate": event_rate.round(3),
                    "mission_days": missions,
                    "maintenance_hours": maint,
                    "inquiry_wait_days": 7 * wait_weeks,
                    "birthday_in_14d": birthday,
                }
            )
        )
    weekly = pd.concat(rows, ignore_index=True)

    # 7~8주차에 한 번도 접속하지 않았으면 이미 14일 미접속(=이탈)이므로 대상에서 있을 수 없다.
    login = weekly.pivot(index="user_id", columns="week", values="login_days")
    inactive = login.index[(login[N_WEEKS - 1] + login[N_WEEKS]) == 0]
    weekly.loc[(weekly.week == N_WEEKS) & weekly.user_id.isin(inactive), "login_days"] = 1
    weekly = weekly.sort_values(["user_id", "week"]).reset_index(drop=True)

    # 일 단위 접속 배치로 비접속 기간 계산: 주말 시점의 연속 비접속 일수, 관측 8주 중 최장 비접속 일수
    login_matrix = weekly.pivot(index="user_id", columns="week", values="login_days").loc[user_id].to_numpy()
    days = day_level_logins(login_matrix, rng2)
    idle_now = np.zeros((n, N_WEEKS), dtype=int)
    gap_max = np.zeros((n, N_WEEKS), dtype=int)
    for w in range(1, N_WEEKS + 1):
        end = 7 * w
        # 마지막 접속일의 위치 (한 번도 없으면 -1)
        pos = np.where(days[:, :end].any(axis=1), end - 1 - np.argmax(days[:, :end][:, ::-1], axis=1), -1)
        idle_now[:, w - 1] = end - 1 - pos
        gap_max[:, w - 1] = longest_gap(days[:, :end])
    weekly["idle_days"] = idle_now.reshape(-1)
    weekly["idle_gap_max"] = gap_max.reshape(-1)

    # 접속 감소율: 직전 주들 평균 대비 이번 주 (양수 = 줄었음)
    g = weekly.groupby("user_id")["login_days"]
    prev_mean = g.transform(lambda s: s.shift(1).expanding().mean())
    weekly["login_drop_rate"] = ((prev_mean - weekly.login_days) / prev_mean.clip(lower=1)).fillna(0).round(3)
    prev_spend = weekly.groupby("user_id")["spend_krw"].transform(lambda s: s.shift(1).expanding().mean())
    weekly["spend_change_krw"] = (weekly.spend_krw - prev_spend).fillna(0).round(0).astype(int)

    eng = np.stack(engagement_by_week, axis=1)
    recent_eng = eng[:, -2:].mean(axis=1)
    decline = np.clip(eng[:, :3].mean(axis=1) - recent_eng, 0, None)
    logit_none = churn_logit(causes, recent_eng, decline, tenure)

    # 새 지원의 대상 조건과 효과는 앱이 쓰는 특징값(ml/features.py)으로 정한다.
    feat = build_features(weekly).loc[user_id]
    prob = {arm: expected_prob(logit_none + support_shift(arm, causes, tenure, feat)) for arm in ARMS}

    _ = rng.choice(OLD_ARMS, size=n)  # 처음 만들 때 쓴 난수를 그대로 소비해 이후 잡음을 같게 둔다
    weights = np.array([CONTROL_SHARE] + [(1 - CONTROL_SHARE) / len(SUPPORTS)] * len(SUPPORTS))
    campaign = rng2.choice(ARMS, size=n, p=weights)  # 무작위 배정 (지원 없음 20%, 나머지 똑같이)
    noise = rng.normal(0, NOISE_SD, n)
    shift = np.select([campaign == a for a in ARMS], [support_shift(a, causes, tenure, feat) for a in ARMS])
    churned = (rng.random(n) < sigmoid(logit_none + shift + noise)).astype(int)
    # 결과 구간 14일의 접속일수: 이탈이면 0, 아니면 1 이상
    logins_after = np.where(churned == 1, 0, 1 + rng.binomial(CHURN_WINDOW_DAYS - 1, np.clip(recent_eng, 0.05, 0.95)))

    spend_total = weekly.groupby("user_id")["spend_krw"].sum().reindex(user_id).to_numpy()
    users = pd.DataFrame(
        {
            "user_id": user_id,
            "tenure_days": tenure,
            "spend_total_8w": spend_total,
            "campaign": campaign,
            "logins_next_14d": logins_after,
            "churned": churned,
        }
    )
    truth = pd.DataFrame({"user_id": user_id})
    for c in CAUSES:
        truth[f"cause_{c}"] = causes[c].round(4)
    for arm in ARMS:
        truth[f"p_{arm}"] = prob[arm].round(5)
    for arm in ARMS[1:]:
        truth[f"tau_{arm}"] = (prob["none"] - prob[arm]).round(5)  # 양수 = 이탈 감소
    return weekly, users, truth


def main():
    weekly, users, truth = generate()
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(SYNTH_DIR / "weekly_logs.csv", index=False, lineterminator="\n")
    users.to_csv(SYNTH_DIR / "users.csv", index=False, lineterminator="\n")
    truth.to_csv(SYNTH_DIR / "truth.csv", index=False, lineterminator="\n")
    print(f"이용자 {len(users)}명, 로그 {len(weekly)}행")
    print(f"전체 이탈률 {users.churned.mean():.3f}")
    print(users.groupby("campaign").churned.agg(["count", "mean"]).round(3))
    tau = truth[[c for c in truth.columns if c.startswith("tau_")]]
    print("지원별 평균 진짜 효과:", tau.mean().round(3).to_dict())
    options = np.column_stack([np.zeros(len(tau)), tau.to_numpy()])
    best = np.array(ARMS)[options.argmax(axis=1)]
    print("진짜 최선의 지원 분포:", pd.Series(best).value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
