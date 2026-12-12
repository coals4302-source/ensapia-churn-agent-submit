"""집단별 놓친 비율(실제 이탈인데 지목 안 함)과 잘못 지목한 비율(이탈 안 했는데 지목)."""
import numpy as np
import pandas as pd

from churn_agent.config import CONTROL, FLAG_THRESHOLD, GRADES, SPEND_TIERS, TENURE_GROUPS

GROUPINGS = {"과금 구간": ("spend_tier", SPEND_TIERS), "가입 기간": ("tenure_group", TENURE_GROUPS)}


def _ci(p, n):
    """95% 신뢰구간 반폭 (정규 근사)."""
    return 1.96 * np.sqrt(p * (1 - p) / n) if n else np.nan


def group_table(users: pd.DataFrame, grouping: str, threshold: float = FLAG_THRESHOLD) -> pd.DataFrame:
    column, order = GROUPINGS[grouping]
    rows = []
    for name in order + ["전체"]:
        g = users if name == "전체" else users[users[column] == name]
        flagged = g.risk >= threshold
        churned = g.churned == 1
        n_pos, n_neg = int(churned.sum()), int((~churned).sum())
        miss = float((~flagged & churned).sum() / n_pos) if n_pos else np.nan
        false_flag = float((flagged & ~churned).sum() / n_neg) if n_neg else np.nan
        rows.append(
            {
                "집단": name,
                "인원": len(g),
                "실제 이탈률": float(churned.mean()) if len(g) else np.nan,
                "지목 비율": float(flagged.mean()) if len(g) else np.nan,
                "놓친 비율": miss,
                "놓친 비율 ±": _ci(miss, n_pos),
                "잘못 지목한 비율": false_flag,
                "잘못 지목 ±": _ci(false_flag, n_neg),
            }
        )
    return pd.DataFrame(rows)


def spender_threshold_table(users: pd.DataFrame) -> pd.DataFrame:
    """Evaluate stored no-support risk scores against the synthetic control outcomes."""
    control = users[users.campaign == CONTROL]
    rows = []
    for tier in SPEND_TIERS:
        group = control[control.spend_tier == tier]
        churned = group.churned == 1
        n_pos = int(churned.sum())
        n_neg = len(group) - n_pos
        # Average ranks give tied positive and negative scores half credit.
        rank_sum = group.risk.rank()[churned].sum()
        auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg) if n_pos and n_neg else np.nan
        for grade, threshold in GRADES:
            flagged = group.risk >= threshold
            n_flagged = int(flagged.sum())
            hits = int((flagged & churned).sum())
            rows.append({
                "과금 구간": tier,
                "등급 하한": f"{grade} {threshold:.0%}",
                "인원": len(group),
                "이탈": n_pos,
                "지목": n_flagged,
                "포착": hits,
                "재현율": hits / n_pos if n_pos else np.nan,
                "정밀도": hits / n_flagged if n_flagged else np.nan,
                "AUC": auc,
            })
    return pd.DataFrame(rows)
