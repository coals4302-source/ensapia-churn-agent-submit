"""시연용 가상 문의 글을 만든다. 실제 리뷰나 문의가 아니다.

가상 이용자의 숨은 원인에 맞춰 미리 써 둔 문장을 붙인다.
실행: python -m ml.make_sample_inquiries
"""
import json

import numpy as np
import pandas as pd

from churn_agent.config import CAUSE_LABELS, DATA_DIR, SEED, SYNTH_DIR

SOURCE_LABEL = "가상 예시 문의"


def main():
    templates = json.loads((DATA_DIR / "inquiry_templates.json").read_text(encoding="utf-8"))
    by_cause = {c: [t for t in templates if t["cause"] == c] for c in CAUSE_LABELS}
    crisis = [t for t in templates if t["cause"] == "crisis"]

    users = pd.read_csv(SYNTH_DIR / "users.csv")
    truth = pd.read_csv(SYNTH_DIR / "truth.csv")
    weekly = pd.read_csv(SYNTH_DIR / "weekly_logs.csv")
    unresolved = weekly[weekly.week == 8].set_index("user_id").unresolved_inquiries
    pred = pd.read_csv("artifacts/predictions.csv").set_index("user_id")

    rng = np.random.default_rng(SEED)
    causes = truth.set_index("user_id")[[f"cause_{c}" for c in CAUSE_LABELS]]
    rows = []

    def add(user_id, template):
        day = int(rng.integers(1, 15))
        rows.append(
            {"inquiry_id": f"Q{len(rows) + 1:04d}", "user_id": user_id, "template_id": template["id"],
             "date": f"2026-11-{16 + day:02d}", "text": template["text"], "source": SOURCE_LABEL}
        )

    # 위기 신호 시연용: 위험도가 높은 이용자 중 두 명
    high = pred.sort_values("risk", ascending=False).index
    crisis_users = [high[4], high[11]]
    for uid, template in zip(crisis_users, crisis):
        add(uid, template)

    for uid in users.user_id:
        if uid in crisis_users:
            continue
        row = causes.loc[uid]
        cause = row.idxmax().replace("cause_", "")
        strong = row.max() > 0.5
        chance = 0.9 if unresolved[uid] > 0 else (0.25 if strong else 0.0)
        if rng.random() < chance:
            if not strong:
                cause = "operation"
            add(uid, by_cause[cause][int(rng.integers(len(by_cause[cause])))])

    out = pd.DataFrame(rows)
    out.to_csv(DATA_DIR / "sample_inquiries.csv", index=False, lineterminator="\n")
    print(f"가상 문의 {len(out)}건, 이용자 {out.user_id.nunique()}명, 위기 시연 {crisis_users}")


if __name__ == "__main__":
    main()
