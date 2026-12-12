"""묶음 승인: 사유·지원·이용 시기가 같은 이용자를 묶어 한 번에 검토한다.

원칙
- 담당자가 보는 것은 묶음마다 대표 메시지 1개, 무작위 표본 3명, 예외 목록이다.
- 묶음 승인은 에이전트가 이미 만든 개별 결과(사유, 지원 추천, 메시지)를 **묶어서 보여 주는 것**이다.
  새 판단을 하지 않고, 승인하면 이용자마다 기존과 같은 결정 기록(agent.write_log)을 남긴다.
- 위기 의심 이용자와 아동 안전 표시가 있는 이용자는 묶음에 들어가지 않는다 (개별 화면에서만 다룬다).
- '문의 후 이탈 조짐' 태그가 있는 이용자는 묶지 않는다. 문의에 먼저 답해야 하므로 지원 문구를 묶음 승인하지 않는다.
- 기본 추천의 근거가 약한 이용자(Causal Forest 95% 구간이 0 포함, agent.evidence_for)는 묶지 않는다.
- 문구는 미리 저장한 예시만 쓴다 (수천 명에 대한 API 호출을 하지 않고, 대표 메시지와 개별 메시지를 비교할 수 있게).
- 예외(이 이용자의 메시지가 대표 메시지와 다름, 검수에 걸림)는 묶음 승인에서 빼고 개별 검토로 돌린다.
- 표본 3명 중 한 명이라도 예외면 묶음 전체를 다시 검토해야 하며, 묶음 승인 버튼은 열리지 않는다.
- 표본은 묶음 정보와 운영 규칙 버전으로 정해져서 다시 뽑아 고를 수 없다.
"""
import hashlib
from collections import defaultdict

import numpy as np

from churn_agent import agent, evidence, llm, policy, risk_rules
from churn_agent.checks import BLOCKING, rule_check
from churn_agent.config import SUPPORT_LABELS
from churn_agent.data import load_users

SAMPLE_SIZE = 3
MIN_GROUP = 5            # 이보다 작은 묶음은 묶지 않고 개별 검토로 센다
UNCLEAR_REASON = "뚜렷하지 않음"
# 기준 저장소의 아동 안전은 메시지 검수(checks.BLOCKING)이고 이용자 표에 표시 열은 없다.
# 그래서 묶음에서는 (1) 이용자의 메시지가 아동 안전에 걸리면 그 이용자를 빼고,
# (2) 나중에 이용자 표에 아래 이름의 열(1이면 대상)이 생기면 그 이용자도 뺀다. 열이 없으면 (2)는 아무것도 하지 않는다.
CHILD_SAFETY_COLUMNS = ("minor_possible", "child_safety")
HANDLED = {"승인", "수정 후 승인", "반려", "위기 확인", "담당자 확인", agent.DECISION_HOLDOUT}

FLAG_LABELS = {
    "message_differs": "메시지가 대표 메시지와 다름",
    "check_issue": "검수에 걸림",
}


def group_id(reason, support, tenure, gacha_stopped=False):
    key = f"{reason}|{support}|{tenure}" + ("|gacha" if gacha_stopped else "")
    return f"G-{hashlib.sha1(key.encode()).hexdigest()[:6]}"


def title_of(reason, support, tenure, gacha_stopped=False):
    title = f"{reason} · {SUPPORT_LABELS[support]} · {tenure}"
    return f"{title} · {risk_rules.RULES[risk_rules.TAG_GACHA]['short']}" if gacha_stopped else title


def child_safety_ids(users):
    """아동 안전 표시가 있는 이용자 (표시 열이 있을 때만)."""
    ids = set()
    for col in CHILD_SAFETY_COLUMNS:
        if col in users.columns:
            ids |= set(users.user_id[users[col].fillna(0).astype(int) == 1])
    return ids


def handled_ids(log):
    return {e["user_id"] for e in log if e["decision"] in HANDLED}


def _issue_names(issues):
    return sorted({i["category"] for i in issues})


def build(rules=None, limit=None, log=None, users=None):
    """묶음 목록과 집계를 만든다.

    대상: 현재 운영 규칙에서 '경고' 이상이고 아직 결정이 없는 이용자 (위험도 높은 순, limit 이 있으면 그만큼만).
    돌려주는 값: {"groups", "solo", "inquiry", "weak", "excluded", "counts"}
    """
    rules = rules or policy.load()
    log = agent.read_log() if log is None else log
    users = load_users() if users is None else users
    method = agent.default_method()

    crisis = agent.crisis_users()
    minors = child_safety_ids(users)
    done = handled_ids(log)

    targets = users[users.risk >= rules["grades"]["경고"]].sort_values("risk", ascending=False)
    if limit:
        targets = targets.head(limit)
    excluded = {
        "crisis": [u for u in targets.user_id if u in crisis],
        "child_safety": [u for u in targets.user_id if u in minors and u not in crisis],
    }
    skip = set(excluded["crisis"]) | set(excluded["child_safety"])
    pending = targets[~targets.user_id.isin(skip | done)]
    levels = dict(zip(pending.user_id, evidence.levels_for(pending.user_id, log)))
    common_feedback = agent.feedback_for("__batch__")  # 이 이용자 본인의 반려가 없을 때 받는 메시지 기준

    members, solo, inquiry, weak = [], [], [], []
    templates = {}
    for u in pending.itertuples():
        info = agent.analyze_user(u.user_id, use_llm=False)
        if info["crisis"]:  # 문의 글에서 위기 신호가 잡히면 어떤 경우에도 묶음에 넣지 않는다
            excluded["crisis"].append(u.user_id)
            continue
        reason = info["main_reason"]
        tags = risk_rules.flags_of(u.user_id)
        rejected = sum(1 for e in agent.user_history(u.user_id) if e["decision"] == "반려")
        rec = agent.recommend(u.user_id, method, agent.excluded_supports(u.user_id), salt=rejected)
        row = {"user_id": u.user_id, "risk": float(u.risk), "grade": u.grade, "tenure_group": u.tenure_group,
               "reason": reason, "basis": info["reason_basis"], "level": levels[u.user_id],
               "detected": risk_rules.DETECTION in tags,
               "tags": [risk_rules.RULES[t]["short"] for t in risk_rules.TAGS if t in tags],
               "shap": [f"{r['label']} {r['value']}" for r in info["shap"][:3]],
               "quotes": [q["text"] for q in info["inquiries"]][:2],
               "experiment": rec["experiment"][0] if rec["experiment"] else None}
        if risk_rules.TAG_INQUIRY in tags:  # 문의에 답하기 전에는 지원 문구를 묶음 승인하지 않는다
            inquiry.append(row)
            continue
        if rec["weak"]:  # 앱의 기존 '근거 약함' 기준
            weak.append(row)
            continue
        if reason == UNCLEAR_REASON or not rec["default"]:
            row["why_solo"] = "사유가 뚜렷하지 않음" if reason == UNCLEAR_REASON else "추천할 지원이 없음"
            solo.append(row)
            continue
        support, effect = rec["default"]  # 묶음은 기본 추천만 쓴다. 실험 후보는 묶지 않는다
        gacha = risk_rules.TAG_GACHA in tags
        key = (reason, support, u.tenure_group, gacha)  # 뽑기 멈춤은 문구가 달라 따로 묶는다
        if key not in templates:
            t = llm.draft_message(support, reason, common_feedback, variant=0, tone=rules["tone"],
                                  gacha_stopped=gacha, use_llm=False)
            templates[key] = {"title": t["title"], "body": t["body"], "source": t["source"]}
        mine = llm.draft_message(support, reason, agent.feedback_for(u.user_id), variant=rejected, tone=rules["tone"],
                                 gacha_stopped=gacha, use_llm=False)
        issues = rule_check(f"{mine['title']}\n{mine['body']}")
        if any(i["category"] == BLOCKING for i in issues):  # 아동 안전에 걸린 메시지는 묶음에 넣지 않는다
            excluded["child_safety"].append(u.user_id)
            continue
        flags = []
        if (mine["title"], mine["body"]) != (templates[key]["title"], templates[key]["body"]):
            flags.append("message_differs")
        if issues:
            flags.append("check_issue")
        row.update(support=support, effect=float(effect), flags=flags, issues=_issue_names(issues))
        members.append((key, row))

    by_key = defaultdict(list)
    for key, row in members:
        by_key[key].append(row)
    groups = []
    for key, rows in by_key.items():
        if len(rows) < MIN_GROUP:
            for r in rows:
                solo.append({**r, "why_solo": f"묶음이 작음({len(rows)}명 < {MIN_GROUP}명)"})
            continue
        groups.append(_make_group(key, rows, templates[key], rules))
    groups.sort(key=lambda g: -len(g["members"]))

    return {"groups": groups, "solo": solo, "inquiry": inquiry, "weak": weak, "excluded": excluded,
            "counts": counts(groups, solo, inquiry, weak, excluded, targets, done)}


def _make_group(key, rows, template, rules):
    reason, support, tenure, gacha = key
    gid = group_id(*key)
    rng = np.random.default_rng(int(hashlib.sha256(f"{gid}|{rules['version']}".encode()).hexdigest()[:8], 16))
    picked = sorted(rng.choice(len(rows), size=min(SAMPLE_SIZE, len(rows)), replace=False))
    sample = [rows[i] for i in picked]
    exceptions = [r for r in rows if r["flags"]]
    eligible = [r for r in rows if not r["flags"]]
    flagged_sample = [r for r in sample if r["flags"]]
    return {
        "id": gid, "reason": reason, "support": support, "tenure_group": tenure, "gacha_stopped": gacha,
        "title": title_of(*key), "template": template, "members": rows,
        "sample": sample, "exceptions": exceptions, "eligible": eligible,
        "full_review": bool(flagged_sample),
        "full_review_users": [r["user_id"] for r in flagged_sample],
    }


def counts(groups, solo, inquiry, weak, excluded, targets, done):
    """담당자가 확인해야 할 항목 수: 묶기 전 대 묶은 뒤. 시간 환산은 하지 않는다(가정은 화면에서 따로 표시)."""
    grouped = sum(len(g["members"]) for g in groups)
    # 묶은 뒤: 묶음마다 대표 메시지 1개 + 표본 3명 + 예외 개별 검토. 표본 재검토 묶음은 구성원 전체를 다시 본다.
    review_after = 0
    for g in groups:
        if g["full_review"]:
            review_after += len(g["members"])
        else:
            review_after += 1 + len(g["sample"]) + len(g["exceptions"])
    individual = len(solo) + len(inquiry) + len(weak)  # 묶지 않는 사람은 묶기 전후 모두 1건
    review_after += individual
    people = grouped + individual
    return {
        "targets": int(len(targets)),
        "already_handled": int(len(set(targets.user_id) & done)),
        "excluded_crisis": len(excluded["crisis"]),
        "excluded_child_safety": len(excluded["child_safety"]),
        "excluded_inquiry": len(inquiry),
        "excluded_weak": len(weak),
        "people_to_review": people,
        "groups": len(groups),
        "grouped_people": grouped,
        "solo_people": len(solo),
        "review_before": people,          # 묶기 전: 한 명씩
        "review_after": review_after,     # 묶은 뒤: 대표 + 표본 + 예외 + 묶이지 않은 사람
        "full_review_groups": sum(1 for g in groups if g["full_review"]),
    }


def decide(group, decision, title, body, reason="", note=""):
    """묶음에 결정을 기록한다. 예외(플래그가 있는 이용자)는 건드리지 않는다.

    decision: 승인 | 수정 후 승인 | 반려. 기록은 개별 승인과 같은 형식(agent.write_log)이다.
    표본 재검토가 필요한 묶음은 어떤 결정도 기록하지 않는다.
    """
    if decision not in ("승인", "수정 후 승인", "반려"):
        raise ValueError(decision)
    if any(i["category"] == BLOCKING for i in rule_check(title + chr(10) + body)):
        raise PermissionError("아동 안전에 걸린 문구는 승인할 수 없습니다.")
    if group["full_review"]:
        raise PermissionError("표본에서 예외가 나온 묶음은 묶음 결정을 할 수 없습니다. 개별로 검토하세요.")
    done = handled_ids(agent.read_log())  # 묶음을 만든 뒤에 처리된 이용자는 다시 기록하지 않는다
    targets = [m for m in group["eligible"] if m["user_id"] not in done]
    tag = f"묶음 승인 {group['id']} · {len(targets)}명 · 표본 {len(group['sample'])}명 확인"
    entries = []
    for m in targets:
        entries.append(agent.write_log(
            m["user_id"], decision, group["support"], title.strip(), body.strip(),
            reason if decision == "반려" else "", f"{tag}" + (f" · {note}" if note else ""),
            group["template"]["source"], kind=agent.KIND_DEFAULT,
            evidence=agent.evidence_for(m["user_id"], group["support"]),
        ))
    return entries
