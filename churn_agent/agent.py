"""에이전트 판단 로직: 사유 추정, 지원 추천, What-if, 담당자 결정 기록."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st

from churn_agent import bandit, config, memory, policy, rewards
from churn_agent.config import CAUSE_LABELS, SUPPORT_LABELS, SUPPORTS
from churn_agent.crisis import find_crisis
from churn_agent.data import load_artifact, load_features, load_inquiries, load_json, load_users, reasons_for
from churn_agent.llm import analyze_text
from churn_agent.memory import FEATURE_CAUSE

METHOD_LABELS = {"causal_forest": "Causal Forest", "dr_learner": "DR-Learner"}
# 추정 효과가 이보다 작으면 지원을 권하지 않는다 (이탈 확률 2%p)
MIN_EFFECT = 0.02
KST = timezone(timedelta(hours=9))

REJECT_REASONS = ["지원 수단이 맞지 않음", "말투가 부담스러움", "내용이 너무 김", "지금은 보내지 않는 게 좋음", "기타"]
WRONG_SUPPORT = REJECT_REASONS[0]


def log_path():
    return config.LOG_DIR / "decisions.jsonl"


# ---------- 효과와 What-if ----------

def default_method():
    """가상 데이터 정답 대비 오차(PEHE)가 작은 쪽."""
    metrics = load_json("causal_metrics.json")["methods"]
    return min(metrics, key=lambda m: metrics[m]["pehe_mean"])


@st.cache_data
def _effects_table():
    return load_artifact("effects.csv").set_index("user_id")


def effects_for(user_id, method):
    row = _effects_table().loc[user_id]
    return {s: float(row[f"{method}__{s}"]) for s in SUPPORTS}


def eligible_supports(user_id):
    """대상 조건(churn_agent/rewards.py)을 만족하는 지원. 대상이 아닌 보상은 추천하지 않는다."""
    row = load_features().loc[user_id]
    return [s for s in SUPPORTS if rewards.eligible(s, row)]


def inquiry_wait_days(user_id):
    """가장 오래 기다린 미해결 문의의 답변 대기일 (위험 입력이자 문의 답변 '대응'의 표시값, 보상이 아님)."""
    return float(load_features().loc[user_id, "inquiry_wait_days"])


# ---------- 근거 확신 (효과의 불확실성 구간) ----------

EVIDENCE_OK = "근거 충분"
EVIDENCE_WEAK = "근거 약함"
DECISION_HOLDOUT = "보류군"
# '문의 후 이탈 조짐' 태그: 추천 지원보다 문의 답변이 먼저다. 담당자가 답변을 확인하면 남긴다.
DECISION_INQUIRY = "문의 답변 확인"
KIND_INQUIRY = "문의 먼저 답변"


@st.cache_data
def _intervals_table():
    try:
        return load_artifact("effect_intervals.csv").set_index("user_id")
    except FileNotFoundError:
        return None


def evidence_for(user_id, support):
    """이 이용자에게 이 지원의 효과가 0보다 크다고 말할 근거가 있는가 (Causal Forest 95% 구간).

    구간이 0을 포함하면 '근거 약함': 효과가 없을 가능성을 배제할 수 없다.
    """
    table = _intervals_table()
    if table is None or support is None or user_id not in table.index:
        return None
    row = table.loc[user_id]
    low, high = float(row[f"{support}__low"]), float(row[f"{support}__high"])
    span = f"{low * 100:+.1f}%p ~ {high * 100:+.1f}%p"
    if low <= 0:
        return {"level": EVIDENCE_WEAK, "low": low, "high": high,
                "reason": f"Causal Forest 95% 구간({span})이 0을 포함해, 효과가 없을 가능성을 배제할 수 없습니다."}
    return {"level": EVIDENCE_OK, "low": low, "high": high,
            "reason": f"Causal Forest 95% 구간({span}) 전체가 0보다 큽니다."}


def what_if(risk, effect):
    """지원했을 때의 위험도와 등급. 효과는 이탈 확률 감소폭."""
    after = min(max(risk - effect, 0.01), 0.99)
    return after, policy.grade_of(after)


# ---------- 원인 ----------

def inquiries_for(user_id):
    df = load_inquiries()
    return df[df.user_id == user_id].to_dict("records")


def analyze_user(user_id, use_llm=True):
    """문의 분석 + SHAP 요인으로 이탈 사유를 정리한다. use_llm=False 면 API를 부르지 않는다."""
    analyses = [
        {**q, "analysis": analyze_text(q["text"], q.get("template_id"), use_llm)} for q in inquiries_for(user_id)
    ]
    shap_reasons = reasons_for(user_id, top=6)
    from_logs = []
    for r in shap_reasons:
        cause = FEATURE_CAUSE.get(r["feature"])
        if cause and CAUSE_LABELS[cause] not in from_logs:
            from_logs.append(CAUSE_LABELS[cause])
    from_text = [
        a["analysis"]["reason"] for a in analyses
        if a["analysis"].get("reason") not in (None, "해당 없음")
    ]
    if from_text:
        main, basis = from_text[0], "문의 글 분석"
    elif from_logs:
        main, basis = from_logs[0], "행동 로그의 SHAP 요인"
    else:
        main, basis = "뚜렷하지 않음", "근거 부족"
    return {
        "inquiries": analyses,
        "crisis": [a for a in analyses if a["analysis"]["source"] == "crisis"],
        "shap": shap_reasons[:3],
        "main_reason": main,
        "reason_basis": basis,
        "log_reasons": from_logs,
    }


# ---------- 추천 ----------

KIND_DEFAULT = "기본 추천"
KIND_EXPERIMENT = "실험 후보"
KIND_MANUAL = "담당자 선택"


def recommend(user_id, method, excluded=(), salt=0, rules=None, counts=None):
    """기본 추천과 실험 후보를 따로 낸다. 반려·제외한 지원은 뺀다.

    - default: 추정 효과가 가장 큰 지원. 화면의 기본값은 항상 이것이다.
    - draw: 톰슨 샘플링이 이번에 뽑은 지원.
    - experiment: draw 가 기본 추천과 다를 때의 '실험 후보'. 같으면 None.
    """
    rules = rules or policy.load()
    effects = effects_for(user_id, method)
    ranked = sorted(effects.items(), key=lambda kv: kv[1], reverse=True)
    eligible = eligible_supports(user_id)
    candidates = [s for s, e in ranked if s not in excluded and s in eligible and e >= MIN_EFFECT]
    if not candidates:
        return {"ranked": ranked, "default": None, "experiment": None, "draw": None, "probs": {},
                "evidence": None, "weak": False, "eligible": eligible}
    counts = memory.counts(rules["memory_cycles"]) if counts is None else counts
    probs = bandit.selection_probs(user_id, effects, candidates, method, counts)
    drawn = bandit.draw(user_id, effects, candidates, method, counts, rules["version"], salt)
    best = candidates[0]
    evidence = evidence_for(user_id, best)
    return {
        "ranked": ranked,
        "default": (best, effects[best]),
        "experiment": (drawn, effects[drawn]) if drawn != best else None,
        "draw": drawn,
        "probs": probs,
        # 기본 추천의 근거. 약하면 화면은 기본 추천을 확정으로 내지 않고 실험 후보·보류군으로 보낸다.
        "evidence": evidence,
        "weak": bool(evidence and evidence["level"] == EVIDENCE_WEAK),
        "eligible": eligible,
    }


def kind_of(support, rec):
    """승인·제외 기록에 남길 추천 종류."""
    if rec["default"] and support == rec["default"][0]:
        return KIND_DEFAULT
    if rec["experiment"] and support == rec["experiment"][0]:
        return KIND_EXPERIMENT
    return KIND_MANUAL


def crisis_users():
    df = load_inquiries()
    return set(df[df.text.map(lambda t: bool(find_crisis(t)))].user_id)


def run_next_cycle(size=memory.CYCLE_SIZE, seed=None):
    """14일이 지난 것으로 치고 다음 주기의 결과를 만든다 (가상).

    대상: 지금 규칙의 '경고' 이상 이용자 중 무작위 size명 + 그동안 담당자가 승인한 이용자.
    """
    rules = policy.load()
    cycle = memory.latest_cycle() + 1
    rng = np.random.default_rng(seed if seed is not None else 1000 + cycle)
    method = default_method()
    counts = memory.counts(rules["memory_cycles"])

    # 아직 결과를 만들지 않은 담당자 승인
    approvals = [e for e in read_log() if e["decision"] in ("승인", "수정 후 승인") and e["support"]]
    used_path = config.LOG_DIR / "used_approvals.json"
    used = json.loads(used_path.read_text(encoding="utf-8")) if used_path.exists() else 0
    approved = {e["user_id"]: e["support"] for e in approvals[used:]}
    rows = [{"user_id": u, "support": s, "origin": "담당자 승인 + 결과 시뮬레이션"} for u, s in approved.items()]

    users = load_users()
    eligible = users[(users.risk >= rules["grades"]["경고"]) & ~users.user_id.isin(crisis_users() | set(approved))]
    picked = rng.choice(eligible.user_id.to_numpy(), size=min(size, len(eligible)), replace=False)
    for user_id in picked:
        rec = recommend(user_id, method, salt=cycle, rules=rules, counts=counts)
        # 시뮬레이션 주기에서는 결과를 모으기 위해 톰슨 샘플링이 뽑은 지원을 배정한다.
        if rec["draw"]:
            rows.append({"user_id": user_id, "support": rec["draw"], "origin": "시뮬레이션"})
    result = memory.simulate_outcomes(pd.DataFrame(rows), cycle, int(rng.integers(1_000_000_000)))
    memory.append_outcomes(result)
    used_path.write_text(json.dumps(len(approvals)), encoding="utf-8")
    return cycle


# ---------- 회고 반영 전후 ----------

def top_choice(user_id, rules, method, counts=None):
    """이 규칙에서 가장 뽑힐 가능성이 큰 지원과 그 확률."""
    rec = recommend(user_id, method, rules=rules, counts=counts)
    if not rec["probs"]:
        return None, 0.0
    best = max(rec["probs"], key=rec["probs"].get)
    return best, rec["probs"][best]


def compare_rules(before, after, sample=300):
    """같은 이용자들에게 이전 규칙과 새 규칙을 적용해 비교한다."""
    method = default_method()
    users = load_users()
    low = min(before["grades"]["경고"], after["grades"]["경고"])
    targets = users[(users.risk >= low) & ~users.user_id.isin(crisis_users())]
    picked = targets.sample(min(sample, len(targets)), random_state=config.SEED).sort_values("risk", ascending=False)
    counts_before = memory.counts(before["memory_cycles"])
    counts_after = memory.counts(after["memory_cycles"])
    rows = []
    for u in picked.itertuples():
        s0, p0 = top_choice(u.user_id, before, method, counts_before)
        s1, p1 = top_choice(u.user_id, after, method, counts_after)
        rows.append({
            "user_id": u.user_id, "segment": memory.segment_of(u.user_id), "risk": u.risk,
            "grade_before": policy.grade_of(u.risk, before), "grade_after": policy.grade_of(u.risk, after),
            "support_before": s0, "prob_before": p0, "support_after": s1, "prob_after": p1,
        })
    return {
        "targets_before": int((users.risk >= before["grades"]["경고"]).sum()),
        "targets_after": int((users.risk >= after["grades"]["경고"]).sum()),
        "table": pd.DataFrame(rows),
    }


# ---------- 담당자 결정 기록 ----------

def read_log():
    if not log_path().exists():
        return []
    entries = []
    for line in log_path().read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def describe(entry):
    """처리 기록에 보일 한 줄. 기본 추천 승인·실험 후보 승인·실험 후보 제외가 서로 다른 말로 남는다."""
    decision, kind = entry.get("decision", ""), entry.get("kind", "")
    label = entry.get("support_label") or SUPPORT_LABELS.get(entry.get("support"), "")
    text = _describe(decision, kind, label, entry)
    if entry.get("evidence") == EVIDENCE_WEAK and decision != DECISION_HOLDOUT:
        text += " [근거 약함: 효과 95% 구간이 0 포함]"
    return text


def _describe(decision, kind, label, entry):
    if decision == DECISION_INQUIRY:
        return "문의 먼저 답변: 담당자가 문의 답변을 확인함 (추천 지원은 그 뒤의 후속 안내, 실제 발송 없음)"
    if decision == DECISION_HOLDOUT:
        return (f"보류군 배정: 기본 추천 {label}의 근거가 약해 지원하지 않고 14일 뒤 결과를 관찰 "
                "(효과 95% 구간이 0 포함)")
    if decision in ("승인", "수정 후 승인"):
        how = "문구 수정 후 " if decision == "수정 후 승인" else ""
        if kind == KIND_DEFAULT:
            return f"기본 추천 {how}승인: {label} (추정 효과가 가장 큰 지원, 실험 아님)"
        if kind == KIND_EXPERIMENT:
            return f"실험 후보 {how}승인: {label} (톰슨 샘플링 실험으로 기본 추천 대신 제공, 14일 뒤 결과 확인)"
        if kind == KIND_MANUAL:
            return f"담당자 선택 지원 {how}승인: {label} (추천 목록에서 직접 고름)"
        return f"{how}승인: {label}"
    if decision == "제외":
        if kind == KIND_EXPERIMENT:
            return f"실험 후보 제외: {label} (이 이용자에게는 실험하지 않음, 기본 추천은 유지)"
        if kind == KIND_DEFAULT:
            return f"기본 추천 제외: {label} (이 이용자에게 맞지 않음, 다음으로 효과가 큰 지원을 추천)"
        return f"지원 제외: {label}"
    if decision == "반려":
        return f"{kind + ' ' if kind else ''}반려: {label} (사유: {entry.get('reason', '')})"
    return decision


def write_log(user_id, decision, support=None, title="", body="", reason="", note="", source="", kind="",
              evidence=None):
    """evidence: evidence_for() 결과 (그 지원의 효과 구간). 기록에 근거 수준과 구간을 남긴다."""
    entry = {
        "time": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S"),
        "user_id": user_id,
        "decision": decision,  # 승인 | 수정 후 승인 | 반려 | 제외 | 보류군 | 문의 답변 확인 | 위기 확인 | 담당자 확인
        "kind": kind,  # 기본 추천 | 실험 후보 | 담당자 선택 | 문의 먼저 답변
        "support": support,
        "support_label": SUPPORT_LABELS.get(support, ""),
        "title": title,
        "body": body,
        "reason": reason,
        "note": note,
        "message_source": source,
        "evidence": evidence["level"] if evidence else "",
        "effect_low": round(evidence["low"], 4) if evidence else None,
        "effect_high": round(evidence["high"], 4) if evidence else None,
    }
    entry["summary"] = describe(entry)
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(log_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def user_history(user_id):
    return [e for e in read_log() if e["user_id"] == user_id]


# 다시 승인·반려·보류하려면 담당자가 명시적으로 확인해야 하는 결정
FINAL_DECISIONS = ("승인", "수정 후 승인", "반려", DECISION_HOLDOUT)


def final_decision(user_id):
    """이 이용자의 가장 최근 승인·반려·보류 기록. 없으면 None."""
    return next((e for e in reversed(user_history(user_id)) if e["decision"] in FINAL_DECISIONS), None)


def inquiry_confirmed(user_id):
    return any(e["decision"] == DECISION_INQUIRY for e in user_history(user_id))


def excluded_supports(user_id):
    """이 이용자에게서 제외했거나 '지원 수단이 맞지 않음'으로 반려한 지원."""
    return {e["support"] for e in user_history(user_id)
            if e["support"] and (e["decision"] == "제외"
                                 or (e["decision"] == "반려" and e["reason"] == WRONG_SUPPORT))}


def feedback_for(user_id):
    """다음 초안에 반영할 반려 사유 (최신 순). 이 이용자 것 먼저, 그다음 전체의 최근 말투 지적."""
    def text(e):
        return f"{e['reason']}" + (f": {e['note']}" if e["note"] else "")

    rejected = [e for e in read_log() if e["decision"] == "반려"]
    mine = [text(e) for e in reversed(rejected) if e["user_id"] == user_id]
    others = [text(e) for e in reversed(rejected)
              if e["user_id"] != user_id and e["reason"] != WRONG_SUPPORT]
    return (mine + others)[:5]
