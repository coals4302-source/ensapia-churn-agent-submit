"""AI 토론: 역할이 다른 세 AI가 지난 14일의 결과를 두고 의견을 나누고 투표한다.

수치와 수정안 후보는 코드가 만든다. AI는 그 후보를 두고 의견 → 반박 → 투표만 한다.
과반(2표 이상)이 찬성한 수정안만 담당자에게 승인 후보로 올라가고, 반대 의견도 남긴다.
토론은 Gemini가 한다. 키(GEMINI_API_KEY)가 없거나 오류가 나거나 하루 한도를 넘으면
미리 써 둔 예시 문장에 이번 주기의 수치를 채워 보여준다.
AI에게 가는 입력은 evidence_text()가 만든 집계 수치와 수정안 제목뿐이다
(가상 데이터의 집단별 복귀율·비용·기준 효과. 이용자 개인 정보, 문의·리뷰 원문은 들어가지 않는다).
"""
import json
import threading
from datetime import date

from churn_agent import gemini, llm, memory
from churn_agent.config import DEBATE_DAILY_CAP, SUPPORT_LABELS
from churn_agent.data import load_users

ROLES = {
    "advocate": ("이용자 대변인", "메시지와 지원이 이용자에게 부담스럽거나 과금을 압박하지 않았는지 본다."),
    "analyst": ("데이터 분석가", "복귀율 차이가 우연이 아니라고 할 만한지 표본 수와 보류군으로 본다."),
    "manager": ("운영 책임자", "지원 비용만큼의 효과가 있었는지, 담당자가 감당할 수 있는지 본다."),
}
VOTES = ["찬성", "반대", "보류"]
# 1명에게 지원할 때의 비용 (가정값, 원). 실제 값은 운영팀에 확인해야 한다.
UNIT_COST = {"exchange_ticket": 300, "free_ticket": 500, "outfit_rec": 50, "friend_rec": 50}
THRESHOLD_STEP = 0.05
MIN_WARNING = 0.25
SOFT_TONE = "부드럽게"


# ---------- 근거 수치 ----------

def threshold_effect(current, proposed):
    """지원 없음 집단의 실제 결과로, 경고 기준을 바꾸면 무엇이 달라지는지."""
    users = load_users()
    control = users[users.campaign == "none"]
    out = {}
    for key, t in [("current", current), ("proposed", proposed)]:
        flagged = control.risk >= t
        out[key] = {
            "threshold": t,
            "targets_all": int((users.risk >= t).sum()),
            "recall": float(control.churned[flagged].sum() / control.churned.sum()),
            "precision": float(control.churned[flagged].mean()),
        }
    return out


def evidence_for(cycle, policy, log):
    summary = memory.cycle_summary(cycle)
    cost = {}
    for s, r in summary["by_support"].items():
        spent = r["n_treated"] * UNIT_COST[s]
        extra = r["n_treated"] * r["diff"] if r["diff"] is not None else 0
        cost[s] = {"unit_cost": UNIT_COST[s], "spent": spent,
                   "cost_per_return": int(spent / extra) if extra > 0.5 else None}
    rejections = {}
    for e in log:
        if e["decision"] == "반려":
            rejections[e["reason"]] = rejections.get(e["reason"], 0) + 1
    current = policy["grades"]["경고"]
    proposed = round(current - THRESHOLD_STEP, 2)
    return {
        **summary,
        "cost": cost,
        "rejections": rejections,
        "approvals": sum(1 for e in log if e["decision"] in ("승인", "수정 후 승인")),
        "threshold": threshold_effect(current, proposed) if proposed >= MIN_WARNING else None,
        "tone": policy["tone"],
    }


def proposals_for(evidence, policy):
    cycle = evidence["cycle"]
    out = []
    if cycle not in policy["memory_cycles"]:
        out.append({
            "id": "support", "kind": "지원 선택",
            "title": f"{cycle}주기 결과를 실험 후보 선택(톰슨 샘플링)의 장기 기억에 반영한다",
            "change": {"key": "memory_cycles", "value": cycle},
        })
    t = evidence["threshold"]
    if t:
        out.append({
            "id": "threshold", "kind": "등급 기준",
            "title": f"'경고' 기준을 위험도 {t['current']['threshold']:.0%}에서 "
                     f"{t['proposed']['threshold']:.0%}로 낮춘다",
            "change": {"key": "warning_threshold", "value": t["proposed"]["threshold"]},
        })
    if policy["tone"] != SOFT_TONE:
        out.append({
            "id": "tone", "kind": "메시지 말투",
            "title": f"안내 메시지의 기본 말투를 '{policy['tone']}'에서 '{SOFT_TONE}'로 바꾼다",
            "change": {"key": "tone", "value": SOFT_TONE},
        })
    return out


def evidence_text(e):
    """AI에게 주는 근거 요약."""
    def pct(x):
        return "자료 없음" if x is None else f"{x:.1%}"

    o = e["overall"]
    lines = [
        f"{e['cycle']}주기 대상 {e['n']}명 (14일 뒤 결과는 가상 시뮬레이션 값)",
        f"전체: 지원군 {o['n_treated']}명 복귀율 {pct(o['rate_treated'])}, 보류군 {o['n_holdout']}명 "
        f"{pct(o['rate_holdout'])}, 차이 {pct(o['diff'])} (95% 구간 {pct(o['low'])} ~ {pct(o['high'])})",
    ]
    for s, r in e["by_support"].items():
        c = e["cost"][s]
        lines.append(
            f"- {SUPPORT_LABELS[s]}: 지원 {r['n_treated']} / 보류 {r['n_holdout']}, 차이 {pct(r['diff'])} "
            f"(95% 구간 {pct(r['low'])} ~ {pct(r['high'])}), 1인 비용 {c['unit_cost']}원(가정), "
            f"추가 복귀 1명당 {c['cost_per_return'] or '계산 불가'}원"
        )
    lines.append(f"담당자 승인 {e['approvals']}건, 반려 사유별 건수 {e['rejections'] or '없음'}")
    t = e["threshold"]
    if t:
        for key, name in [("current", "현재"), ("proposed", "제안")]:
            r = t[key]
            lines.append(f"{name} 경고 기준 {r['threshold']:.0%}: 대상 {r['targets_all']}명, "
                         f"실제 이탈자 중 {r['recall']:.1%} 포착, 대상 중 실제 이탈 {r['precision']:.1%}")
    lines.append(f"현재 메시지 말투: {e['tone']}. 말투별 효과를 비교한 결과 데이터는 없음.")
    return "\n".join(lines)


# ---------- 토론 ----------

def tally(votes, proposals):
    results = {}
    for p in proposals:
        mine = votes[p["id"]]
        count = {v: sum(1 for x in mine.values() if x["vote"] == v) for v in VOTES}
        adopted = count["찬성"] >= 2
        minority = "반대" if adopted else "찬성"
        dissent = [
            f"{ROLES[role][0]}({x['vote']}): {x['reason']}"
            for role, x in mine.items()
            if (x["vote"] != "찬성" if adopted else x["vote"] == minority)
        ]
        results[p["id"]] = {"count": count, "adopted": adopted, "dissent": dissent}
    return results


def example_debate(e, proposals):
    """미리 써 둔 문장에 이번 주기의 수치를 채운다. 표는 아래의 단순 규칙으로 정한다."""
    o = e["overall"]
    significant = o["low"] is not None and o["low"] > 0
    diff = f"{o['diff'] * 100:+.1f}%p" if o["diff"] is not None else "자료 없음"
    interval = f"{o['low'] * 100:+.1f} ~ {o['high'] * 100:+.1f}%p" if o["low"] is not None else "자료 없음"
    free = e["cost"]["free_ticket"]["cost_per_return"]
    t = e["threshold"]
    more = t["proposed"]["targets_all"] - t["current"]["targets_all"] if t else 0
    gain = t["proposed"]["recall"] - t["current"]["recall"] if t else 0

    opinions = {
        "advocate": "복귀율만 보면 안 됩니다. 메시지를 받는 사람이 감시당한다고 느끼거나 서두르게 되면 "
                    "남아 있어도 만족이 아닙니다. 말투를 더 부드럽게 하고, 대상을 늘리는 건 신중해야 합니다.",
        "analyst": f"지원군과 보류군의 복귀율 차이는 {diff} (95% 구간 {interval})입니다. "
                   + ("구간이 0보다 위라서 이번 주기에는 지원이 효과가 있었다고 볼 만합니다. "
                      if significant else "구간이 0을 포함해서 효과가 있었다고 말하기 어렵습니다. ")
                   + "지원별로는 표본이 작아 순위를 단정할 수 없습니다.",
        "manager": "비용을 함께 봐야 합니다. "
                   + (f"무료 뽑기티켓은 추가 복귀 1명에 약 {free:,}원(비용은 가정값)이 듭니다. "
                      if free else "무료 뽑기티켓은 이번 주기에 추가 복귀가 뚜렷하지 않았습니다. ")
                   + (f"경고 기준을 낮추면 대상이 {more:,}명 늘고 이탈자 포착은 {gain * 100:.1f}%p 오릅니다." if t else ""),
    }
    rebuttals = {
        "advocate": "운영 책임자께: 대상이 늘면 위험하지 않았던 사람도 메시지를 더 받습니다. "
                    "포착률 숫자만으로 늘리면 알림이 쌓여 오히려 떠날 수 있고, 그건 이번 결과에 잡히지 않습니다.",
        "analyst": "대변인께: 부담감은 중요하지만 지금 데이터에는 말투별 비교가 없습니다. "
                   "말투를 바꾸면 좋아진다는 건 가설이며, 바꾼 뒤 나눠서 비교해야 확인됩니다.",
        "manager": "분석가께: 표본이 더 쌓일 때까지 아무것도 안 바꾸면 학습이 늦습니다. "
                   "톰슨 샘플링은 불확실한 지원도 계속 시험하니 결과를 반영하면서 지켜볼 수 있습니다.",
    }
    reasons = {
        "support": {
            "advocate": ("찬성", "한 가지 지원만 밀어붙이지 않고 결과를 보며 고르는 방식이라 괜찮습니다."),
            "analyst": ("찬성", "보류군이 있는 결과입니다. 사전분포의 무게가 있어 한 주기에 크게 흔들리지 않습니다."
                        if significant else
                        "효과는 불확실하지만 톰슨 샘플링은 불확실성을 그대로 반영하므로 넣어도 됩니다."),
            "manager": ("찬성", "추가 비용 없이 다음 선택이 결과를 따라갑니다."),
        },
        "threshold": {
            "advocate": ("반대", f"메시지를 받는 사람이 {more:,}명 늘어납니다. 부담이 커질 수 있습니다."),
            "analyst": ("찬성" if gain >= 0.03 else "반대",
                        f"실제 이탈자 포착이 {gain * 100:.1f}%p 늘어납니다. 대신 대상의 정확도는 낮아집니다."),
            "manager": ("찬성" if t and t["proposed"]["precision"] >= 0.45 else "반대",
                        f"늘어난 뒤에도 대상 중 실제 이탈 비율은 "
                        f"{t['proposed']['precision']:.0%}입니다." if t else ""),
        },
        "tone": {
            "advocate": ("찬성", "천천히 보셔도 된다는 말투가 압박감을 가장 줄입니다."),
            "analyst": ("반대", "말투의 효과를 보여주는 데이터가 아직 없습니다. 나눠서 비교한 뒤 정해야 합니다."),
            "manager": ("찬성", "비용이 들지 않고 되돌리기 쉽습니다."),
        },
    }
    votes = {
        p["id"]: {role: {"vote": reasons[p["id"]][role][0], "reason": reasons[p["id"]][role][1]}
                  for role in ROLES}
        for p in proposals
    }
    return opinions, rebuttals, votes


def _system(role):
    name, job = ROLES[role]
    return (
        f"너는 모바일 아바타 앱 '포켓트윈' 운영 회고 회의의 '{name}'이다. 네 역할: {job}\n"
        "주어진 수치만 근거로 말하고, 없는 수치를 지어내지 않는다. 불확실하면 불확실하다고 말한다.\n"
        "14일 뒤 결과는 가상 시뮬레이션 값이다. 한국어로 2~4문장."
    )


def _check(cast, proposals):
    """AI 응답이 투표 형식을 지켰는지 확인한다. 어긋나면 LLMError."""
    try:
        for r in ROLES:
            for p in proposals:
                v = cast[r][p["id"]]
                if v["vote"] not in VOTES or not isinstance(v["reason"], str):
                    raise ValueError
    except (KeyError, TypeError, ValueError) as e:
        raise llm.LLMError("AI 응답을 읽지 못했습니다.") from e


def _statement(call, system, user, say):
    text = call(system, user, say).get("statement")
    if not isinstance(text, str) or not text.strip():
        raise llm.LLMError("AI 응답을 읽지 못했습니다.")
    return text


def live_debate(e, proposals, call=None):
    call = call or gemini._call
    facts = evidence_text(e) + "\n\n수정안 후보:\n" + "\n".join(f"- ({p['id']}) {p['title']}" for p in proposals)
    say = llm._object({"statement": {"type": "string"}})
    opinions = {r: _statement(call, _system(r), f"{facts}\n\n먼저 네 의견을 말해라.", say) for r in ROLES}
    transcript = "\n".join(f"{ROLES[r][0]}: {t}" for r, t in opinions.items())
    rebuttals = {
        r: _statement(call, _system(r), f"{facts}\n\n1라운드 의견:\n{transcript}\n\n다른 참가자의 의견에 반박하거나 보완해라.", say)
        for r in ROLES
    }
    transcript += "\n" + "\n".join(f"{ROLES[r][0]} (반박): {t}" for r, t in rebuttals.items())
    ballot = llm._object(
        {p["id"]: llm._object({"vote": {"type": "string", "enum": VOTES}, "reason": {"type": "string"}})
         for p in proposals}
    )
    cast = {
        r: call(_system(r), f"{facts}\n\n토론:\n{transcript}\n\n수정안마다 투표하고 이유를 한 문장으로 말해라.", ballot)
        for r in ROLES
    }
    _check(cast, proposals)
    votes = {p["id"]: {r: cast[r][p["id"]] for r in ROLES} for p in proposals}
    return opinions, rebuttals, votes


# ---------- 하루 한도 (메모리에만 두는 횟수. 이용자 정보는 저장하지 않는다) ----------

_quota = {"day": None, "used": 0}
_quota_lock = threading.Lock()


def reserve_live_debate():
    """실시간 토론 1회를 쓸 수 있으면 True 로 횟수를 올린다. 날짜가 바뀌면 0부터."""
    today = date.today().isoformat()
    with _quota_lock:
        if _quota["day"] != today:
            _quota.update(day=today, used=0)
        if _quota["used"] >= DEBATE_DAILY_CAP:
            return False
        _quota["used"] += 1
        return True


def run(cycle, policy, log):
    evidence = evidence_for(cycle, policy, log)
    proposals = proposals_for(evidence, policy)
    source, note = "example", None
    result = None
    if gemini.is_live() and proposals:
        if not reserve_live_debate():
            note = f"오늘 실시간 AI 토론 한도({DEBATE_DAILY_CAP}회)에 도달해 저장된 예시를 보여줍니다."
        else:
            try:
                result, source = live_debate(evidence, proposals), "live"
            except llm.LLMError as err:
                note = str(err)
    opinions, rebuttals, votes = result or example_debate(evidence, proposals)
    return json.loads(json.dumps({
        "cycle": cycle,
        "source": source,
        "note": note,
        "evidence": evidence,
        "proposals": proposals,
        "opinions": opinions,
        "rebuttals": rebuttals,
        "votes": votes,
        "results": tally(votes, proposals),
    }, ensure_ascii=False))
