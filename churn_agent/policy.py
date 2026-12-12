"""바로 대응이 따르는 운영 규칙. 담당자가 승인한 회고 수정안만 이 값을 바꾼다."""
import copy
import json

from churn_agent import config

DEFAULT = {
    "version": 1,
    # 등급 하한 (이 값 이상이면 해당 등급)
    "grades": {name: low for name, low in config.GRADES if name != "관심"},
    # 톰슨 샘플링이 참고하는 장기 기억(회고에서 승인된 주기)
    "memory_cycles": [],
    "tone": "기본",
    "history": [],
}


def path():
    return config.LOG_DIR / "policy.json"


def load():
    if path().exists():
        try:
            return json.loads(path().read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return copy.deepcopy(DEFAULT)


def save(policy):
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    path().write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")


def reset():
    path().unlink(missing_ok=True)


def grade_of(risk, policy=None):
    grades = (policy or load())["grades"]
    for name in ["심각", "경고", "주의"]:
        if risk >= grades[name]:
            return name
    return "관심"


def previous(policy):
    """직전 버전의 규칙. 없으면 None."""
    return policy["history"][-1] if policy["history"] else None


def apply_changes(policy, changes):
    """승인된 수정안을 반영한 새 버전을 만들어 저장한다."""
    new = copy.deepcopy(policy)
    snapshot = {k: copy.deepcopy(v) for k, v in policy.items() if k != "history"}
    new["history"] = policy["history"] + [snapshot]
    new["version"] = policy["version"] + 1
    for change in changes:
        if change["key"] == "memory_cycles":
            new["memory_cycles"] = sorted(set(new["memory_cycles"]) | {change["value"]})
        elif change["key"] == "warning_threshold":
            new["grades"]["경고"] = change["value"]
        elif change["key"] == "tone":
            new["tone"] = change["value"]
    save(new)
    return new
