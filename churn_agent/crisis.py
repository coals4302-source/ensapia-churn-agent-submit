"""위기 신호 감지. 해당하면 AI에게 보내지 않고 담당자에게 바로 전달한다.

규칙(표현 목록)으로만 판단한다. 놓치는 것보다 잘못 올리는 쪽이 낫다는 기준이라
일부 과장 표현도 걸릴 수 있고, 목록에 없는 표현은 놓칠 수 있다.
"""
import re

PATTERNS = [
    r"죽고\s*싶",
    r"죽어\s*버리",
    r"죽을\s*(것|거)\s*같",
    r"살고\s*싶지\s*않",
    r"살기\s*(가\s*)?싫",
    r"살아서\s*뭐",
    r"자살",
    r"자해",
    r"극단적\s*(인\s*)?(선택|생각)",
    r"(그냥|다)\s*사라지고\s*싶",
    r"없어지고\s*싶",
    r"끝내고\s*싶",
    r"목숨",
    r"유서",
    r"死にたい",
    r"消えたい",
    # 해외 스토어의 영어 리뷰
    r"(?i)kill\s+myself",
    r"(?i)want(ed)?\s+to\s+die",
    r"(?i)suicid",
    r"(?i)self[\s-]?harm",
]
_REGEX = [re.compile(p) for p in PATTERNS]


def find_crisis(text: str) -> list[str]:
    """걸린 표현 목록. 비어 있으면 위기 신호 없음."""
    hits = []
    for regex in _REGEX:
        match = regex.search(text or "")
        if match:
            hits.append(match.group(0))
    return hits
