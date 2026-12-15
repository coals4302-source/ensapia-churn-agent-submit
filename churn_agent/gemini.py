"""AI 토론 전용 Gemini 호출. 글 분석·메시지 초안은 llm.py(Claude)를 그대로 쓴다.

키(GEMINI_API_KEY)는 st.secrets 또는 환경 변수에서만 읽고, 출력·기록하지 않는다.
키가 없거나 오류가 나면 호출한 쪽(arena)이 저장된 예시 토론으로 대신한다.
"""
import json
import os

import streamlit as st

from churn_agent.config import GEMINI_MODEL
from churn_agent.llm import LLMError

MAX_OUTPUT_TOKENS = 2000
TEMPERATURE = 0.2
TIMEOUT_MS = 60_000


def api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:  # secrets.toml 이 없는 환경
        key = None
    return key or os.environ.get("GEMINI_API_KEY")


def is_live():
    return bool(api_key())


def _call(system, user, schema):
    """schema(JSON 스키마)에 맞는 dict 를 돌려준다. 실패하면 LLMError(한국어 설명)."""
    from google import genai
    from google.genai import errors, types

    try:
        client = genai.Client(api_key=api_key(), http_options=types.HttpOptions(timeout=TIMEOUT_MS))
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=TEMPERATURE,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
    except errors.APIError as e:
        code = getattr(e, "code", None)
        if code in (401, 403) or (code == 400 and "API key" in str(e)):
            raise LLMError("AI 토론용 API 키가 올바르지 않습니다.") from e
        if code == 429:
            raise LLMError("AI 요청 한도를 넘었습니다. 잠시 후 다시 시도해야 합니다.") from e
        raise LLMError(f"AI API 오류({code})가 발생했습니다.") from e
    except Exception as e:  # noqa: BLE001  네트워크·시간 초과 등
        raise LLMError("AI API에 연결하지 못했습니다.") from e

    candidates = getattr(response, "candidates", None) or []
    block = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
    if block or not candidates:
        raise LLMError("AI가 이 요청에 답하지 않았습니다. 담당자가 직접 확인해 주세요.")
    reason = str(getattr(candidates[0], "finish_reason", "") or "")
    if "MAX_TOKENS" in reason:
        raise LLMError("AI 응답이 중간에 끊겼습니다.")
    if reason and not reason.endswith("STOP"):
        raise LLMError("AI가 이 요청에 답하지 않았습니다. 담당자가 직접 확인해 주세요.")
    try:
        data = json.loads(response.text or "")
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        raise LLMError("AI 응답을 읽지 못했습니다.") from e
    if not isinstance(data, dict):
        raise LLMError("AI 응답을 읽지 못했습니다.")
    return data
