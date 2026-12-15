"""AI 토론의 Gemini 연결. 네트워크와 키 없이 클라이언트를 가짜로 바꿔 검사한다."""
import json
import sys
import types as pytypes

import pytest
from google.genai import errors, types

from churn_agent import arena, config, gemini, llm, policy


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setitem(arena._quota, "day", None)
    monkeypatch.setitem(arena._quota, "used", 0)


class FakeResponse:
    def __init__(self, text='{"statement": "의견"}', finish="STOP", block=None, candidates=True):
        self.text = text
        self.prompt_feedback = pytypes.SimpleNamespace(block_reason=block)
        self.candidates = [pytypes.SimpleNamespace(finish_reason=finish)] if candidates else []


def fake_client(monkeypatch, response=None, exc=None):
    calls = []

    class Models:
        def generate_content(self, **kw):
            calls.append(kw)
            if exc:
                raise exc
            return response

    class Client:
        def __init__(self, **kw):
            self.models = Models()

    monkeypatch.setattr("google.genai.Client", Client)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    return calls


def one(monkeypatch, **kw):
    fake_client(monkeypatch, **kw)
    return gemini._call("sys", "user", llm._object({"statement": {"type": "string"}}))


def test_model_is_fixed_constant():
    assert config.GEMINI_MODEL == "gemini-3.5-flash-lite"


def test_success_passes_schema_and_limits(monkeypatch):
    calls = fake_client(monkeypatch, response=FakeResponse())
    schema = llm._object({"statement": {"type": "string"}})
    assert gemini._call("sys", "user", schema) == {"statement": "의견"}
    kw = calls[0]
    cfg = kw["config"]
    assert kw["model"] == config.GEMINI_MODEL
    assert cfg.response_mime_type == "application/json" and cfg.response_json_schema == schema
    assert cfg.max_output_tokens == gemini.MAX_OUTPUT_TOKENS and cfg.temperature <= 0.3


@pytest.mark.parametrize("exc,word", [
    (errors.ClientError(401, {"error": {"message": "bad"}}), "키가 올바르지"),
    (errors.ClientError(403, {"error": {"message": "bad"}}), "키가 올바르지"),
    (errors.ClientError(429, {"error": {"message": "quota"}}), "한도"),
    (errors.ServerError(503, {"error": {"message": "x"}}), "503"),
    (ConnectionError("down"), "연결하지 못했습니다"),
    (TimeoutError("slow"), "연결하지 못했습니다"),
])
def test_api_errors_become_llm_error(monkeypatch, exc, word):
    with pytest.raises(llm.LLMError, match=word):
        one(monkeypatch, exc=exc)


@pytest.mark.parametrize("resp,word", [
    (FakeResponse(block="SAFETY"), "답하지 않았습니다"),
    (FakeResponse(candidates=False), "답하지 않았습니다"),
    (FakeResponse(finish="FinishReason.SAFETY"), "답하지 않았습니다"),
    (FakeResponse(finish="FinishReason.MAX_TOKENS"), "끊겼습니다"),
    (FakeResponse(text="not json"), "읽지 못했습니다"),
    (FakeResponse(text="[1]"), "읽지 못했습니다"),
    (FakeResponse(text=None), "읽지 못했습니다"),
])
def test_bad_responses_become_llm_error(monkeypatch, resp, word):
    with pytest.raises(llm.LLMError, match=word):
        one(monkeypatch, response=resp)


def scripted(votes_ok=True):
    def call(system, user, schema):
        if "statement" in schema["properties"]:
            return {"statement": "Gemini 발언"}
        vote = {"vote": "찬성", "reason": "이유"} if votes_ok else {"vote": "모름", "reason": "x"}
        return {k: vote for k in schema["properties"]}
    return call


def test_live_debate_when_key_present(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(gemini, "_call", scripted())
    d = arena.run(1, policy.load(), [])
    assert d["source"] == "live" and d["note"] is None
    assert set(d["opinions"].values()) == {"Gemini 발언"}
    assert all(r["adopted"] for r in d["results"].values())


def test_no_key_uses_example(monkeypatch):
    monkeypatch.setattr(gemini, "_call", lambda *a: pytest.fail("키 없이 호출됨"))
    assert arena.run(1, policy.load(), [])["source"] == "example"


@pytest.mark.parametrize("fail", [
    lambda *a: (_ for _ in ()).throw(llm.LLMError("AI API에 연결하지 못했습니다.")),
    scripted(votes_ok=False),
])
def test_error_or_malformed_falls_back_to_example(monkeypatch, fail):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(gemini, "_call", fail)
    d = arena.run(1, policy.load(), [])
    assert d["source"] == "example" and d["note"] and d["votes"]


def test_daily_cap_falls_back_with_notice(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(gemini, "_call", scripted())
    monkeypatch.setattr(arena, "DEBATE_DAILY_CAP", 2)
    sources = [arena.run(1, policy.load(), [])["source"] for _ in range(3)]
    assert sources == ["live", "live", "example"]
    assert "한도" in arena.run(1, policy.load(), [])["note"]


def test_debate_input_is_aggregate_only(monkeypatch):
    seen = []
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(gemini, "_call", lambda s, u, sc: (seen.append(s + u), scripted()(s, u, sc))[1])
    arena.run(1, policy.load(), [])
    text = "\n".join(seen)
    assert "가상 시뮬레이션" in text and not __import__("re").search(r"U\d{5}", text)


def test_screen_texts_do_not_name_models(monkeypatch):
    """화면에 보이는 문구(출처 표시·오류 설명)에는 모델 이름을 쓰지 않는다."""
    import pathlib
    for f in pathlib.Path(config.ROOT, "views").glob("*.py"):
        assert "Gemini" not in f.read_text(encoding="utf-8") and "Claude" not in f.read_text(encoding="utf-8"), f
    for exc in [errors.ClientError(429, {"error": {"message": "q"}}), ConnectionError("x")]:
        with pytest.raises(llm.LLMError) as e:
            one(monkeypatch, exc=exc)
        assert "Gemini" not in str(e.value)
