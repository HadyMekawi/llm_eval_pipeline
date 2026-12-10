import asyncio
import json

import httpx
import pytest

from evalpipe import providers as P


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    for v in ("GEMINI_STRICT", "GEMINI_FALLBACK_MODELS", "OPENAI_API_KEY"):
        monkeypatch.delenv(v, raising=False)

    async def nosleep(_):
        pass
    monkeypatch.setattr(P.asyncio, "sleep", nosleep)


def make(spec, handler):
    p = P.get_provider(spec)
    p.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return p


def call(p):
    return asyncio.run(p.complete("q", "SYS", {"temperature": 0, "max_tokens": 400}))


def ok(text):
    return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}],
                                     "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3}})


def test_gemini_busy_then_404_then_fallback_succeeds():
    seen = []

    def h(req):
        m = req.url.path.split("/models/")[1].split(":")[0]
        seen.append(m)
        if m == "gemini-flash-latest":
            return httpx.Response(503, json={"error": {"message": "high demand"}})
        if m == "gemini-2.5-flash":
            return httpx.Response(404, json={"error": {"message": "not found"}})
        return ok("hi")

    c = call(make("gemini:auto", h))
    assert seen == ["gemini-flash-latest", "gemini-flash-latest", "gemini-2.5-flash", "gemini-flash-lite-latest"]
    assert c.text == "hi" and c.model_used == "gemini-flash-lite-latest"


def test_gemini_request_shape_has_no_output_cap():
    body = {}

    def h(req):
        body.update(json.loads(req.content))
        return ok("x")

    call(make("gemini:auto", h))
    assert body["systemInstruction"]["parts"][0]["text"] == "SYS"
    assert "maxOutputTokens" not in body["generationConfig"]


@pytest.mark.parametrize("resp", [
    httpx.Response(400, json={"error": {"message": "API key not valid. Please pass a valid API key."}}),
    httpx.Response(403, json={"error": {"message": "denied"}}),
])
def test_gemini_bad_key_stops_immediately(resp):
    n = []
    with pytest.raises(P.AuthError):
        call(make("gemini:auto", lambda r: (n.append(1), resp)[1]))
    assert len(n) == 1


def test_gemini_empty_answer_reports_reason():
    def h(r):
        return httpx.Response(200, json={"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]})

    with pytest.raises(P.ProviderError, match="SAFETY"):
        call(make("gemini:auto", h))


def test_gemini_strict_pins_model(monkeypatch):
    monkeypatch.setenv("GEMINI_STRICT", "1")
    assert make("gemini:gemini-2.5-flash", lambda r: ok("x")).models == ["gemini-2.5-flash"]


def test_openai_compatible_without_key_sends_no_auth_header(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    headers = {}

    def h(req):
        headers.update(req.headers)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    assert call(make("openai:llama3", h)).text == "hi"
    assert "authorization" not in headers


def test_anthropic_overloaded_is_retried():
    n = []

    def h(req):
        n.append(1)
        if len(n) < 3:
            return httpx.Response(529, json={"error": {}})
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]})

    assert call(make("anthropic:m", h)).text == "ok" and len(n) == 3


def test_anthropic_bad_key_is_auth_error():
    with pytest.raises(P.AuthError):
        call(make("anthropic:m", lambda r: httpx.Response(401, json={"error": {"message": "invalid x-api-key"}})))


def test_gemini_waits_for_retry_delay_then_same_model(monkeypatch):
    seen = []
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    monkeypatch.setattr(P.asyncio, "sleep", fake_sleep)

    def h(req):
        m = req.url.path.split("/models/")[1].split(":")[0]
        seen.append(m)
        if len(seen) == 1:
            return httpx.Response(429, json={"error": {"message": "quota", "details": [
                {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                 "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "12s"}]}})
        return ok("hi")

    c = call(make("gemini:auto", h))
    assert seen == ["gemini-flash-latest", "gemini-flash-latest"] and c.model_used == "gemini-flash-latest"
    assert slept == [12.5]


def test_gemini_daily_quota_moves_on_without_waiting():
    seen = []

    def h(req):
        m = req.url.path.split("/models/")[1].split(":")[0]
        seen.append(m)
        if m == "gemini-flash-latest":
            return httpx.Response(429, json={"error": {"message": "quota", "details": [
                {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
                {"retryDelay": "40s"}]}})
        return ok("hi")

    assert call(make("gemini:auto", h)).model_used == "gemini-2.5-flash"


def test_gemini_sends_files_and_system_as_user():
    body = {}

    def h(req):
        body.update(json.loads(req.content))
        return ok("{}")

    p = make("gemini:auto", h)
    asyncio.run(p.complete("Read every file above and report.", "SYSTEM AND SCHEMA",
                           {"temperature": 0, "json_output": True, "system_as_user": True},
                           files=[("rc.pdf", "application/pdf", b"%PDF-1.4")]))
    parts = body["contents"][0]["parts"]
    assert parts[0] == {"text": "SYSTEM AND SCHEMA"}
    assert parts[1] == {"text": "File: rc.pdf"}
    assert parts[2]["inline_data"]["mime_type"] == "application/pdf"
    assert parts[3] == {"text": "Read every file above and report."}
    assert "systemInstruction" not in body
    assert body["generationConfig"]["responseMimeType"] == "application/json"
