from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml


@dataclass
class Completion:
    text: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    model_used: str = ""


class ProviderError(RuntimeError):
    pass


class AuthError(ProviderError):
    pass


def _is_auth(status: int, msg: str) -> bool:
    return status in (401, 403) or (status == 400 and "api key" in msg.lower())


class Provider:
    name = "base"

    def __init__(self, model: str):
        self.model = model

    @property
    def spec(self) -> str:
        return f"{self.name}:{self.model}"

    async def complete(self, prompt: str, system: str | None, params: dict, case_id: str = "",
                       files: list | None = None) -> Completion:
        raise NotImplementedError

    async def aclose(self) -> None:
        if client := getattr(self, "client", None):
            await client.aclose()


async def _post_with_retry(client: httpx.AsyncClient, url: str, headers: dict, body: dict, retries: int = 4) -> dict:
    last = ""
    for attempt in range(retries + 1):
        try:
            r = await client.post(url, headers=headers, json=body)
        except httpx.TransportError as e:
            last = f"network error: {e!r}"
        else:
            if r.is_success:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if _is_auth(r.status_code, r.text):
                raise AuthError(last)
            if r.status_code != 429 and r.status_code < 500:
                raise ProviderError(last)
        if attempt < retries:
            await asyncio.sleep(min(2 ** attempt + random.random(), 30))
    raise ProviderError(f"gave up after {retries + 1} attempts: {last}")


class OpenAIProvider(Provider):
    name = "openai"

    def __init__(self, model: str):
        super().__init__(model)
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.key = os.getenv("OPENAI_API_KEY", "")
        if not self.key and "api.openai.com" in self.base_url:
            raise AuthError("OPENAI_API_KEY is not set")
        self.client = httpx.AsyncClient(timeout=120)

    async def complete(self, prompt, system, params, case_id="", files=None):
        if files:
            raise ProviderError("openai provider: file attachments are not supported")
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        body = {"model": self.model, "messages": messages,
                "temperature": params.get("temperature", 0), "max_tokens": params.get("max_tokens", 512)}
        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        data = await _post_with_retry(self.client, f"{self.base_url}/chat/completions", headers, body)
        usage = data.get("usage", {})
        return Completion(
            text=data["choices"][0]["message"]["content"] or "",
            latency_ms=(time.perf_counter() - t0) * 1000,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, model: str):
        super().__init__(model)
        self.key = os.getenv("ANTHROPIC_API_KEY", "")
        if not self.key:
            raise AuthError("ANTHROPIC_API_KEY is not set")
        self.client = httpx.AsyncClient(timeout=120)

    async def complete(self, prompt, system, params, case_id="", files=None):
        content = []
        if system and params.get("system_as_user"):
            content.append({"type": "text", "text": system})
        for name, mime, data in files or []:
            kind = "document" if mime == "application/pdf" else "image"
            content.append({"type": "text", "text": f"File: {name}"})
            content.append({"type": kind, "source": {"type": "base64", "media_type": mime,
                                                     "data": base64.b64encode(data).decode()}})
        content.append({"type": "text", "text": prompt})
        body = {"model": self.model, "max_tokens": params.get("max_tokens", 512),
                "temperature": params.get("temperature", 0),
                "messages": [{"role": "user", "content": content}]}
        if system and not params.get("system_as_user"):
            body["system"] = system
        headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01"}
        t0 = time.perf_counter()
        data = await _post_with_retry(self.client, "https://api.anthropic.com/v1/messages", headers, body)
        usage = data.get("usage", {})
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return Completion(text=text, latency_ms=(time.perf_counter() - t0) * 1000,
                          input_tokens=usage.get("input_tokens", 0),
                          output_tokens=usage.get("output_tokens", 0))


def _retry_delay(data: dict, cap: float = 60.0):
    details = (data.get("error") or {}).get("details", [])
    if any("PerDay" in (v.get("quotaId") or "") for d in details for v in d.get("violations", [])):
        return None
    for d in details:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(d.get("retryDelay", "")))
        if m and float(m.group(1)) <= cap:
            return float(m.group(1))
    return None


class GeminiProvider(Provider):
    name = "gemini"
    CHAIN = ["gemini-flash-latest", "gemini-2.5-flash", "gemini-flash-lite-latest",
             "gemini-2.5-flash-lite", "gemini-2.0-flash"]
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"

    def __init__(self, model: str):
        super().__init__(model)
        self.key = os.getenv("GEMINI_API_KEY") or os.getenv("Gemini_API_KEY") or ""
        if not self.key:
            raise AuthError("GEMINI_API_KEY is not set")
        chain = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()] or self.CHAIN
        first = [] if model == "auto" else [model]
        if os.getenv("GEMINI_STRICT") == "1" and first:
            self.models = first
        else:
            self.models = list(dict.fromkeys(first + chain))
        self.client = httpx.AsyncClient(timeout=180)

    async def complete(self, prompt, system, params, case_id="", files=None):
        gen = {"temperature": params.get("temperature", 0)}
        if params.get("gemini_max_tokens"):
            gen["maxOutputTokens"] = params["gemini_max_tokens"]
        if params.get("json_output"):
            gen["responseMimeType"] = "application/json"
        parts = []
        if system and params.get("system_as_user"):
            parts.append({"text": system})
        for name, mime, data in files or []:
            parts.append({"text": f"File: {name}"})
            parts.append({"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}})
        parts.append({"text": prompt})
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen}
        if system and not params.get("system_as_user"):
            body["systemInstruction"] = {"parts": [{"text": system}]}
        headers = {"content-type": "application/json", "x-goog-api-key": self.key}
        last_err = "Gemini unavailable"
        t0 = time.perf_counter()
        waited = 0.0
        for model in self.models:
            attempt, waits = 0, 0
            while attempt < 2:
                try:
                    r = await self.client.post(self.URL.format(model), headers=headers, json=body)
                except httpx.TransportError as e:
                    last_err = str(e)
                    attempt += 1
                    await asyncio.sleep(1.5)
                    continue
                try:
                    data = r.json()
                except ValueError:
                    data = {}
                if r.is_success:
                    cand = (data.get("candidates") or [{}])[0]
                    parts = cand.get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    if not text:
                        reason = cand.get("finishReason") or (data.get("promptFeedback") or {}).get("blockReason")
                        raise ProviderError(f"{model} returned no text (reason: {reason or 'unknown'})")
                    usage = data.get("usageMetadata", {})
                    return Completion(
                        text=text,
                        latency_ms=(time.perf_counter() - t0 - waited) * 1000,
                        input_tokens=usage.get("promptTokenCount", 0),
                        output_tokens=usage.get("candidatesTokenCount", 0),
                        model_used=model,
                    )
                last_err = (data.get("error") or {}).get("message") or f"Gemini HTTP {r.status_code}"
                if _is_auth(r.status_code, last_err):
                    raise AuthError(last_err)
                if r.status_code == 400:
                    raise ProviderError(last_err)
                if r.status_code == 404:
                    break
                delay = _retry_delay(data) if r.status_code == 429 else None
                if delay is not None and waits < 3:
                    waits += 1
                    t_wait = time.perf_counter()
                    await asyncio.sleep(delay + 0.5)
                    waited += time.perf_counter() - t_wait
                    continue
                attempt += 1
                t_wait = time.perf_counter()
                await asyncio.sleep(1.5)
                waited += time.perf_counter() - t_wait
        raise ProviderError(last_err)


class MockProvider(Provider):
    name = "mock"

    @staticmethod
    def fixtures_path() -> Path:
        candidates = [os.getenv("EVALPIPE_MOCK_FIXTURES"), Path.cwd() / "fixtures" / "mock_responses.yaml",
                      Path(__file__).resolve().parent.parent / "fixtures" / "mock_responses.yaml"]
        for c in candidates:
            if c and Path(c).exists():
                return Path(c)
        raise ProviderError("mock provider: fixtures/mock_responses.yaml not found. Run from the project folder "
                            "or set EVALPIPE_MOCK_FIXTURES")

    def __init__(self, model: str):
        super().__init__(model)
        self.answers = {} if model == "judge" else yaml.safe_load(self.fixtures_path().read_text(encoding="utf-8"))
        self.latency_base = {"v1": 400, "v2": 520}.get(model, 450)

    async def complete(self, prompt, system, params, case_id="", files=None):
        await asyncio.sleep(0.005)
        rng = random.Random(f"{self.model}:{case_id}")
        latency = self.latency_base * (0.8 + 0.4 * rng.random())

        if prompt.startswith("[JUDGE]"):
            m = re.search(r"REQUIRED:(.*?)\n", prompt)
            req = [w.strip().lower() for w in (m.group(1).split(",") if m else []) if w.strip()]
            ans = prompt.split("RESPONSE:", 1)[-1].lower()
            hit = sum(1 for w in req if w in ans)
            score = round(1 + 4 * hit / len(req)) if req else 3
            return Completion(json.dumps({"score": score, "reason": f"{hit}/{len(req)} rubric points"}), latency)

        entry = self.answers.get(case_id.split("[")[0], {})
        if isinstance(entry, dict) and case_id in entry.get("matrix", {}):
            entry = entry["matrix"][case_id]
        text = entry.get(self.model, entry.get("v1", "I don't know.")) if isinstance(entry, dict) else str(entry)
        return Completion(text=text, latency_ms=latency,
                          input_tokens=len(prompt.split()) * 4 // 3,
                          output_tokens=len(text.split()) * 4 // 3)


PROVIDERS = {"gemini": GeminiProvider, "openai": OpenAIProvider,
             "anthropic": AnthropicProvider, "mock": MockProvider}


def get_provider(spec: str) -> Provider:
    if ":" not in spec:
        raise ValueError(f"Model spec must look like provider:model, got {spec!r}")
    name, model = spec.split(":", 1)
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider {name!r}. Options: {', '.join(PROVIDERS)}")
    return PROVIDERS[name](model)
