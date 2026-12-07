"""Unit tests for `GeminiLLMClient` initialization, backoff, fallback, and Pydantic parsing."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import APIStatusError, RateLimitError
from pydantic import BaseModel

from src.utils.config import EnvSettings
from src.utils.llm_client import GeminiLLMClient


class DistilledTrace(BaseModel):
    thinking: str
    answer: str
    used_theorem: bool


def _make_completion(content: str, model: str = "gemini-3.5-flash-lite") -> Any:
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=15, completion_tokens=25),
    )


def _make_rate_limit_error(retry_after: str | None = None) -> RateLimitError:
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
    resp = httpx.Response(status_code=429, headers=headers, request=req)
    return RateLimitError("Rate limit exceeded", response=resp, body={"error": "rate_limit"})


def _make_server_error(status_code: int = 503) -> APIStatusError:
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
    resp = httpx.Response(status_code=status_code, request=req)
    return APIStatusError("Upstream server error", response=resp, body={"error": "server"})


class _FakeCompletions:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return await self._handler(kwargs)


class _FakeAsyncOpenAI:
    def __init__(self, handler: Any) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(handler))

    async def close(self) -> None:
        return None


def test_client_initializes_from_env_settings() -> None:
    env = EnvSettings(
        gemini_api_key="test-key-123",
        gemini_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_model="gemini-3.1-flash-lite",
    )
    llm = GeminiLLMClient(env=env)
    cfg = llm.get_openai_compat_config()
    assert cfg["api_key"] == "test-key-123"
    assert cfg["base_url"] == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert cfg["model"] == "gemini-3.5-flash-lite"
    assert cfg["fallback_model"] == "gemini-3.1-flash-lite"
    assert str(llm._client.base_url).rstrip("/") == cfg["base_url"].rstrip("/")
    assert llm._client.api_key == "test-key-123"
    asyncio.run(llm.aclose())


def test_rate_limit_switches_to_fallback_model_with_backoff() -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def handler(kwargs: dict[str, Any]) -> Any:
        if kwargs["model"] == "gemini-3.5-flash-lite":
            raise _make_rate_limit_error(retry_after="0.5")
        return _make_completion("ok from fallback", model=kwargs["model"])

    fake_client = _FakeAsyncOpenAI(handler)
    env = EnvSettings(gemini_api_key="dummy")
    llm = GeminiLLMClient(
        env=env,
        client=fake_client,  # type: ignore[arg-type]
        sleep_fn=fake_sleep,
        base_delay=0.2,
    )

    resp = asyncio.run(llm.generate_text([{"role": "user", "content": "Solve 2+2"}]))
    assert resp.content == "ok from fallback"
    assert resp.model == "gemini-3.1-flash-lite"
    assert resp.used_fallback is True
    assert llm.stats.fallback_switches == 1
    assert len(sleeps) == 1
    assert sleeps[0] >= 0.2
    assert [c["model"] for c in fake_client.chat.completions.calls] == [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]


def test_exponential_backoff_on_5xx_errors() -> None:
    sleeps: list[float] = []
    attempts = 0

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def handler(kwargs: dict[str, Any]) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise _make_server_error(503)
        return _make_completion("recovered", model=kwargs["model"])

    fake_client = _FakeAsyncOpenAI(handler)
    env = EnvSettings(gemini_api_key="dummy")
    llm = GeminiLLMClient(
        env=env,
        client=fake_client,  # type: ignore[arg-type]
        sleep_fn=fake_sleep,
        base_delay=0.5,
        max_retries=4,
    )

    resp = asyncio.run(llm.generate_text([{"role": "user", "content": "hi"}]))
    assert resp.content == "recovered"
    assert resp.used_fallback is False
    assert len(sleeps) == 2
    assert sleeps[1] >= sleeps[0]


def test_structured_output_uses_json_object_no_strict_and_parses_pydantic() -> None:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    call_idx = 0

    async def handler(kwargs: dict[str, Any]) -> Any:
        nonlocal call_idx
        call_idx += 1
        assert kwargs["response_format"] == {"type": "json_object"}
        assert "strict" not in str(kwargs["response_format"]).lower()
        if call_idx == 1:
            return _make_completion("not valid json")
        return _make_completion(
            '```json\n{"thinking": "Apply AM-GM.", "answer": "4", "used_theorem": true}\n```'
        )

    fake_client = _FakeAsyncOpenAI(handler)
    env = EnvSettings(gemini_api_key="dummy")
    llm = GeminiLLMClient(
        env=env,
        client=fake_client,  # type: ignore[arg-type]
        sleep_fn=fake_sleep,
    )

    parsed = asyncio.run(
        llm.generate_structured([{"role": "user", "content": "x + 1/x"}], DistilledTrace)
    )
    assert isinstance(parsed, DistilledTrace)
    assert parsed.thinking == "Apply AM-GM."
    assert parsed.answer == "4"
    assert parsed.used_theorem is True
    assert llm.stats.parse_retries == 1


def test_strict_response_format_is_rejected() -> None:
    fake_client = _FakeAsyncOpenAI(lambda kwargs: asyncio.sleep(0))
    env = EnvSettings(gemini_api_key="dummy")
    llm = GeminiLLMClient(env=env, client=fake_client)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="strict"):
        asyncio.run(
            llm.generate_text(
                [{"role": "user", "content": "test"}],
                response_format={"type": "json_schema", "json_schema": {"strict": True}},
            )
        )


def test_generate_batch_preserves_order() -> None:
    async def handler(kwargs: dict[str, Any]) -> Any:
        prompt = kwargs["messages"][-1]["content"]
        return _make_completion(f"ans:{prompt}")

    fake_client = _FakeAsyncOpenAI(handler)
    env = EnvSettings(gemini_api_key="dummy")
    llm = GeminiLLMClient(env=env, client=fake_client, max_concurrency=2)  # type: ignore[arg-type]

    results = asyncio.run(
        llm.generate_batch(
            [
                [{"role": "user", "content": "p1"}],
                [{"role": "user", "content": "p2"}],
                [{"role": "user", "content": "p3"}],
            ]
        )
    )
    assert [r.content for r in results] == ["ans:p1", "ans:p2", "ans:p3"]
