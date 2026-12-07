"""Async OpenAI-compatible client for Google AI Studio (Gemini) with backoff & fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from src.utils.config import EnvSettings, load_env

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)
SleepFn = Callable[[float], Awaitable[None]]

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_INVALID_JSON_ESCAPE_RE = re.compile(r'(?<!\\)\\(?![\\"bfnrtu/])')


class LLMResponse(BaseModel):
    """Normalized response returned by `GeminiLLMClient`."""

    content: str
    model: str
    used_fallback: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass
class ClientStats:
    """Runtime call/retry/fallback counters."""

    total_requests: int = 0
    retries: int = 0
    fallback_switches: int = 0
    parse_retries: int = 0


def _extract_json_payload(raw_text: str) -> str:
    """Strip markdown fences and isolate the outermost JSON object or array."""
    text = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    first_brace = text.find("{")
    first_bracket = text.find("[")
    starts = [idx for idx in (first_brace, first_bracket) if idx != -1]
    if not starts:
        return text

    start = min(starts)
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    end = text.rfind(close_ch)
    if end > start:
        return text[start : end + 1]
    return text[start:]


def _parse_retry_after(exc: BaseException) -> float | None:
    """Extract Retry-After header in seconds if present on an OpenAI error."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if not headers:
        return None
    raw_val = headers.get("retry-after") or headers.get("Retry-After")
    if raw_val is None:
        return None
    try:
        parsed = float(raw_val)
    except (TypeError, ValueError):
        return None
    return max(0.0, parsed)


class GeminiLLMClient:
    """Async wrapper over `AsyncOpenAI` for Google AI Studio OpenAI-compatible endpoints."""

    def __init__(
        self,
        *,
        env: EnvSettings | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        max_retries: int = 4,
        base_delay: float = 1.0,
        max_delay: float = 30.0,
        timeout: float = 120.0,
        max_concurrency: int = 8,
        client: AsyncOpenAI | None = None,
        sleep_fn: SleepFn | None = None,
    ) -> None:
        resolved_env = env
        if resolved_env is None and (api_key is None or base_url is None):
            resolved_env = load_env()

        self.api_key = api_key if api_key is not None else resolved_env.gemini_api_key  # type: ignore[union-attr]
        self.base_url = base_url if base_url is not None else resolved_env.gemini_base_url  # type: ignore[union-attr]
        if not self.api_key or not self.api_key.strip():
            raise ValueError("GEMINI_API_KEY must be non-empty")

        self.primary_model = primary_model or (
            resolved_env.gemini_model if resolved_env else "gemini-3.5-flash-lite"
        )
        self.fallback_model = fallback_model or (
            resolved_env.gemini_fallback_model if resolved_env else "gemini-3.1-flash-lite"
        )
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.timeout = timeout
        self.max_concurrency = max_concurrency

        self._owns_client = client is None
        self._client = client or AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            max_retries=0,
            timeout=self.timeout,
        )
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._sleep: SleepFn = sleep_fn or asyncio.sleep
        self.stats = ClientStats()

    async def __aenter__(self) -> GeminiLLMClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying `AsyncOpenAI` client if owned by this wrapper."""
        if self._owns_client:
            await self._client.close()

    def get_openai_compat_config(self) -> dict[str, str]:
        """Return OpenAI-compatible credentials and model names (e.g. for RAGAS / langchain-openai)."""
        return {
            "base_url": self.base_url,
            "api_key": self.api_key,
            "model": self.primary_model,
            "fallback_model": self.fallback_model,
        }

    def _compute_backoff_delay(self, attempt: int, exc: BaseException) -> float:
        retry_after = _parse_retry_after(exc)
        exp_delay = min(self.max_delay, self.base_delay * (2**attempt))
        jitter = random.uniform(0.0, 0.25 * exp_delay)
        delay = exp_delay + jitter
        if retry_after is not None:
            delay = max(delay, min(self.max_delay, retry_after))
        return delay

    @staticmethod
    def _is_retryable_error(exc: BaseException) -> bool:
        if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
            return True
        if isinstance(exc, APIStatusError):
            return exc.status_code >= 500 or exc.status_code == 429
        return False

    @staticmethod
    def _is_rate_limit(exc: BaseException) -> bool:
        if isinstance(exc, RateLimitError):
            return True
        if isinstance(exc, APIStatusError) and exc.status_code == 429:
            return True
        return False

    async def _call_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        async with self._semaphore:
            self.stats.total_requests += 1
            return await self._client.chat.completions.create(**kwargs)

    async def generate_text(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        model: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Generate text with exponential backoff on 429/5xx and automatic fallback model switch."""
        if response_format is not None and "strict" in json.dumps(response_format):
            raise ValueError("`strict` JSON schema mode is disabled for Google AI Studio compatibility")

        active_model = model or self.primary_model
        can_fallback = bool(self.fallback_model and active_model != self.fallback_model)
        used_fallback = False
        msg_list = [dict(m) for m in messages]

        attempt = 0
        last_exc: BaseException | None = None

        while True:
            try:
                completion = await self._call_chat_completion(
                    model=active_model,
                    messages=msg_list,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                )
                choice = completion.choices[0]
                content = choice.message.content or ""
                usage = getattr(completion, "usage", None)
                return LLMResponse(
                    content=content,
                    model=getattr(completion, "model", None) or active_model,
                    used_fallback=used_fallback,
                    prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                    completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                )
            except Exception as exc:
                last_exc = exc
                if not self._is_retryable_error(exc):
                    raise

                # Switch immediately from primary to fallback on rate limit (429)
                if self._is_rate_limit(exc) and can_fallback and not used_fallback:
                    delay = self._compute_backoff_delay(attempt, exc)
                    logger.warning(
                        "Rate limit on %s; backing off %.2fs and switching to fallback %s",
                        active_model,
                        delay,
                        self.fallback_model,
                    )
                    self.stats.fallback_switches += 1
                    self.stats.retries += 1
                    await self._sleep(delay)
                    active_model = self.fallback_model
                    used_fallback = True
                    attempt = 0
                    continue

                if attempt >= self.max_retries:
                    if can_fallback and not used_fallback:
                        logger.warning(
                            "Exhausted retries on %s; switching to fallback %s",
                            active_model,
                            self.fallback_model,
                        )
                        self.stats.fallback_switches += 1
                        active_model = self.fallback_model
                        used_fallback = True
                        attempt = 0
                        continue
                    assert last_exc is not None
                    raise last_exc from exc

                delay = self._compute_backoff_delay(attempt, exc)
                self.stats.retries += 1
                logger.warning(
                    "Retryable error on %s (attempt %d/%d): %s. Sleeping %.2fs",
                    active_model,
                    attempt + 1,
                    self.max_retries,
                    type(exc).__name__,
                    delay,
                )
                await self._sleep(delay)
                attempt += 1

    async def generate_structured(
        self,
        messages: Sequence[dict[str, str]],
        response_model: type[TModel],
        *,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        model: str | None = None,
        max_parse_retries: int = 2,
    ) -> TModel:
        """Generate structured output parsed locally via Pydantic (without `strict: true`)."""
        schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        schema_instruction = (
            "Return ONLY a valid JSON object matching this JSON Schema (no markdown fences, no extra text):\n"
            f"{schema_json}"
        )

        conversation = [dict(m) for m in messages]
        if conversation and conversation[0].get("role") == "system":
            conversation[0]["content"] = f"{conversation[0]['content']}\n\n{schema_instruction}"
        else:
            conversation.insert(0, {"role": "system", "content": schema_instruction})

        last_error: Exception | None = None
        for parse_attempt in range(max_parse_retries + 1):
            response = await self.generate_text(
                conversation,
                temperature=temperature,
                max_tokens=max_tokens,
                model=model,
                response_format={"type": "json_object"},
            )
            payload = _extract_json_payload(response.content)
            try:
                return response_model.model_validate_json(payload)
            except (ValidationError, ValueError) as exc:
                repaired = _INVALID_JSON_ESCAPE_RE.sub(r"\\\\", payload)
                if repaired != payload:
                    try:
                        return response_model.model_validate_json(repaired)
                    except (ValidationError, ValueError):
                        pass
                last_error = exc
                if parse_attempt >= max_parse_retries:
                    break
                self.stats.parse_retries += 1
                conversation.append({"role": "assistant", "content": response.content})
                conversation.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed JSON/schema validation: {exc}. "
                            "Reply ONLY with a corrected valid JSON object matching the schema."
                        ),
                    }
                )

        raise ValueError(
            f"Failed to parse structured response as {response_model.__name__} "
            f"after {max_parse_retries + 1} attempts: {last_error}"
        )

    async def generate_batch(
        self,
        batch_messages: Sequence[Sequence[dict[str, str]]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        model: str | None = None,
    ) -> list[LLMResponse]:
        """Run a batch of chat completion requests concurrently under the client semaphore."""
        tasks = [
            self.generate_text(
                msgs,
                temperature=temperature,
                max_tokens=max_tokens,
                model=model,
            )
            for msgs in batch_messages
        ]
        return list(await asyncio.gather(*tasks))
