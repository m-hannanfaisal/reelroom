"""The only module that calls a model API."""

import base64
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

DEFAULT_MODELS = {"gemini": "gemini-3.8-flash", "groq": "openai/gpt-oss-120b"}
KEY_VARS = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
RETRY_STATUSES = {408, 429, 500, 502, 503, 504}
T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    pass


@dataclass
class Usage:
    api_calls: int = 0  # HTTP requests sent, retries included
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient:
    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        *,
        timeout: float = 60,
        max_retries: int = 3,
        cache_dir: str | Path | None = None,
        use_cache: bool | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep=time.sleep,
    ):
        self.provider = (provider or os.getenv("LLM_PROVIDER") or "gemini").lower()
        if self.provider not in DEFAULT_MODELS:
            raise LLMError(f"unknown LLM_PROVIDER {self.provider!r}; use gemini or groq")
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS[self.provider]
        self.timeout = timeout
        self.max_retries = max_retries
        self.cache_dir = Path(cache_dir or os.getenv("REELROOM_CACHE_DIR") or ".cache/llm")
        if use_cache is None:
            use_cache = os.getenv("REELROOM_CACHE", "1") != "0"
        self.use_cache = use_cache
        self.transport = transport
        self.sleep = sleep
        self.usage = Usage()

    def cache_path(
        self, prompt: str, schema: type[BaseModel], image: bytes | None = None
    ) -> Path:
        parts = [prompt, self.model, schema.model_json_schema()]
        if image is not None:
            parts.append(hashlib.sha256(image).hexdigest())
        key = json.dumps(parts, sort_keys=True)
        return self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def generate(
        self,
        prompt: str,
        schema: type[BaseModel],
        deadline: float | None = None,
        image: bytes | None = None,  # JPEG
    ) -> str:
        """Return the model's raw JSON text, from the cache when possible."""
        path = self.cache_path(prompt, schema, image)
        if self.use_cache and path.exists():
            self.usage.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["text"]
        text = self._request(prompt, schema.model_json_schema(), deadline, image)
        if self.use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {"model": self.model, "text": text}
            path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return text

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        deadline: float | None = None,
        image: bytes | None = None,
    ) -> T:
        """Validate against the schema, re-asking once with the error text."""
        attempts = [prompt]
        while True:
            text = self.generate(attempts[-1], schema, deadline, image)
            try:
                return schema.model_validate_json(text)
            except ValidationError as exc:
                error = "; ".join(
                    f"{'.'.join(map(str, e['loc'])) or 'script'}: {e['msg']}" for e in exc.errors()
                )
            if len(attempts) == 2:
                # Drop the bad responses so a later run asks again.
                for sent in attempts:
                    self.cache_path(sent, schema, image).unlink(missing_ok=True)
                raise LLMError(f"invalid output after one re-ask: {error}")
            attempts.append(
                f"{prompt}\n\nYour last answer was rejected: {error}\nReturn corrected JSON only."
            )

    def _request(
        self, prompt: str, schema: dict, deadline: float | None, image: bytes | None
    ) -> str:
        if image is not None and self.provider != "gemini":
            raise LLMError(f"{self.provider} has no image input here; use gemini")
        key = os.getenv(KEY_VARS[self.provider])
        if not key:
            raise LLMError(f"{KEY_VARS[self.provider]} is not set (add it to .env)")
        if self.provider == "gemini":
            url = GEMINI_URL.format(model=self.model)
            headers = {"x-goog-api-key": key}
            parts: list[dict] = [{"text": prompt}]
            if image is not None:
                data = base64.b64encode(image).decode()
                parts.append({"inlineData": {"mimeType": "image/jpeg", "data": data}})
            body = {
                "contents": [{"parts": parts}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": schema,
                },
            }
        else:
            url = GROQ_URL
            headers = {"Authorization": f"Bearer {key}"}
            system = f"Reply with JSON matching this schema:\n{json.dumps(schema)}"
            body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
            }
        return self._parse(self._post(url, headers, body, deadline))

    def _post(self, url: str, headers: dict, body: dict, deadline: float | None) -> dict:
        with httpx.Client(transport=self.transport) as client:
            for attempt in range(self.max_retries + 1):
                timeout = self.timeout
                if deadline is not None:
                    timeout = min(timeout, deadline - time.monotonic())
                    if timeout <= 0:
                        raise LLMError("time budget exhausted")
                self.usage.api_calls += 1
                delay = 2**attempt
                try:
                    response = client.post(url, headers=headers, json=body, timeout=timeout)
                except httpx.TransportError as exc:
                    failure = type(exc).__name__
                else:
                    if response.is_success:
                        return response.json()
                    failure = f"HTTP {response.status_code}"
                    if response.status_code not in RETRY_STATUSES:
                        raise LLMError(f"{self.provider} request failed: {failure}")
                    retry_after = response.headers.get("retry-after", "")
                    if retry_after.isdigit():
                        delay = max(delay, int(retry_after))
                if attempt == self.max_retries:
                    break
                if deadline is not None and time.monotonic() + delay >= deadline:
                    break
                self.sleep(delay)
        raise LLMError(f"{self.provider} request failed after retries: {failure}")

    def _parse(self, data: dict) -> str:
        try:
            if self.provider == "gemini":
                parts = data["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                usage = data.get("usageMetadata", {})
                tokens_in = usage.get("promptTokenCount", 0)
                tokens_out = usage.get("candidatesTokenCount", 0) + usage.get(
                    "thoughtsTokenCount", 0
                )
            else:
                text = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                tokens_in = usage.get("prompt_tokens", 0)
                tokens_out = usage.get("completion_tokens", 0)
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected {self.provider} response shape") from exc
        self.usage.input_tokens += tokens_in
        self.usage.output_tokens += tokens_out
        if not text:
            raise LLMError(f"{self.provider} returned no text")
        return text
