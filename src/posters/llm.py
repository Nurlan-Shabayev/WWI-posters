"""One small wrapper around Gemini: schema-checked JSON, retries, a disk cache and a usage log.

Every call goes through `LLM.json()` or `LLM.text()`. The same prompt, image and
model give the same cached answer, so rerunning a step costs nothing.
`FakeLLM` stands in for Gemini in the tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections.abc import Callable
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from posters import config
from posters.io import append_jsonl

T = TypeVar("T", bound=BaseModel)

RETRY_CODES = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


class LLM:
    """Base class: caching, retries and logging. Subclasses implement `_call`."""

    model = "base"

    def __init__(self, cache: bool = True, min_interval: float = 0.0, sleep: Callable[[float], None] = time.sleep):
        self.cache = cache
        self.min_interval = min_interval  # seconds between real calls, for free-tier limits
        self.sleep = sleep
        self._last_call = 0.0

    # ---- what subclasses provide -------------------------------------------------
    def _call(self, prompt: str, image: bytes | None, schema: type[BaseModel] | None, system: str | None):
        """Return (text, usage dict)."""
        raise NotImplementedError

    def _retryable(self, err: Exception) -> bool:
        return False

    # ---- public ------------------------------------------------------------------
    def json(
        self,
        prompt: str,
        schema: type[T],
        image: bytes | None = None,
        system: str | None = None,
        step: str = "",
        ref: str = "",
    ) -> T:
        text = self._cached(prompt, image, schema, system, step, ref)
        try:
            return schema.model_validate_json(text)
        except ValidationError:
            # One repair attempt: show the model its own answer and the error.
            text = self._cached(
                prompt + "\n\nYour last answer was not valid JSON for the schema. Answer again.",
                image,
                schema,
                system,
                step + ":repair",
                ref,
            )
            try:
                return schema.model_validate_json(text)
            except ValidationError as err:
                raise LLMError(f"{step} {ref}: answer did not match {schema.__name__}: {err}") from err

    def text(self, prompt: str, system: str | None = None, step: str = "", ref: str = "") -> str:
        return self._cached(prompt, None, None, system, step, ref)

    # ---- internals -----------------------------------------------------------------
    def _key(self, prompt, image, schema, system) -> str:
        h = hashlib.sha256()
        for part in (self.model, prompt, system or "", schema.__name__ if schema else ""):
            h.update(part.encode("utf-8") + b"\0")
        if schema:
            h.update(json.dumps(schema.model_json_schema(), sort_keys=True).encode())
        if image:
            h.update(hashlib.sha256(image).digest())
        return h.hexdigest()

    def _cached(self, prompt, image, schema, system, step, ref) -> str:
        key = self._key(prompt, image, schema, system)
        path = config.CACHE_DIR / key[:2] / f"{key}.json"
        if self.cache and path.exists():
            hit = json.loads(path.read_text(encoding="utf-8"))
            self._log(step, ref, hit.get("usage", {}), 0.0, cached=True)
            return hit["text"]
        t0 = time.time()
        text, usage = self._with_retries(prompt, image, schema, system)
        self._log(step, ref, usage, time.time() - t0, cached=False)
        if self.cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": text, "usage": usage}, ensure_ascii=False), encoding="utf-8")
        return text

    def _with_retries(self, prompt, image, schema, system, tries: int = 6):
        for attempt in range(tries):
            wait = self.min_interval - (time.time() - self._last_call)
            if wait > 0:
                self.sleep(wait)
            self._last_call = time.time()
            try:
                return self._call(prompt, image, schema, system)
            except Exception as err:  # noqa: BLE001 - provider errors vary
                if not self._retryable(err) or attempt == tries - 1:
                    raise
                pause = min(60.0, 2.0**attempt) + random.uniform(0, 1)
                print(f"  {type(err).__name__}, retrying in {pause:.0f} s")
                self.sleep(pause)
        raise AssertionError("unreachable")

    def _log(self, step, ref, usage, seconds, cached):
        tokens_in, tokens_out = usage.get("in", 0), usage.get("out", 0)
        append_jsonl(
            config.USAGE_FILE,
            {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "step": step,
                "ref": ref,
                "model": self.model,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "seconds": round(seconds, 2),
                "cached": cached,
                "usd": round((tokens_in * config.PRICE_IN + tokens_out * config.PRICE_OUT) / 1e6, 6)
                if not cached
                else 0,
            },
        )


class GeminiLLM(LLM):
    def __init__(self, model: str = config.MODEL, api_key: str | None = None, **kw):
        super().__init__(**kw)
        from google import genai

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise LLMError("Set GEMINI_API_KEY (make one at https://aistudio.google.com/apikey).")
        self.client = genai.Client(api_key=key)
        self.model = model

    def _call(self, prompt, image, schema, system):
        from google.genai import types

        contents = []
        if image:
            contents.append(types.Part.from_bytes(data=image, mime_type="image/jpeg"))
        contents.append(prompt)
        cfg = types.GenerateContentConfig(temperature=0.2 if schema else 0.8, system_instruction=system)
        if schema:
            cfg.response_mime_type = "application/json"
            cfg.response_schema = schema
        r = self.client.models.generate_content(model=self.model, contents=contents, config=cfg)
        if not r.text:
            raise LLMError(f"empty answer (finish reason: {r.candidates[0].finish_reason if r.candidates else '?'})")
        u = r.usage_metadata
        usage = {
            "in": (u.prompt_token_count or 0) if u else 0,
            "out": ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0,
        }
        return r.text, usage

    def _retryable(self, err):
        from google.genai import errors

        return isinstance(err, errors.APIError) and getattr(err, "code", None) in RETRY_CODES


class FakeLLM(LLM):
    """For tests. `responder(prompt, schema, image)` returns a pydantic object or a string."""

    model = "fake"

    def __init__(self, responder: Callable, **kw):
        kw.setdefault("cache", False)
        super().__init__(**kw)
        self.responder = responder
        self.calls = 0

    def _call(self, prompt, image, schema, system):
        self.calls += 1
        out = self.responder(prompt, schema, image)
        text = out.model_dump_json() if isinstance(out, BaseModel) else str(out)
        return text, {"in": len(prompt) // 4, "out": len(text) // 4}


def default_llm(**kw) -> LLM:
    return GeminiLLM(**kw)
