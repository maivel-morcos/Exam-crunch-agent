"""Thin LLM layer used by every agent.

All agents talk to the model through ``get_llm().structured(...)``, which returns a
validated Pydantic object. The layer also records token usage, cost and latency per
agent so the evaluation can report efficiency.
"""
from __future__ import annotations

import base64
import hashlib
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from .config import settings

T = TypeVar("T", bound=BaseModel)

# USD per 1M tokens (input, output) - Anthropic first-party prices.
PRICES = {
    "claude-fable-5-1": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-4-5": (1.0, 5.0),
}


class LLMError(RuntimeError):
    pass


@dataclass
class UsageStats:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    cost_usd: float = 0.0


@dataclass
class UsageTracker:
    by_agent: dict[str, UsageStats] = field(default_factory=lambda: defaultdict(UsageStats))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, agent: str, model: str, inp: int, out: int, seconds: float) -> None:
        # Unknown ids (e.g. dated variants) match by prefix; the offline fake costs nothing.
        key = next((k for k in PRICES if model.startswith(k)), None)
        pin, pout = PRICES[key] if key else ((0.0, 0.0) if model in ("fake", "gemini-free") else PRICES["claude-opus-5"])
        with self._lock:
            s = self.by_agent[agent]
            s.calls += 1
            s.input_tokens += inp
            s.output_tokens += out
            s.seconds += seconds
            s.cost_usd += inp / 1e6 * pin + out / 1e6 * pout

    def total(self) -> UsageStats:
        t = UsageStats()
        for s in self.by_agent.values():
            t.calls += s.calls
            t.input_tokens += s.input_tokens
            t.output_tokens += s.output_tokens
            t.seconds += s.seconds
            t.cost_usd += s.cost_usd
        return t

    def as_dict(self) -> dict:
        rows = {a: vars(s).copy() for a, s in self.by_agent.items()}
        rows["TOTAL"] = vars(self.total()).copy()
        return rows

    def reset(self) -> None:
        with self._lock:
            self.by_agent.clear()


usage = UsageTracker()


class AnthropicLLM:
    """Claude via the official Anthropic SDK with structured outputs."""

    def __init__(self, model: Optional[str] = None):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=4)
        self.model = model or settings.model

    def structured(
        self,
        *,
        agent: str,
        system: str,
        prompt: str,
        schema: Type[T],
        images: Optional[list[bytes]] = None,
        max_tokens: int = 16000,
    ) -> T:
        content: list[dict] = []
        for png in images or []:
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png",
                           "data": base64.standard_b64encode(png).decode()},
            })
        content.append({"type": "text", "text": prompt})

        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=schema,
            output_config={"effort": settings.effort},
        )
        if settings.use_fallbacks:
            # Server-side refusal fallback: if the model declines, the API reruns the
            # request on a fallback model inside the same call.
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")

        t0 = time.perf_counter()
        try:
            resp = self.client.beta.messages.parse(**kwargs)
        except self._anthropic.AuthenticationError as e:
            raise LLMError("Anthropic authentication failed - set ANTHROPIC_API_KEY in .env") from e
        except self._anthropic.BadRequestError as e:
            raise LLMError(f"Bad request from {agent}: {e.message}") from e
        except self._anthropic.APIStatusError as e:
            raise LLMError(f"API error ({e.status_code}) in {agent}: {e.message}") from e
        except self._anthropic.APIConnectionError as e:
            raise LLMError(f"Network error in {agent}: {e}") from e
        elapsed = time.perf_counter() - t0
        usage.record(agent, resp.model or self.model, resp.usage.input_tokens,
                     resp.usage.output_tokens, elapsed)

        if resp.stop_reason == "refusal":
            raise LLMError(f"{agent}: the model declined this request")
        if resp.stop_reason == "max_tokens":
            raise LLMError(f"{agent}: output hit max_tokens={max_tokens}; reduce batch size")
        if resp.parsed_output is None:
            raise LLMError(f"{agent}: model returned no parseable output")
        return resp.parsed_output


class GeminiLLM:
    """Google Gemini (free tier) via the google-genai SDK with JSON-schema output.

    The free tier has a small *daily* request quota per model (e.g. 20/day) plus a
    per-minute limit. So this backend:
    * paces requests to ``GEMINI_RPM``;
    * on a per-minute 429, waits the delay Google asks for and retries;
    * on a *daily* 429 (or unknown model), switches to the next free model in
      ``GEMINI_MODELS`` - every model has its own daily quota.
    """

    def __init__(self, models: Optional[list[str]] = None):
        import os

        from google import genai
        from google.genai import errors, types

        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise LLMError("No GEMINI_API_KEY found. Create a free key at "
                           "https://aistudio.google.com/apikey and put it in the .env file.")
        self._types, self._errors = types, errors
        self.client = genai.Client(api_key=key)
        self.models = models or settings.gemini_models
        self.exhausted: set[str] = set()
        self._gap = 60.0 / max(1, settings.gemini_rpm)
        self._next = 0.0
        self._pace = threading.Lock()

    @property
    def model(self) -> str:
        return next((m for m in self.models if m not in self.exhausted), self.models[-1])

    def _wait_turn(self) -> None:
        with self._pace:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self._gap
        if start > now:
            time.sleep(start - now)

    @staticmethod
    def _retry_delay(message: str) -> float:
        m = re.search(r"retry in ([\d.]+)s", message) or re.search(r"retryDelay'?: '?(\d+)s", message)
        return min(90.0, float(m.group(1)) + 1) if m else 20.0

    def structured(self, *, agent: str, system: str, prompt: str, schema: Type[T],
                   images: Optional[list[bytes]] = None, max_tokens: int = 16000) -> T:
        types = self._types
        parts = [types.Part.from_bytes(data=png, mime_type="image/png") for png in images or []]
        parts.append(types.Part.from_text(text=prompt))
        config = types.GenerateContentConfig(
            system_instruction=system, response_mime_type="application/json",
            response_schema=schema, max_output_tokens=max(max_tokens, 16000), temperature=0.2,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))

        last = None
        for _ in range(12):
            model = next((m for m in self.models if m not in self.exhausted), None)
            if model is None:
                raise LLMError(
                    "The free Gemini quota is used up for today on every model in GEMINI_MODELS "
                    f"({', '.join(self.models)}). It resets daily (midnight US Pacific time). "
                    "Finished steps are saved, so the next run continues where this one stopped. "
                    "Meanwhile you can demo with EXAM_CRUNCH_LLM=fake.")
            self._wait_turn()
            t0 = time.perf_counter()
            try:
                resp = self.client.models.generate_content(model=model, contents=parts, config=config)
            except self._errors.APIError as e:
                last = e
                msg = str(e)
                if e.code == 429 and "PerDay" in msg:          # daily quota: next model
                    self.exhausted.add(model)
                    continue
                if e.code == 404 or (e.code == 400 and "model" in msg.lower() and "not" in msg.lower()):
                    self.exhausted.add(model)                   # model not offered: next model
                    continue
                if e.code in (429, 500, 503):                   # per-minute limit / overload
                    time.sleep(self._retry_delay(msg))
                    continue
                raise LLMError(f"Gemini rejected the request in {agent} ({e.code}): {e.message}") from e
            meta = resp.usage_metadata
            usage.record(agent, "gemini-free", (meta.prompt_token_count or 0) if meta else 0,
                         (meta.candidates_token_count or 0) if meta else 0, time.perf_counter() - t0)
            try:
                return resp.parsed if isinstance(resp.parsed, schema) else schema.model_validate_json(resp.text or "")
            except Exception as e:                              # truncated / malformed JSON
                last = e
        raise LLMError(f"{agent}: Gemini did not return a valid answer after several tries ({last}).")


class CachedLLM:
    """Saves answers of the expensive, repeatable agents to disk. If a run stops half
    way (e.g. quota), the requests that already succeeded are not spent again."""

    CACHED_AGENTS = {"ingest-ocr", "topic_map", "weighting", "formula_sheet"}

    def __init__(self, inner):
        self.inner = inner

    @property
    def model(self):
        return self.inner.model

    def structured(self, *, agent: str, system: str, prompt: str, schema: Type[T],
                   images: Optional[list[bytes]] = None, max_tokens: int = 16000) -> T:
        if agent not in self.CACHED_AGENTS:
            return self.inner.structured(agent=agent, system=system, prompt=prompt, schema=schema,
                                         images=images, max_tokens=max_tokens)
        h = hashlib.sha256()
        for part in (agent, system, prompt, schema.__name__):
            h.update(part.encode("utf-8"))
        for img in images or []:
            h.update(img)
        path = settings.workspace / "_llm_cache" / f"{h.hexdigest()[:32]}.json"
        if path.exists():
            try:
                return schema.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                pass
        out = self.inner.structured(agent=agent, system=system, prompt=prompt, schema=schema,
                                    images=images, max_tokens=max_tokens)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(out.model_dump_json(), encoding="utf-8")
        return out


_llm = None
_llm_lock = threading.Lock()


def get_llm():
    global _llm
    with _llm_lock:
        if _llm is None:
            if settings.llm_backend == "fake":
                from .fake_llm import FakeLLM

                _llm = FakeLLM()
            elif settings.llm_backend == "anthropic":
                _llm = CachedLLM(AnthropicLLM())
            else:
                _llm = CachedLLM(GeminiLLM())
        return _llm


def set_llm(llm) -> None:
    """Swap the backend (tests, offline demo)."""
    global _llm
    with _llm_lock:
        _llm = llm
