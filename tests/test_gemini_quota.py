"""The free Gemini tier answers 429 both for per-minute and per-day limits.
These tests fake the API to check the backend reacts correctly to each."""
import pytest
from google.genai import errors

from exam_crunch import llm as llm_mod
from exam_crunch.llm import GeminiLLM, LLMError
from exam_crunch.schemas import PageTranscriptOut

DAILY = ("429 RESOURCE_EXHAUSTED. Quota exceeded for metric: generate_content_free_tier_requests, "
         "limit: 20 ... 'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier' Please retry in 45.4s.")
MINUTE = ("429 RESOURCE_EXHAUSTED. 'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier' "
          "Please retry in 3.2s.")


class _Resp:
    def __init__(self):
        self.parsed = PageTranscriptOut(text="ok")
        self.text = '{"text": "ok"}'
        self.usage_metadata = None


class _Models:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        step = self.script.pop(0)
        if step == "ok":
            return _Resp()
        raise errors.APIError(429, {"error": {"code": 429, "message": step, "status": "RESOURCE_EXHAUSTED"}})


def _backend(monkeypatch, script, models=("m1", "m2")):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    sleeps = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: sleeps.append(s))
    b = GeminiLLM(models=list(models))
    b._gap = 0
    fake = _Models(script)
    b.client = type("C", (), {"models": fake})()
    return b, fake, sleeps


def _call(b):
    return b.structured(agent="t", system="s", prompt="p", schema=PageTranscriptOut)


def test_daily_quota_switches_to_next_model(monkeypatch):
    b, fake, sleeps = _backend(monkeypatch, [DAILY, "ok"])
    assert _call(b).text == "ok"
    assert fake.calls == ["m1", "m2"] and not sleeps      # no pointless waiting
    assert b.model == "m2"                                 # later calls start on m2


def test_per_minute_limit_waits_the_requested_delay(monkeypatch):
    b, fake, sleeps = _backend(monkeypatch, [MINUTE, "ok"])
    assert _call(b).text == "ok"
    assert fake.calls == ["m1", "m1"] and sleeps and 4.0 <= sleeps[0] <= 5.0


def test_all_models_exhausted_gives_clear_message(monkeypatch):
    b, _, _ = _backend(monkeypatch, [DAILY, DAILY])
    with pytest.raises(LLMError, match="used up for today"):
        _call(b)
