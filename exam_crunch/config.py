"""Central configuration, loaded from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


@dataclass
class WeightingParams:
    """Knobs of the transparent priority formula (see docs/ARCHITECTURE.md)."""

    w_marks: float = 0.50       # share of past-exam marks
    w_frequency: float = 0.35   # fraction of past exams the topic appeared in
    w_lecture: float = 0.15     # share of lecture slides (prior for unseen topics)
    recency_decay: float = 0.85  # weight of an exam = decay ** (age in exams); 1.0 = no decay
    minutes_per_slide: float = 3.0  # study-time estimate used for marks-per-hour


FREE_GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-2.5-flash", "gemini-3.5-flash-lite",
                      "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]


def _gemini_models() -> list[str]:
    """GEMINI_MODELS (comma list) replaces the default list; a single GEMINI_MODEL is
    just tried first. Each model has its own free daily quota."""
    if _env("GEMINI_MODELS"):
        return [m.strip() for m in _env("GEMINI_MODELS").split(",") if m.strip()]
    first = [_env("GEMINI_MODEL")] if _env("GEMINI_MODEL") else []
    return list(dict.fromkeys(first + FREE_GEMINI_MODELS))


@dataclass
class Settings:
    # LLM
    # gemini (free tier, default) | anthropic (paid) | fake (offline heuristic)
    llm_backend: str = field(default_factory=lambda: _env("EXAM_CRUNCH_LLM", "gemini"))
    # Free models tried in order; when one hits its daily quota the next one is used.
    gemini_models: list = field(default_factory=lambda: _gemini_models())
    gemini_rpm: int = field(default_factory=lambda: int(_env("GEMINI_RPM", "5")))  # stay under free-tier limits
    model: str = field(default_factory=lambda: _env("EXAM_CRUNCH_MODEL", "claude-opus-5"))  # anthropic only
    effort: str = field(default_factory=lambda: _env("EXAM_CRUNCH_EFFORT", "medium"))
    use_fallbacks: bool = field(default_factory=lambda: _env("EXAM_CRUNCH_FALLBACKS", "1") == "1")
    vision_ocr: bool = field(default_factory=lambda: _env("EXAM_CRUNCH_VISION_OCR", "1") == "1")
    # also re-read equation-heavy exam pages with vision (many extra calls; off for free quotas)
    vision_math: bool = field(default_factory=lambda: _env("EXAM_CRUNCH_VISION_MATH", "0") == "1")
    exam_batch_pages: int = field(default_factory=lambda: int(_env("EXAM_CRUNCH_EXAM_BATCH_PAGES", "45")))
    assign_batch: int = field(default_factory=lambda: int(_env("EXAM_CRUNCH_ASSIGN_BATCH", "600")))
    max_workers: int = field(default_factory=lambda: int(_env("EXAM_CRUNCH_WORKERS", "2")))

    # Paths
    data_dir: Path = field(default_factory=lambda: Path(_env("EXAM_CRUNCH_DATA", str(ROOT / "data"))))
    workspace: Path = field(default_factory=lambda: Path(_env("EXAM_CRUNCH_WORKSPACE", str(ROOT / "workspace"))))

    # Google (optional; everything falls back to local files)
    google_service_account_file: str = field(default_factory=lambda: _env("GOOGLE_SERVICE_ACCOUNT_FILE"))
    google_sheet_id: str = field(default_factory=lambda: _env("GOOGLE_SHEET_ID"))
    google_calendar_id: str = field(default_factory=lambda: _env("GOOGLE_CALENDAR_ID"))
    timezone: str = field(default_factory=lambda: _env("EXAM_CRUNCH_TZ", "Africa/Cairo"))

    # Email (SMTP, e.g. Gmail with an app password)
    smtp_host: str = field(default_factory=lambda: _env("SMTP_HOST", "smtp.gmail.com"))
    smtp_port: int = field(default_factory=lambda: int(_env("SMTP_PORT", "587")))
    smtp_user: str = field(default_factory=lambda: _env("SMTP_USER"))
    smtp_password: str = field(default_factory=lambda: _env("SMTP_PASSWORD"))
    email_to: str = field(default_factory=lambda: _env("EMAIL_TO"))

    weighting: WeightingParams = field(default_factory=lambda: WeightingParams(
        w_marks=_float("W_MARKS", 0.50),
        w_frequency=_float("W_FREQUENCY", 0.35),
        w_lecture=_float("W_LECTURE", 0.15),
        recency_decay=_float("RECENCY_DECAY", 0.85),
        minutes_per_slide=_float("MINUTES_PER_SLIDE", 3.0),
    ))


settings = Settings()


def active_model() -> str:
    return {"gemini": " > ".join(settings.gemini_models), "fake": "offline heuristic"}.get(settings.llm_backend, settings.model)
