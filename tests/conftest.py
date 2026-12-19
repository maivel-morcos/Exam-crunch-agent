import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from exam_crunch.config import settings  # noqa: E402
from exam_crunch.fake_llm import FakeLLM  # noqa: E402
from exam_crunch.llm import set_llm, usage  # noqa: E402

COURSE = "sample_signals"


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """Isolated data/workspace dirs with the synthetic course, offline LLM, no Google/SMTP."""
    import make_sample_course

    data, ws = tmp_path / "data", tmp_path / "workspace"
    make_sample_course.make(data, COURSE)
    monkeypatch.setattr(settings, "data_dir", data)
    monkeypatch.setattr(settings, "workspace", ws)
    monkeypatch.setattr(settings, "google_service_account_file", "")
    monkeypatch.setattr(settings, "smtp_user", "")
    set_llm(FakeLLM())
    usage.reset()
    yield tmp_path
    set_llm(None)
