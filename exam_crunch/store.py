"""Per-course JSON persistence under ``workspace/<course>/``."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Type, TypeVar

from pydantic import BaseModel, TypeAdapter

from .config import settings

T = TypeVar("T", bound=BaseModel)


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "course"


class CourseStore:
    def __init__(self, course: str, root: Path | None = None):
        self.course = course
        self.dir = (root or settings.workspace) / slug(course)
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.dir / name

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    # generic JSON
    def save_json(self, name: str, data) -> Path:
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(p)
        return p

    def load_json(self, name: str, default=None):
        p = self.path(name)
        if not p.exists():
            return default
        return json.loads(p.read_text(encoding="utf-8"))

    # pydantic lists
    def save_models(self, name: str, items: list[BaseModel]) -> Path:
        return self.save_json(name, [m.model_dump() for m in items])

    def load_models(self, name: str, model: Type[T]) -> list[T]:
        return TypeAdapter(list[model]).validate_python(self.load_json(name, []))

    def save_model(self, name: str, item: BaseModel) -> Path:
        return self.save_json(name, item.model_dump())

    def load_model(self, name: str, model: Type[T]) -> T | None:
        data = self.load_json(name)
        return model.model_validate(data) if data is not None else None


def list_courses(root: Path | None = None) -> list[str]:
    """Courses are sub-folders of the data directory: data/<course>/{slides,exams}/."""
    base = root or settings.data_dir
    if not base.exists():
        return []
    return sorted(p.name for p in base.iterdir()
                  if p.is_dir() and ((p / "slides").exists() or (p / "exams").exists()))
