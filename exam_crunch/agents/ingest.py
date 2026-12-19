"""Agent 1 - Ingest.

Extracts text per slide / page with PyMuPDF. Pages with (almost) no text layer -
scanned or handwritten exams - fall back to a vision transcription by Claude.
Exam pages whose text layer looks like mangled equations are also re-read with vision.

Expected layout::

    data/<course>/slides/*.pdf
    data/<course>/exams/*.pdf          (question papers; name them with a year, e.g. 2019_fall_q1.pdf)
    data/<course>/syllabus.pdf|.txt|.md   (optional)
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf as fitz

from ..config import settings
from ..llm import get_llm
from ..schemas import Chunk, PageTranscriptOut
from ..store import CourseStore

MIN_TEXT_CHARS = 30
_TERM_RANK = {"spring": 1, "sp": 1, "summer": 2, "su": 2, "fall": 3, "fa": 3, "autumn": 3, "winter": 0}

OCR_SYSTEM = (
    "You transcribe pages of university lecture slides and exam papers. Return the full "
    "text in reading order. Write equations in LaTeX between $...$. Keep question numbers "
    "and mark allocations such as '(10 points)'. Describe figures in one short bracketed line."
)


def exam_sort_key(name: str) -> tuple:
    """Chronological key from a file name such as 'fall2011_midterm2.pdf'."""
    low = name.lower()
    year = re.search(r"(19|20)\d{2}", low)
    term = next((rank for t, rank in _TERM_RANK.items() if re.search(rf"(^|[^a-z]){t}", low)), 0)
    final = 1 if "final" in low else 0  # within a term: quizzes/midterms before the final
    return (int(year.group()) if year else 0, term, final, low)


def is_math_heavy(text: str) -> bool:
    """Heuristic: equations extracted from PDFs turn into many 1-3 char lines or odd glyphs."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 5:
        return False
    tiny = sum(1 for ln in lines if len(ln) <= 3)
    odd = sum(1 for ch in text if ch == "�" or "" <= ch <= "")
    return tiny / len(lines) > 0.35 or odd > 5


def _render_png(page: "fitz.Page", dpi: int = 110) -> bytes:
    return page.get_pixmap(dpi=dpi).tobytes("png")


def _vision_transcribe(png: bytes, hint: str) -> str:
    out = get_llm().structured(
        agent="ingest-ocr", system=OCR_SYSTEM, schema=PageTranscriptOut, images=[png],
        prompt=f"Transcribe this page ({hint}).", max_tokens=4000,
    )
    return out.text


def extract_pdf(path: Path, course: str, kind: str, order: int = 0,
                vision: bool | None = None) -> list[Chunk]:
    vision = settings.vision_ocr if vision is None else vision
    chunks: list[Chunk] = []
    pending: list[tuple[int, bytes]] = []  # (index into chunks, png) for vision pass
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            math = is_math_heavy(text)
            needs_ocr = len(text) < MIN_TEXT_CHARS and (page.get_images() or page.get_drawings())
            chunk = Chunk(
                id=f"{course}/{kind}/{path.name}#p{i}", course=course, kind=kind,
                source=path.name, page=i, text=text, math_heavy=math, order=order,
            )
            if vision and kind == "exam" and (needs_ocr or (math and settings.vision_math)):
                pending.append((len(chunks), _render_png(page)))
            chunks.append(chunk)

    if pending:
        with ThreadPoolExecutor(settings.max_workers) as pool:
            texts = list(pool.map(lambda p: _vision_transcribe(p[1], f"{kind} {path.name}"), pending))
        for (idx, _), txt in zip(pending, texts):
            if txt.strip():
                chunks[idx].text = txt.strip()
                chunks[idx].ocr = True
    return chunks


def dedupe_builds(chunks: list[Chunk], containment: float = 0.9) -> list[Chunk]:
    """Lecture PDFs often contain animation builds: page n+1 repeats page n plus one more
    line. Keep only the most complete page of each build sequence."""
    out = []
    for i, c in enumerate(chunks):
        nxt = chunks[i + 1] if i + 1 < len(chunks) else None
        if c.kind == "slide" and nxt and nxt.kind == "slide" and nxt.source == c.source:
            words = set(c.text.split())
            if words and len(words & set(nxt.text.split())) / len(words) >= containment:
                continue
        out.append(c)
    return out


def ingest_course(course: str, data_dir: Path | None = None) -> list[Chunk]:
    base = (data_dir or settings.data_dir) / course
    chunks: list[Chunk] = []

    for pdf in sorted((base / "slides").glob("*.pdf")):
        chunks += extract_pdf(pdf, course, "slide")

    exams = sorted((base / "exams").glob("*.pdf"), key=lambda p: exam_sort_key(p.name))
    for order, pdf in enumerate(exams):
        chunks += extract_pdf(pdf, course, "exam", order=order)

    for name in ("syllabus.pdf", "syllabus.txt", "syllabus.md"):
        f = base / name
        if not f.exists():
            continue
        if f.suffix == ".pdf":
            chunks += extract_pdf(f, course, "syllabus", vision=False)
        else:
            chunks.append(Chunk(id=f"{course}/syllabus/{name}#p1", course=course, kind="syllabus",
                                source=name, page=1, text=f.read_text(encoding="utf-8")))

    # Drop blank slides and incremental "build" pages whose words reappear on the next page.
    chunks = [c for c in dedupe_builds(chunks) if c.kind != "slide" or len(c.text) >= 10]
    CourseStore(course).save_models("chunks.json", chunks)
    return chunks
