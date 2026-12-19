"""Agent 2 - Topic map.

Step A: propose 15-30 topics for the course, using the syllabus (if any) as the
skeleton so topic names match how the professor organises the material.
Step B: assign every slide to one topic, in batches.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from ..config import settings
from ..llm import get_llm
from ..schemas import AssignmentListOut, Chunk, Topic, TopicListOut
from ..store import CourseStore

PREVIEW_CHARS = 350

TOPICS_SYSTEM = (
    "You are the topic-mapping agent of an exam preparation system. You organise a "
    "course into study topics a student can revise one at a time. Topics must be "
    "concrete technical units (e.g. 'Fourier series', 'BJT biasing'), not lecture "
    "numbers, and must not overlap. Exclude administrative material."
)

ASSIGN_SYSTEM = (
    "You are the topic-mapping agent. Assign each slide to exactly one topic from the "
    "numbered list. Use -1 only for administrative slides (title pages, logistics, "
    "announcements) with no technical content."
)


def _preview(c: Chunk) -> str:
    return " ".join(c.text.split())[:PREVIEW_CHARS]


def propose_topics(course: str, slides: list[Chunk], syllabus: list[Chunk],
                   n_min: int = 15, n_max: int = 30) -> list[Topic]:
    syl = "\n".join(c.text for c in syllabus)[:20000] or "(no syllabus provided)"
    # One line per slide keeps even a 400-slide course within a single request.
    outline = "\n".join(f"[{c.source} p{c.page}] {_preview(c)[:160]}" for c in slides)
    n_max = max(n_min, min(n_max, len(slides) // 3 or n_min))
    prompt = (
        f"Course: {course}\n\nSYLLABUS:\n{syl}\n\nSLIDE OUTLINE:\n{outline}\n\n"
        f"Propose between {min(n_min, n_max)} and {n_max} topics that together cover the "
        "course. If a syllabus is given, follow its structure and wording. For each topic "
        "give a one-sentence description and 3-8 keywords that would appear on its slides."
    )
    out = get_llm().structured(agent="topic_map", system=TOPICS_SYSTEM, prompt=prompt,
                               schema=TopicListOut)
    return [Topic(id=f"T{i + 1:02d}", name=t.name.strip(), description=t.description,
                  keywords=t.keywords) for i, t in enumerate(out.topics)]


def topic_menu(topics: list[Topic]) -> str:
    return "\n".join(f"{i}. {t.name} - {t.description} (keywords: {', '.join(t.keywords)})"
                     for i, t in enumerate(topics))


def assign_slides(slides: list[Chunk], topics: list[Topic]) -> dict[str, str]:
    menu = topic_menu(topics)

    def run(batch: list[Chunk]) -> dict[str, str]:
        # Short ids (S1, S2, ...) keep the answer small, so one request can cover many slides.
        short = {f"S{i + 1}": c.id for i, c in enumerate(batch)}
        listing = "\n".join(f"<slide id=\"{sid}\">{_preview(c)}</slide>"
                            for sid, c in zip(short, batch))
        out = get_llm().structured(
            agent="topic_map", system=ASSIGN_SYSTEM, schema=AssignmentListOut, max_tokens=32000,
            prompt=f"TOPICS:\n{menu}\n\nSLIDES:\n{listing}\n\nReturn one assignment per slide id.",
        )
        return {short[a.chunk_id]: topics[a.topic_index].id
                for a in out.assignments
                if a.chunk_id in short and 0 <= a.topic_index < len(topics)}

    size = settings.assign_batch
    batches = [slides[i:i + size] for i in range(0, len(slides), size)]
    result: dict[str, str] = {}
    with ThreadPoolExecutor(settings.max_workers) as pool:
        for part in pool.map(run, batches):
            result.update(part)
    return result


def map_topics(course: str, chunks: list[Chunk]) -> tuple[list[Topic], dict[str, str]]:
    slides = [c for c in chunks if c.kind == "slide"]
    syllabus = [c for c in chunks if c.kind == "syllabus"]
    if not slides:
        raise ValueError(f"{course}: no slides found - put PDFs in data/{course}/slides/")
    topics = propose_topics(course, slides, syllabus)
    assignment = assign_slides(slides, topics)
    store = CourseStore(course)
    store.save_models("topics.json", topics)
    store.save_json("slide_topics.json", assignment)
    return topics, assignment
