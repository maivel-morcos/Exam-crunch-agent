"""Agent 3 - Weighting.

1. The LLM splits every past exam into questions, reads their marks and tags each
   question with one topic from the topic map.
2. A transparent formula (no LLM) turns those tags into a priority per topic:

   F  = recency-weighted fraction of past exams containing the topic
   M  = recency-weighted share of all past-exam marks on the topic
   L  = share of lecture slides on the topic
   importance = (wM*M + wF*F + wL*L) / (wM + wF + wL)
   C  = effective confidence 1..5 (self-rating, blended with quiz mastery once you practise)
   priority   = importance * (6 - C)

   est_hours      = study time estimate from slide count and confidence
   marks_per_hour = 100 * M / est_hours   (expected % of exam marks gained per hour)
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from ..config import WeightingParams, settings
from ..llm import get_llm
from ..schemas import Chunk, ExamParseOut, ExamQuestion, Topic, TopicWeight
from ..store import CourseStore
from .topic_map import topic_menu

EXAM_SYSTEM = (
    "You are the weighting agent of an exam preparation system. You read past exam "
    "papers, split them into questions and tag each question with the course topic it "
    "mainly tests. Be faithful to the paper: copy question text, keep the numbering "
    "and read marks exactly as printed."
)

DEFAULT_CONFIDENCE = 3.0
MASTERY_CAP = 3  # quiz attempts after which mastery counts 3x the self-rating


def parse_exam_batch(course: str, papers: list[tuple[str, int, list[Chunk]]],
                     topics: list[Topic]) -> list[ExamQuestion]:
    """Parse several exam papers in one request (saves free-tier quota)."""
    body = "\n\n".join(
        f"##### EXAM PAPER ({source})\n" +
        "\n\n".join(f"=== page {c.page} ===\n{c.text}" for c in sorted(pages, key=lambda c: c.page))
        for source, _, pages in papers)
    prompt = (
        f"TOPICS:\n{topic_menu(topics)}\n\n{body}\n\n"
        "List every question of every paper. Split a question into its lettered parts only "
        "when the parts carry their own marks. For each item give: paper (the file name in "
        "the paper header), number (e.g. '3b'), the full question text, marks (0 if the "
        "paper does not state them), qtype (mcq / short / calculation), topic_index from the "
        "TOPICS list (the single best match) and the page number. Skip cover pages, "
        "instructions and formula sheets."
    )
    out = get_llm().structured(agent="weighting", system=EXAM_SYSTEM, prompt=prompt,
                               schema=ExamParseOut, max_tokens=32000)
    order = {source: o for source, o, _ in papers}
    result: list[ExamQuestion] = []
    for source in order:
        qs = [q for q in out.questions if q.paper.strip() == source]
        if len(papers) == 1 and not qs:      # model left 'paper' blank on a single paper
            qs = out.questions
        if qs and all(q.marks <= 0 for q in qs):  # unmarked paper: weight questions equally
            for q in qs:
                q.marks = 10.0
        result += [
            ExamQuestion(
                id=f"{source}#Q{q.number}", course=course, exam=source, exam_order=order[source],
                number=q.number, text=q.text, marks=max(q.marks, 0.0), qtype=q.qtype,
                topic_id=topics[q.topic_index].id if 0 <= q.topic_index < len(topics) else "",
                page=q.page,
            )
            for q in qs
        ]
    return result


def parse_exams(course: str, chunks: list[Chunk], topics: list[Topic]) -> list[ExamQuestion]:
    by_exam: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        if c.kind == "exam":
            by_exam[c.source].append(c)
    papers = sorted(((src, pages[0].order, pages) for src, pages in by_exam.items()), key=lambda p: p[1])
    # Group papers into requests of about EXAM_CRUNCH_EXAM_BATCH_PAGES pages each.
    batches, current, n_pages = [], [], 0
    for paper in papers:
        if current and n_pages + len(paper[2]) > settings.exam_batch_pages:
            batches.append(current)
            current, n_pages = [], 0
        current.append(paper)
        n_pages += len(paper[2])
    if current:
        batches.append(current)
    with ThreadPoolExecutor(settings.max_workers) as pool:
        parts = pool.map(lambda b: parse_exam_batch(course, b, topics), batches)
    questions = [q for part in parts for q in part]
    CourseStore(course).save_models("exam_questions.json", questions)
    return questions


def effective_confidence(self_rating: float, mastery: Optional[dict]) -> float:
    c = min(5.0, max(1.0, float(self_rating)))
    if not mastery or not mastery.get("attempts"):
        return c
    n = min(int(mastery["attempts"]), MASTERY_CAP)
    c_quiz = 1.0 + 4.0 * float(mastery["mastery"])
    return (c + n * c_quiz) / (1 + n)


def compute_priorities(
    topics: list[Topic],
    slide_topics: dict[str, str],
    questions: list[ExamQuestion],
    exam_orders: list[int],
    confidence: Optional[dict[str, float]] = None,
    mastery: Optional[dict[str, dict]] = None,
    params: Optional[WeightingParams] = None,
    triage_hours: Optional[float] = None,
    triage_coverage: float = 0.8,
) -> list[TopicWeight]:
    p = params or settings.weighting
    confidence = confidence or {}
    mastery = mastery or {}

    orders = sorted(set(exam_orders) | {q.exam_order for q in questions})
    newest = max(orders) if orders else 0
    w_exam = {o: p.recency_decay ** (newest - o) for o in orders}
    total_w = sum(w_exam.values()) or 1.0

    slides = defaultdict(int)
    for tid in slide_topics.values():
        slides[tid] += 1
    total_slides = sum(slides.values()) or 1

    raw_marks = defaultdict(float)
    w_marks = defaultdict(float)
    hit_exams: dict[str, set] = defaultdict(set)
    for q in questions:
        if not q.topic_id:
            continue
        raw_marks[q.topic_id] += q.marks
        w_marks[q.topic_id] += q.marks * w_exam.get(q.exam_order, 1.0)
        hit_exams[q.topic_id].add(q.exam_order)
    total_w_marks = sum(w_marks.values()) or 1.0

    wsum = (p.w_marks + p.w_frequency + p.w_lecture) or 1.0
    rows: list[TopicWeight] = []
    for t in topics:
        F = sum(w_exam[o] for o in hit_exams[t.id]) / total_w
        M = w_marks[t.id] / total_w_marks
        L = slides[t.id] / total_slides
        importance = (p.w_marks * M + p.w_frequency * F + p.w_lecture * L) / wsum
        C = effective_confidence(confidence.get(t.id, DEFAULT_CONFIDENCE), mastery.get(t.id))
        gap = 6.0 - C
        hours = max(0.5, slides[t.id] * p.minutes_per_slide / 60 * (0.4 + 0.6 * gap / 5))
        rows.append(TopicWeight(
            topic_id=t.id, name=t.name, slide_count=slides[t.id], exam_hits=len(hit_exams[t.id]),
            exam_marks=round(raw_marks[t.id], 2), frequency=round(F, 4), marks_share=round(M, 4),
            lecture_share=round(L, 4), confidence=round(C, 2), importance=round(importance, 4),
            priority=round(importance * gap, 4), est_hours=round(hours, 2),
            marks_per_hour=round(100 * M / hours, 2),
        ))

    rows.sort(key=lambda r: r.priority, reverse=True)
    mark_triage(rows, triage_hours, triage_coverage)
    return rows


def mark_triage(rows: list[TopicWeight], hours: Optional[float], coverage: float = 0.8) -> None:
    """'3 days left' mode: keep the best marks-per-hour topics until they cover
    ``coverage`` of past marks or the hour budget runs out."""
    for r in rows:
        r.in_triage = False
    covered, used = 0.0, 0.0
    for r in sorted(rows, key=lambda r: r.marks_per_hour, reverse=True):
        if r.marks_share <= 0 or covered >= coverage:
            break
        if hours is not None and used + r.est_hours > hours and used > 0:
            continue
        r.in_triage = True
        covered += r.marks_share
        used += r.est_hours


def weigh_course(course: str, chunks: list[Chunk], topics: list[Topic],
                 slide_topics: dict[str, str], questions: Optional[list[ExamQuestion]] = None,
                 **kwargs) -> list[TopicWeight]:
    store = CourseStore(course)
    if questions is None:
        questions = parse_exams(course, chunks, topics)
    confidence = kwargs.pop("confidence", None) or store.load_json("confidence.json", {})
    mastery = kwargs.pop("mastery", None) or store.load_json("mastery.json", {})
    exam_orders = sorted({c.order for c in chunks if c.kind == "exam"})
    weights = compute_priorities(topics, slide_topics, questions, exam_orders,
                                 confidence=confidence, mastery=mastery, **kwargs)
    store.save_models("weights.json", weights)
    return weights
