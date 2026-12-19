"""Agent 4 - Quiz generator.

Generates practice questions for a topic in the style of the past exams, each with a
worked solution grounded in retrieved slides (RAG) and citing slide ids.
"""
from __future__ import annotations

import uuid

from ..llm import get_llm
from ..retrieval import SlideIndex
from ..schemas import Chunk, ExamQuestion, QuizOut, QuizQuestion, Topic

QUIZ_SYSTEM = (
    "You are the quiz agent of an exam preparation system. You write exam-style practice "
    "questions with fully worked solutions. Every fact, formula and number in a solution "
    "must be supported by the provided slides; cite the slide ids you used. Do not invent "
    "notation the slides do not use. Prefer calculation questions when the past exams are "
    "calculation-heavy."
)


def build_context(topic: Topic, slide_topics: dict[str, str], index: SlideIndex,
                  k: int = 8) -> list[Chunk]:
    own = {cid for cid, tid in slide_topics.items() if tid == topic.id}
    query = f"{topic.name} {topic.description} {' '.join(topic.keywords)}"
    hits = index.search(query, k=k, restrict_to=own or None)
    if len(hits) < 3:  # sparse topic: widen to the whole course
        hits += [c for c in index.search(query, k=k) if c not in hits]
    return hits[:k]


def generate_quiz(course: str, topic: Topic, slide_topics: dict[str, str], index: SlideIndex,
                  past_questions: list[ExamQuestion], n: int = 3) -> list[QuizQuestion]:
    context = build_context(topic, slide_topics, index)
    slides_txt = "\n\n".join(f"<slide id=\"{c.id}\">\n{c.text[:1500]}\n</slide>" for c in context)
    examples = [q for q in past_questions if q.topic_id == topic.id][:3]
    style = "\n\n".join(f"[{q.exam} Q{q.number}, {q.marks:g} marks, {q.qtype}]\n{q.text[:800]}"
                        for q in examples) or "(no past exam questions on this topic)"
    prompt = (
        f"TOPIC: {topic.name} - {topic.description}\n\n"
        f"PAST EXAM QUESTIONS ON THIS TOPIC (match their style and difficulty):\n{style}\n\n"
        f"SLIDES:\n{slides_txt}\n\n"
        f"Write {n} practice questions. Mix types if the past exams do. For mcq give 4 "
        "options and set 'answer' to the exact text of the correct option; otherwise leave "
        "options empty. 'solution' is a step-by-step worked solution. 'citations' lists the "
        "slide ids (exactly as given) that support the solution."
    )
    out = get_llm().structured(agent="quiz", system=QUIZ_SYSTEM, prompt=prompt, schema=QuizOut)
    valid = {c.id for c in context}
    return [
        QuizQuestion(
            id=uuid.uuid4().hex[:10], course=course, topic_id=topic.id, qtype=q.qtype,
            question=q.question, options=q.options if q.qtype == "mcq" else [],
            answer=q.answer, solution=q.solution,
            citations=[c for c in q.citations if c in valid],
        )
        for q in out.questions
    ]
