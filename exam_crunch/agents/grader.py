"""Agent 5 - Grader.

Two jobs, both done by a separate, stricter prompt than the quiz agent's:
* ``verify_keys``: solve each generated question independently from the cited slides
  and reject questions whose answer key disagrees (catches wrong keys before you see them).
* ``grade``: score your answer 0..1 with feedback, then update per-topic mastery.
"""
from __future__ import annotations

from datetime import datetime

from ..llm import get_llm
from ..retrieval import SlideIndex
from ..schemas import Attempt, GradeListOut, KeyCheckListOut, QuizQuestion
from ..store import CourseStore

VERIFY_SYSTEM = (
    "You are an independent checker of exam practice questions. Solve the question "
    "yourself from the slides first, then compare with the proposed answer key. Be "
    "strict: numerical answers must match to reasonable rounding; a key that is only "
    "partly right does not agree."
)

GRADE_SYSTEM = (
    "You are the grader agent of an exam preparation system. Grade the student's answer "
    "against the reference solution like a fair but strict examiner. Give partial credit "
    "for correct method with arithmetic slips. Score is a number from 0 to 1. Feedback is "
    "2-4 sentences addressed to the student; name the misconception if there is one."
)

MASTERY_ALPHA = 0.4   # weight of the newest quiz result in the moving average


def _cited_text(q: QuizQuestion, index: SlideIndex) -> str:
    parts = [f"<slide id=\"{cid}\">\n{index.by_id[cid].text[:1500]}\n</slide>"
             for cid in q.citations if cid in index.by_id]
    return "\n\n".join(parts) or "(no slides cited)"


def verify_keys(questions: list[QuizQuestion], index: SlideIndex) -> list[QuizQuestion]:
    """Check all answer keys of a quiz in one request."""
    if not questions:
        return questions
    blocks = []
    for q in questions:
        options = "\n".join(f"- {o}" for o in q.options)
        blocks.append(
            f"<item question_id=\"{q.id}\">\nSLIDES:\n{_cited_text(q, index)}\n\n"
            f"QUESTION ({q.qtype}):\n{q.question}\n{options}\n\n"
            f"PROPOSED ANSWER KEY: {q.answer}\nPROPOSED SOLUTION:\n{q.solution}\n</item>")
    prompt = ("\n\n".join(blocks) + "\n\nFor every item: solve it independently, then say "
              "whether the proposed key is correct and whether the solution is supported by the "
              "slides. Return one check per question_id.")
    out = get_llm().structured(agent="grader-verify", system=VERIFY_SYSTEM, prompt=prompt,
                               schema=KeyCheckListOut, max_tokens=16000)
    checks = {c.question_id: c for c in out.checks}
    for q in questions:
        c = checks.get(q.id)
        if c is None:                       # checker skipped it: treat as unverified
            q.key_verified, q.verifier_note = False, "not checked"
            continue
        q.key_verified = bool(c.agrees_with_key)
        q.verifier_note = c.note if c.grounded_in_slides else f"[not grounded] {c.note}"
    return questions


def _norm(s: str) -> str:
    return " ".join(s.lower().strip().rstrip(".").split())


def grade_all(questions: list[QuizQuestion], answers: dict[str, str]) -> list[Attempt]:
    """MCQs and blanks are graded in code; all written answers in one LLM request."""
    now = datetime.now().isoformat(timespec="seconds")
    attempts: dict[str, Attempt] = {}
    written = []
    for q in questions:
        a = str(answers.get(q.id, ""))
        if not a.strip() or (q.qtype == "mcq" and q.options):
            attempts[q.id] = grade(q, a)
        else:
            written.append((q, a))
    if written:
        prompt = "\n\n".join(
            f"<item question_id=\"{q.id}\">\nQUESTION:\n{q.question}\n\nREFERENCE ANSWER: {q.answer}\n"
            f"REFERENCE SOLUTION:\n{q.solution}\n\nSTUDENT ANSWER:\n{a}\n</item>" for q, a in written)
        out = get_llm().structured(agent="grader", system=GRADE_SYSTEM, schema=GradeListOut,
                                   prompt=prompt + "\n\nReturn one grade per question_id.",
                                   max_tokens=8000)
        grades = {g.question_id: g for g in out.grades}
        for q, a in written:
            g = grades.get(q.id)
            fb = (g.feedback + (f" Misconception: {g.misconception}" if g.misconception else "")
                  if g else "The grader returned no result for this answer.")
            attempts[q.id] = Attempt(question_id=q.id, topic_id=q.topic_id, answer=a,
                                     score=min(1.0, max(0.0, g.score)) if g else 0.0,
                                     feedback=fb, timestamp=now)
    return [attempts[q.id] for q in questions]


def grade(q: QuizQuestion, answer: str) -> Attempt:
    now = datetime.now().isoformat(timespec="seconds")
    if not answer.strip():
        return Attempt(question_id=q.id, topic_id=q.topic_id, answer="", score=0.0,
                       feedback="No answer given.", timestamp=now)
    if q.qtype == "mcq" and q.options:
        ok = _norm(answer) == _norm(q.answer) or (
            len(answer.strip()) == 1 and answer.strip().upper() in "ABCD"
            and "ABCD".index(answer.strip().upper()) < len(q.options)
            and _norm(q.options["ABCD".index(answer.strip().upper())]) == _norm(q.answer))
        fb = "Correct." if ok else f"Incorrect. The answer is: {q.answer}. {q.solution[:400]}"
        return Attempt(question_id=q.id, topic_id=q.topic_id, answer=answer,
                       score=1.0 if ok else 0.0, feedback=fb, timestamp=now)

    return grade_all([q], {q.id: answer})[0]


def update_mastery(mastery: dict[str, dict], attempts: list[Attempt],
                   confidence: dict[str, float] | None = None) -> dict[str, dict]:
    """Exponential moving average of quiz scores per topic. The prior for a topic
    with no attempts is the self-rated confidence mapped to 0..1."""
    confidence = confidence or {}
    for a in attempts:
        m = mastery.get(a.topic_id)
        if m is None:
            prior = (float(confidence.get(a.topic_id, 3)) - 1) / 4
            m = {"mastery": prior, "attempts": 0}
        m["mastery"] = round(m["mastery"] + MASTERY_ALPHA * (a.score - m["mastery"]), 4)
        m["attempts"] += 1
        mastery[a.topic_id] = m
    return mastery


def record_attempts(course: str, attempts: list[Attempt]) -> dict[str, dict]:
    store = CourseStore(course)
    log = store.load_json("quiz_log.json", [])
    log += [a.model_dump() for a in attempts]
    store.save_json("quiz_log.json", log)
    mastery = update_mastery(store.load_json("mastery.json", {}), attempts,
                             store.load_json("confidence.json", {}))
    store.save_json("mastery.json", mastery)
    return mastery
