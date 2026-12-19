"""LangGraph orchestration.

PREP GRAPH (once per course, courses fan out in parallel with ``Send``)::

    START -> dispatch --Send--> prepare_course[ingest -> topic_map -> weighting] -> END

STUDY LOOP (reruns after every quiz; pauses for the student's answers)::

    START -> load -> quiz -> answer (interrupt) -> grade -> reweigh -> schedule -> sync
                ^                                                              |
                +------------------------- rounds_left > 0 --------------------+
    (n_questions == 0 skips straight from load to schedule: "just give me a plan")
"""
from __future__ import annotations

import operator
import time
import traceback
from datetime import date
from typing import Annotated, Any, Optional, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from .agents import grader, ingest, quiz, scheduler, topic_map, weighting
from .integrations import calendar_sync, emailer, sheets
from .retrieval import SlideIndex
from .schemas import Chunk, ExamQuestion, QuizQuestion, StudyPlan, Topic, TopicWeight
from .store import CourseStore


def _merge(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}


# ============================================================== per-course prep
class CourseState(TypedDict, total=False):
    course: str
    force: bool
    confidence: dict
    chunks: list[Chunk]
    topics: list[Topic]
    slide_topics: dict
    weights: list[TopicWeight]
    timings: Annotated[dict, _merge]


def _timed(name: str, fn):
    def node(state: CourseState) -> dict:
        t0 = time.perf_counter()
        out = fn(state)
        out["timings"] = {name: round(time.perf_counter() - t0, 2)}
        return out
    return node


def _ingest(state: CourseState) -> dict:
    store = CourseStore(state["course"])
    if not state.get("force") and store.exists("chunks.json"):
        return {"chunks": store.load_models("chunks.json", Chunk)}
    return {"chunks": ingest.ingest_course(state["course"])}


def _topic_map(state: CourseState) -> dict:
    store = CourseStore(state["course"])
    if not state.get("force") and store.exists("topics.json") and store.exists("slide_topics.json"):
        return {"topics": store.load_models("topics.json", Topic),
                "slide_topics": store.load_json("slide_topics.json")}
    topics, assignment = topic_map.map_topics(state["course"], state["chunks"])
    return {"topics": topics, "slide_topics": assignment}


def _weighting(state: CourseState) -> dict:
    course = state["course"]
    store = CourseStore(course)
    conf = {**store.load_json("confidence.json", {}), **sheets.read_confidence(course),
            **(state.get("confidence") or {})}
    store.save_json("confidence.json", conf)
    questions = None
    if not state.get("force") and store.exists("exam_questions.json"):
        questions = store.load_models("exam_questions.json", ExamQuestion)
    weights = weighting.weigh_course(course, state["chunks"], state["topics"],
                                     state["slide_topics"], questions=questions, confidence=conf)
    return {"weights": weights}


def build_course_graph():
    g = StateGraph(CourseState)
    g.add_node("ingest", _timed("ingest", _ingest))
    g.add_node("topic_map", _timed("topic_map", _topic_map))
    g.add_node("weighting", _timed("weighting", _weighting))
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "topic_map")
    g.add_edge("topic_map", "weighting")
    g.add_edge("weighting", END)
    return g.compile()


course_graph = build_course_graph()


class PrepState(TypedDict, total=False):
    courses: list[str]
    force: bool
    confidence: dict            # {course: {topic_id: 1..5}}
    results: Annotated[dict, _merge]
    errors: Annotated[list, operator.add]


def _dispatch(state: PrepState):
    return [Send("prepare_course", {"course": c, "force": state.get("force", False),
                                    "confidence": (state.get("confidence") or {}).get(c, {})})
            for c in state["courses"]]


def _prepare_course(payload: dict) -> dict:
    course = payload["course"]
    t0 = time.perf_counter()
    try:
        out = course_graph.invoke(payload)
    except Exception as e:  # one failing course must not sink the others
        return {"errors": [{"course": course, "error": str(e), "trace": traceback.format_exc()}],
                "results": {course: {"ok": False, "error": str(e)}}}
    w = out["weights"]
    return {"results": {course: {
        "ok": True,
        "seconds": round(time.perf_counter() - t0, 2),
        "timings": out.get("timings", {}),
        "slides": sum(1 for c in out["chunks"] if c.kind == "slide"),
        "exam_pages": sum(1 for c in out["chunks"] if c.kind == "exam"),
        "ocr_pages": sum(1 for c in out["chunks"] if c.ocr),
        "topics": len(out["topics"]),
        "top5": [x.name for x in w[:5]],
    }}}


def build_prep_graph():
    g = StateGraph(PrepState)
    g.add_node("prepare_course", _prepare_course)
    g.add_conditional_edges(START, _dispatch, ["prepare_course"])
    g.add_edge("prepare_course", END)
    return g.compile()


prep_graph = build_prep_graph()


def prepare(courses: list[str], force: bool = False, confidence: Optional[dict] = None) -> dict:
    return prep_graph.invoke({"courses": courses, "force": force, "confidence": confidence or {}})


# ================================================================== study loop
class StudyState(TypedDict, total=False):
    course: str
    exam_date: str
    start_date: str
    hours_per_day: float
    day_start: str
    triage: bool
    triage_hours: Optional[float]
    n_questions: int
    rounds_left: int
    topic_id: Optional[str]          # force a topic; otherwise highest priority
    preset_answers: Optional[dict]   # {question_id: answer} - skips the interrupt (eval/tests)
    send_email: bool
    quiz: list[QuizQuestion]
    rejected: list[QuizQuestion]
    answers: dict
    attempts: list[dict]
    weights: list[TopicWeight]
    plan: StudyPlan
    sync: dict
    history: Annotated[list, operator.add]


def _course_data(course: str):
    s = CourseStore(course)
    return (s.load_models("chunks.json", Chunk), s.load_models("topics.json", Topic),
            s.load_json("slide_topics.json", {}), s.load_models("exam_questions.json", ExamQuestion))


def _load(state: StudyState) -> dict:
    weights = CourseStore(state["course"]).load_models("weights.json", TopicWeight)
    if not weights:
        raise ValueError(f"{state['course']} is not prepared yet - run the prep graph first")
    return {"weights": weights}


def _route_after_load(state: StudyState) -> str:
    return "quiz" if state.get("n_questions", 0) > 0 and state.get("rounds_left", 1) > 0 else "schedule"


def _pick_topic(state: StudyState) -> str:
    if state.get("topic_id"):
        return state["topic_id"]
    pool = [w for w in state["weights"] if w.in_triage] if state.get("triage") else state["weights"]
    return max(pool or state["weights"], key=lambda w: w.priority).topic_id


def _quiz(state: StudyState) -> dict:
    course = state["course"]
    chunks, topics, slide_topics, questions = _course_data(course)
    topic = next(t for t in topics if t.id == _pick_topic(state))
    index = SlideIndex(chunks)
    kept, rejected = [], []
    for _ in range(2):  # one regeneration round if the checker rejects everything
        qs = quiz.generate_quiz(course, topic, slide_topics, index, questions,
                                n=state.get("n_questions", 3))
        qs = grader.verify_keys(qs, index)
        kept += [q for q in qs if q.key_verified]
        rejected += [q for q in qs if not q.key_verified]
        if kept:
            break
    store = CourseStore(course)
    bank = store.load_json("quiz_bank.json", [])
    store.save_json("quiz_bank.json", bank + [q.model_dump() for q in kept + rejected])
    return {"quiz": kept, "rejected": rejected}


def _answer(state: StudyState) -> dict:
    if state.get("preset_answers") is not None:
        return {"answers": state["preset_answers"]}
    resumed = interrupt({"questions": [q.model_dump(exclude={"answer", "solution"})
                                       for q in state["quiz"]]})
    return {"answers": (resumed or {}).get("answers", {})}


def resume_with(answers: dict) -> Command:
    """Resume the study loop with {question_id: answer}. The payload is wrapped so an
    empty dict is not mistaken for LangGraph's interrupt-id resume map."""
    return Command(resume={"answers": answers})


def _grade(state: StudyState) -> dict:
    attempts = grader.grade_all(state["quiz"], state["answers"])
    grader.record_attempts(state["course"], attempts)
    score = sum(a.score for a in attempts) / len(attempts) if attempts else None
    topic = state["quiz"][0].topic_id if state["quiz"] else None
    return {"attempts": [a.model_dump() for a in attempts],
            "history": [{"topic_id": topic, "score": score}]}


def _reweigh(state: StudyState) -> dict:
    course = state["course"]
    chunks, topics, slide_topics, questions = _course_data(course)
    weights = weighting.weigh_course(course, chunks, topics, slide_topics, questions=questions,
                                     triage_hours=state.get("triage_hours"))
    return {"weights": weights, "rounds_left": state.get("rounds_left", 1) - 1, "topic_id": None}


def _schedule(state: StudyState) -> dict:
    weights = state["weights"]
    if state.get("triage") and not any(w.in_triage for w in weights):
        weighting.mark_triage(weights, state.get("triage_hours"))
    start = date.fromisoformat(state["start_date"]) if state.get("start_date") else None
    plan = scheduler.build_plan(state["course"], weights, date.fromisoformat(state["exam_date"]),
                                state.get("hours_per_day", 4.0), start_date=start,
                                day_start=state.get("day_start", "17:00"),
                                triage=state.get("triage", False))
    CourseStore(state["course"]).save_model("plan.json", plan)
    return {"plan": plan}


def _sync(state: StudyState) -> dict:
    course, plan, weights = state["course"], state["plan"], state["weights"]
    results: dict[str, Any] = {}
    for name, fn in (
        ("sheets", lambda: sheets.sync(course, weights, plan)),
        ("calendar", lambda: calendar_sync.sync(plan)),
        ("email", lambda: emailer.send(*emailer.render_daily(
            plan, weights, date.fromisoformat(plan.sessions[0].date) if plan.sessions else None,
            CourseStore(course).load_json("mastery.json", {})), course)
            if state.get("send_email", True) else "skipped"),
    ):
        try:
            results[name] = fn()
        except Exception as e:  # integrations are best-effort; the plan is already saved
            results[name] = f"FAILED: {e}"
    return {"sync": results}


def _route_after_sync(state: StudyState) -> str:
    return "quiz" if state.get("n_questions", 0) > 0 and state.get("rounds_left", 0) > 0 else END


_CHECKPOINT_TYPES = [("exam_crunch.schemas", n) for n in
                     ("TopicWeight", "QuizQuestion", "StudyPlan", "StudySession")]


def new_checkpointer() -> InMemorySaver:
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_TYPES))


def build_study_graph(checkpointer=None):
    g = StateGraph(StudyState)
    for name, fn in (("load", _load), ("quiz", _quiz), ("answer", _answer), ("grade", _grade),
                     ("reweigh", _reweigh), ("schedule", _schedule), ("sync", _sync)):
        g.add_node(name, fn)
    g.add_edge(START, "load")
    g.add_conditional_edges("load", _route_after_load, ["quiz", "schedule"])
    g.add_edge("quiz", "answer")
    g.add_edge("answer", "grade")
    g.add_edge("grade", "reweigh")
    g.add_edge("reweigh", "schedule")
    g.add_edge("schedule", "sync")
    g.add_conditional_edges("sync", _route_after_sync, ["quiz", END])
    return g.compile(checkpointer=checkpointer or new_checkpointer())


__all__ = ["prepare", "prep_graph", "course_graph", "build_study_graph", "resume_with"]
