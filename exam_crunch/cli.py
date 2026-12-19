"""Command line entry point: ``python -m exam_crunch <command>``.

    prepare [COURSE ...] [--force]         agents 1-3 (all courses in data/ if none given)
    plan COURSE --exam-date YYYY-MM-DD      scheduler + Sheets/Calendar/e-mail sync
    quiz COURSE --exam-date ... [--rounds]  quiz -> grade -> re-weigh -> re-plan loop
    confidence COURSE                       rate each topic 1-5
    formulas COURSE                         formula sheet for the top topics
    usage                                   token / cost summary of this process
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import date, timedelta

from .graph import build_study_graph, prepare, resume_with
from .llm import usage
from .schemas import Chunk, Topic, TopicWeight
from .store import CourseStore, list_courses


def _print_weights(course: str, n: int = 15) -> None:
    weights = CourseStore(course).load_models("weights.json", TopicWeight)
    print(f"\n{course}: topic priorities")
    print(f"{'#':>2}  {'topic':38} {'prio':>6} {'marks%':>6} {'hits':>4} {'conf':>4} {'h':>5} {'%/h':>6} triage")
    for i, w in enumerate(weights[:n], 1):
        print(f"{i:>2}  {w.name[:38]:38} {w.priority:6.3f} {w.marks_share * 100:6.1f} {w.exam_hits:>4} "
              f"{w.confidence:4.1f} {w.est_hours:5.1f} {w.marks_per_hour:6.1f} {'*' if w.in_triage else ''}")


def _study_input(a) -> dict:
    return {"course": a.course, "exam_date": a.exam_date, "hours_per_day": a.hours,
            "start_date": a.start or date.today().isoformat(), "triage": a.triage,
            "triage_hours": a.triage_hours, "day_start": a.day_start,
            "send_email": not a.no_email}


def cmd_prepare(a) -> None:
    courses = a.courses or list_courses()
    if not courses:
        raise SystemExit("No courses found. Put PDFs in data/<course>/slides and data/<course>/exams.")
    out = prepare(courses, force=a.force)
    for c, r in out["results"].items():
        if r["ok"]:
            print(f"[ok] {c}: {r['slides']} slides, {r['exam_pages']} exam pages, "
                  f"{r['topics']} topics in {r['seconds']}s  {r['timings']}")
            _print_weights(c, 10)
        else:
            print(f"[FAILED] {c}: {r['error']}")


def cmd_plan(a) -> None:
    g = build_study_graph()
    out = g.invoke({**_study_input(a), "n_questions": 0},
                   {"configurable": {"thread_id": uuid.uuid4().hex}})
    plan = out["plan"]
    print(f"\nPlan for {a.course} ({len(plan.sessions)} sessions, exam {plan.exam_date})")
    day = None
    for s in plan.sessions:
        if s.date != day:
            day = s.date
            print(f"\n  {day}")
        print(f"    {s.start}  {s.minutes:>3} min  {s.activity:8} {s.topic}")
    if plan.dropped_topics:
        print(f"\n  Dropped (not enough time): {', '.join(plan.dropped_topics)}")
    print("\nSync:", json.dumps(out["sync"], indent=2))


def cmd_quiz(a) -> None:
    g = build_study_graph()
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
    state = g.invoke({**_study_input(a), "n_questions": a.n, "rounds_left": a.rounds,
                      "topic_id": a.topic}, cfg)
    while "__interrupt__" in state:
        questions = state["__interrupt__"][0].value["questions"]
        answers = {}
        for i, q in enumerate(questions, 1):
            print(f"\nQ{i} [{q['qtype']}] {q['question']}")
            for letter, opt in zip("ABCD", q["options"]):
                print(f"   {letter}) {opt}")
            answers[q["id"]] = input("Your answer: ")
        state = g.invoke(resume_with(answers), cfg)
        for att in state.get("attempts", []):
            print(f"  score {att['score']:.0%}: {att['feedback']}")
    _print_weights(a.course, 10)
    print("\nSync:", json.dumps(state.get("sync", {}), indent=2))


def cmd_confidence(a) -> None:
    store = CourseStore(a.course)
    topics = store.load_models("topics.json", Topic)
    conf = store.load_json("confidence.json", {})
    for t in topics:
        raw = input(f"{t.name} [1-5, current {conf.get(t.id, 3)}]: ").strip()
        if raw:
            conf[t.id] = min(5, max(1, int(raw)))
    store.save_json("confidence.json", conf)
    prepare([a.course], confidence={a.course: conf})
    _print_weights(a.course)


def cmd_formulas(a) -> None:
    from .agents.formula_sheet import build_formula_sheet

    s = CourseStore(a.course)
    f = build_formula_sheet(a.course, s.load_models("weights.json", TopicWeight),
                            s.load_models("topics.json", Topic), s.load_models("chunks.json", Chunk),
                            s.load_json("slide_topics.json", {}))
    print(f"{len(f)} formulas -> {s.path('formula_sheet.html')}")


def main(argv=None) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="exam_crunch", description="Exam Crunch Agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare")
    sp.add_argument("courses", nargs="*")
    sp.add_argument("--force", action="store_true", help="re-run agents even if cached")
    sp.set_defaults(fn=cmd_prepare)

    for name, fn in (("plan", cmd_plan), ("quiz", cmd_quiz)):
        sp = sub.add_parser(name)
        sp.add_argument("course")
        sp.add_argument("--exam-date", default=(date.today() + timedelta(days=3)).isoformat())
        sp.add_argument("--hours", type=float, default=4.0, help="study hours per day")
        sp.add_argument("--start", help="first study day (default today)")
        sp.add_argument("--day-start", default="17:00")
        sp.add_argument("--triage", action="store_true", help="'3 days left' mode")
        sp.add_argument("--triage-hours", type=float)
        sp.add_argument("--no-email", action="store_true")
        if name == "quiz":
            sp.add_argument("--n", type=int, default=3)
            sp.add_argument("--rounds", type=int, default=1)
            sp.add_argument("--topic", help="topic id (default: highest priority)")
        sp.set_defaults(fn=fn)

    for name, fn in (("confidence", cmd_confidence), ("formulas", cmd_formulas)):
        sp = sub.add_parser(name)
        sp.add_argument("course")
        sp.set_defaults(fn=fn)

    sp = sub.add_parser("usage")
    sp.set_defaults(fn=lambda a: print(json.dumps(usage.as_dict(), indent=2)))

    a = p.parse_args(argv)
    a.fn(a)
    if a.cmd != "usage":
        t = usage.total()
        print(f"\nLLM: {t.calls} calls, {t.input_tokens + t.output_tokens:,} tokens, ~${t.cost_usd:.3f}")


if __name__ == "__main__":
    main()
