from datetime import date

import pymupdf
import pytest

from conftest import COURSE
from exam_crunch.agents import grader, ingest, scheduler, weighting
from exam_crunch.config import WeightingParams
from exam_crunch.graph import build_study_graph, prepare, resume_with
from exam_crunch.schemas import Attempt, ExamQuestion, QuizQuestion, Topic, TopicWeight
from exam_crunch.store import CourseStore


# ------------------------------------------------------------------ ingest
def test_exam_sort_key_orders_chronologically():
    names = ["fall2011_final.pdf", "fall2011_q3.pdf", "spring2011_q2.pdf", "2009_exam.pdf", "spring_2012.pdf"]
    assert sorted(names, key=ingest.exam_sort_key) == [
        "2009_exam.pdf", "spring2011_q2.pdf", "fall2011_q3.pdf", "fall2011_final.pdf", "spring_2012.pdf"]


def test_math_heavy_heuristic():
    assert ingest.is_math_heavy("x\n=\n∑\nk\n0\nN\na\nb\nc")
    assert not ingest.is_math_heavy("A normal slide\nwith several complete lines\nof prose text\nand more\nhere")


def test_ingest_extracts_pages_with_ids(sandbox):
    chunks = ingest.ingest_course(COURSE)
    kinds = {c.kind for c in chunks}
    assert kinds == {"slide", "exam", "syllabus"}
    exam_orders = {c.source: c.order for c in chunks if c.kind == "exam"}
    assert exam_orders["final_2019_spring.pdf"] < exam_orders["final_2022_spring.pdf"]
    assert all(c.id.startswith(f"{COURSE}/") for c in chunks)


def test_scanned_page_goes_to_vision_fallback(sandbox, tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), 0)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(10, 10, 300, 300), pixmap=pix)
    path = tmp_path / "scan.pdf"
    doc.save(path)
    chunks = ingest.extract_pdf(path, COURSE, "exam", vision=True)
    assert chunks[0].ocr is True


def test_build_slides_are_merged():
    from exam_crunch.schemas import Chunk
    mk = lambda p, t: Chunk(id=f"x#p{p}", course="c", kind="slide", source="L1.pdf", page=p, text=t)
    out = ingest.dedupe_builds([mk(1, "a b c"), mk(2, "a b c d"), mk(3, "totally different slide")])
    assert [c.page for c in out] == [2, 3]


# --------------------------------------------------------------- weighting
def _topics():
    return [Topic(id="A", name="A"), Topic(id="B", name="B"), Topic(id="C", name="C")]


def _q(exam_order, topic, marks):
    return ExamQuestion(id=f"e{exam_order}#{topic}{marks}", course="c", exam=f"e{exam_order}",
                        exam_order=exam_order, number="1", text="", marks=marks, topic_id=topic)


def test_priority_formula_is_transparent():
    qs = [_q(0, "A", 60), _q(0, "B", 40), _q(1, "A", 50), _q(1, "B", 50)]
    slides = {"s1": "A", "s2": "B", "s3": "C", "s4": "C"}
    p = WeightingParams(w_marks=0.5, w_frequency=0.35, w_lecture=0.15, recency_decay=1.0)
    rows = {r.topic_id: r for r in weighting.compute_priorities(_topics(), slides, qs, [0, 1], params=p)}
    a = rows["A"]
    assert a.marks_share == pytest.approx(110 / 200)
    assert a.frequency == 1.0 and a.lecture_share == 0.25
    expected_importance = (0.5 * 0.55 + 0.35 * 1.0 + 0.15 * 0.25) / 1.0
    assert a.importance == pytest.approx(expected_importance, abs=1e-4)
    assert a.priority == pytest.approx(expected_importance * 3, abs=1e-3)   # (6 - neutral 3)
    assert rows["C"].marks_share == 0 and rows["C"].priority < a.priority


def test_confidence_and_recency_change_ranking():
    qs = [_q(0, "A", 100), _q(1, "B", 100)]
    slides = {"s1": "A", "s2": "B"}
    decayed = weighting.compute_priorities(_topics(), slides, qs, [0, 1],
                                           params=WeightingParams(recency_decay=0.5))
    assert decayed[0].topic_id == "B"          # newer exam counts more
    confident = weighting.compute_priorities(_topics(), slides, qs, [0, 1],
                                             confidence={"B": 5, "A": 1},
                                             params=WeightingParams(recency_decay=0.5))
    assert confident[0].topic_id == "A"        # low confidence lifts A


def test_triage_covers_target_share():
    qs = [_q(0, "A", 70), _q(0, "B", 25), _q(0, "C", 5)]
    rows = weighting.compute_priorities(_topics(), {"s": "A", "t": "B", "u": "C"}, qs, [0])
    kept = [r for r in rows if r.in_triage]
    assert sum(r.marks_share for r in kept) >= 0.8
    assert not next(r for r in rows if r.topic_id == "C").in_triage


def test_effective_confidence_blends_mastery():
    assert weighting.effective_confidence(3, None) == 3
    assert weighting.effective_confidence(5, {"mastery": 0.0, "attempts": 3}) == pytest.approx(2.0)


# ------------------------------------------------------------------ grader
def test_mcq_graded_without_llm_and_mastery_update():
    q = QuizQuestion(id="q", course="c", topic_id="A", qtype="mcq", question="?",
                     options=["one", "two", "three", "four"], answer="two", solution="")
    assert grader.grade(q, "B").score == 1.0
    assert grader.grade(q, "two").score == 1.0
    assert grader.grade(q, "A").score == 0.0
    m = grader.update_mastery({}, [Attempt(question_id="q", topic_id="A", answer="", score=1.0,
                                           feedback="", timestamp="")], {"A": 3})
    assert m["A"]["attempts"] == 1 and m["A"]["mastery"] == pytest.approx(0.5 + 0.4 * 0.5)


# --------------------------------------------------------------- scheduler
def _weights(n=6):
    return [TopicWeight(topic_id=f"T{i}", name=f"Topic {i}", slide_count=10, exam_hits=2, exam_marks=10,
                        frequency=0.5, marks_share=1 / n, lecture_share=1 / n, confidence=3,
                        importance=1 / (i + 1), priority=3 / (i + 1), est_hours=1.0,
                        marks_per_hour=10, in_triage=i < 3) for i in range(n)]


def test_plan_respects_daily_hours_and_exam_date():
    plan = scheduler.build_plan("c", _weights(), date(2026, 10, 10), 3, start_date=date(2026, 10, 6))
    per_day = {}
    for s in plan.sessions:
        per_day[s.date] = per_day.get(s.date, 0) + s.minutes
    assert max(per_day.values()) <= 180
    assert max(per_day) < "2026-10-10"
    acts = {s.activity for s in plan.sessions}
    assert {"learn", "practice", "review", "mock"} <= acts
    first = {}
    for s in plan.sessions:
        if s.activity == "learn":
            first.setdefault(s.topic_id, s.date)
    assert list(first)[:3] == ["T0", "T1", "T2"]      # highest priority learned first


def test_plan_drops_low_priority_when_time_is_short():
    plan = scheduler.build_plan("c", _weights(10), date(2026, 10, 3), 1, start_date=date(2026, 10, 1))
    assert plan.dropped_topics and "Topic 0" not in plan.dropped_topics


def test_triage_plan_only_uses_triage_topics():
    plan = scheduler.build_plan("c", _weights(), date(2026, 10, 5), 4, start_date=date(2026, 10, 1), triage=True)
    assert {s.topic_id for s in plan.sessions} <= {"T0", "T1", "T2"}


# ------------------------------------------------------------ orchestration
def test_prep_graph_and_study_loop_end_to_end(sandbox):
    out = prepare([COURSE, "missing_course"])
    assert out["results"][COURSE]["ok"]
    assert not out["results"]["missing_course"]["ok"]      # failure isolated per course
    store = CourseStore(COURSE)
    weights = store.load_models("weights.json", TopicWeight)
    assert weights[0].name == "Fourier series"             # most marks in the sample exams

    g = build_study_graph()
    cfg = {"configurable": {"thread_id": "t"}}
    st = g.invoke({"course": COURSE, "exam_date": "2026-10-05", "start_date": "2026-10-01",
                   "hours_per_day": 3, "n_questions": 2, "rounds_left": 1}, cfg)
    qs = st["__interrupt__"][0].value["questions"]
    assert qs and all("answer" not in q for q in qs)       # key hidden from the student
    st = g.invoke(resume_with({q["id"]: "wrong" for q in qs}), cfg)
    assert all(a["score"] == 0 for a in st["attempts"])
    assert store.load_json("mastery.json")[qs[0]["topic_id"]]["attempts"] == 2
    assert st["plan"].sessions
    assert store.path("study_plan.ics").read_text().startswith("BEGIN:VCALENDAR")
    assert (store.path("sheets") / "topics.csv").exists()
    assert list(store.path("outbox").glob("*.html"))
