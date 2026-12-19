"""Evaluation harness for Exam Crunch.

    python eval/run_eval.py COURSE [COURSE ...] [--prep] [--quiz-topics 5] [--e2e 3]

Metrics (written to eval/results/<course>.json and eval/results/REPORT.md):

1. Priority validation (the key one) - walk-forward back-test: for every exam i >= 2,
   compute priorities from exams 0..i-1 only, then measure how many of exam i's marks
   fall in the predicted top-k topics. Compared against a slide-count baseline, a
   random ranking and the oracle (best possible top-k).
2. Topic tagging accuracy - agent topic of each past-exam question vs. hand labels in
   eval/labels/<course>.csv (create the template with eval/make_label_sheet.py).
3. Quiz quality - answer-key rejection rate by the independent checker, citation
   validity, and lexical grounding of solutions in the cited slides. Exports a CSV
   for human rating; summarises it if eval/labels/<course>_quiz_ratings.csv exists.
4. Efficiency - per-agent time, tokens and cost; end-to-end study-loop success rate.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import traceback
import uuid
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exam_crunch.agents import grader, quiz, weighting  # noqa: E402
from exam_crunch.graph import build_study_graph, prepare  # noqa: E402
from exam_crunch.llm import usage  # noqa: E402
from exam_crunch.retrieval import SlideIndex  # noqa: E402
from exam_crunch.schemas import Chunk, ExamQuestion, Topic  # noqa: E402
from exam_crunch.store import CourseStore  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
LABELS = HERE / "labels"
KS = (3, 5, 8)


# ----------------------------------------------------------------- 1. priorities
def _coverage(ranking: list[str], marks: dict[str, float], k: int) -> float:
    total = sum(marks.values())
    return sum(marks.get(t, 0.0) for t in ranking[:k]) / total if total else 0.0


def priority_backtest(topics: list[Topic], slide_topics: dict, questions: list[ExamQuestion],
                      gold: dict[str, str] | None = None, seed: int = 0) -> dict:
    """Walk-forward held-out test. ``gold`` (question id -> topic id) replaces agent tags
    on the held-out exam when hand labels exist."""
    orders = sorted({q.exam_order for q in questions})
    if len(orders) < 3:
        return {"skipped": f"need >= 3 exams with questions, have {len(orders)}"}
    rng = random.Random(seed)
    ids = [t.id for t in topics]
    ks = [k for k in KS if k < len(ids)] or [1]
    slides = {t: 0 for t in ids}
    for tid in slide_topics.values():
        slides[tid] = slides.get(tid, 0) + 1
    slide_rank = sorted(ids, key=lambda t: slides[t], reverse=True)

    folds = []
    for held in orders[2:]:
        train = [q for q in questions if q.exam_order < held]
        test = [q for q in questions if q.exam_order == held]
        marks: dict[str, float] = {}
        for q in test:
            tid = (gold or {}).get(q.id, q.topic_id)
            if tid:
                marks[tid] = marks.get(tid, 0.0) + q.marks
        weights = weighting.compute_priorities(topics, slide_topics, train,
                                               sorted({q.exam_order for q in train}))
        agent_rank = [w.topic_id for w in weights]
        oracle = sorted(ids, key=lambda t: marks.get(t, 0.0), reverse=True)
        fold = {"held_out_exam": test[0].exam if test else held, "train_exams": len({q.exam for q in train}),
                "held_out_marks": sum(marks.values()), "topics_on_paper": len(marks)}
        for k in ks:
            rand = mean(_coverage(rng.sample(ids, len(ids)), marks, k) for _ in range(2000))
            fold[f"top{k}"] = {"agent": round(_coverage(agent_rank, marks, k), 3),
                               "slides_baseline": round(_coverage(slide_rank, marks, k), 3),
                               "random": round(rand, 3),
                               "oracle": round(_coverage(oracle, marks, k), 3)}
        folds.append(fold)

    summary = {f"top{k}": {m: round(mean(f[f"top{k}"][m] for f in folds), 3)
                           for m in ("agent", "slides_baseline", "random", "oracle")} for k in ks}
    return {"folds": folds, "mean": summary, "n_topics": len(ids), "ks": ks}


# ------------------------------------------------------------------- 2. tagging
def load_gold(course: str) -> dict[str, str]:
    path = LABELS / f"{course}.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["question_id"]: r["gold_topic_id"].strip() for r in csv.DictReader(f)
                if r.get("gold_topic_id", "").strip()}


def tagging_accuracy(questions: list[ExamQuestion], gold: dict[str, str], topics: list[Topic]) -> dict:
    if not gold:
        return {"skipped": f"no labels - run eval/make_label_sheet.py and fill eval/labels/<course>.csv"}
    names = {t.id: t.name for t in topics}
    rows = [(q, gold[q.id]) for q in questions if q.id in gold]
    correct = [q for q, g in rows if q.topic_id == g]
    marks_total = sum(q.marks for q, _ in rows) or 1.0
    errors = [{"question": q.id, "agent": names.get(q.topic_id, q.topic_id), "gold": names.get(g, g),
               "text": q.text[:160]} for q, g in rows if q.topic_id != g]
    return {"labelled": len(rows), "accuracy": round(len(correct) / len(rows), 3) if rows else None,
            "mark_weighted_accuracy": round(sum(q.marks for q in correct) / marks_total, 3),
            "errors": errors[:25]}


# ---------------------------------------------------------------------- 3. quiz
def quiz_quality(course: str, n_topics: int, per_topic: int = 3) -> dict:
    store = CourseStore(course)
    chunks = store.load_models("chunks.json", Chunk)
    topics = {t.id: t for t in store.load_models("topics.json", Topic)}
    slide_topics = store.load_json("slide_topics.json", {})
    questions = store.load_models("exam_questions.json", ExamQuestion)
    weights = store.load_json("weights.json", [])
    index = SlideIndex(chunks)

    generated = []
    for w in weights[:n_topics]:
        qs = quiz.generate_quiz(course, topics[w["topic_id"]], slide_topics, index, questions, n=per_topic)
        generated += grader.verify_keys(qs, index)

    def grounding(q) -> float:
        cited = " ".join(index.by_id[c].text for c in q.citations if c in index.by_id)
        return index.similarity(q.solution, cited) if cited else 0.0

    scores = [grounding(q) for q in generated]
    out_csv = RESULTS / f"{course}_quiz_sample.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "topic", "qtype", "question", "options", "answer", "solution", "citations",
                    "checker_agrees", "checker_note", "grounding", "correct(0/1)", "relevant(1-5)"])
        for q, g in zip(generated, scores):
            w.writerow([q.id, topics[q.topic_id].name, q.qtype, q.question, " | ".join(q.options), q.answer,
                        q.solution, " ".join(q.citations), q.key_verified, q.verifier_note, round(g, 3), "", ""])

    n = len(generated) or 1
    result = {
        "generated": len(generated),
        "checker_rejected_rate": round(sum(1 for q in generated if not q.key_verified) / n, 3),
        "has_valid_citation_rate": round(sum(1 for q in generated if q.citations) / n, 3),
        "grounded_rate(sim>=0.10)": round(sum(1 for s in scores if s >= 0.10) / n, 3),
        "mean_grounding_similarity": round(mean(scores), 3) if scores else 0.0,
        "rating_sheet": str(out_csv),
    }
    rated = LABELS / f"{course}_quiz_ratings.csv"
    if rated.exists():
        with open(rated, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("correct(0/1)", "").strip()]
        if rows:
            result["human_rated"] = len(rows)
            result["human_wrong_key_rate"] = round(sum(r["correct(0/1)"].strip() == "0" for r in rows) / len(rows), 3)
            rel = [float(r["relevant(1-5)"]) for r in rows if r.get("relevant(1-5)", "").strip()]
            result["human_mean_relevance"] = round(mean(rel), 2) if rel else None
    return result


# ------------------------------------------------------------ 4. end-to-end runs
def e2e_success(course: str, runs: int) -> dict:
    """Runs the full study loop with blank answers; the student's real progress files
    are restored afterwards so evaluation does not distort mastery."""
    store = CourseStore(course)
    backup = {n: store.load_json(n) for n in ("mastery.json", "quiz_log.json", "plan.json", "weights.json")}
    ok, failures, secs = 0, [], []
    for i in range(runs):
        t0 = time.perf_counter()
        try:
            g = build_study_graph()
            cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
            st = g.invoke({"course": course, "exam_date": (date.today() + timedelta(days=4)).isoformat(),
                           "hours_per_day": 4, "n_questions": 2, "rounds_left": 1, "send_email": False,
                           "preset_answers": {}}, cfg)
            assert st["plan"].sessions, "empty plan"
            assert st.get("attempts") is not None, "no grading happened"
            ok += 1
        except Exception as e:
            failures.append({"run": i, "error": str(e), "trace": traceback.format_exc()[-800:]})
        secs.append(time.perf_counter() - t0)
    for name, data in backup.items():
        if data is None:
            store.path(name).unlink(missing_ok=True)
        else:
            store.save_json(name, data)
    return {"runs": runs, "success_rate": round(ok / runs, 3) if runs else None,
            "mean_seconds": round(mean(secs), 2) if secs else None, "failures": failures}


# --------------------------------------------------------------------- report
def _md(course: str, r: dict) -> str:
    lines = [f"## {course}", ""]
    p = r["priority"]
    if "mean" in p:
        lines += ["### Priority validation (walk-forward, held-out exams)", "",
                  "| k | agent | slide-count baseline | random | oracle |", "|---|---|---|---|---|"]
        for k in p["ks"]:
            m = p["mean"][f"top{k}"]
            lines.append(f"| top-{k} of {p['n_topics']} | **{m['agent']:.0%}** | {m['slides_baseline']:.0%} "
                         f"| {m['random']:.0%} | {m['oracle']:.0%} |")
        lines += ["", "Per fold: " + "; ".join(
            f"{f['held_out_exam']} (trained on {f['train_exams']}) top-{p['ks'][-1]} "
            f"{f[f'top{p["ks"][-1]}']['agent']:.0%}"
            for f in p["folds"]), ""]
    else:
        lines += [f"Priority validation skipped: {p.get('skipped')}", ""]
    t = r["tagging"]
    lines += ["### Topic tagging", "",
              (f"Accuracy {t['accuracy']:.0%} on {t['labelled']} hand-labelled questions "
               f"(mark-weighted {t['mark_weighted_accuracy']:.0%})." if "accuracy" in t and t["accuracy"] is not None
               else f"Skipped: {t.get('skipped')}"), ""]
    if r.get("quiz"):
        q = r["quiz"]
        lines += ["### Quiz quality", "",
                  f"- generated: {q['generated']}",
                  f"- rejected by independent key checker: {q['checker_rejected_rate']:.0%}",
                  f"- with a valid slide citation: {q['has_valid_citation_rate']:.0%}",
                  f"- solution lexically grounded in cited slides: {q['grounded_rate(sim>=0.10)']:.0%}"
                  f" (mean similarity {q['mean_grounding_similarity']})"]
        if "human_wrong_key_rate" in q:
            lines.append(f"- human-rated wrong-key rate: {q['human_wrong_key_rate']:.0%} "
                         f"(n={q['human_rated']}), relevance {q['human_mean_relevance']}/5")
        lines.append("")
    if r.get("prep"):
        lines += ["### Efficiency", "", f"- prep: {r['prep']}"]
    if r.get("e2e"):
        e = r["e2e"]
        lines.append(f"- end-to-end study loop success: {e['success_rate']:.0%} of {e['runs']} runs, "
                     f"{e['mean_seconds']}s each")
    u = r["usage"].get("TOTAL", {})
    lines += [f"- LLM: {u.get('calls', 0)} calls, {u.get('input_tokens', 0):,} in / "
              f"{u.get('output_tokens', 0):,} out tokens, ${u.get('cost_usd', 0):.3f}", ""]
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("courses", nargs="+")
    ap.add_argument("--prep", action="store_true", help="re-run agents 1-3 from scratch and time them")
    ap.add_argument("--quiz-topics", type=int, default=0, help="generate quizzes for the top-N topics")
    ap.add_argument("--e2e", type=int, default=0, help="number of end-to-end study-loop runs")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    report = ["# Exam Crunch - evaluation report", "", f"Generated {date.today().isoformat()}.", ""]
    for course in a.courses:
        usage.reset()
        r: dict = {}
        if a.prep:
            out = prepare([course], force=True)
            r["prep"] = out["results"][course]
            r["prep_usage"] = usage.as_dict()
        store = CourseStore(course)
        topics = store.load_models("topics.json", Topic)
        questions = store.load_models("exam_questions.json", ExamQuestion)
        if not topics:
            reason = (r.get("prep") or {}).get("error") or "this course has not been prepared yet"
            msg = (f"## {course}\n\n**Skipped: {reason}.** Open the app, choose this course and run "
                   f"*1 · Prepare* until it succeeds (or run `python -m exam_crunch prepare {course}`), "
                   "then run the evaluation again.\n")
            print(msg)
            report.append(msg)
            continue
        gold = load_gold(course)
        r["priority"] = priority_backtest(topics, store.load_json("slide_topics.json", {}), questions, gold)
        r["tagging"] = tagging_accuracy(questions, gold, topics)
        if a.quiz_topics:
            r["quiz"] = quiz_quality(course, a.quiz_topics)
        if a.e2e:
            r["e2e"] = e2e_success(course, a.e2e)
        r["usage"] = usage.as_dict()
        (RESULTS / f"{course}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        report.append(_md(course, r))
        print(_md(course, r))
    (RESULTS / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\nWrote {RESULTS / 'REPORT.md'}")


if __name__ == "__main__":
    main()
