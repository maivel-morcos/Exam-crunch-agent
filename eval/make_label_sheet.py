"""Create the hand-labelling sheet for topic-tagging accuracy.

    python eval/make_label_sheet.py COURSE

Writes eval/labels/<COURSE>.csv with one row per parsed past-exam question and an
empty ``gold_topic_id`` column, plus eval/labels/<COURSE>_topics.csv listing the topic
ids. The agent's own tag is deliberately NOT included so labelling stays blind.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exam_crunch.schemas import ExamQuestion, Topic  # noqa: E402
from exam_crunch.store import CourseStore  # noqa: E402

LABELS = Path(__file__).resolve().parent / "labels"


def main(course: str) -> None:
    store = CourseStore(course)
    topics = store.load_models("topics.json", Topic)
    questions = store.load_models("exam_questions.json", ExamQuestion)
    LABELS.mkdir(parents=True, exist_ok=True)
    out = LABELS / f"{course}.csv"
    if out.exists():
        raise SystemExit(f"{out} exists - not overwriting your labels")
    with open(LABELS / f"{course}_topics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["topic_id", "name", "description"])
        w.writerows([t.id, t.name, t.description] for t in topics)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "exam", "number", "marks", "text", "gold_topic_id"])
        w.writerows([q.id, q.exam, q.number, q.marks, q.text[:500], ""] for q in questions)
    print(f"Label {len(questions)} questions in {out} (topic ids in {course}_topics.csv)")


if __name__ == "__main__":
    main(sys.argv[1])
