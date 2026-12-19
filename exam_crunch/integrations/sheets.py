"""Google Sheets sync (progress dashboard) with CSV fallback.

Tabs written per course: ``<course> Topics`` (priorities + mastery), ``<course> Plan``
and ``<course> Quiz log``. The ``<course> Confidence`` tab is also *read*: edit the
1-5 confidence column in the sheet and the next run picks it up.
"""
from __future__ import annotations

import csv
from pathlib import Path

from ..config import settings
from ..schemas import StudyPlan, TopicWeight
from ..store import CourseStore

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


def enabled() -> bool:
    return bool(settings.google_service_account_file and settings.google_sheet_id
                and Path(settings.google_service_account_file).exists())


def _sheet():
    import gspread

    gc = gspread.service_account(filename=settings.google_service_account_file, scopes=SCOPES)
    return gc.open_by_key(settings.google_sheet_id)


def _write_tab(sh, title: str, rows: list[list]) -> None:
    import gspread

    try:
        ws = sh.worksheet(title)
        ws.clear()
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=title, rows=max(len(rows) + 10, 50), cols=max(len(rows[0]), 5))
    ws.update(rows, value_input_option="USER_ENTERED")
    ws.freeze(rows=1)


def _tables(weights: list[TopicWeight], mastery: dict, plan: StudyPlan | None,
            quiz_log: list[dict]) -> dict[str, list[list]]:
    topics = [["Rank", "Topic ID", "Topic", "Priority", "Importance", "% past marks", "Exam hits",
               "Slides", "Confidence (eff.)", "Mastery", "Quiz attempts", "Est. hours",
               "Marks %/hour", "Triage"]]
    for i, w in enumerate(weights, 1):
        m = mastery.get(w.topic_id, {})
        topics.append([i, w.topic_id, w.name, w.priority, w.importance, round(w.marks_share * 100, 1),
                       w.exam_hits, w.slide_count, w.confidence, m.get("mastery", ""),
                       m.get("attempts", 0), w.est_hours, w.marks_per_hour,
                       "yes" if w.in_triage else ""])
    plan_rows = [["Date", "Start", "Minutes", "Activity", "Topic", "Note"]]
    for s in (plan.sessions if plan else []):
        plan_rows.append([s.date, s.start, s.minutes, s.activity, s.topic, s.note])
    log = [["Time", "Topic ID", "Question ID", "Score", "Feedback"]]
    for a in quiz_log:
        log.append([a["timestamp"], a["topic_id"], a["question_id"], a["score"], a["feedback"][:300]])
    return {"Topics": topics, "Plan": plan_rows, "Quiz log": log}


def sync(course: str, weights: list[TopicWeight], plan: StudyPlan | None = None) -> str:
    store = CourseStore(course)
    tables = _tables(weights, store.load_json("mastery.json", {}), plan,
                     store.load_json("quiz_log.json", []))
    if enabled():
        sh = _sheet()
        for name, rows in tables.items():
            _write_tab(sh, f"{course} {name}"[:99], rows)
        conf_tab = f"{course} Confidence"[:99]
        titles = [ws.title for ws in sh.worksheets()]
        if conf_tab not in titles:  # seed the editable confidence tab once
            conf = store.load_json("confidence.json", {})
            _write_tab(sh, conf_tab, [["Topic ID", "Topic", "Confidence 1-5"]] +
                       [[w.topic_id, w.name, conf.get(w.topic_id, 3)] for w in weights])
        return f"https://docs.google.com/spreadsheets/d/{settings.google_sheet_id}"

    out = store.path("sheets")
    out.mkdir(exist_ok=True)
    for name, rows in tables.items():
        with open(out / f"{name.replace(' ', '_').lower()}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
    return str(out)


def read_confidence(course: str) -> dict[str, float]:
    """Confidence ratings edited in the Google Sheet (empty dict if unavailable)."""
    if not enabled():
        return {}
    import gspread

    try:
        ws = _sheet().worksheet(f"{course} Confidence"[:99])
    except gspread.WorksheetNotFound:
        return {}
    ratings = {}
    for row in ws.get_all_values()[1:]:
        try:
            ratings[row[0]] = min(5.0, max(1.0, float(row[2])))
        except (IndexError, ValueError):
            continue
    return ratings
