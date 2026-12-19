"""Study plan -> calendar. Always writes an .ics file (importable into Google/Outlook/
Apple calendars); also pushes events to Google Calendar when a service account and
calendar id are configured (share the calendar with the service account e-mail)."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from ..config import settings
from ..schemas import StudyPlan
from ..store import CourseStore

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
TAG = "exam-crunch"


def _times(s) -> tuple[datetime, datetime]:
    start = datetime.fromisoformat(f"{s.date}T{s.start}")
    return start, start + timedelta(minutes=s.minutes)


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", r"\;").replace(",", r"\,").replace("\n", r"\n")


def write_ics(plan: StudyPlan) -> Path:
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Exam Crunch Agent//EN", "CALSCALE:GREGORIAN"]
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    for i, s in enumerate(plan.sessions):
        a, b = _times(s)
        lines += [
            "BEGIN:VEVENT",
            f"UID:{plan.course}-{s.date}-{i}@exam-crunch",
            f"DTSTAMP:{stamp}",
            f"DTSTART:{a.strftime('%Y%m%dT%H%M%S')}",
            f"DTEND:{b.strftime('%Y%m%dT%H%M%S')}",
            f"SUMMARY:{_esc(f'[{s.activity}] {s.topic}')}",
            f"DESCRIPTION:{_esc(f'{plan.course} - {s.note}')}",
            "END:VEVENT",
        ]
    lines.append("END:VCALENDAR")
    path = CourseStore(plan.course).path("study_plan.ics")
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    return path


def enabled() -> bool:
    return bool(settings.google_service_account_file and settings.google_calendar_id
                and Path(settings.google_service_account_file).exists())


def push_google(plan: StudyPlan) -> int:
    """Replace previously pushed Exam Crunch events for this course; returns count."""
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    creds = service_account.Credentials.from_service_account_file(
        settings.google_service_account_file, scopes=SCOPES)
    svc = build("calendar", "v3", credentials=creds, cache_discovery=False)
    cal = settings.google_calendar_id

    old = svc.events().list(calendarId=cal, privateExtendedProperty=[f"app={TAG}", f"course={plan.course}"],
                            maxResults=2500).execute().get("items", [])
    for ev in old:
        svc.events().delete(calendarId=cal, eventId=ev["id"]).execute()

    for s in plan.sessions:
        a, b = _times(s)
        svc.events().insert(calendarId=cal, body={
            "summary": f"[{s.activity}] {s.topic}",
            "description": f"{plan.course} - {s.note}",
            "start": {"dateTime": a.isoformat(), "timeZone": settings.timezone},
            "end": {"dateTime": b.isoformat(), "timeZone": settings.timezone},
            "extendedProperties": {"private": {"app": TAG, "course": plan.course}},
        }).execute()
    return len(plan.sessions)


def sync(plan: StudyPlan) -> str:
    path = write_ics(plan)
    if enabled():
        n = push_google(plan)
        return f"{n} events pushed to Google Calendar (+ {path.name})"
    return str(path)
