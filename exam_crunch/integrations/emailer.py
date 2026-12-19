"""Daily plan e-mail via SMTP (Gmail: use an app password). Without SMTP settings
the e-mail is written to ``workspace/<course>/outbox/`` instead."""
from __future__ import annotations

import html
import smtplib
from datetime import date
from email.message import EmailMessage

from ..config import settings
from ..schemas import StudyPlan, TopicWeight
from ..store import CourseStore


def enabled() -> bool:
    return bool(settings.smtp_user and settings.smtp_password and settings.email_to)


def render_daily(plan: StudyPlan, weights: list[TopicWeight], day: date | None = None,
                 mastery: dict | None = None) -> tuple[str, str]:
    day = day or date.today()
    mastery = mastery or {}
    todays = [s for s in plan.sessions if s.date == day.isoformat()]
    days_left = (date.fromisoformat(plan.exam_date) - day).days
    subject = f"[Exam Crunch] {plan.course}: {days_left} day(s) left - {len(todays)} sessions today"

    rows = "".join(
        f"<tr><td>{s.start}</td><td>{s.minutes} min</td><td><b>{s.activity}</b></td>"
        f"<td>{html.escape(s.topic)}</td><td style='color:#666'>{html.escape(s.note)}</td></tr>"
        for s in todays) or "<tr><td colspan=5>No sessions scheduled today.</td></tr>"
    weak = sorted((w for w in weights if w.topic_id in mastery),
                  key=lambda w: mastery[w.topic_id]["mastery"])[:3]
    weak_html = "".join(f"<li>{html.escape(w.name)} - mastery {mastery[w.topic_id]['mastery']:.0%}</li>"
                        for w in weak) or "<li>Take a quiz to find your weak areas.</li>"
    top_html = "".join(f"<li>{html.escape(w.name)} ({w.marks_share:.0%} of past marks)</li>"
                       for w in weights[:5])
    body = f"""<html><body style="font-family:Segoe UI,Arial,sans-serif;max-width:720px">
<h2>{html.escape(plan.course)} - plan for {day.isoformat()}</h2>
<p>Exam on <b>{plan.exam_date}</b> ({days_left} day(s) left).</p>
<table cellpadding="6" style="border-collapse:collapse" border="1">
<tr><th>Start</th><th>Length</th><th>Activity</th><th>Topic</th><th>Note</th></tr>{rows}</table>
<h3>Top priorities</h3><ol>{top_html}</ol>
<h3>Weakest areas (from your quizzes)</h3><ul>{weak_html}</ul>
<p style="color:#888">Priorities are estimates from past-exam frequency, not predictions.</p>
</body></html>"""
    return subject, body


def send(subject: str, body_html: str, course: str) -> str:
    if enabled():
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = settings.smtp_user
        msg["To"] = settings.email_to
        msg.set_content("Your Exam Crunch plan is attached as HTML.")
        msg.add_alternative(body_html, subtype="html")
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=30) as s:
            s.starttls()
            s.login(settings.smtp_user, settings.smtp_password)
            s.send_message(msg)
        return f"sent to {settings.email_to}"
    out = CourseStore(course).path("outbox")
    out.mkdir(exist_ok=True)
    path = out / f"daily_{date.today().isoformat()}.html"
    path.write_text(body_html, encoding="utf-8")
    return str(path)
