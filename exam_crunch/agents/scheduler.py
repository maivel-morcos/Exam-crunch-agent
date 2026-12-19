"""Agent 6 - Scheduler.

Builds a spaced revision plan from topic priorities and current mastery:

* every selected topic gets a *learn* block sized by its priority (capped by its
  estimated hours) followed by a *practice* quiz block the same day;
* spaced *review* blocks are placed 1 and 3 days after first study;
* the last day before the exam is a *mock* exam plus reviews of the top-priority
  and weakest topics;
* if time is short, the lowest-priority topics are dropped and reported.

Pure Python (deterministic) so the plan is explainable and testable.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Optional

from ..schemas import StudyPlan, StudySession, TopicWeight

BLOCK = 15          # minutes granularity
MIN_LEARN = 30
PRACTICE = 15
REVIEW = 15
MOCK = 60
GAP = 5             # break between sessions
REVIEW_OFFSETS = (1, 3)


def _round(m: float) -> int:
    return max(BLOCK, int(round(m / BLOCK)) * BLOCK)


class _Calendar:
    def __init__(self, days: list[date], minutes_per_day: int, start: str):
        self.days = days
        self.left = [minutes_per_day] * len(days)
        self.clock = [datetime.strptime(start, "%H:%M")] * len(days)
        self.sessions: list[StudySession] = []

    def place(self, day: int, minutes: int, tw: TopicWeight, activity: str, note: str = "",
              allow_later: bool = True) -> int | None:
        """Place a block on ``day`` or the next day with room; returns the day used."""
        for d in range(day, len(self.days) if allow_later else day + 1):
            if d >= len(self.days) or self.left[d] < minutes + GAP:
                continue
            t = self.clock[d]
            self.sessions.append(StudySession(
                date=self.days[d].isoformat(), start=t.strftime("%H:%M"), minutes=minutes,
                topic_id=tw.topic_id, topic=tw.name, activity=activity, note=note))
            self.left[d] -= minutes + GAP
            self.clock[d] = t + timedelta(minutes=minutes + GAP)
            return d
        return None



def _cost(minutes: int) -> int:
    return minutes + GAP


def build_plan(
    course: str,
    weights: list[TopicWeight],
    exam_date: date,
    hours_per_day: float,
    start_date: Optional[date] = None,
    day_start: str = "17:00",
    triage: bool = False,
    extra_practice: bool = True,
) -> StudyPlan:
    start_date = start_date or date.today()
    n_days = max(1, (exam_date - start_date).days)
    days = [start_date + timedelta(days=i) for i in range(n_days)]
    cal = _Calendar(days, int(hours_per_day * 60), day_start)

    ranked = sorted(weights, key=lambda w: w.priority, reverse=True)
    pool = [w for w in ranked if w.in_triage] if triage else [w for w in ranked if w.priority > 0]
    dropped = [w.name for w in ranked if w not in pool]

    # With >= 3 days, the last day starts with a timed mock paper (if the day is long
    # enough for one) and ends with reviews.
    final_day = n_days - 1 if n_days >= 3 else None
    study_days = n_days - (1 if final_day is not None else 0)
    if final_day is not None and pool and cal.left[final_day] >= 2 * MOCK:
        cal.place(final_day, MOCK, pool[0], "mock",
                  note="timed past-exam paper; mark it, then review mistakes", allow_later=False)

    # Drop lowest-priority topics until every kept topic gets its minimum blocks
    # (learn + practice + one review; further reviews are best-effort).
    per_topic_min = _cost(MIN_LEARN) + _cost(PRACTICE) + _cost(REVIEW)
    while pool and len(pool) * per_topic_min > sum(cal.left):
        dropped.insert(0, pool.pop().name)

    # Learn time: split what is left on the study days in proportion to priority,
    # capped by the topic's estimated hours.
    fixed = _cost(PRACTICE) + len(REVIEW_OFFSETS) * _cost(REVIEW) + GAP
    learn_budget = max(0, sum(cal.left[:study_days]) - len(pool) * fixed)
    total_p = sum(w.priority for w in pool) or 1.0
    learn = {w.topic_id: max(MIN_LEARN, min(_round(learn_budget * w.priority / total_p),
                                            _round(max(MIN_LEARN, w.est_hours * 60))))
             for w in pool}

    first_day: dict[str, int] = {}
    day = 0
    for w in pool:
        remaining = learn[w.topic_id]
        while remaining > 0 and day < study_days:
            chunk = min(remaining, cal.left[day] - _cost(PRACTICE) - GAP)
            chunk = (chunk // BLOCK) * BLOCK
            if chunk < BLOCK:
                day += 1
                continue
            d = cal.place(day, chunk, w, "learn",
                          note=f"priority {w.priority:.2f}, ~{w.marks_share * 100:.0f}% of past marks",
                          allow_later=False)
            first_day.setdefault(w.topic_id, d)
            remaining -= chunk
        if w.topic_id in first_day:
            cal.place(day, PRACTICE, w, "practice", note="quiz in Exam Crunch; results update mastery")

    for w in pool:
        if w.topic_id not in first_day:
            dropped.append(w.name)
            continue
        for off in REVIEW_OFFSETS:
            target = first_day[w.topic_id] + off
            if target < n_days:
                cal.place(target, REVIEW, w, "review", note=f"spaced review (+{off}d)")

    studied = [w for w in pool if w.topic_id in first_day]
    if final_day is not None and studied:
        weakest = sorted(studied, key=lambda w: w.confidence)[:3]
        for w in {w.topic_id: w for w in studied[:3] + weakest}.values():
            cal.place(final_day, REVIEW, w, "review", note="final pass", allow_later=False)

    # Spare time: extra past-exam practice, round-robin from the highest priority topic.
    if extra_practice:
        for d in range(n_days):
            ready = [w for w in studied if first_day[w.topic_id] <= d]
            i = 0
            while ready and cal.left[d] >= _cost(2 * BLOCK):
                w = ready[i % len(ready)]
                cal.place(d, 2 * BLOCK, w, "practice", note="extra: past-exam questions on this topic",
                          allow_later=False)
                i += 1

    sessions = sorted(cal.sessions, key=lambda s: (s.date, s.start))
    return StudyPlan(course=course, exam_date=exam_date.isoformat(),
                     generated_at=datetime.now().isoformat(timespec="seconds"),
                     triage=triage, sessions=sessions, dropped_topics=list(dict.fromkeys(dropped)))


def todays_sessions(plan: StudyPlan, day: Optional[date] = None) -> list[StudySession]:
    d = (day or date.today()).isoformat()
    return [s for s in plan.sessions if s.date == d]
