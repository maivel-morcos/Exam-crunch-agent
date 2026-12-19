"""Data models shared by all agents.

Two families:
* LLM output schemas (suffix ``Out``): passed to the model as structured-output
  formats, so they stay simple (str / int / float / list / Literal).
* Domain records persisted in the workspace as JSON.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

DocKind = Literal["slide", "exam", "syllabus"]
QType = Literal["mcq", "short", "calculation"]


# --------------------------------------------------------------------------- domain
class Chunk(BaseModel):
    id: str                      # e.g. "6.003/slides/L05.pdf#p12"
    course: str
    kind: DocKind
    source: str                  # file name
    page: int                    # 1-based page / slide number
    text: str
    ocr: bool = False            # text came from the vision fallback
    math_heavy: bool = False     # extraction likely mangled equations
    order: int = 0               # exams: chronological index (0 = oldest)


class Topic(BaseModel):
    id: str
    name: str
    description: str = ""
    keywords: list[str] = Field(default_factory=list)


class ExamQuestion(BaseModel):
    id: str                      # "<exam source>#Q<number>"
    course: str
    exam: str
    exam_order: int
    number: str
    text: str
    marks: float
    qtype: QType = "short"
    topic_id: str = ""
    page: int = 0


class TopicWeight(BaseModel):
    topic_id: str
    name: str
    slide_count: int
    exam_hits: int               # number of past exams the topic appeared in
    exam_marks: float            # raw marks across past exams
    frequency: float             # recency-weighted fraction of exams (0..1)
    marks_share: float           # recency-weighted share of marks (0..1)
    lecture_share: float         # share of slides (0..1)
    confidence: float            # effective confidence 1..5 (self-rating blended with mastery)
    importance: float            # weighted blend of the three shares (0..1)
    priority: float              # importance * (6 - confidence)
    est_hours: float
    marks_per_hour: float        # expected % of exam marks per study hour
    in_triage: bool = False


class QuizQuestion(BaseModel):
    id: str
    course: str
    topic_id: str
    qtype: QType
    question: str
    options: list[str] = Field(default_factory=list)
    answer: str
    solution: str
    citations: list[str] = Field(default_factory=list)   # chunk ids
    key_verified: Optional[bool] = None
    verifier_note: str = ""


class Attempt(BaseModel):
    question_id: str
    topic_id: str
    answer: str
    score: float                 # 0..1
    feedback: str
    timestamp: str


class StudySession(BaseModel):
    date: str                    # ISO date
    start: str                   # "HH:MM"
    minutes: int
    topic_id: str
    topic: str
    activity: Literal["learn", "practice", "review", "mock"]
    note: str = ""


class StudyPlan(BaseModel):
    course: str
    exam_date: str
    generated_at: str
    triage: bool
    sessions: list[StudySession]
    dropped_topics: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------- LLM outputs
class TopicOut(BaseModel):
    name: str
    description: str
    keywords: list[str]


class TopicListOut(BaseModel):
    topics: list[TopicOut]


class AssignmentOut(BaseModel):
    chunk_id: str
    topic_index: int             # index into the topic list, -1 = admin / no topic


class AssignmentListOut(BaseModel):
    assignments: list[AssignmentOut]


class ExamQuestionOut(BaseModel):
    paper: str                   # file name of the exam paper the question is on
    number: str
    text: str
    marks: float
    qtype: QType
    topic_index: int
    page: int


class ExamParseOut(BaseModel):
    questions: list[ExamQuestionOut]


class QuizQuestionOut(BaseModel):
    qtype: QType
    question: str
    options: list[str]
    answer: str
    solution: str
    citations: list[str]


class QuizOut(BaseModel):
    questions: list[QuizQuestionOut]


class KeyCheckOut(BaseModel):
    question_id: str
    independent_answer: str
    agrees_with_key: bool
    grounded_in_slides: bool
    note: str


class KeyCheckListOut(BaseModel):
    checks: list[KeyCheckOut]


class GradeOut(BaseModel):
    question_id: str
    score: float                 # 0..1
    feedback: str
    misconception: str


class GradeListOut(BaseModel):
    grades: list[GradeOut]


class PageTranscriptOut(BaseModel):
    text: str


class FormulaOut(BaseModel):
    name: str
    latex: str
    when_to_use: str
    source_chunk: str


class FormulaSheetOut(BaseModel):
    formulas: list[FormulaOut]
