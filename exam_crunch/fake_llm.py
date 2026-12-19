"""Deterministic keyword-based stand-in for the LLM.

Used by the test-suite and for an offline demo (``EXAM_CRUNCH_LLM=fake``). It
reads the same prompts the real agents send and answers with simple heuristics,
so the whole pipeline (graph, storage, integrations) can run without an API key.
It is NOT a quality baseline - evaluation numbers must come from the real model.
"""
from __future__ import annotations

import re
from collections import Counter

from .llm import usage
from .schemas import (AssignmentListOut, AssignmentOut, ExamParseOut, ExamQuestionOut,
                      FormulaOut, FormulaSheetOut, GradeListOut, GradeOut, KeyCheckListOut,
                      KeyCheckOut, PageTranscriptOut, QuizOut, QuizQuestionOut, TopicListOut,
                      TopicOut)

WORD = re.compile(r"[a-z][a-z0-9]+")


def _words(s: str) -> list[str]:
    return WORD.findall(s.lower())


def _menu(prompt: str) -> list[tuple[str, list[str]]]:
    """Parse 'i. Name - desc (keywords: a, b)' lines from a TOPICS block."""
    topics = []
    for m in re.finditer(r"^(\d+)\. (.+?) - .*?\(keywords: (.*?)\)$", prompt, re.M):
        topics.append((m.group(2), [k.strip().lower() for k in m.group(3).split(",") if k.strip()]))
    return topics


def _best_topic(text: str, topics: list[tuple[str, list[str]]]) -> int:
    low = text.lower()
    scores = [sum(low.count(k) for k in kws) + low.count(name.lower()) * 2 for name, kws in topics]
    return max(range(len(topics)), key=lambda i: scores[i]) if topics and max(scores) > 0 else -1


class FakeLLM:
    model = "fake"

    def structured(self, *, agent, system, prompt, schema, images=None, max_tokens=16000):
        usage.record(agent, "fake", len(prompt) // 4, 200, 0.0)
        handler = getattr(self, f"_{schema.__name__}")
        return handler(prompt)

    # --------------------------------------------------------------- handlers
    def _PageTranscriptOut(self, prompt):
        return PageTranscriptOut(text="[vision transcript unavailable in offline mode]")

    def _TopicListOut(self, prompt):
        syl = prompt.split("SYLLABUS:", 1)[1].split("SLIDE OUTLINE:", 1)[0]
        topics = []
        for line in syl.splitlines():
            m = re.match(r"\s*[-*\d.]+\s*([^:]+):\s*(.+)", line)
            if m:
                kws = [k.strip() for k in m.group(2).split(",") if k.strip()]
                topics.append(TopicOut(name=m.group(1).strip(), description=m.group(1).strip(),
                                       keywords=kws))
        if not topics:  # no syllabus: one topic per slide deck
            decks = sorted(set(re.findall(r"^\[(.+?) p\d+\]", prompt, re.M)))
            for d in decks:
                common = Counter(w for ln in prompt.splitlines() if ln.startswith(f"[{d} ")
                                 for w in _words(ln) if len(w) > 4).most_common(5)
                topics.append(TopicOut(name=d.rsplit(".", 1)[0], description=d,
                                       keywords=[w for w, _ in common]))
        return TopicListOut(topics=topics)

    def _AssignmentListOut(self, prompt):
        topics = _menu(prompt)
        out = []
        for cid, text in re.findall(r'<slide id="(.+?)">(.*?)</slide>', prompt, re.S):
            out.append(AssignmentOut(chunk_id=cid, topic_index=_best_topic(text, topics)))
        return AssignmentListOut(assignments=out)

    def _ExamParseOut(self, prompt):
        topics = _menu(prompt)
        qs, page, paper = [], 1, ""
        pattern = re.compile(r"^(?:##### EXAM PAPER \((.+?)\)|=== page (\d+) ===|"
                             r"Q(\w+)\s*\((\d+(?:\.\d+)?) marks?\)\s*(.*))$", re.M)
        for m in pattern.finditer(prompt):
            if m.group(1):
                paper = m.group(1)
                continue
            if m.group(2):
                page = int(m.group(2))
                continue
            text = m.group(5)
            qs.append(ExamQuestionOut(paper=paper, number=m.group(3), text=text, marks=float(m.group(4)),
                                      qtype="calculation" if re.search(r"comput|calculat|find", text, re.I)
                                      else "short",
                                      topic_index=_best_topic(text, topics), page=page))
        return ExamParseOut(questions=qs)

    def _QuizOut(self, prompt):
        n = int(re.search(r"Write (\d+) practice", prompt).group(1))
        topic = re.search(r"TOPIC: (.+?) -", prompt).group(1)
        slides = re.findall(r'<slide id="(.+?)">\n(.*?)\n</slide>', prompt, re.S)
        qs = []
        for i in range(n):
            cid, text = slides[i % len(slides)] if slides else ("", topic)
            sentence = next((s.strip() for s in re.split(r"[.\n]", text) if len(s.strip()) > 20), topic)
            opts = [sentence, f"The opposite of: {sentence}", "None of the above", "All of the above"]
            qs.append(QuizQuestionOut(
                qtype="mcq", question=f"({topic}) Which statement is supported by the lecture?",
                options=opts, answer=sentence, solution=f"The slide states: {sentence}.",
                citations=[cid] if cid else []))
        return QuizOut(questions=qs)

    def _KeyCheckListOut(self, prompt):
        checks = [KeyCheckOut(question_id=qid, independent_answer="(offline)", agrees_with_key=True,
                              grounded_in_slides="(no slides cited)" not in body, note="offline check")
                  for qid, body in re.findall(r'<item question_id="(.+?)">(.*?)</item>', prompt, re.S)]
        return KeyCheckListOut(checks=checks)

    def _GradeListOut(self, prompt):
        grades = []
        for qid, body in re.findall(r'<item question_id="(.+?)">(.*?)</item>', prompt, re.S):
            ref = set(_words(body.split("REFERENCE ANSWER:", 1)[1].split("REFERENCE SOLUTION:", 1)[0]))
            ans = set(_words(body.split("STUDENT ANSWER:", 1)[1]))
            score = len(ref & ans) / len(ref) if ref else 0.0
            grades.append(GradeOut(question_id=qid, score=round(score, 2),
                                   feedback=f"Keyword overlap {score:.0%} (offline grader).", misconception=""))
        return GradeListOut(grades=grades)

    def _FormulaSheetOut(self, prompt):
        out = []
        for cid, text in re.findall(r'<slide id="(.+?)"[^>]*>\n(.*?)\n</slide>', prompt, re.S):
            for line in text.splitlines():
                if "=" in line and len(out) < 40:
                    out.append(FormulaOut(name=line.split("=")[0].strip()[:40] or "formula",
                                          latex=line.strip(), when_to_use="see slide", source_chunk=cid))
        return FormulaSheetOut(formulas=out)
