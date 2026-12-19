"""Stretch: one-page formula sheet for the high-priority topics."""
from __future__ import annotations

import html

from ..llm import get_llm
from ..schemas import Chunk, FormulaOut, FormulaSheetOut, Topic, TopicWeight
from ..store import CourseStore

SYSTEM = (
    "You extract a formula sheet from lecture slides. Include only equations that "
    "actually appear on the slides, written in LaTeX, with a short note on when to use "
    "each. Merge duplicates. Order by topic."
)


def build_formula_sheet(course: str, weights: list[TopicWeight], topics: list[Topic],
                        chunks: list[Chunk], slide_topics: dict[str, str],
                        top_k: int = 6) -> list[FormulaOut]:
    top = [w.topic_id for w in weights[:top_k]]
    names = {t.id: t.name for t in topics}
    slides = [c for c in chunks if c.kind == "slide" and slide_topics.get(c.id) in top
              and any(ch in c.text for ch in "=∑∫^")]
    if not slides:
        return []
    body = "\n\n".join(f"<slide id=\"{c.id}\" topic=\"{names[slide_topics[c.id]]}\">\n"
                       f"{c.text[:1200]}\n</slide>" for c in slides[:120])
    out = get_llm().structured(agent="formula_sheet", system=SYSTEM, schema=FormulaSheetOut,
                               prompt=f"SLIDES:\n{body}\n\nBuild the formula sheet (at most 40 formulas).")
    formulas = out.formulas
    html_rows = "".join(
        f"<tr><td>{html.escape(f.name)}</td><td>$${html.escape(f.latex)}$$</td>"
        f"<td>{html.escape(f.when_to_use)}</td><td><small>{html.escape(f.source_chunk)}</small></td></tr>"
        for f in formulas)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(course)} formula sheet</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
 onload="renderMathInElement(document.body)"></script>
<style>body{{font-family:Segoe UI,Arial;font-size:12px;margin:16px}}td{{border-bottom:1px solid #ddd;padding:4px}}</style>
</head><body><h2>{html.escape(course)} - formula sheet (top {top_k} topics)</h2>
<table><tr><th>Name</th><th>Formula</th><th>When to use</th><th>Source</th></tr>{html_rows}</table></body></html>"""
    CourseStore(course).path("formula_sheet.html").write_text(page, encoding="utf-8")
    return formulas
