"""Download a public MIT OpenCourseWare course (slides, past exams, syllabus) into data/.

    python scripts/download_ocw.py                      # 6.003 Signals and Systems, Fall 2011
    python scripts/download_ocw.py --quizzes            # also the quizzes (more exams, finer back-test)
    python scripts/download_ocw.py --solutions          # also exam solutions (kept in exams/solutions/)

OCW material is CC BY-NC-SA 4.0 - fine for a public demo with attribution; do not
commit other people's copyrighted course files to a public repository.
"""
from __future__ import annotations

import argparse
import html
import re
import time
import urllib.request
from pathlib import Path

BASE = "https://ocw.mit.edu"
COURSES = {
    "6.003_signals_systems": {
        "root": "/courses/6-003-signals-and-systems-fall-2011",
        "slides": [f"mit6_003f11_lec{i:02d}" for i in range(1, 26)],
        # (resource slug, saved name) - saved names carry year/term for chronological order
        "finals": [("final-exam-fall-2009", "2009_fall_final.pdf"),
                   ("final-exam-spring-2010", "2010_spring_final.pdf"),
                   ("final-exam-fall-2011", "2011_fall_final.pdf")],
        "quizzes": [("quiz-1-fall-2009", "2009_fall_q1.pdf"), ("quiz-2-fall-2009", "2009_fall_q2.pdf"),
                    ("quiz-3-fall-2009", "2009_fall_q3.pdf"), ("quiz-1-spring-2010", "2010_spring_q1.pdf"),
                    ("quiz-2-spring-2010", "2010_spring_q2.pdf"), ("quiz-1-fall-2011", "2011_fall_q1.pdf"),
                    ("quiz-2-fall-2011", "2011_fall_q2.pdf"), ("quiz-3-fall-2011", "2011_fall_q3.pdf")],
        "text_pages": ["pages/syllabus/", "pages/calendar/"],
    },
}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "exam-crunch-demo/1.0 (student project)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _pdf_url(root: str, slug: str) -> str:
    page = _get(f"{BASE}{root}/resources/{slug}/").decode("utf-8", "ignore")
    m = re.search(r'href="([^"]+\.pdf)"', page)
    if not m:
        raise RuntimeError(f"no PDF link on resource page {slug}")
    return m.group(1) if m.group(1).startswith("http") else BASE + m.group(1)


def _save_pdf(root: str, slug: str, dest: Path) -> None:
    if dest.exists():
        print("  skip", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(_get(_pdf_url(root, slug)))
    print("  saved", dest.relative_to(dest.parents[2]))
    time.sleep(0.5)  # be polite to OCW


def _page_text(url: str) -> str:
    raw = _get(url).decode("utf-8", "ignore")
    main = re.search(r"<main.*?</main>", raw, re.S)
    raw = main.group(0) if main else raw
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S)
    raw = re.sub(r"</(p|li|tr|h\d)>", "\n", raw)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    return "\n".join(ln.strip() for ln in text.splitlines() if ln.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", default="6.003_signals_systems", choices=list(COURSES))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data"))
    ap.add_argument("--quizzes", action="store_true")
    ap.add_argument("--solutions", action="store_true")
    a = ap.parse_args()

    c = COURSES[a.course]
    base = Path(a.out) / a.course
    print("slides:")
    for slug in c["slides"]:
        _save_pdf(c["root"], slug, base / "slides" / f"{slug}.pdf")
    print("exams:")
    exams = c["finals"] + (c["quizzes"] if a.quizzes else [])
    for slug, name in exams:
        _save_pdf(c["root"], slug, base / "exams" / name)
        if a.solutions:
            sol = slug.replace("final-exam-", "final-exam-solutions-").replace("quiz-", "quiz-", 1)
            sol = re.sub(r"^(quiz-\d)-", r"\1-solutions-", sol)
            _save_pdf(c["root"], sol, base / "exams" / "solutions" / name.replace(".pdf", "_sol.pdf"))
    print("syllabus:")
    text = "\n\n".join(_page_text(f"{BASE}{c['root']}/{p}") for p in c["text_pages"])
    (base / "syllabus.txt").write_text(text, encoding="utf-8")
    print(f"  saved syllabus.txt ({len(text)} chars)\nDone: {base}")


if __name__ == "__main__":
    main()
