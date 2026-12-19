<p align="center">
  <img src="assets/logo.png" alt="Exam Crunch logo" width="360">
</p>

<p align="center">
  <b>A multi-agent study planner that tells you which topics to study first, quizzes you on them, and builds a revision plan that adapts as you practise.</b>
</p>



---

## The idea

You have three days before a final and 400 lecture slides. You can't cover everything, so the real
question is: **which topics give the most marks per hour of study?**

Most AI study tools summarise your slides. Exam Crunch treats summarising as a side step. It reads your
slides **and your past exam papers**, finds out which topics the exams actually reward, compares that with
how confident you are in each topic, and ranks the topics by expected marks per hour. Then it:

1. **Quizzes you** with practice questions written in the style of your past exams and grounded in your
   own slides.
2. **Grades your answers** and updates how well you know each topic.
3. **Re-ranks the topics** and **rebuilds a day-by-day revision plan** (learn, practise, spaced review,
   final mock exam).
4. **Pushes the plan** to Google Sheets, Google Calendar and your inbox.

Every time you take a quiz, the loop runs again, so the plan follows what you actually know rather than
what you guessed at the start.


## How it works

```
 Slides PDFs ─┐
 Past exams  ─┼─► [1 Ingest] ─► [2 Topic map] ─► [3 Weighting] ──┐        PREP GRAPH
 Syllabus    ─┘                                                   │        (once per course,
                                                                  │         courses in parallel)
                                                                  ▼
                        ┌──────────► [4 Quiz] ──► you answer ──► [5 Grader] ──┐   STUDY LOOP
                        │                         (human-in-                  │   (reruns after
                        │                          the-loop)                  ▼    every quiz)
                        │                                        re-weigh priorities
                        │                                                     ▼
                        └── more rounds? ◄── sync ◄──────────────── [6 Scheduler]
                                              │
                                 Google Sheets · Google Calendar · e-mail
```

The system is orchestrated with **LangGraph** in two graphs:

* **Prep graph.** Runs once per course. All courses are prepared **in parallel** (one LangGraph `Send` per
  course), and each runs `ingest → topic map → weighting`. If one course fails, the others carry on. Every
  stage caches its output, so re-runs are cheap.
* **Study loop.** `quiz → answer → grade → re-weigh → schedule → sync`, repeated for as many rounds as you
  want. The *answer* step uses LangGraph's `interrupt()`: the graph pauses, waits for you to submit your
  answers, then resumes from its checkpoint.

## The agents

| # | Agent | What it does | Uses the LLM for |
|---|-------|--------------|------------------|
| 1 | **Ingest** | Extracts the text of every slide and exam page with PyMuPDF. Scanned pages with no text layer are read with the model's vision. Merges incremental "build" slides and orders past exams chronologically from their file names. | Vision OCR fallback only |
| 2 | **Topic map** | Proposes 15–30 course topics, using the syllabus as a skeleton, then assigns every slide to a topic in large batches. | Topic discovery and slide assignment |
| 3 | **Weighting** | Splits each past exam into questions, reads the marks, and tags each question with a topic. Then computes each topic's priority with the formula below. | Exam parsing and tagging only. The score itself is computed in code. |
| 4 | **Quiz** | Retrieves the topic's slides (TF-IDF RAG), shows the model past exam questions on that topic as style examples, and writes MCQ, short-answer and calculation questions with worked solutions that cite slide ids. Invalid citations are rejected. | Question generation |
| 5 | **Grader** | First, a stricter *key checker* solves each question independently and drops any question whose answer key it disagrees with, before you see it. Then it grades your answers (0–1, with feedback) and updates per-topic mastery. | Key checking and grading (MCQs are graded in code) |
| 6 | **Scheduler** | Turns the priorities into a calendar: study time in proportion to priority, same-day practice, spaced reviews at +1 and +3 days, and a final-day mock paper. In **triage mode** it drops low-value topics when time is short. | None: it is deterministic |
| + | **Formula sheet** | Collects the equations from the high-priority slides into a printable one-page sheet. | Equation extraction |

Every LLM call goes through one layer ([exam_crunch/llm.py](exam_crunch/llm.py)) that uses **structured
outputs** (Pydantic schemas), paces requests to fit the free-tier rate limit, falls back to the next free
Gemini model when one runs out of quota, and records the calls, tokens and time used by each agent.

## The priority formula

For each topic, using past exams weighted by recency:

| Symbol | Meaning |
|---|---|
| **M** | share of past-exam marks on the topic |
| **F** | fraction of past exams that include the topic |
| **L** | share of lecture slides on the topic (a prior for topics not examined yet) |
| **C** | your confidence (1–5): your self-rating, blended with your quiz results as you practise |

```
importance     = 0.50·M + 0.35·F + 0.15·L
priority       = importance × (6 − C)
est_hours      = based on the topic's slide count and your confidence
marks_per_hour = 100 · M / est_hours
```

A topic that is examined often, carries many marks, and that you don't know well rises to the top. All the
weights can be changed in `.env`. The full details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Features 

* Upload slides, past exams and a syllabus through the UI, or drop them in `data/<course>/`.
* Ranked topic list with the reason for each rank (marks share, frequency, confidence, hours needed).
* Practice quizzes in the style of your past exams, with answer keys checked by a second agent.
* Adaptive plan: priorities and schedule are recomputed after every quiz.
* "Three days left" triage mode that keeps only the topics covering most of the marks.
* Google Sheets dashboard, Google Calendar events and a daily e-mail. Without credentials, these are
  written to local CSV, `.ics` and HTML files instead, so everything still works.
* Runs at **no cost** on Gemini's free tier. Paid Claude is an optional alternative, and an offline mode
  needs no API key at all.

## Quick start

**1. Install** (tested with Python 3.14):

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and paste a free Gemini API key from <https://aistudio.google.com/apikey>.

**2. Get some course material.** Either download a real public course (MIT OCW 6.003 Signals and Systems):

```powershell
.venv\Scripts\python scripts\download_ocw.py --quizzes
```

or generate a tiny synthetic course:

```powershell
.venv\Scripts\python scripts\make_sample_course.py
```

To use your own course, see [data/README.md](data/README.md).

**3. Run the app:**

```powershell
.venv\Scripts\streamlit run app.py
```

or double-click `run_app.bat`.

> **No API key?** Set `EXAM_CRUNCH_LLM=fake` in `.env` to run the whole pipeline offline with a keyword
> heuristic. This is useful for trying the UI, but its outputs are not meaningful.

### Optional: Google Sheets, Calendar and e-mail

Fill in the optional section of `.env.example`. You need a Google Cloud service account with the Sheets and
Calendar APIs enabled; share your spreadsheet and calendar with its e-mail address. For Gmail, use an app
password.

## Evaluation

```powershell
.venv\Scripts\python -m pytest -q                                      # offline test suite
.venv\Scripts\python eval\run_eval.py 6.003_signals_systems --prep --quiz-topics 5 --e2e 3
```

Results are written to [eval/results/REPORT.md](eval/results/REPORT.md) and shown in the app's
*Evaluation* tab.

* **Priority back-test (walk-forward).** For each past exam from the third onward, priorities are computed
  from the earlier exams only, and the report measures how many of that exam's marks fall in the predicted
  top-3/5/8 topics, against a slide-count baseline, a random ranking and a perfect oracle. On MIT 6.003
  (9 held-out exams), the agent's top-8 topics covered **56%** of the marks, against 41% for the slide-count
  baseline and 40% for random.
* **Topic tagging accuracy** against hand labels (create the sheet with `eval/make_label_sheet.py`).
* **Quiz quality.** Share of questions rejected by the key checker, citation validity, and how well each
  solution is grounded in its cited slides.
* **Efficiency.** Time per stage, LLM calls, tokens and cost per agent, and end-to-end success rate.

## Project structure

```
app.py               Streamlit UI
assets/              logo and app icon
exam_crunch/
  agents/            ingest, topic_map, weighting, quiz, grader, scheduler, formula_sheet
  integrations/      Google Sheets, Google Calendar, e-mail
  graph.py           LangGraph prep graph and study loop
  llm.py             Gemini / Claude backends, structured outputs, rate limiting, usage tracking
  fake_llm.py        offline stand-in for tests and demos
  retrieval.py       TF-IDF slide index (RAG)
  schemas.py         Pydantic data models
  store.py           per-course JSON storage in workspace/<course>/
  cli.py             command-line interface
eval/                evaluation scripts and results
scripts/             data download and sample-course generator
tests/               pytest suite
docs/ARCHITECTURE.md design details, formula and known limitations
.
