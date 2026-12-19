# Exam Crunch Agent: architecture

**The question it answers:** given limited hours before an exam, which topics give the most marks per hour?
Summarising slides is a side effect. The system's real output is a ranked, explainable priority list and a
plan built from it, and both update as you practise.

## Pipeline

```
 Slides PDFs ─┐
 Past exams  ─┼─► [1 Ingest] ─► [2 Topic map] ─► [3 Weighting] ──┐        PREP GRAPH
 Syllabus    ─┘   PyMuPDF +       LLM, syllabus    LLM tags exam  │        (once per course,
                  vision OCR      as skeleton      questions +    │         courses in parallel)
                                                   formula        │
                                                                  ▼
                        ┌──────────► [4 Quiz] ──► answer ──► [5 Grader] ──┐   STUDY LOOP
                        │            RAG over     (human     scores,      │   (reruns after
                        │            slides       interrupt) mastery      │    every quiz)
                        │                                                 ▼
                        │                                  re-weigh priorities
                        │                                                 ▼
                        └── rounds_left > 0 ◄── sync ◄──────────── [6 Scheduler]
                                                │
                                   Google Sheets · Google Calendar (.ics) · e-mail
```

Orchestration is **LangGraph** ([exam_crunch/graph.py](../exam_crunch/graph.py)):

* **Prep graph.** `START → dispatch` fans out one `Send("prepare_course")` per course. They run in parallel,
  and each runs the course sub-graph `ingest → topic_map → weighting`. A failing course is caught and reported
  without stopping the others. Every stage caches its output in `workspace/<course>/`, so re-runs are cheap
  unless `--force` is used.
* **Study loop.** `load → quiz → answer → grade → reweigh → schedule → sync`, with a conditional edge back to
  `quiz` while `rounds_left > 0`. `answer` calls LangGraph's `interrupt()`, so the graph pauses (checkpointed)
  until the student submits answers and resumes with `Command(resume=…)`. With `n_questions = 0` the loop
  skips straight to scheduling ("just give me a plan").

## Agents

| # | Agent | File | LLM? | What it does |
|---|-------|------|------|--------------|
| 1 | Ingest | [agents/ingest.py](../exam_crunch/agents/ingest.py) | vision fallback only | Text per slide/page with PyMuPDF. Pages with no text layer (scans) are re-read by the model's vision; equation-heavy exam pages too when `EXAM_CRUNCH_VISION_MATH=1` (off by default to save free quota). Incremental "build" slides are merged. Exams are ordered chronologically from their file names. |
| 2 | Topic map | [agents/topic_map.py](../exam_crunch/agents/topic_map.py) | yes | (a) Proposes 15–30 topics from the syllabus plus a one-line outline of every slide. (b) Assigns every slide to a topic in batches of 600, with short slide ids so one request covers hundreds of slides. |
| 3 | Weighting | [agents/weighting.py](../exam_crunch/agents/weighting.py) | tagging only | The LLM splits each past exam into questions, reads the marks and tags one topic per question. The priority itself is a **transparent formula** (below). |
| 4 | Quiz | [agents/quiz.py](../exam_crunch/agents/quiz.py) | yes | Retrieves the topic's slides (TF-IDF RAG), shows past exam questions on the topic as style examples, and writes MCQ, short and calculation questions with worked solutions that cite slide ids. Citations are validated against the retrieved set. |
| 5 | Grader | [agents/grader.py](../exam_crunch/agents/grader.py) | yes (MCQ graded in code) | (a) **Key check:** a separate, stricter prompt solves each question independently and rejects questions whose key it disagrees with, before the student sees them. (b) Grades answers 0–1 with feedback. (c) Updates per-topic mastery with an exponential moving average (α = 0.4). |
| 6 | Scheduler | [agents/scheduler.py](../exam_crunch/agents/scheduler.py) | no (deterministic) | Allocates learn time in proportion to priority, adds same-day practice, spaced reviews at +1 and +3 days, and a final-day mock paper plus reviews of the top and weakest topics. Drops the lowest-priority topics when time is short, and fills spare time with extra past-paper practice. |
| + | Formula sheet | [agents/formula_sheet.py](../exam_crunch/agents/formula_sheet.py) | yes | Pulls the equations from high-priority slides into a printable one-page KaTeX sheet. |

All LLM calls go through [exam_crunch/llm.py](../exam_crunch/llm.py). The default backend is **Google Gemini's
free tier** (`gemini-3.8-flash`, via the `google-genai` SDK); paid Claude and an offline keyword heuristic are
alternatives chosen with `EXAM_CRUNCH_LLM`. Every call uses **structured outputs** (a Pydantic model as the
response schema), so each agent gets validated objects rather than free text. The layer also paces requests
to the free-tier rate limit, retries on quota errors, and records calls, tokens and latency per agent.

## The priority formula

For each topic *t*, with every past exam weighted by recency (`decay^(age in exams)`, default 0.85):

| Symbol | Meaning |
|---|---|
| **M** | share of all past-exam marks on *t* |
| **F** | fraction of past exams containing *t* |
| **L** | share of lecture slides on *t* (a prior for topics never examined yet) |
| **C** | effective confidence 1–5: the self-rating, blended with quiz mastery once you practise: `(self + n·(1+4·mastery)) / (1+n)`, where n = number of attempts, capped at 3 |

```
importance     = (0.50·M + 0.35·F + 0.15·L) / 1.0
priority       = importance × (6 − C)
est_hours      = max(0.5, slides × 3 min × (0.4 + 0.6·(6−C)/5))
marks_per_hour = 100 · M / est_hours
```

**Triage ("3 days left") mode:** topics are sorted by marks per hour and kept until they cover 80% of past
marks or the available hours run out. Everything else is dropped from the plan. All weights are set in `.env`.

## Integrations (automated actions)

| Output | With credentials | Without (fallback) |
|---|---|---|
| Google Sheets dashboard | Tabs `<course> Topics / Plan / Quiz log` are rewritten after every loop. The `<course> Confidence` tab is **read back** as input. | CSVs in `workspace/<course>/sheets/` |
| Google Calendar | Events are replaced on each re-plan (tagged with private extended properties) | `study_plan.ics` (always written) |
| E-mail | Daily plan, top priorities and weakest areas, sent over SMTP | HTML in `workspace/<course>/outbox/` |

Integrations are best-effort: a failure is reported in the `sync` result, and the plan is still saved.

## Data sources

PDFs (slides, exams, syllabus), Google Sheets (confidence ratings), the Gemini API, and the local JSON
store (`workspace/<course>/*.json`: chunks, topics, slide_topics, exam_questions, weights, mastery, quiz_log,
quiz_bank, plan).

## Known limitations

* **Equations and diagrams.** PyMuPDF text for equation-heavy slides is mangled: 6.003 has many such pages,
  flagged `math_heavy`. Exam pages can be re-read with vision (`EXAM_CRUNCH_VISION_MATH=1`); slides are not
  (to stay inside the free quota), so topic assignment for a slide that is only a diagram relies on its title.
* **Prediction overclaiming.** Past frequency does not guarantee future questions. The UI and e-mail say
  "likely priority", and the held-out back-test measures how often it holds.
* **Wrong answer keys.** These are reduced by grounding solutions in cited slides and by the independent
  key check, not eliminated. The human-rated sample in the evaluation measures the remainder.
* **Topic granularity.** Topics come from the LLM, so re-running `--force` can change them. Freeze
  `topics.json` before hand-labelling for the tagging-accuracy metric.
