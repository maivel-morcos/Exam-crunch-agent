"""Exam Crunch Agent - Streamlit UI.   Run:  streamlit run app.py"""
from __future__ import annotations

import uuid
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from exam_crunch.agents import weighting
from exam_crunch.config import active_model, settings
from exam_crunch.graph import build_study_graph, prepare, resume_with
from exam_crunch.integrations import calendar_sync, emailer, sheets
from exam_crunch.llm import LLMError, usage
from exam_crunch.schemas import Chunk, ExamQuestion, StudyPlan, Topic, TopicWeight
from exam_crunch.store import CourseStore, list_courses, slug

ASSETS = Path(__file__).parent / "assets"
st.set_page_config(page_title="Exam Crunch Agent", page_icon=str(ASSETS / "icon.png"), layout="wide")

ACTIVITY_ICON = {"learn": "📖", "practice": "✍️", "review": "🔁", "mock": "⏱️"}


# ----------------------------------------------------------------- helpers
def load(course: str):
    s = CourseStore(course)
    return dict(
        store=s,
        weights=s.load_models("weights.json", TopicWeight),
        topics=s.load_models("topics.json", Topic),
        questions=s.load_models("exam_questions.json", ExamQuestion),
        slide_topics=s.load_json("slide_topics.json", {}),
        mastery=s.load_json("mastery.json", {}),
        confidence=s.load_json("confidence.json", {}),
        plan=s.load_model("plan.json", StudyPlan),
    )


def cost_caption() -> None:
    t = usage.total()
    if t.calls:
        st.caption(f"LLM this session: {t.calls} calls · {t.input_tokens + t.output_tokens:,} tokens · "
                   f"${t.cost_usd:.3f} · {t.seconds:.0f}s model time")


def study_input(course: str, cfg: dict) -> dict:
    return {"course": course, "exam_date": cfg["exam_date"].isoformat(),
            "start_date": cfg["start"].isoformat(), "hours_per_day": cfg["hours"],
            "day_start": cfg["day_start"].strftime("%H:%M"), "triage": cfg["triage"],
            "triage_hours": cfg["hours"] * max(1, (cfg["exam_date"] - cfg["start"]).days) if cfg["triage"] else None,
            "send_email": cfg["email"]}


if "graph" not in st.session_state:
    st.session_state.graph = build_study_graph()


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.image(str(ASSETS / "logo.png"), width="stretch")
    st.caption("What to study first, practice questions, and a day-by-day plan.")

    courses = list_courses()
    with st.expander("➕ Add / update a course", expanded=not courses):
        new_course = st.text_input("Course name", placeholder="e.g. 6.003 Signals and Systems")
        slides_up = st.file_uploader("Lecture slides (PDF)", type="pdf", accept_multiple_files=True)
        exams_up = st.file_uploader("Past exams (PDF) - put the year/term in the file name",
                                    type="pdf", accept_multiple_files=True)
        syl_up = st.file_uploader("Syllabus (optional)", type=["pdf", "txt", "md"])
        if st.button("Save files", disabled=not new_course):
            base = settings.data_dir / slug(new_course)
            for folder, files in (("slides", slides_up), ("exams", exams_up)):
                (base / folder).mkdir(parents=True, exist_ok=True)
                for f in files or []:
                    (base / folder / Path(f.name).name).write_bytes(f.getvalue())
            if syl_up:
                (base / f"syllabus{Path(syl_up.name).suffix}").write_bytes(syl_up.getvalue())
            st.success(f"Saved to {base}")
            st.rerun()

    if courses:
        course = st.selectbox("Course", courses)

if not courses:
    st.title("Welcome to Exam Crunch")
    st.write("Upload your lecture slides and past exams, and Exam Crunch works out which topics give the most "
             "marks per hour, quizzes you on them, and builds a day-by-day revision plan.")
    st.info("**No course yet.** Open **➕ Add / update a course** in the sidebar and upload your PDFs, "
            "or create a demo course from a terminal:\n\n"
            "```\npython scripts/make_sample_course.py                # tiny synthetic course\n"
            "python scripts/download_ocw.py --quizzes            # MIT 6.003 Signals and Systems\n```\n\n"
            f"Courses are read from `{settings.data_dir}`.")
    st.stop()

with st.sidebar:

    st.subheader("Exam & time")
    cfg = dict(
        exam_date=st.date_input("Exam date", date.today() + timedelta(days=3)),
        start=st.date_input("Start studying", date.today()),
        hours=st.slider("Hours per day", 0.5, 12.0, 4.0, 0.5),
        day_start=st.time_input("Daily start time", value=pd.Timestamp("17:00").time()),
        triage=st.toggle("⚡ 3-days-left triage mode", help="Only the topics with the best marks per hour, "
                                                           "until they cover ~80% of past marks."),
        email=st.checkbox("E-mail the daily plan", value=emailer.enabled()),
    )

    st.subheader("Connections")
    st.markdown(
        f"- LLM: `{settings.llm_backend}` / `{active_model()}`\n"
        f"- Google Sheets: {'✅' if sheets.enabled() else '— CSV fallback'}\n"
        f"- Google Calendar: {'✅' if calendar_sync.enabled() else '— .ics file'}\n"
        f"- E-mail: {'✅' if emailer.enabled() else '— saved to outbox/'}")
    cost_caption()

data = load(course)
tab_prep, tab_prio, tab_quiz, tab_plan, tab_formula, tab_eval = st.tabs(
    ["1 · Prepare", "2 · Priorities", "3 · Quiz", "4 · Plan", "Formula sheet", "Evaluation"])

# ------------------------------------------------------------- 1. prepare
with tab_prep:
    st.header("Ingest → Topic map → Weighting")
    st.write("Reads every PDF (vision fallback for scanned pages), clusters slides into topics using "
             "the syllabus as a skeleton, then tags every past-exam question with a topic and its marks.")
    c1, c2 = st.columns([1, 3])
    force = c1.checkbox("Re-run from scratch", help="Otherwise cached results are reused.")
    all_courses = c1.checkbox("All courses in parallel")
    if c1.button("▶ Run agents 1-3", type="primary"):
        with st.status("Running the prep graph...", expanded=True) as status:
            try:
                out = prepare(courses if all_courses else [course], force=force)
                for c, r in out["results"].items():
                    if r["ok"]:
                        st.write(f"✅ **{c}** - {r['slides']} slides, {r['exam_pages']} exam pages "
                                 f"({r['ocr_pages']} via vision), {r['topics']} topics · {r['timings']}")
                    else:
                        st.error(f"{c}: {r['error']}")
                status.update(label="Done", state="complete")
            except LLMError as e:
                status.update(label="Failed", state="error")
                st.error(str(e))
        data = load(course)
    if data["weights"]:
        chunks = data["store"].load_models("chunks.json", Chunk)
        m = st.columns(4)
        m[0].metric("Slides", sum(c.kind == "slide" for c in chunks))
        m[1].metric("Past exams", len({c.source for c in chunks if c.kind == "exam"}))
        m[2].metric("Exam questions tagged", len(data["questions"]))
        m[3].metric("Topics", len(data["topics"]))
        flagged = [c for c in chunks if c.math_heavy and not c.ocr]
        if flagged:
            st.warning(f"{len(flagged)} slide pages look equation-heavy; text extraction may have mangled "
                       "the maths (documented limitation).")

# ----------------------------------------------------------- 2. priorities
with tab_prio:
    st.header("Which topics give the most marks per hour?")
    if not data["weights"]:
        st.info("Run step 1 first.")
    else:
        p = settings.weighting
        st.latex(r"\text{priority} = \frac{%.2f\,M + %.2f\,F + %.2f\,L}{%.2f} \times (6 - C)"
                 % (p.w_marks, p.w_frequency, p.w_lecture, p.w_marks + p.w_frequency + p.w_lecture))
        st.caption(f"M = share of past-exam marks, F = share of past exams containing the topic (newer exams "
                   f"weigh more, decay {p.recency_decay}), L = share of slides, C = your confidence 1-5 "
                   "(blended with quiz mastery). A likely priority, not a prediction.")
        df = pd.DataFrame([{
            "Topic": w.name, "Priority": w.priority, "% of past marks": w.marks_share * 100,
            "Exams (of past)": w.exam_hits, "Slides": w.slide_count, "Confidence": w.confidence,
            "Mastery": data["mastery"].get(w.topic_id, {}).get("mastery"),
            "Est. hours": w.est_hours, "Marks %/hour": w.marks_per_hour,
            "Triage": "⚡" if w.in_triage else ""} for w in data["weights"]])
        st.dataframe(df, hide_index=True, width="stretch", column_config={
            "Priority": st.column_config.ProgressColumn(format="%.2f", min_value=0,
                                                        max_value=float(df["Priority"].max() or 1)),
            "% of past marks": st.column_config.NumberColumn(format="%.1f%%"),
            "Mastery": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})

        with st.expander("🎚️ Rate your confidence per topic (1 = lost, 5 = could teach it)"):
            with st.form("conf"):
                new_conf = {t.id: st.slider(t.name, 1, 5, int(data["confidence"].get(t.id, 3)), key=f"c_{t.id}")
                            for t in data["topics"]}
                if st.form_submit_button("Save & re-rank"):
                    data["store"].save_json("confidence.json", new_conf)
                    chunks = data["store"].load_models("chunks.json", Chunk)
                    weighting.weigh_course(course, chunks, data["topics"], data["slide_topics"],
                                           questions=data["questions"], confidence=new_conf)
                    st.rerun()

        with st.expander("🔍 Evidence per topic"):
            t_sel = st.selectbox("Topic", data["topics"], format_func=lambda t: t.name)
            qs = [q for q in data["questions"] if q.topic_id == t_sel.id]
            st.write(f"**{len(qs)} past-exam questions**")
            for q in qs:
                st.markdown(f"- *{q.exam} Q{q.number}* ({q.marks:g} marks): {q.text[:300]}")
            slides_for = [cid for cid, tid in data["slide_topics"].items() if tid == t_sel.id]
            st.write(f"**{len(slides_for)} slides:** " + ", ".join(s.split("/")[-1] for s in slides_for[:40]))

# ----------------------------------------------------------------- 3. quiz
with tab_quiz:
    st.header("Practice → grade → re-rank")
    if not data["weights"]:
        st.info("Run step 1 first.")
    else:
        order = sorted(data["weights"], key=lambda w: w.priority, reverse=True)
        c1, c2, c3 = st.columns([3, 1, 1])
        topic = c1.selectbox("Topic (default: current top priority)", order,
                             format_func=lambda w: f"{w.name}  ·  priority {w.priority:.2f}")
        n = c2.number_input("Questions", 1, 8, 3)
        if c3.button("🎲 Generate quiz", type="primary"):
            tid = uuid.uuid4().hex
            st.session_state.quiz_cfg = {"configurable": {"thread_id": tid}}
            with st.spinner("Quiz agent writes questions from the slides; grader cross-checks the answer keys..."):
                try:
                    stt = st.session_state.graph.invoke(
                        {**study_input(course, cfg), "n_questions": int(n), "rounds_left": 1,
                         "topic_id": topic.topic_id}, st.session_state.quiz_cfg)
                    st.session_state.quiz = stt["__interrupt__"][0].value["questions"]
                    st.session_state.rejected = len(stt.get("rejected", []))
                    st.session_state.pop("graded", None)
                except LLMError as e:
                    st.error(str(e))

        if st.session_state.get("quiz") and not st.session_state.get("graded"):
            if st.session_state.get("rejected"):
                st.caption(f"🛡️ The grader rejected {st.session_state.rejected} generated question(s) "
                           "whose answer key it could not confirm.")
            with st.form("answers"):
                answers = {}
                for i, q in enumerate(st.session_state.quiz, 1):
                    st.markdown(f"**Q{i}** · *{q['qtype']}*  \n{q['question']}")
                    if q["options"]:
                        answers[q["id"]] = st.radio("Answer", q["options"], index=None, key=q["id"],
                                                    label_visibility="collapsed") or ""
                    else:
                        answers[q["id"]] = st.text_area("Answer", key=q["id"], label_visibility="collapsed")
                if st.form_submit_button("Submit answers", type="primary"):
                    with st.spinner("Grading, updating mastery, re-planning, syncing..."):
                        st.session_state.graded = st.session_state.graph.invoke(
                            resume_with(answers), st.session_state.quiz_cfg)
                    st.rerun()

        if st.session_state.get("graded"):
            res = st.session_state.graded
            bank = {q["id"]: q for q in data["store"].load_json("quiz_bank.json", [])}
            total = sum(a["score"] for a in res["attempts"]) / max(1, len(res["attempts"]))
            st.subheader(f"Score: {total:.0%}")
            for i, a in enumerate(res["attempts"], 1):
                q = bank.get(a["question_id"], {})
                icon = "✅" if a["score"] >= 0.8 else "🟡" if a["score"] > 0.3 else "❌"
                with st.expander(f"{icon} Q{i} - {a['score']:.0%}", expanded=a["score"] < 0.8):
                    st.markdown(f"**Your answer:** {a['answer'] or '_blank_'}")
                    st.markdown(f"**Feedback:** {a['feedback']}")
                    st.markdown(f"**Answer:** {q.get('answer', '')}")
                    st.markdown(f"**Worked solution:**\n\n{q.get('solution', '')}")
                    if q.get("citations"):
                        st.caption("Sources: " + ", ".join(c.split("/")[-1] for c in q["citations"]))
            st.info("Mastery updated → priorities re-ranked → plan rebuilt → Sheets/Calendar/e-mail synced: "
                    + ", ".join(f"{k}: {v}" for k, v in res.get("sync", {}).items()))

# ----------------------------------------------------------------- 4. plan
with tab_plan:
    st.header("Spaced revision plan")
    if not data["weights"]:
        st.info("Run step 1 first.")
    else:
        if st.button("🗓️ Build plan & sync", type="primary"):
            with st.spinner("Scheduling and syncing..."):
                out = st.session_state.graph.invoke({**study_input(course, cfg), "n_questions": 0},
                                                    {"configurable": {"thread_id": uuid.uuid4().hex}})
            for k, v in out["sync"].items():
                st.write(f"**{k}**: {v}")
            data = load(course)
        plan = data["plan"]
        if plan:
            st.caption(f"Exam {plan.exam_date} · {len(plan.sessions)} sessions · "
                       f"{'triage mode · ' if plan.triage else ''}generated {plan.generated_at}")
            if plan.dropped_topics:
                st.warning("Not enough time for: " + ", ".join(plan.dropped_topics))
            days = sorted({s.date for s in plan.sessions})
            cols = st.columns(min(len(days), 4) or 1)
            for i, d in enumerate(days):
                with cols[i % len(cols)]:
                    ss = [s for s in plan.sessions if s.date == d]
                    st.markdown(f"#### {pd.Timestamp(d):%a %d %b}  \n{sum(s.minutes for s in ss) / 60:.1f} h")
                    for s in ss:
                        st.markdown(f"`{s.start}` {ACTIVITY_ICON[s.activity]} **{s.topic}** · {s.minutes}m  \n"
                                    f"<small>{s.note}</small>", unsafe_allow_html=True)
            ics = data["store"].path("study_plan.ics")
            if ics.exists():
                st.download_button("⬇️ Download .ics", ics.read_bytes(), file_name=f"{slug(course)}_plan.ics")

# -------------------------------------------------------------- formula sheet
with tab_formula:
    st.header("One-page formula sheet for the top topics")
    if data["weights"] and st.button("🧮 Build formula sheet"):
        from exam_crunch.agents.formula_sheet import build_formula_sheet
        with st.spinner("Extracting equations from high-priority slides..."):
            f = build_formula_sheet(course, data["weights"], data["topics"],
                                    data["store"].load_models("chunks.json", Chunk), data["slide_topics"])
        for x in f:
            st.markdown(f"**{x.name}** - {x.when_to_use}")
            try:
                st.latex(x.latex)
            except Exception:
                st.code(x.latex)
    fs = data["store"].path("formula_sheet.html")
    if fs.exists():
        st.download_button("⬇️ Printable formula sheet (HTML)", fs.read_bytes(), file_name="formula_sheet.html")

# ---------------------------------------------------------------- evaluation
with tab_eval:
    rep = Path(__file__).parent / "eval" / "results" / "REPORT.md"
    st.markdown(rep.read_text(encoding="utf-8") if rep.exists()
                else "Run `python eval/run_eval.py <course> --quiz-topics 5 --e2e 3` to produce the report.")
