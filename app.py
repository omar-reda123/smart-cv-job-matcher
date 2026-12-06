#by gemini
import streamlit as st

from src.analyzer import JobAnalysis, JobAnalyzer
from src.matcher import JobMatch, JobMatcher

st.set_page_config(
    page_title="CvJobMatching | Hybrid Search + Gemini",
    page_icon="🎯",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading Hybrid Embedding Models (Jina V2 + BM25)...")
def load_engines() -> tuple[JobMatcher, JobAnalyzer]:
    """Load heavy embedding models and API clients once across reruns."""
    return JobMatcher(), JobAnalyzer()


def init_session_state() -> None:
    defaults = {
        "cv_text": "",
        "cv_filename": "",
        "matches": [],
        "analyses": {},
        "search_latency_ms": 0.0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_analysis(analysis: JobAnalysis) -> None:
    """Render structured LLM gap analysis inside a job card."""
    st.divider()
    if analysis.is_relevant:
        st.success(f"**Domain Match: Relevant** | **LLM Fit Score: {analysis.fit_score}/100**")
    else:
        st.warning(
            f"**Domain Match: Low / Unrelated Role** | **LLM Fit Score: {analysis.fit_score}/100**"
        )

    col_reasons, col_missing, col_tips = st.columns(3)

    with col_reasons:
        st.markdown("#### ✅ Match Reasons")
        if analysis.match_reasons:
            for reason in analysis.match_reasons:
                st.markdown(f"- {reason}")
        else:
            st.caption("No direct skill overlap found.")

    with col_missing:
        st.markdown("#### ⚠️ Missing Skills & Gaps")
        if analysis.missing_skills:
            for skill in analysis.missing_skills:
                st.markdown(f"- {skill}")
        else:
            st.caption("No major skill gaps detected.")

    with col_tips:
        st.markdown("#### 💡 CV Tailoring Tips")
        if analysis.cv_tailoring_tips:
            for tip in analysis.cv_tailoring_tips:
                st.markdown(f"- {tip}")
        else:
            st.caption("No tailoring tips needed.")


def render_job_card(job: JobMatch, analyzer: JobAnalyzer) -> None:
    """Render a single matched job with on-demand Gemini gap analysis."""
    job_key = f"{job.rank}_{job.title}_{job.company}"

    with st.container(border=True):
        header_col, meta_col = st.columns([4, 1])

        with header_col:
            st.subheader(f"#{job.rank} — {job.title}")
            st.caption(f"🏢 **{job.company}**  |  💼 **Experience:** {job.experience or 'N/A'}")

        with meta_col:
            st.metric(label="Hybrid RRF Score", value=f"{job.score:.4f}")
            if job.url and job.url.startswith(("http://", "https://")):
                st.link_button("Open Job Link ↗", job.url, use_container_width=True)

        if job.skills and job.skills != "N/A":
            st.markdown(f"**Required Skills:** {job.skills}")

        with st.expander("📄 View Full Job Description"):
            st.write(job.description or "No description provided.")

        analyses: dict[str, JobAnalysis] = st.session_state["analyses"]

        if job_key in analyses:
            render_analysis(analyses[job_key])
        else:
            if st.button(
                "✨ Analyze Fit & Skill Gaps (Gemini)",
                key=f"analyze_{job_key}",
                type="secondary",
            ):
                with st.spinner(f"Analyzing fit for '{job.title}'..."):
                    try:
                        result = analyzer.analyze(
                            cv_text=st.session_state["cv_text"],
                            job=job,
                        )
                        st.session_state["analyses"][job_key] = result
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gemini analysis failed: {exc}")


def main() -> None:
    init_session_state()
    matcher, analyzer = load_engines()

    st.title("🎯 CvJobMatching")
    st.caption(
        "Hybrid Vector Retrieval (**Jina V2 Dense + BM25 Sparse + RRF**) paired with **Gemini Structured Gap Analysis**"
    )

    with st.sidebar:
        st.header("1. Upload Your CV")
        uploaded_file = st.file_uploader(
            "Choose a text-based PDF file",
            type=["pdf"],
            help="Personal contact details (email, phone, links) are automatically stripped before processing.",
        )

        top_k = st.slider(
            "Number of candidate jobs (Top-K)",
            min_value=3,
            max_value=15,
            value=5,
            step=1,
        )

        search_clicked = st.button(
            "🔍 Find Matching Jobs",
            type="primary",
            use_container_width=True,
            disabled=uploaded_file is None,
        )

        st.divider()
        st.markdown("**Architecture Stack**")
        st.caption(
            "- **Dense:** `jina-embeddings-v2-base-en`\n"
            "- **Sparse:** `Qdrant/bm25` (IDF)\n"
            "- **Vector DB:** Qdrant Cloud (RRF Fusion)\n"
            "- **LLM Judge:** `gemini-3.5-flash-lite`"
        )

    if search_clicked and uploaded_file is not None:
        with st.spinner("Parsing CV & running Hybrid Search on Qdrant..."):
            try:
                file_bytes = uploaded_file.getvalue()
                cv_text = matcher.parser.parse(
                    file_bytes=file_bytes,
                    filename=uploaded_file.name,
                )
                matches = matcher.match_text(cv_text=cv_text, limit=top_k)

                st.session_state["cv_text"] = cv_text
                st.session_state["cv_filename"] = uploaded_file.name
                st.session_state["matches"] = matches
                st.session_state["analyses"] = {}
            except ValueError as err:
                st.error(f"CV Validation Error: {err}")
            except Exception as exc:
                st.error(f"Unexpected error during search: {exc}")

    matches: list[JobMatch] = st.session_state["matches"]

    if matches:
        st.success(
            f"Found **{len(matches)}** candidate roles for **{st.session_state['cv_filename']}**."
        )

        with st.expander("🛡️ Preview Sanitized CV Text (PII Stripped)"):
            st.text(st.session_state["cv_text"])

        for job in matches:
            render_job_card(job=job, analyzer=analyzer)
    else:
        st.info("👈 Upload your PDF CV from the sidebar and click **Find Matching Jobs** to start.")


if __name__ == "__main__":
    main()