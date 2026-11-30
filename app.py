"""JobScope Streamlit application: historical market and explainable job matching."""

from __future__ import annotations

import os
import hashlib
from collections import Counter
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from docx import Document
from pypdf import PdfReader

from src.feature_extraction import extract_skills
from src.resume_profile import extract_profile_evidence
from src.resume_studio import build_resume_docx, ordered_resume_sections, SECTION_TITLES, TEMPLATES
from src.resume_draft import (restore_widgets,
                              save_widgets, import_fields, merge_matching_profile, clear_draft,
                              current_draft, FIELDS, accept_revision, keep_original,
                              can_undo_revision, undo_revision, DISMISSED_REVISIONS, REVISION_HISTORY)
from src.resume_optimization import (
    compare_matching_scores, format_score, resume_changes, studio_candidate,
    studio_import, target_from_job, target_is_current, targeted_evidence,
    evidence_action, has_explicit_skill_list,
)
from src.resume_revisions import proposed_revisions
from src.matching import prepare_candidate
from src.market_filters import (REGION_SUBREGIONS, filter_labels, filter_location, group_counts, group_name, label_counts, labels, sorted_states, state_region, state_subregion)
from src.dashboard_charts import DEFAULT_CHARTS, available_charts, chart_data, draw_chart, valid_salary
from src.matching_index import load_matching_resources
from src.career_fit import analyze_career_fit
from src.recommendation import rank_job_categories, score_jobs

from src.industry_groups import LOOKUP

from src.app_data import (
    full_market_available,
    load_market_data,
    normalize_labels,
)

ROOT = Path(__file__).resolve().parent
THEMES = {
    "Forest Atelier": ("#32645b", "#f4f6f2", "#203e39"),
    "Midnight Ink": ("#334d70", "#f2f5f9", "#26364b"),
    "Bordeaux & Linen": ("#875365", "#faf5f3", "#563944"),
    "Graphite & Gold": ("#87683c", "#f7f6f1", "#383a3c"),
}


def to_labels(value) -> list[str]:
    """Use the shared category normalization for every website data path."""
    return normalize_labels(value)


@st.cache_data(show_spinner="Loading historical postings...")
def load_jobs() -> tuple[pd.DataFrame, str]:
    """Prefer locally prepared data, falling back to the committed sample."""
    # Demo mode avoids extracting skills from the entire historical dataset
    # during the first browser page load. Set JOBSCOPE_DATA_MODE=full to opt in.
    sample = ROOT / "data/sample/sample_jobs.csv"
    full = ROOT / "data/processed/clean_jobs.parquet"
    full_mode = os.getenv("JOBSCOPE_DATA_MODE", "sample").lower() == "full"
    sources = [full, sample] if full_mode else [sample, full]
    for path in sources:
        if not path.exists():
            continue
        jobs = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        if not {"job_id", "title", "description"}.issubset(jobs.columns):
            continue
        jobs = jobs.dropna(subset=["job_id"]).drop_duplicates("job_id").reset_index(drop=True)
        for field in ("job_function", "industry", "job_industry", "skill_labels"):
            if field in jobs.columns:
                jobs[field] = jobs[field].map(to_labels)
        if "skill_labels" not in jobs.columns:
            if len(jobs) > 5000:
                # Do not run expensive regex extraction for every full-data JD
                # as part of a Streamlit page load. Precompute this offline.
                jobs["skill_labels"] = [[] for _ in range(len(jobs))]
                st.warning("Skill labels are not precomputed in the full dataset. "
                           "Skill charts are unavailable until preprocessing; "
                           "Hybrid matching falls back to TF-IDF for those rows.")
            else:
                jobs["skill_labels"] = jobs["description"].fillna("").map(extract_skills)
        return jobs, ("Full local cleaned dataset" if path.suffix == ".parquet" else "Demonstration sample")
    raise FileNotFoundError("No suitable job data found in data/processed or data/sample.")


def theme_style(name: str) -> tuple[str, str]:
    """Apply the selected visual theme and return its accent and text colors."""
    accent, pale, dark = THEMES[name]
    st.markdown(
        f"""<style>
        .stApp {{background: {pale}; color: {dark};}}
        div[data-testid="stMetric"] {{background: white; border:1px solid #e8e8e8;
            padding: 16px; border-radius: 14px;}}
        div[data-testid="stVerticalBlockBorderWrapper"] {{border-radius: 15px;}}
        .stButton button[kind="primary"] {{background-color: {accent}; border-color: {accent};}}
        .hero {{padding: 15px 0 7px 0;}}
        .muted-note {{font-size: 0.85rem; opacity: 0.8;}}
        [data-testid="stHeader"] {{border-bottom: 1px solid rgba(110,110,110,.10);}}
        [data-testid="stAppViewContainer"] {{background: {pale};}}
        .stApp h1, .stApp h2, .stApp h3 {{letter-spacing: -0.025em;}}
        div[data-testid="stMetric"] {{box-shadow: 0 3px 16px rgba(0,0,0,.025);}}
        [data-testid="stTopNav"] {{font-weight: 550;}}
        </style>""",
        unsafe_allow_html=True,
    )
    return accent, dark


def label_options(jobs: pd.DataFrame, field: str) -> list[str]:
    """Return sorted unique labels for the requested job attribute."""
    if field not in jobs.columns:
        return []
    if field in {"job_function", "industry", "job_industry"}:
        return sorted({v for group in jobs[field] for v in to_labels(group)})
    return sorted(str(v) for v in jobs[field].dropna().unique() if str(v).strip())


def subset(jobs: pd.DataFrame, column: str, choice: str) -> pd.DataFrame:
    """Filter job postings by the selected attribute, preserving all rows for All."""
    if choice == "All" or column not in jobs.columns:
        return jobs
    if column in {"job_function", "industry", "job_industry"}:
        return jobs[jobs[column].map(lambda x: choice in to_labels(x))]
    return jobs[jobs[column].astype(str) == choice]


def counts(jobs: pd.DataFrame, column: str, top: int = 8) -> pd.Series:
    """Count the most frequent labels in a job attribute column."""
    if column not in jobs.columns:
        return pd.Series(dtype=int)
    c = Counter(label for group in jobs[column] for label in to_labels(group))
    return pd.Series(dict(c.most_common(top)), dtype=int)


def card_plot(series: pd.Series, title: str, accent: str) -> None:
    """Render a horizontal bar chart for the supplied category counts."""
    if series.empty:
        st.info(f"No available data for {title.lower()}.")
        return
    chart = px.bar(x=series.values, y=series.index, orientation="h", title=title)
    chart.update_traces(marker_color=accent)
    chart.update_layout(yaxis={"categoryorder": "total ascending"},
                        margin=dict(l=5, r=8, t=48, b=10), height=320)
    st.plotly_chart(chart, use_container_width=True)


def _frequency_options(series: pd.Series) -> list[str]:
    """Frequency-ranked choices with no forced narrow default."""
    return ["All"] + [str(x) for x in series.index.tolist()]


def _valid_salary(data: pd.DataFrame) -> pd.Series:
    """Return plausible disclosed annual USD values only."""
    values = pd.to_numeric(data.get("salary_annual", pd.Series(index=data.index, dtype=float)), errors="coerce")
    mask = values.between(10_000, 1_000_000)
    if "salary_currency" in data:
        mask &= data["salary_currency"].fillna("USD").astype(str).str.upper().eq("USD")
    if "work_type" in data:
        mask &= data["work_type"].eq("Full-time")
    return values[mask]


def _chart_bar(series: pd.Series, title: str, accent: str, *, horizontal: bool = True, height: int = 340) -> None:
    """Render a configurable horizontal or vertical categorical bar chart."""
    if series.empty:
        st.info(f"No available data for {title.lower()}.")
        return
    if horizontal:
        fig = px.bar(x=series.values, y=series.index.astype(str), orientation="h", title=title)
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_title="Historical postings", yaxis_title="")
    else:
        fig = px.bar(x=series.index.astype(str), y=series.values, title=title)
        fig.update_layout(xaxis_title="", yaxis_title="Historical postings")
    fig.update_traces(marker_color=accent, hovertemplate="%{y}: %{x}<extra></extra>" if horizontal else None)
    fig.update_layout(margin=dict(l=8, r=8, t=50, b=18), height=height)
    st.plotly_chart(fig, use_container_width=True)


def _ranked_specific_options(data: pd.DataFrame, column: str, group: str, kind: str) -> list[str]:
    """Show the most frequent original labels within a broad group."""
    choices = label_counts(data, column)
    if group != "All":
        choices = choices.loc[[group_name(x, kind) == group for x in choices.index]]
    return ["All"] + choices.index.astype(str).tolist()


def _safe_widget_selection(key: str, options: list[str], default="All") -> None:
    """Clear stale cascading selections before Streamlit constructs a widget."""
    if st.session_state.get(key, default) not in options:
        st.session_state[key] = default


def market_page(jobs: pd.DataFrame, source: str, accent: str) -> None:
    """Compact hierarchical filters and a user-customizable market dashboard."""
    st.title("Market Explorer")

    st.caption(
        "Explore historical LinkedIn job postings "
        "from March 24 to April 20, 2024. "
        "All charts use the selected research dataset."
    )

    role_groups = group_counts(jobs, "job_function", "role")
    has_full_taxonomy = "industry_group" in jobs.columns

    if has_full_taxonomy:
        industry_groups = label_counts(
            jobs, "industry_group"
        )
    else:
        industry_groups = group_counts(
            jobs, "industry", "industry"
        )

    available_states = sorted_states(jobs)
    regions = [
        r for r in REGION_SUBREGIONS
        if any(state_region(x) == r for x in available_states)
    ]

    with st.container(border=True):
        role_col, region_col, industry_col, keyword_col = st.columns([1, 0.85, 1, 1.1])
        role_group = role_col.selectbox("Career Field", _frequency_options(role_groups), key="market_role_group")
        region = region_col.selectbox("Location", ["All"] + regions, key="market_region",
                                     help="Choose East, Central or West. Specific states are optional under More Filters.")
        industry_group = industry_col.selectbox("Industry Sector", _frequency_options(industry_groups), key="market_industry_group")
        keyword = keyword_col.text_input("Title Keyword", placeholder="e.g., Analyst", key="market_keyword")

        with st.expander("More Filters · Role / State / Salary / Requirements"):
            with st.container():
                detail1, detail2 = st.columns(2)
                with detail1:
                    role_opts = _ranked_specific_options(jobs, "job_function", role_group, "role")
                    _safe_widget_selection("market_role_specific", role_opts)
                    role_specific = st.selectbox("Specific Job Function", role_opts, key="market_role_specific")
                with detail2:

                    if has_full_taxonomy:
                        raw_counts = label_counts(jobs, "industry")
                        industry_opts = ["All"] + [
                             name for name in raw_counts.index
                             if industry_group == "All"
                             or LOOKUP.get(name, name) == industry_group
                             ]
                    else:
                        industry_opts = _ranked_specific_options(
                            jobs, "industry", industry_group, "industry"
                            )

                    _safe_widget_selection("market_industry_specific", industry_opts)
                    industry_specific = st.selectbox("Specific Industry", industry_opts, key="market_industry_specific")

            state_options = [s for s in available_states if region == "All" or state_region(s) == region]
            previous_states = st.session_state.get("market_states", [])
            if any(x not in state_options for x in previous_states):
                st.session_state["market_states"] = [x for x in previous_states if x in state_options]
            selected_states = st.multiselect("Specific States (optional)", state_options, key="market_states",
                help="Choose one or more states; leaving this empty includes all states in the selected region.")
            req1, req2, req3 = st.columns(3)
            salary_only = req1.checkbox("Comparable annual USD salary only", key="market_salary_only")
            experience = req2.selectbox("Experience Level", ["All"] + label_options(jobs, "experience_level"),
                                        key="market_experience")
            work_type = req3.selectbox("Work Type", ["All"] + label_options(jobs, "work_type"),
                                      key="market_work_type")
            if "degree" in jobs.columns:
                degree = st.selectbox("Detected Degree Mention", ["All"] + label_options(jobs, "degree"), key="market_degree")
            else:
                degree = "All"

            if has_full_taxonomy:
                st.caption(
                    "Industry groups follow the project's research taxonomy. "
                    "Career-field groupings remain heuristic."
                )
            else:
                st.caption(
                    "Demonstration mode uses heuristic groupings."
                )

    # The corresponding widget values persist even when the Advanced panel is closed.
    filtered = filter_labels(jobs, "job_function", group=role_group,
                             specific=role_specific, kind="role")
    filtered = filter_location(filtered, region=region)
    if selected_states:
        filtered = filtered.loc[filtered["state"].fillna("").astype(str).str.upper().isin(selected_states)]
    if has_full_taxonomy:
        if industry_group != "All":
            filtered = filtered.loc[
                filtered["industry_group"].map(
                    lambda values: industry_group in values
                )
            ]

        if industry_specific != "All":
            filtered = filtered.loc[
                filtered["industry"].map(
                    lambda values: industry_specific in values
                )
            ]

    else:
        filtered = filter_labels(
            filtered,
            "industry",
            group=industry_group,
            specific=industry_specific,
            kind="industry",
        )

    filtered = subset(subset(filtered, "experience_level", experience), "work_type", work_type)
    filtered = subset(filtered, "degree", degree)
    if keyword.strip():
        filtered = filtered[filtered["title"].fillna("").str.contains(keyword.strip(), case=False, regex=False)]
    if salary_only:
        filtered = filtered.loc[valid_salary(filtered).index]

    summary, reset = st.columns([6, 1])
    summary.caption(f"**{len(filtered):,} of {len(jobs):,} historical postings** · {source}"
                    + (f" · Region: {region}" if region != "All" else ""))
    if reset.button("Reset All", key="market_reset", use_container_width=True):
        for key in list(st.session_state):
            if key.startswith("market_"):
                del st.session_state[key]
        st.rerun()
    if source == "Full historical dataset":
        st.info(
            f"This dashboard covers {len(jobs):,} historical "
            "postings from our study dataset. "
            "It is not a representative census of the labor "
            "market or a live vacancy database."
        )
    else:
        st.info(
            f"Historical data only. Data source: {source}. "
            "These are not verified current vacancies."
        )
    if filtered.empty:
        st.warning("No postings match these filters. Try Reset All or broaden your selection.")
        return

    salaries = valid_salary(filtered)
    counts_by_function = label_counts(filtered, "job_function")
    counts_by_skill = label_counts(filtered, "skill_labels")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Historical Postings", f"{len(filtered):,}")
    k2.metric("Median Annual Salary (USD)", f"${salaries.median():,.0f}" if not salaries.empty else "Unknown")
    k3.metric("Comparable Salary Share", f"{len(salaries)/len(filtered):.1%}")
    k4.metric("Top Detected Skill", str(counts_by_skill.index[0]) if not counts_by_skill.empty else "Unknown")

    st.subheader("Explore Your Dashboard")
    chart_options = available_charts(jobs)
    if "market_charts" not in st.session_state:
        st.session_state["market_charts"] = [x for x in DEFAULT_CHARTS if x in chart_options]
    else:
        st.session_state["market_charts"] = [x for x in st.session_state["market_charts"] if x in chart_options]

    toolbar, compact = st.columns([4, 1])
    with toolbar:
        with st.popover("Customize Charts", icon="📊", use_container_width=False):
            st.multiselect("Visible Charts", options=list(chart_options),
                           format_func=lambda x: chart_options[x], key="market_charts",
                           help="Charts display in your chosen order. To change it, remove and re-add a chart.")
            st.selectbox("Charts per Row", options=[1, 2, 3], index=1, key="market_chart_columns")
            st.slider("Top Categories per Chart", 5, 20, value=10, key="market_top_n")
            st.selectbox("Category Chart Style", ["Auto", "Bar", "Donut"], key="market_chart_style",
                         help="Applies to categorical charts; salaries and timelines keep their suitable plot types.")
            if st.button("Restore Default Charts", use_container_width=True):
                st.session_state["market_charts"] = [x for x in DEFAULT_CHARTS if x in chart_options]
                st.session_state["market_chart_columns"] = 2
                st.session_state["market_top_n"] = 10
                st.session_state["market_chart_style"] = "Auto"
                st.rerun()
    with compact:
        st.caption(f"{len(st.session_state['market_charts'])} visible charts")

    chosen = st.session_state["market_charts"]
    if not chosen:
        st.info("Select at least one chart from Customize Charts.")
    else:
        ncols = st.session_state.get("market_chart_columns", 2)
        top_n = st.session_state.get("market_top_n", 10)
        for idx in range(0, len(chosen), ncols):
            cols = st.columns(ncols)
            for col, chart_id in zip(cols, chosen[idx:idx+ncols]):
                with col:
                    with st.container(border=True):
                        draw_chart(st, filtered, chart_id, accent, top_n, st.session_state.get("market_chart_style", "Auto"))
    st.caption("Charts recalculate for the current filters. Multiple labels can overlap. Salary data includes comparable disclosed full-time annual USD records only; charts are descriptive, not forecasts.")

def parse_resume(filename: str, file_bytes: bytes) -> str:
    """Read text-based PDF and DOCX resumes, without storing the original file."""
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if filename.lower().endswith(".docx"):
        doc = Document(BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs)
    raise ValueError("Unsupported resume format. Use PDF or DOCX.")


def import_studio_resume(state, text):
    """Set the imported draft and its private original snapshot together."""
    fields, original = studio_import(text)
    import_fields(state, fields)
    state["jobscope_resume_original"] = original
    state.pop("jobscope_resume_comparison", None)
    state["studio_matching_text"] = text
    state["studio_draft_ready"] = any(
        any(char.isalnum() for char in fields[field]) for field in FIELDS
    )


def select_resume_target(state, target, resume, confirmed_fields):
    """Keep existing edits or seed an empty Studio from the matching page."""
    draft = current_draft(state)
    if not state.get("jobscope_resume_original") and not any(draft[field].strip() for field in FIELDS):
        if resume:
            import_studio_resume(state, resume)
        else:
            import_fields(state, confirmed_fields)
    state["jobscope_resume_target"] = target
    state.pop("jobscope_resume_comparison", None)
    state["jobscope_open_target_studio"] = True


def matching_page(jobs: pd.DataFrame, source: str, accent: str, matcher) -> None:
    """Render resume parsing, candidate editing, and explainable job recommendations."""
    if st.session_state.pop("jobscope_open_target_studio", False):
        studio = st.session_state.get("jobscope_studio_page")
        if studio is not None:
            st.switch_page(studio)
        st.info("Target selected. Open Resume Studio to tailor your draft.")
    st.title("Resume Matching")
    st.caption("Discover relevant historical job postings and inspect the evidence behind each recommendation.")
    st.caption(f"Job pool: {source} · {len(jobs):,} postings")
    saved_profile = st.session_state.get("jobscope_matching_profile", {})
    for field in ("skills", "education", "experience"):
        st.session_state.setdefault(f"resume_matching_{field}", saved_profile.get(field, ""))
    if st.button("Refine My Resume"):
        profile = {
            "skills": st.session_state.get("resume_matching_skills", ""),
            "education": st.session_state.get("resume_matching_education", ""),
            "experience": st.session_state.get("resume_matching_experience", ""),
        }
        if not st.session_state.get("jobscope_resume_original"):
            merge_matching_profile(st.session_state, profile)
        target_page = st.session_state.get("jobscope_studio_page")
        if target_page is not None:
            st.switch_page(target_page)
        else:
            st.info("Open Resume Studio to refine your session draft.")
    col_upload, col_profile = st.columns([1, 1.5])
    with col_upload:
        with st.container(border=True):
            st.subheader("Your Resume")
            uploaded = st.file_uploader("Upload a PDF or DOCX (max 10 MB)", type=["pdf", "docx"],
                                        key="resume_matching_upload")
            pasted = st.text_area("Or paste resume text", height=135, key="resume_matching_paste")
            resume = pasted.strip()
            if uploaded and uploaded.size > 10 * 1024 * 1024:
                st.error("File is larger than 10 MB. Paste text or upload a smaller resume.")
                uploaded = None
            if uploaded and not resume:
                try:
                    resume = parse_resume(uploaded.name, uploaded.getvalue()).strip()
                except Exception:
                    st.warning("Text extraction failed. Please paste your resume text instead.")
            if uploaded and not resume:
                st.info("No extractable text found. Scanned documents require pasted text.")
    with col_profile:
        with st.container(border=True):
            st.subheader("Candidate Profile")
            transferred = st.session_state.pop("jobscope_matching_transfer", None)
            if transferred:
                st.session_state["jobscope_matching_profile"] = transferred.copy()
                for field in ("skills", "education", "experience"):
                    st.session_state[f"resume_matching_{field}"] = transferred[field]
                st.session_state["studio_matching_text"] = "\n".join(
                    f"{field.title()}\n{transferred[field]}" for field in
                    ("education", "experience", "skills") if transferred[field])
                st.session_state["resume_matching_fingerprint"] = hashlib.sha256(
                    st.session_state["studio_matching_text"].encode("utf-8")
                ).hexdigest()
            if not resume and st.session_state.get("studio_matching_text"):
                resume = st.session_state["studio_matching_text"]
            if resume and not transferred:
                fingerprint = hashlib.sha256(resume.encode("utf-8")).hexdigest()
                if st.session_state.get("resume_matching_fingerprint") != fingerprint:
                    evidence = extract_profile_evidence(resume)
                    st.session_state["resume_matching_fingerprint"] = fingerprint
                    st.session_state["resume_matching_skills"] = ", ".join(extract_skills(resume))
                    st.session_state["resume_matching_education"] = (
                        "\n".join(evidence["education_lines"]))
                    st.session_state["resume_matching_experience"] = (
                        "\n".join(evidence["experience_lines"]))
                evidence_preview = extract_profile_evidence(resume)
                st.caption("Parsed profile overview (unverified; editable below)")
                st.markdown("**Education:** " + str(evidence_preview["education_summary"]))
                st.markdown("**Experience:** " + str(evidence_preview["experience_summary"]))
                st.caption("Dates, school names, roles and eligibility are not independently validated.")
            if st.session_state.get("studio_matching_text"):
                st.caption("Using the edited Resume Studio profile for this session.")
            skills_input = st.text_area(
                "Confirmed Skills (editable)", key="resume_matching_skills", height=82,
                help="Review detected skills and correct them before matching.")
            education = st.text_area(
                "Education — extracted / editable", key="resume_matching_education", height=85,
                help="Verify degree, institution and dates yourself; this is a conservative text extraction.")
            experience = st.text_area(
                "Experience — extracted / editable", key="resume_matching_experience", height=105,
                help="Confirm roles and dates yourself; no employer or seniority verification is performed.")
    st.session_state["jobscope_matching_profile"] = {
        "skills": skills_input, "education": education, "experience": experience,
    }
    settings_a, settings_b, settings_c = st.columns(3)
    method = settings_a.selectbox("Ranking Method", ["Hybrid", "TF-IDF", "Skill-only"])
    top_k = settings_b.selectbox("Top Jobs", [5, 10, 20])
    target = settings_c.selectbox("Preferred Job Function", ["All"] + label_options(jobs, "job_function"))
    st.caption("Scores are model relevance signals, not hiring probabilities or verified qualification assessments.")
    if not st.button("Find Matching Jobs", key="find_matching_jobs", type="primary", use_container_width=True):
        st.info("Upload or paste a resume, confirm your skills, and select Find Matching Jobs.")
        return
    candidate = prepare_candidate(skills_input, education, experience)
    if not any(candidate[field] for field in ("skills", "education", "experience")):
        st.warning("Add at least one confirmed skill or some education/experience text.")
        return
    scored = score_jobs(candidate, jobs, matcher=matcher, skills_column="skill_labels", text_weight=0.5)
    ranking_method = {"Hybrid": "hybrid_score", "TF-IDF": "text_score", "Skill-only": "skill_score"}[method]
    displayed = subset(scored, "job_function", target)
    displayed = displayed.dropna(subset=[ranking_method]).sort_values(
        [ranking_method, "job_id"], ascending=[False, True]).head(top_k)
    links = scored[["job_id", "job_function"]].explode("job_function").rename(columns={"job_function": "category"})
    links = links.dropna(subset=["category"])
    paths = (rank_job_categories(scored[["job_id", "text_score"]], links,
                                 score_column="text_score", m=5)
             if not links.empty else pd.DataFrame(columns=["category", "category_score"]))
    analysis = analyze_career_fit(candidate, scored, paths, preferred=target, source=source)
    st.subheader("Your Career Fit Analysis")
    st.caption(f"Based on {source.lower()} postings; scores show model similarity, not hiring probability or current vacancies.")
    st.markdown("**Candidate overview**")
    st.write("**Education:**", analysis["education"].splitlines()[0] if analysis["education"] else "Not documented")
    st.write("**Experience:**", analysis["experience"].splitlines()[0] if analysis["experience"] else "Not documented")
    st.write("**Confirmed matching skills:**", ", ".join(analysis["skills"][:8]) or "None confirmed")
    with st.expander("Full confirmed profile"):
        st.write("**Education and major:**", analysis["education"] or "Not documented in the confirmed profile")
        st.write("**Documented experience:**", analysis["experience"] or "Not documented in the confirmed profile")
        st.write("**Confirmed skills:**", ", ".join(analysis["skills"]) or "None confirmed")
        st.write("**Historical categories with confirmed skill overlap:**", ", ".join(analysis["domains"]) or "No category skill overlap verified")
    with st.expander("Recommended career paths", expanded=True):
        if not analysis["categories"]:
            st.info("No career category has positive text similarity for this profile.")
        for item in analysis["categories"]:
            st.markdown(f"**{item['category']} · Existing category text similarity: {item['score']:.3f}**")
            st.write("Representative historical titles:", ", ".join(item["titles"]) or "Unavailable")
            st.write("Supporting matched skills:", ", ".join(item["matched"]) or "None verified")
            st.write("Potential skills to verify:", ", ".join(item["gaps"]) or "None observed")
            st.caption(item["explanation"])
    with st.expander("Strengths and potential gaps"):
        st.write("**Strongly aligned skills:**", ", ".join(analysis["aligned"]) or "None verified")
        st.write("**Transferable across paths:**", ", ".join(analysis["transferable"]) or "None verified")
        st.write("**Frequently requested, unverified skills:**", ", ".join(analysis["unverified"][:8]) or "None observed")
        st.caption("Unverified means absent from confirmed evidence, not absent from your abilities. Education and experience gaps cannot be established from missing resume details alone.")
    with st.expander("Skill demand comparison"):
        if analysis["demand"]:
            chart = pd.DataFrame([{"Skill": skill, "Top historical postings": count,
                                   "Evidence": "Confirmed" if skill in {x.casefold() for x in analysis["skills"]} else "Unverified"}
                                  for skill, count in analysis["demand"].most_common(10)])
            st.bar_chart(chart, x="Skill", y="Top historical postings", color="Evidence")
        else:
            st.info("No detected skill labels are available in the recommended historical postings.")
    with st.expander("Prioritized development suggestions"):
        for priority, suggestion in enumerate(analysis["suggestions"], 1):
            st.write(f"{priority}. {suggestion}")
    st.subheader("Recommended Historical Jobs")
    st.caption(f"Method: {method} · Job pool: {source} · Baseline text weight: 0.5 for Hybrid")
    if displayed.empty:
        st.warning("No ranked postings are available for this selection.")
        return
    for rank, (_, job) in enumerate(displayed.iterrows(), start=1):
        title = str(job.get("title", "Unknown Title"))
        score = float(job[ranking_method])
        with st.expander(f"#{rank}  {title}  ·  Relevance {score:.3f} / 1", expanded=(rank == 1)):
            company = job.get("company_name", "Company unavailable")
            location = job.get("location", "Location unavailable")
            st.caption(f"{company} · {location} · Historical posting")
            t1, t2, t3 = st.columns(3)
            t1.metric("TF-IDF Similarity", f"{job['text_score']:.3f}")
            t2.metric("Skill Coverage", f"{job['skill_score']:.1%}" if pd.notna(job["skill_score"]) else "Unknown")
            t3.metric("Hybrid Relevance", f"{job['hybrid_score']:.3f}")
            matched = to_labels(job["matched_skills"])
            unknown = to_labels(job["unverified_skills"])
            st.write("**Matched detected skills:**", ", ".join(matched) or "None confirmed")
            st.write("**Unverified detected skills:**", ", ".join(unknown) or "None detected")
            reason = "Text overlap with the candidate profile"
            if matched:
                reason += "; confirmed overlap includes " + ", ".join(matched[:5])
            if pd.isna(job["skill_score"]):
                reason += ". Skill evidence is unavailable, so Hybrid falls back to TF-IDF"
            st.write("**Why recommended:** " + reason + ".")
            st.caption("Unverified means not confirmed by this extractor; it does not prove a skill is absent.")
            posting = target_from_job(job, source, matcher)
            st.button("Tailor Resume for This Job", key=f"tailor_job_{posting.job_id}",
                      on_click=select_resume_target,
                      args=(st.session_state, posting, resume, st.session_state["jobscope_matching_profile"]))
            with st.expander("Original job description"):
                st.write(job.get("description", "Description unavailable"))
    st.subheader("Skills to Explore")
    missing = Counter(v for values in displayed["unverified_skills"] for v in to_labels(values))
    if missing:
        st.dataframe(pd.DataFrame(missing.most_common(10), columns=["Unverified Skill", "Jobs in Top Results"]),
                     hide_index=True, use_container_width=True)
    else:
        st.info("No unverified detected skills in the displayed recommendations.")
    st.subheader("Alternative Career Paths")
    if not paths.empty:
        st.dataframe(paths.head(8), hide_index=True, use_container_width=True)
    else:
        st.info("Category labels are not available for these jobs.")


def clear_resume_target(state):
    """Drop the selected posting and any scores computed against it."""
    state.pop("jobscope_resume_target", None)
    state.pop("jobscope_resume_comparison", None)


def show_targeted_suggestions(fields, target, explicit_skills):
    """Show source evidence and explain how it relates to the target labels."""
    if not target.has_description:
        st.caption("The full job description is unavailable. Suggestions use only the posting title and detected skill labels.")
    evidence = targeted_evidence(fields, target, explicit_skills=explicit_skills)
    st.markdown("**Explicitly listed skills**")
    if explicit_skills:
        st.text(fields["skills"])
    elif fields["skills"].strip():
        st.caption("The Skills field was populated by import detection. Review those entries before listing them as your own.")
    else:
        st.caption("No skills are listed in the draft.")
    st.write("**Listed skills matching this target**", ", ".join(evidence["listed_matches"]) or "None")
    st.write("**Target skills demonstrated in education, work, or projects**",
             ", ".join(evidence["demonstrated"]) or "No supporting passages identified")
    st.write("**Unverified target skills**", ", ".join(evidence["unverified"]) or "None identified")
    if not target.skill_labels:
        st.caption("This posting has no detected skill labels.")
    for bullet in evidence["bullets"]:
        st.write(evidence_action(bullet))
        st.code(bullet.text, language=None, wrap_lines=True)
    listed_only = sorted(set(evidence["listed_matches"]) - set(evidence["demonstrated"]))
    if listed_only:
        st.write(f"Your draft lists {', '.join(listed_only)}. If you used one of these skills in an existing "
                 "role, course, or project, connect it to that specific example.")
    if evidence["unverified"]:
        st.caption("Check unverified labels against your actual experience before adding any skills.")


def show_optional_revisions(fields, target, explicit_skills):
    """Let the user inspect, accept, dismiss, or undo individual text changes."""
    state = st.session_state
    target_skills = target.skill_labels if target else ()
    dismissed = state.get(DISMISSED_REVISIONS, ())
    revisions = [revision for revision in proposed_revisions(
        fields, target_skills=target_skills, explicit_skills=explicit_skills
    ) if revision.key not in dismissed]
    if state.get(REVISION_HISTORY):
        can_undo = can_undo_revision(state)
        st.button("Undo Last Accepted Revision", on_click=undo_revision, args=(state,), disabled=not can_undo,
                  help="Undo is available while the field still matches the accepted revision.")
    if not revisions:
        st.caption("No pending revisions for the current draft.")
    for revision in revisions:
        with st.expander(f"{revision.title} · {SECTION_TITLES[revision.field]}"):
            before, after = st.columns(2)
            before.markdown("**Original text**")
            before.code(revision.before, language=None, wrap_lines=True)
            after.markdown("**Proposed text**")
            after.code(revision.after, language=None, wrap_lines=True)
            before.button("Accept", key=f"accept_{revision.key}",
                          on_click=accept_revision, args=(state, revision))
            after.button("Keep Original", key=f"keep_{revision.key}",
                         on_click=keep_original, args=(state, revision))


def resume_optimization_panel(fields, export):
    """Render session-only resume differences and target-specific guidance."""
    state = st.session_state
    original = state.get("jobscope_resume_original")
    target = state.get("jobscope_resume_target")
    explicit_skills = has_explicit_skill_list(fields, original)
    st.subheader("Resume Optimization")
    if target:
        st.text(target.title)
        st.caption(f"Selected target job · {target.dataset_mode} · Historical posting ID {target.job_id}")
        st.button("Clear Target Job", on_click=clear_resume_target, args=(state,))
        st.caption("To change the target, choose another historical job in Job Matching. Selection keeps your current Studio draft.")
    else:
        st.caption("Select Tailor Resume for This Job on a Job Matching result to choose a target.")

    suggestions, differences, scores, revisions = st.tabs([
        "Tailored Suggestions", "Original vs. Edited Resume", "Matching Score Comparison", "Optional Revisions",
    ])
    with suggestions:
        if target:
            show_targeted_suggestions(fields, target, explicit_skills)
        else:
            st.info("Choose a target to see suggestions based on its historical evidence.")
    with differences:
        if original:
            changes = resume_changes(original, fields)
            if changes:
                changed_sections = dict.fromkeys(row["Section"] for row in changes)
                st.caption("Changed sections · " + ", ".join(changed_sections))
                for section in changed_sections:
                    with st.expander(section):
                        for row in changes:
                            if row["Section"] != section:
                                continue
                            st.write(row["Change"])
                            lines = [f"- {line}" for line in row["Original"].splitlines()]
                            lines.extend(f"+ {line}" for line in row["Edited"].splitlines())
                            st.code("\n".join(lines), language="diff", wrap_lines=True)
            else:
                st.info("The edited fields match the original import.")
            with st.expander("Original extracted text"):
                st.text(original.text)
        else:
            st.info("Import a resume to capture its original version.")
    with scores:
        st.caption("Scores use Education, Experience, and detected skills in the Skills field. "
                   "The baseline uses the original Studio fields. Job Matching may use a shorter extracted profile. "
                   "Score changes measure model relevance. Hiring probability, verified qualifications, and resume quality are outside this comparison.")
        if target and original:
            show_resume_score_comparison(state, target, original, fields)
        else:
            st.info("Import a resume and select a target job to compare scores.")
    with revisions:
        show_optional_revisions(fields, target, explicit_skills)
    if target:
        st.download_button("Download Tailored Resume", data=export, file_name="jobscope_tailored_resume.docx",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")


def show_resume_score_comparison(state, target, original, fields):
    """Calculate explicitly and hide prior scores when evidence or data change."""
    before = studio_candidate(dict(original.fields))
    after = studio_candidate(fields)
    key = (target, before, after)
    saved = state.get("jobscope_resume_comparison")
    if saved and saved[0] != key:
        state.pop("jobscope_resume_comparison", None)
        saved = None
    compare = st.button("Compare Matching Scores", key="compare_resume_scores")
    if not compare and not saved:
        return
    try:
        matcher, source, _ = load_matching_resources(
            mode=os.getenv("JOBSCOPE_MATCHING_MODE", "auto").lower())
        if not target_is_current(target, matcher, source):
            raise ValueError("Target index has changed.")
        if compare:
            saved = (key, compare_matching_scores(target, matcher, source, before, after))
            state["jobscope_resume_comparison"] = saved
    except (OSError, ValueError):
        state.pop("jobscope_resume_comparison", None)
        st.warning("This target is unavailable in the current matching index. Select it again in Job Matching.")
        return
    result = saved[1]
    rows = []
    for label, metric in (("TF-IDF Similarity", "text_score"), ("Detected Skill Coverage", "skill_score"),
                          ("Hybrid Relevance", "hybrid_score")):
        old, new = result["before"][metric], result["after"][metric]
        delta = new - old if old is not None and new is not None else None
        rows.append({"Metric": label, "Original": format_score(old),
                     "Edited": format_score(new), "Change": format_score(delta, signed=True)})
    st.table(rows)
    if result["after"]["skill_score"] is None:
        st.caption("Hybrid uses TF-IDF similarity alone because detected skill coverage is unavailable.")
    st.write("**Newly confirmed matched skills**", ", ".join(result["added"]) or "None")
    st.write("**Previously matched skills removed**", ", ".join(result["removed"]) or "None")
    st.write("**Remaining unverified skills**", ", ".join(result["after"]["unverified"]) or "None detected")


def resume_studio_page() -> None:
    """Private in-session resume editor and editable DOCX generator."""
    st.title("Resume Studio")
    restore_widgets(st.session_state)
    st.caption("Build a clean, single-column resume from confirmed information. No account or server-side resume storage is configured.")
    left, right = st.columns([1.1, 1.3])
    with left:
        st.subheader("Import & Organize")
        if st.button("Start New Resume"):
            clear_draft(st.session_state)
            st.rerun()
        source = st.file_uploader("Import PDF / DOCX", type=["pdf", "docx"], key="studio_upload")
        pasted = st.text_area("Or paste existing resume text", height=100, key="studio_paste")
        if st.button("Extract from Resume", key="extract_resume", use_container_width=True):
            raw = pasted.strip()
            if not raw and source:
                if source.size > 10 * 1024 * 1024:
                    st.error("File is larger than 10 MB.")
                    return
                try:
                    raw = parse_resume(source.name, source.getvalue()).strip()
                except Exception as exc:
                    st.error("Could not extract text. Try a text-based PDF/DOCX or paste text.")
                    return
            if not raw:
                st.warning("Please upload a text-based resume or paste text.")
            else:
                import_studio_resume(st.session_state, raw)
                if st.session_state["studio_draft_ready"]:
                    st.success("Draft populated in Edit Your Resume. Review the preview and download the DOCX below.")
                else:
                    st.warning("No recognizable resume details were found. Paste more complete text or edit the fields manually.")
        template = st.selectbox("Resume Layout", list(TEMPLATES), key="studio_template", on_change=save_widgets, args=(st.session_state,))
        st.caption("Technical Classic: compact tech resume · Editorial Modern: refined hierarchy · Research Minimal: academic-friendly layout")
        st.info("Imported formatting, dates and roles may be incomplete. The editor never invents experience or achievements.")
    with right:
        st.subheader("Edit Your Resume")
        c1,c2 = st.columns(2)
        name = c1.text_input("Full Name", key="studio_name", on_change=save_widgets, args=(st.session_state,))
        email = c2.text_input("Email", key="studio_email", on_change=save_widgets, args=(st.session_state,))
        location = c1.text_input("Location", key="studio_location", on_change=save_widgets, args=(st.session_state,))
        phone = c1.text_input("Phone Number", key="studio_phone", on_change=save_widgets, args=(st.session_state,))
        links = c2.text_input("LinkedIn / Portfolio", key="studio_links", on_change=save_widgets, args=(st.session_state,))
        summary = st.text_area("Professional Summary", height=75, key="studio_summary", on_change=save_widgets, args=(st.session_state,))
        education = st.text_area("Education", height=100, key="studio_education", on_change=save_widgets, args=(st.session_state,))
        experience = st.text_area("Experience (one entry per line, bullets with '- ')", height=155, key="studio_experience", on_change=save_widgets, args=(st.session_state,))
        projects = st.text_area("Projects", height=110, key="studio_projects", on_change=save_widgets, args=(st.session_state,))
        skills = st.text_area("Skills", height=75, key="studio_skills", on_change=save_widgets, args=(st.session_state,))
        additional = st.text_area("Additional Information", height=110, key="studio_additional", on_change=save_widgets, args=(st.session_state,))
        fields = {"name":name, "email":email, "phone":phone, "location":location, "links":links,
                  "summary":summary, "education":education, "experience":experience,
                  "projects":projects, "skills":skills, "additional":additional,
                  "section_order": st.session_state["jobscope_resume_draft"]["section_order"],
                  "section_blocks": st.session_state["jobscope_resume_draft"]["section_blocks"],
                  "original_fields": st.session_state["jobscope_resume_draft"]["original_fields"]}
        save_widgets(st.session_state)
        if any(fields[field] for field in FIELDS):
            st.caption("Draft saved for this session")
        export = build_resume_docx(fields, template)
        if st.button("Match Jobs with Updated Resume", use_container_width=True):
            composed = "\n".join(
                f"{label}\n{value.strip()}" for label, value in [
                    ("Education", education), ("Experience", experience),
                    ("Projects", projects), ("Skills", skills)] if value.strip()
            )
            if not composed.strip():
                st.warning("Add some education, experience, project or skill details first.")
            else:
                save_widgets(st.session_state)
                st.session_state["studio_matching_text"] = composed
                candidate = studio_candidate(fields)
                st.session_state["jobscope_matching_transfer"] = {
                    "skills": ", ".join(candidate["skills"]),
                    "education": education, "experience": experience,
                }
                st.session_state.pop("resume_matching_fingerprint", None)
                target_page = st.session_state.get("jobscope_matching_page")
                if target_page is not None:
                    st.switch_page(target_page)
                else:
                    st.success("Edited profile saved for Job Matching.")
        st.download_button("Download Editable DOCX", data=export,
                           file_name="jobscope_resume.docx",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           type="primary", use_container_width=True)
        with st.expander("Preview Resume Text", expanded=st.session_state.get("studio_draft_ready", False)):
            st.markdown(f"**{name or 'Your Name'}**")
            st.caption(" · ".join(v for v in (email, phone, location, links) if v))
            for title, value in ordered_resume_sections(fields):
                if value.strip():
                    st.markdown(f"**{title}**")
                    st.text(value)
    resume_optimization_panel(fields, export)
    st.caption("Resume Studio creates editable documents; it does not verify claims or guarantee automated screening results.")



def main() -> None:
    """Configure the Streamlit application, visual theme, and page navigation."""
    st.set_page_config(
        page_title="JobScope · Career Intelligence",
        page_icon="📊",
        layout="wide",
    )

    heading, theme = st.columns([5, 1])

    heading.markdown(
        "### ◈ JobScope  "
        "<span style='font-size:0.82rem;opacity:.6;"
        "font-weight:400'>CAREER INTELLIGENCE</span>",
        unsafe_allow_html=True,
    )

    selected_theme = theme.selectbox(
        "Design Palette",
        list(THEMES),
        label_visibility="collapsed",
    )

    accent, _ = theme_style(selected_theme)

    def market_view():
        """Load the available market dataset and render the market dashboard."""
        try:
            if full_market_available():
                jobs = load_market_data()
                source = "Full historical dataset"
            else:
                jobs, source = load_jobs()
                st.warning(
                    "Full dataset unavailable. "
                    f"Displaying: {source}."
                )

            market_page(jobs, source, accent)

        except Exception as exc:
            st.error(
                f"Market data could not be loaded: {exc}"
            )

    def matching_view():
        """Load the matching dataset and render the recommendation interface."""
        try:
            matcher, source, _fallback_reason = load_matching_resources(
                mode=os.getenv("JOBSCOPE_MATCHING_MODE", "auto").lower())
            if source == "Demonstration sample":
                st.info(
                    "Job Matching is using a demonstration sample of historical "
                    "postings. Full matching resources are unavailable on this "
                    "deployment."
                )
            matching_page(matcher.jobs, source, accent, matcher)

        except Exception as exc:
            st.error(
                f"Matching data could not be loaded: {exc}"
            )

    market_nav_page = st.Page(
        market_view, title="Market Explorer", icon=":material/monitoring:",
        url_path="market", default=True,
    )
    matching_nav_page = st.Page(
        matching_view, title="Job Matching", icon=":material/work:",
        url_path="matching",
    )
    studio_nav_page = st.Page(
        resume_studio_page, title="Resume Studio", icon=":material/description:",
        url_path="studio",
    )
    st.session_state["jobscope_matching_page"] = matching_nav_page
    st.session_state["jobscope_studio_page"] = studio_nav_page
    nav = st.navigation([market_nav_page, matching_nav_page, studio_nav_page], position="top")

    nav.run()


if __name__ == "__main__":
    main()
