"""Resume optimization tests with synthetic resumes and sparse job rows."""

from dataclasses import FrozenInstanceError, replace
from io import BytesIO

from docx import Document
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import import_studio_resume, select_resume_target
from src.matching import TextMatcher
from src.matching_index import PrecomputedTextMatcher
from src.recommendation import score_jobs
from src.resume_draft import clear_draft, empty_draft, restore_widgets, save_widgets
from src.resume_optimization import (
    compare_matching_scores, format_score, resume_changes, studio_candidate, studio_import,
    target_from_job, targeted_evidence,
)
from src.resume_studio import build_resume_docx


RESUME = """CASEY RIVERA
casey@example.com
EDUCATION
Example University
RESEARCH EXPERIENCE
- Analyzed public records.
RESEARCH AND PROJECTS
- Built a Python dashboard.
SKILLS
Python
ADDITIONAL INFORMATION
- Volunteer activity.
"""


@pytest.fixture
def sample():
    jobs = pd.DataFrame({
        "job_id": [100, 200], "title": ["Data analyst", "Research associate"],
        "description": ["Python SQL dashboard", "Public records and archival research"],
        "skill_labels": [["Python", "SQL"], []],
    }, index=[7, 9])
    matcher = TextMatcher().fit(jobs)
    matcher.index_version = "sample-test"
    return matcher


def test_original_is_immutable_diff_identifies_changes_and_docx_keeps_content():
    fields, original = studio_import(RESUME)
    assert original.text == RESUME
    with pytest.raises(FrozenInstanceError):
        original.text = ""
    state = {}
    import_studio_resume(state, RESUME)
    state["studio_experience"] += "\n- Wrote an internal Python guide."
    state["studio_email"] = "updated@example.com"
    state["studio_additional"] = "ADDITIONAL INFORMATION"
    edited = save_widgets(state)
    assert state["jobscope_resume_original"] == original
    assert "guide" not in dict(original.fields)["experience"]
    assert {(x["Section"], x["Change"]) for x in resume_changes(original, edited)} == {
        ("Experience", "Added"), ("Email", "Modified"), ("Additional Information", "Removed"),
    }
    paragraphs = [p.text for p in Document(BytesIO(build_resume_docx(edited))).paragraphs]
    assert paragraphs.index("Wrote an internal Python guide.") < paragraphs.index("Built a Python dashboard.")
    assert "updated@example.com" in paragraphs
    assert "Volunteer activity." not in paragraphs


@pytest.mark.parametrize("mode", ["Demonstration sample", "Full historical dataset"])
def test_exact_target_scores_match_ranked_rows_and_report_additions_removals(sample, mode, monkeypatch):
    if mode == "Full historical dataset":
        matcher = PrecomputedTextMatcher(sample.jobs, sample.vectorizer, sample.job_vectors.astype("float32"))
        matcher.index_version = (("matrix", 42),)
    else:
        matcher = sample
    fields, original = studio_import(RESUME)
    before = studio_candidate(dict(original.fields))
    after = studio_candidate({**fields, "skills": "SQL", "experience": "SQL dashboard"})
    target = target_from_job(sample.jobs.loc[7], mode, matcher)
    expected = [score_jobs(c, matcher.jobs, matcher=matcher, skills_column="skill_labels").loc[7]
                for c in (before, after)]
    def reject_full_score(_):
        pytest.fail("Comparison must score a single row")
    monkeypatch.setattr(matcher, "score", reject_full_score)
    scores = compare_matching_scores(target, matcher, mode, before, after)
    for name, expected_row in zip(("before", "after"), expected):
        for metric in ("text_score", "skill_score", "hybrid_score"):
            assert scores[name][metric] == pytest.approx(expected_row[metric], abs=1e-7)
    assert scores["added"] == ["sql"]
    assert scores["removed"] == ["python"]
    assert scores["after"]["unverified"] == ("python",)
    assert scores["after"]["hybrid_score"] == pytest.approx(.5 * scores["after"]["text_score"] + .25)


def test_confirming_an_additional_skill_increases_coverage_and_hybrid(sample):
    fields, _ = studio_import(RESUME)
    before = studio_candidate(fields)
    after = studio_candidate({**fields, "skills": "Python, SQL"})
    target = target_from_job(sample.jobs.loc[7], "Demonstration sample", sample)
    scores = compare_matching_scores(target, sample, target.dataset_mode, before, after)
    assert scores["before"]["skill_score"] == .5
    assert scores["after"]["skill_score"] == 1.0
    assert scores["after"]["hybrid_score"] > scores["before"]["hybrid_score"]
    assert scores["added"] == ["sql"]
    assert scores["removed"] == []
    assert scores["after"]["unverified"] == ()


def test_identical_contact_and_layout_edits_and_missing_skills(sample):
    fields, _ = studio_import(RESUME)
    candidate = studio_candidate(fields)
    formatted = studio_candidate({**fields, "template": "Editorial Modern", "name": "Taylor",
                                  "phone": "212-555-0100", "email": "taylor@example.com",
                                  "experience": fields["experience"].replace("- ", "•  ")})
    target = target_from_job(sample.jobs.loc[9], "Demonstration sample", sample)
    unchanged = compare_matching_scores(target, sample, target.dataset_mode, candidate, candidate)
    after = compare_matching_scores(target, sample, target.dataset_mode, candidate, formatted)
    assert after == unchanged
    assert after["after"]["skill_score"] is None
    assert after["after"]["hybrid_score"] == after["after"]["text_score"]


@pytest.mark.parametrize("mismatch", [{"index_version": "stale"}, {"job_id": "missing"},
                                       {"dataset_mode": "Full historical dataset"}])
def test_mismatch_refuses_comparison(sample, mismatch):
    source = "Demonstration sample"
    target = replace(target_from_job(sample.jobs.loc[7], source, sample), **mismatch)
    with pytest.raises(ValueError, match="unavailable"):
        compare_matching_scores(target, sample, source, {}, {})


def test_target_transfer_preserves_existing_edits_and_start_new_clears_session(sample):
    target = target_from_job(sample.jobs.loc[7], "Demonstration sample", sample)
    state = {}
    select_resume_target(state, target, RESUME, {})
    original = state["jobscope_resume_original"]
    state["studio_projects"] += "\n- Added an analysis note."
    save_widgets(state)
    for key in list(state):
        if key.startswith("studio_"):
            del state[key]
    select_resume_target(state, target, "Different resume", {"skills": "SQL"})
    restore_widgets(state)
    assert state["studio_projects"].endswith("Added an analysis note.")
    assert state["jobscope_resume_original"] is original
    assert state["jobscope_resume_target"] is target
    evidence = targeted_evidence(state["jobscope_resume_draft"], target)
    assert evidence["listed_matches"] == ["python"]
    assert evidence["demonstrated"] == ["python"]
    assert evidence["unverified"] == ["sql"]
    assert evidence["bullets"][0].text == "- Built a Python dashboard."
    state["jobscope_resume_comparison"] = ("old", {})
    clear_draft(state)
    assert state["jobscope_resume_draft"] == empty_draft()
    assert not any(key in state for key in ("jobscope_resume_original", "jobscope_resume_target",
                                            "jobscope_resume_comparison", "jobscope_open_target_studio"))


def test_score_panel_renders_negative_and_zero_and_invalidates_saved_result(sample, monkeypatch):
    target = target_from_job(sample.jobs.loc[7], "Demonstration sample", sample)
    monkeypatch.setattr("app.load_matching_resources", lambda **_: (sample, target.dataset_mode, None))
    app = AppTest.from_string("from app import resume_studio_page\nresume_studio_page()").run()
    app.session_state["jobscope_resume_target"] = target
    app.text_area(key="studio_paste").set_value(RESUME)
    app.button(key="extract_resume").click().run()
    app.button(key="compare_resume_scores").click().run()
    assert not app.exception
    assert app.table[-1].value["Change"].tolist() == ["0.0000"] * 3
    app.text_area(key="studio_skills").set_value("").run()
    assert not app.table
    app.button(key="compare_resume_scores").click().run()
    assert app.table[-1].value.loc[1, "Change"] == "-0.5000"
    assert format_score(.125, signed=True) == "+0.1250"
    sample.index_version = "changed"
    app.run()
    assert not app.exception and not app.table
    assert any("unavailable" in warning.value for warning in app.warning)
