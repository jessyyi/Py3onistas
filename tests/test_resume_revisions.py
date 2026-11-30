"""Evidence ranking and user-controlled edits preserve the original resume."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path

from docx import Document
from streamlit.testing.v1 import AppTest

from app import import_studio_resume
from src.resume_draft import (
    DISMISSED_REVISIONS, REVISION_HISTORY, accept_revision, can_undo_revision,
    clear_draft, restore_widgets, undo_revision,
)
from src.resume_optimization import (
    TargetJob, evidence_action, has_explicit_skill_list, studio_import, targeted_evidence,
)
from src.resume_revisions import proposed_revisions, reflow_bullets
from src.resume_studio import build_resume_docx


RESUME = (Path(__file__).parent / "fixtures" / "synthetic_healthcare_analytics_resume.txt").read_text(encoding="utf-8")
TARGET = TargetJob("1", "Healthcare Economics Analyst", "Full historical dataset",
                   "synthetic", 0, ("SQL", "Python", "R", "Statistics", "Excel"), False)


def get_revision(fields, field, title, **kwargs):
    return next(proposal for proposal in proposed_revisions(fields, **kwargs)
                if proposal.field == field and proposal.title == title)


def test_complete_bullets_rank_existing_metrics_and_keep_skill_sources_separate():
    fields, original = studio_import(RESUME)
    assert has_explicit_skill_list(fields, original)
    evidence = targeted_evidence(fields, TARGET)
    assert evidence["listed_matches"] == ["excel", "python", "sql"]
    assert evidence["demonstrated"] == ["python", "sql", "statistics"]
    assert evidence["unverified"] == ["r"]
    top = evidence["bullets"][0]
    assert top.field == "experience"
    assert top.text.endswith("assess utilization, reducing the monthly review time by 24%.")
    assert top.measures == ("120,000 claims", "24%")
    assert evidence["bullets"][1].measures == ("4 cohorts",)
    assert "Keep the existing measure (120,000 claims, 24%)" in evidence_action(top)
    assert all("quantify" not in evidence_action(bullet).lower() for bullet in evidence["bullets"])
    assert "QGIS" in fields["skills"]
    assert "Claims Abstraction" in fields["skills"]


def test_skill_import_guesses_stay_separate_and_years_are_not_achievements():
    fields, original = studio_import(
        "CASEY PARK\nEXPERIENCE\n2025 | Analyst\n- Used SQL Server 2022 for reporting.\n"
        "- Interested in learning Python."
    )
    assert not has_explicit_skill_list(fields, original)
    evidence = targeted_evidence(fields, TARGET, explicit_skills=False)
    assert evidence["listed_matches"] == []
    assert evidence["demonstrated"] == ["sql"]
    assert "python" in evidence["unverified"]
    assert not evidence["bullets"][0].measures
    assert "Move this bullet" in evidence_action(evidence["bullets"][0])


def test_reflow_keeps_paragraphs_and_new_roles_and_recognizes_pdf_bullets():
    source = "\uf0b7Processed claims with\nSQL and Excel.\n\nSeparate paragraph.\n- Used SQL\nAnalyst | Example Lab\n- Used Python."
    assert reflow_bullets(source) == ["\uf0b7Processed claims with SQL and Excel.", "", "Separate paragraph.",
                                     "- Used SQL", "Analyst | Example Lab", "- Used Python."]


def test_proposals_reorder_existing_entries_and_avoid_ambiguous_grouped_lists():
    fields, original = studio_import(RESUME)
    revision = get_revision(fields, "skills", "Put target skills first", target_skills=TARGET.skill_labels)
    assert revision.after == "SQL, Python, Excel, QGIS, Claims Abstraction"
    assert revision.before == dict(original.fields)["skills"]
    for skills in ("Data: QGIS, SQL, Excel", "QGIS (mapping, plotting), SQL",
                   "Tools: QGIS\nLanguages: SQL", "Tools\nQGIS\nSQL"):
        changed = {**fields, "skills": skills}
        assert not any(item.title == revision.title for item in proposed_revisions(changed, target_skills=TARGET.skill_labels))


def test_duplicate_heading_cleanup_keeps_interleaved_sections_in_place():
    state = {}
    import_studio_resume(state, "CASEY PARK\nADDITIONAL INFORMATION\nVolunteer work.\nPROJECTS\n"
                         "Built a dashboard.\nAWARDS\nAward for student service.")
    fields = state["jobscope_resume_draft"]
    revision = get_revision(fields, "additional", "Remove duplicated section heading")
    assert revision.after == "Volunteer work.\nAWARDS\nAward for student service."
    accept_revision(state, revision)
    output = [p.text for p in Document(BytesIO(build_resume_docx(state["jobscope_resume_draft"]))).paragraphs]
    assert output.index("Volunteer work.") < output.index("Built a dashboard.") < output.index("AWARDS")
    assert output.count("ADDITIONAL INFORMATION") == 2  # One title for each interleaved block.
    assert fields["additional"].startswith("ADDITIONAL INFORMATION\n")


def test_stale_revision_and_undo_protect_manual_changes_and_clear_history_on_import():
    state = {}
    import_studio_resume(state, RESUME)
    revision = get_revision(state["jobscope_resume_draft"], "experience", "Correct clear spelling errors")
    linked = {**state["jobscope_resume_draft"], "experience": revision.before + "\nacheived.example.com"}
    assert get_revision(linked, "experience", revision.title).after.endswith("acheived.example.com")
    state["studio_experience"] += "\n- Added a manual note."
    accept_revision(state, revision)
    assert REVISION_HISTORY not in state
    restore_widgets(state)
    state["studio_experience"] = revision.before
    accept_revision(state, revision)
    assert can_undo_revision(state)
    state["studio_experience"] += "\n- Added a later manual note."
    assert not can_undo_revision(state)
    undo_revision(state)
    assert state["studio_experience"].endswith("later manual note.")
    import_studio_resume(state, RESUME)
    assert REVISION_HISTORY not in state
    clear_draft(state)
    assert not {REVISION_HISTORY, DISMISSED_REVISIONS} & state.keys()


def test_studio_accept_keep_undo_diff_preview_and_word_export(monkeypatch):
    exports = []

    def capture(*args):
        data = build_resume_docx(*args)
        exports.append([item.text for item in Document(BytesIO(data)).paragraphs])
        return data

    monkeypatch.setattr("app.build_resume_docx", capture)
    app = AppTest.from_string("from app import resume_studio_page\nresume_studio_page()").run()
    app.session_state["jobscope_resume_target"] = replace(TARGET, has_description=True)
    app.text_area(key="studio_paste").set_value(RESUME)
    app.button(key="extract_resume").click().run()
    original = app.session_state["jobscope_resume_original"]
    fields = app.session_state["jobscope_resume_draft"]
    spelling = get_revision(fields, "experience", "Correct clear spelling errors")
    formatting = get_revision(fields, "experience", "Normalize spacing and bullets")
    app.button(key=f"keep_{formatting.key}").click().run()
    assert app.text_area(key="studio_experience").value == formatting.before
    assert not any(button.key == f"keep_{formatting.key}" for button in app.button)
    app.button(key=f"accept_{spelling.key}").click().run()
    assert not app.exception
    assert app.text_area(key="studio_experience").value == spelling.after
    assert any("achieved a 95%" in item.value for item in app.text)
    assert any("+ • Produced data quality reports and achieved" in item.value for item in app.code)
    assert "Produced data quality reports and achieved a 95% audit pass rate." in exports[-1]
    assert app.session_state["jobscope_resume_original"] == original
    next(button for button in app.button if button.label == "Undo Last Accepted Revision").click().run()
    assert app.text_area(key="studio_experience").value == spelling.before
    assert "Produced data quality reports and acheived a 95% audit pass rate." in exports[-1]
