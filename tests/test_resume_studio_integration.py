"""Studio import populates the editable fields and replaces old candidate data."""

from streamlit.testing.v1 import AppTest
from pathlib import Path


def test_studio_repeated_pasted_imports():
    app = AppTest.from_string("from app import resume_studio_page\nresume_studio_page()").run()
    assert not app.exception
    app.text_area(key="studio_paste").set_value(
        "ALEX CHEN | New York, NY | alex@example.com | 212-555-1234 | linkedin.com/in/alex\n"
        "PROFESSIONAL SUMMARY\nOriginal analyst summary.\nEDUCATION\nMS Data Science\n"
        "EXPERIENCE\nData Analyst at Acme\nPROJECTS\nReporting dashboard\nSKILLS\nPython")
    app.button(key="extract_resume").click().run()
    assert not app.exception
    assert app.text_input(key="studio_name").value == "ALEX CHEN"
    assert app.text_input(key="studio_email").value == "alex@example.com"
    assert app.text_input(key="studio_phone").value == "212-555-1234"
    assert app.text_input(key="studio_location").value == "New York, NY"
    assert app.text_input(key="studio_links").value == "linkedin.com/in/alex"
    assert app.text_area(key="studio_summary").value == "Original analyst summary."
    assert "MS Data Science" in app.text_area(key="studio_education").value
    app.text_area(key="studio_paste").set_value("Experience\nEngineer at Other Co")
    app.button(key="extract_resume").click().run()
    assert not app.exception
    for key in ("studio_name", "studio_email", "studio_phone", "studio_location", "studio_links"):
        assert app.text_input(key=key).value == ""
    assert app.text_area(key="studio_summary").value == ""
    assert "Other Co" in app.text_area(key="studio_experience").value


def test_complete_resume_preview_and_export_follow_edits(monkeypatch):
    from io import BytesIO
    from docx import Document
    import app as app_module

    exported = []
    original = app_module.build_resume_docx

    def capture(fields, template):
        result = original(fields, template)
        exported.append(result)
        return result

    monkeypatch.setattr(app_module, "build_resume_docx", capture)
    resume = ("ALEX CHEN | New York, NY | alex@example.com | 212-555-1234 | "
              "linkedin.com/in/alex | github.com/alex\n"
              "PROFESSIONAL SUMMARY\nAnalyst focused on clear reporting.\n"
              "EDUCATION\nMS Data Science, NYU\n"
              "EXPERIENCE\nData Analyst at Acme\n"
              "PROJECTS\nBuilt a reporting dashboard\n"
              "SKILLS\nPython, SQL")
    runner = AppTest.from_string("from app import resume_studio_page\nresume_studio_page()")
    runner.run()
    runner.text_area(key="studio_paste").set_value(resume)
    runner.button(key="extract_resume").click().run()
    assert not runner.exception
    assert runner.text_area(key="studio_paste").value == resume
    expected_inputs = {"studio_name": "ALEX CHEN", "studio_email": "alex@example.com",
                       "studio_phone": "212-555-1234", "studio_location": "New York, NY",
                       "studio_links": "linkedin.com/in/alex | github.com/alex"}
    for key, expected in expected_inputs.items():
        assert runner.text_input(key=key).value == expected
    expected_areas = {"studio_summary": "Analyst focused on clear reporting.",
                      "studio_education": "MS Data Science, NYU",
                      "studio_experience": "Data Analyst at Acme",
                      "studio_projects": "Built a reporting dashboard"}
    for key, expected in expected_areas.items():
        assert runner.text_area(key=key).value == expected
    assert "Python" in runner.text_area(key="studio_skills").value
    assert runner.expander[0].proto.expanded
    assert any(element.label == "Download Editable DOCX" for element in runner._tree
               if getattr(element, "type", "") == "download_button")
    text = "\n".join(paragraph.text for paragraph in Document(BytesIO(exported[-1])).paragraphs)
    for expected in (*expected_inputs.values(), *expected_areas.values(), "Python", "SQL"):
        assert expected in text
    assert len(exported[-1]) > 1000

    runner.text_area(key="studio_summary").set_value("Edited summary with measured results.").run()
    assert runner.text_area(key="studio_summary").value == "Edited summary with measured results."
    assert any("Edited summary with measured results." in element.value for element in runner.text)
    revised = "\n".join(paragraph.text for paragraph in Document(BytesIO(exported[-1])).paragraphs)
    assert "Edited summary with measured results." in revised
    assert "Analyst focused on clear reporting." not in revised


def test_unrecognized_input_has_no_success_and_clears_previous_draft():
    runner = AppTest.from_string("from app import resume_studio_page\nresume_studio_page()").run()
    runner.text_area(key="studio_paste").set_value("Alex Chen\nSUMMARY\nAnalyst.")
    runner.button(key="extract_resume").click().run()
    assert runner.text_input(key="studio_name").value == "Alex Chen"
    runner.text_area(key="studio_paste").set_value("???")
    runner.button(key="extract_resume").click().run()
    assert runner.text_input(key="studio_name").value == ""
    assert not runner.success
    assert any("No recognizable resume details" in item.value for item in runner.warning)


def test_studio_preserves_explicit_skills_and_transfers_detected_subset():
    from io import BytesIO
    from docx import Document
    from src.resume_studio import build_resume_docx

    runner = AppTest.from_string("from app import resume_studio_page\nresume_studio_page()").run()
    runner.text_area(key="studio_paste").set_value(
        "Alex Chen\nSUMMARY\nAnalyst.\nSKILLS\nPython, Snowflake, dbt\n- SQL")
    runner.button(key="extract_resume").click().run()
    assert not runner.exception
    original = "Python, Snowflake, dbt\n- SQL"
    assert runner.text_area(key="studio_skills").value == original
    assert runner.session_state["jobscope_resume_draft"]["skills"] == original
    document = Document(BytesIO(build_resume_docx({"name": "Alex Chen", "skills": original})))
    exported = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "Snowflake" in exported and "dbt" in exported
    next(button for button in runner.button
         if button.label == "Match Jobs with Updated Resume").click().run()
    assert not runner.exception
    transferred = runner.session_state["jobscope_matching_transfer"]["skills"]
    assert "Python" in transferred and "SQL" in transferred
    assert "Snowflake" not in transferred and "dbt" not in transferred


def test_studio_keeps_detected_skills_without_explicit_section():
    runner = AppTest.from_string("from app import resume_studio_page\nresume_studio_page()").run()
    runner.text_area(key="studio_paste").set_value(
        "Alex Chen\nEXPERIENCE\nData Analyst using Python and SQL at Example Co")
    runner.button(key="extract_resume").click().run()
    assert not runner.exception
    assert "Python" in runner.text_area(key="studio_skills").value
    assert "SQL" in runner.text_area(key="studio_skills").value


def test_multi_entry_import_survives_widget_cleanup_and_exports_all_lines(monkeypatch):
    from io import BytesIO
    from docx import Document
    import app as app_module
    from src.resume_draft import restore_widgets

    source = (Path(__file__).parent / "fixtures/synthetic_multi_resume.txt").read_text()
    exported = []
    original = app_module.build_resume_docx

    def capture(fields, template):
        data = original(fields, template)
        exported.append(data)
        return data

    monkeypatch.setattr(app_module, "build_resume_docx", capture)
    runner = AppTest.from_string("from app import resume_studio_page\nresume_studio_page()")
    runner.run()
    runner.text_area(key="studio_paste").set_value(source)
    runner.button(key="extract_resume").click().run()
    assert not runner.exception
    assert runner.text_input(key="studio_location").value == ""
    assert runner.text_area(key="studio_summary").value == ""
    assert "Central Community College" in runner.text_area(key="studio_education").value
    assert "Civic Library" in runner.text_area(key="studio_experience").value
    assert len(runner.text_area(key="studio_experience").value.splitlines()) > 20
    assert "Community Mapping Project" in runner.text_area(key="studio_projects").value
    assert "PUBLICATIONS" in runner.text_area(key="studio_additional").value
    draft = runner.session_state["jobscope_resume_draft"]
    assert len(draft["section_blocks"]) >= 8
    state = dict(draft)
    session = {"jobscope_resume_draft": state}
    restore_widgets(session)
    assert session["studio_experience"] == runner.text_area(key="studio_experience").value
    document = Document(BytesIO(exported[-1]))
    output = "\n".join(paragraph.text for paragraph in document.paragraphs)
    for line in source.splitlines()[1:]:
        cleaned = line.strip().lstrip("•*- ").strip()
        if cleaned and cleaned not in {"EDUCATION", "PROJECTS", "SKILLS"}:
            assert cleaned in output, cleaned
    runner.text_area(key="studio_additional").set_value(
        runner.text_area(key="studio_additional").value + "\nEdited optional detail").run()
    revised = "\n".join(p.text for p in Document(BytesIO(exported[-1])).paragraphs)
    assert "Edited optional detail" in revised


def test_pdf_style_section_headings_populate_studio_fields():
    source = (Path(__file__).parent / "fixtures/synthetic_pdf_section_order.txt").read_text()
    runner = AppTest.from_string("from app import resume_studio_page\nresume_studio_page()").run()
    runner.text_area(key="studio_paste").set_value(source)
    runner.button(key="extract_resume").click().run()
    assert not runner.exception
    assert "Research Intern" in runner.text_area(key="studio_experience").value
    assert "Community Data Project" in runner.text_area(key="studio_projects").value
    assert "Transit Mapping Project" in runner.text_area(key="studio_projects").value
    assert "Student Committee Coordinator" in runner.text_area(key="studio_additional").value
    assert "Cycling and community workshops" in runner.text_area(key="studio_additional").value
    assert "Community Data Project" not in runner.text_area(key="studio_experience").value
