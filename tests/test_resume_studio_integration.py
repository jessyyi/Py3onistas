"""Studio import populates the editable fields and replaces old candidate data."""

from streamlit.testing.v1 import AppTest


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
