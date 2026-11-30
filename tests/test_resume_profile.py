from pathlib import Path
from src.resume_profile import extract_profile_evidence, extract_resume_content, parse_sections
from src.resume_studio import build_resume_docx, ordered_resume_sections
from io import BytesIO
from docx import Document


def test_explicit_sections_are_preserved():
    text = "Education\nNYU, MS Data Science\nExperience\nData Analyst Intern, Example Co\nSkills\nPython, SQL"
    result = extract_profile_evidence(text)
    assert "NYU" in result["education_summary"]
    assert "Example Co" in result["experience_summary"]
    assert result["education_found"] and result["experience_found"]


def test_explicit_skills_keep_original_terms_and_order():
    text = "Alex Chen\nSKILLS\nPython, Snowflake, dbt\n- SQL\nCERTIFICATIONS\nExample certificate"
    result = extract_profile_evidence(text)
    assert result["skills_lines"] == ["Python, Snowflake, dbt", "- SQL"]
    assert "Example certificate" not in result["skills_lines"]


def test_fallback_does_not_fabricate_history():
    result = extract_profile_evidence("A student interested in data visualization.")
    assert not result["education_found"]
    assert not result["experience_found"]
    assert "confirm manually" in result["education_summary"]


def test_resume_export_round_trip():
    data = build_resume_docx({"name": "Example User", "education": "MS Data Science", "skills": "Python, SQL"})
    doc = Document(BytesIO(data))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "Example User" in text
    assert "MS Data Science" in text
    assert "Python, SQL" in text


def test_uppercase_pipe_contact_and_summary_boundaries():
    text = ("ALEX CHEN | New York, NY | alex@example.com | (212) 555-1234 | "
            "linkedin.com/in/alex-chen | https://github.com/alexchen | https://alexchen.dev\n"
            "PROFESSIONAL SUMMARY\nData analyst with proven reporting experience.\n"
            "Additional original wording.\nEDUCATION\nMS Data Science")
    result = extract_profile_evidence(text)
    assert result["name"] == "ALEX CHEN"
    assert result["email"] == "alex@example.com"
    assert result["phone"] == "(212) 555-1234"
    assert result["location"] == "New York, NY"
    assert result["links"] == ["linkedin.com/in/alex-chen", "https://github.com/alexchen", "https://alexchen.dev"]
    assert result["summary"] == "Data analyst with proven reporting experience.\nAdditional original wording."
    assert "MS Data Science" not in result["summary"]


def test_mixed_case_whitespace_contact_and_missing_evidence():
    text = "Alex Chen New York, NY alex@example.com 212-555-1234\nExperience\nEngineer at Acme"
    result = extract_profile_evidence(text)
    assert result["name"] == "Alex Chen"
    assert result["location"] == "New York, NY"
    assert result["phone"] == "212-555-1234"
    assert result["summary"] == ""
    assert result["links"] == []
    empty = extract_profile_evidence("Experience\nEngineer at Acme")
    assert empty["name"] == empty["email"] == empty["phone"] == empty["location"] == ""


def test_summary_heading_variants():
    for heading in ("SUMMARY", "PROFILE", "CAREER SUMMARY", "ABOUT ME", "OBJECTIVE"):
        result = extract_profile_evidence(f"{heading}\nOriginal candidate sentence.\nSKILLS\nPython")
        assert result["summary"] == "Original candidate sentence."


def test_resume_export_contains_all_contact():
    data = build_resume_docx({"name": "Alex Chen", "email": "alex@example.com",
                              "phone": "212-555-1234", "location": "New York, NY",
                              "links": "linkedin.com/in/alex | github.com/alex"})
    text = "\n".join(p.text for p in Document(BytesIO(data)).paragraphs)
    for value in ("Alex Chen", "alex@example.com", "212-555-1234", "New York, NY",
                  "linkedin.com/in/alex", "github.com/alex"):
        assert value in text


def test_realistic_name_headers_and_contract():
    cases = {
        "ALEX CHEN": "ALEX CHEN", "Alex Chen": "Alex Chen",
        "Shengqi (Jessy) Yi": "Shengqi (Jessy) Yi",
        "Jean-Pierre Dupont": "Jean-Pierre Dupont", "王小明": "王小明",
        "Alex Chen | New York, NY | [alex@example.com](mailto:alex@example.com)": "Alex Chen",
        "RESUME\nAlex Chen": "Alex Chen", "alex@example.com": "",
        "SKILLS\nPython": "", "PROFESSIONAL SUMMARY\nData analyst with reporting experience.": "",
        "Senior Data Analyst\nAcme Corporation": "",
    }
    required = {"name", "email", "phone", "location", "links", "summary", "skills_lines",
                "education_lines", "experience_lines", "project_lines",
                "education_summary", "experience_summary", "education_found", "experience_found"}
    for header, expected in cases.items():
        result = extract_profile_evidence(header + "\nEXPERIENCE\nAnalyst at Example Co")
        assert result["name"] == expected, header
        assert required <= result.keys()


def test_section_heading_punctuation_and_original_text():
    text = "Alex Chen\nP R O F E S S I O N A L   S U M M A R Y: \n  Original  spacing.\nEXPERIENCE —\nAnalyst at Acme"
    result = extract_profile_evidence(text)
    assert result["summary"] == "Original  spacing."
    assert result["experience_lines"] == ["Analyst at Acme"]


def test_pdf_docx_and_pasted_text_share_structured_parser():
    from app import parse_resume
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    source = "Alex Chen\nNew York, NY\nalex@example.com\nSUMMARY\nOriginal summary.\nEDUCATION\nMS Data Science"
    docx = Document()
    for line in source.splitlines():
        docx.add_paragraph(line)
    output = BytesIO()
    docx.save(output)
    docx_text = parse_resume("resume.docx", output.getvalue())

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    commands = ["BT /F1 12 Tf 50 740 Td"]
    for index, line in enumerate(source.splitlines()):
        if index:
            commands.append("0 -18 Td")
        commands.append(f"({line}) Tj")
    commands.append("ET")
    stream = DecodedStreamObject()
    stream.set_data("\n".join(commands).encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    pdf = BytesIO()
    writer.write(pdf)
    pdf_text = parse_resume("resume.pdf", pdf.getvalue())

    for text in (source, docx_text, pdf_text):
        result = extract_profile_evidence(text)
        assert result["name"] == "Alex Chen"
        assert result["email"] == "alex@example.com"
        assert result["location"] == "New York, NY"
        assert result["summary"] == "Original summary."


def test_complete_resume_content_preserves_multi_entry_sections_and_order():
    source = (Path(__file__).parent / "fixtures/synthetic_multi_resume.txt").read_text()
    content = extract_resume_content(source)
    concise = extract_profile_evidence(source)
    assert len(concise["education_lines"]) <= 8
    assert len(concise["experience_lines"]) <= 12
    assert content["summary"] == content["location"] == ""
    assert all(school in content["education"] for school in
               ("North River University", "Lakeview College", "Central Community College"))
    assert all(employer in content["experience"] for employer in
               ("North River Lab", "Harbor Analytics", "Civic Library"))
    assert len(content["experience"].splitlines()) > 20
    assert "Community Mapping Project" in content["projects"]
    assert "Student Club Treasurer" in content["experience"]
    assert all(section in content["additional"] for section in
               ("EXTRACURRICULAR ACTIVITIES", "CERTIFICATIONS", "LANGUAGES", "AWARDS", "PUBLICATIONS", "SELECTED SERVICE:"))
    assert [block["field"] for block in content["section_blocks"]][:4] == [
        "education", "experience", "projects", "experience"]
    profile = {**content, "links": " | ".join(content["links"]),
               "original_fields": {field: content[field] for field in
                                   ("summary", "education", "experience", "projects", "skills", "additional")}}
    ordered = ordered_resume_sections(profile)
    assert [heading for heading, _ in ordered][:4] == [
        "Education", "Experience", "Projects", "Experience"]
    profile["experience"] += "\n- Edited leadership detail."
    edited_order = ordered_resume_sections(profile)
    assert [heading for heading, _ in edited_order][:4] == [
        "Education", "Experience", "Projects", "Experience"]
    assert "Edited leadership detail" in edited_order[-2][1] or any(
        "Edited leadership detail" in value for _, value in edited_order)
    document = Document(BytesIO(build_resume_docx(profile)))
    exported = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert exported.index("North River Lab") < exported.index("Transit Reliability Dashboard") < exported.index("Harbor Analytics")
    assert "Edited leadership detail." in exported
    for line in source.splitlines()[1:]:
        cleaned = line.strip().lstrip("•*- ").strip()
        if cleaned and cleaned not in {"EDUCATION", "PROJECTS", "SKILLS"}:
            assert cleaned in exported, cleaned
    for contact in ("MORGAN LEE", "morgan.lee@example.com", "212-555-0147", "github.com/morganlee"):
        assert contact in exported


def test_multi_entry_docx_import_uses_complete_content_parser():
    from app import parse_resume

    source = (Path(__file__).parent / "fixtures/synthetic_multi_resume.txt").read_text()
    document = Document()
    for line in source.splitlines():
        document.add_paragraph(line)
    buffer = BytesIO()
    document.save(buffer)
    content = extract_resume_content(parse_resume("synthetic.docx", buffer.getvalue()))
    assert "Central Community College" in content["education"]
    assert "Civic Library" in content["experience"]
    assert "Community Mapping Project" in content["projects"]
    assert "SELECTED SERVICE:" in content["additional"]
    assert content["summary"] == content["location"] == ""


def test_school_and_employer_locations_are_not_candidate_contact_details():
    text = ("Alex Chen\nEDUCATION\nExample University | New York, NY\n"
            "EXPERIENCE\nAnalyst | Example Company | Boston, MA")
    content = extract_resume_content(text)
    assert content["location"] == content["summary"] == ""
    assert "New York, NY" in content["education"]
    assert "Boston, MA" in content["experience"]


def test_studio_heading_expansion_does_not_change_matching_section_parser():
    text = "Alex Chen\nRESEARCH EXPERIENCE\nNorth River Lab\n- Documented data checks."
    assert parse_sections(text)["experience"] == []
    assert "North River Lab" in extract_resume_content(text)["experience"]


def test_pdf_style_research_projects_and_additional_boundaries():
    source = (Path(__file__).parent / "fixtures/synthetic_pdf_section_order.txt").read_text()
    content = extract_resume_content(source)
    assert [block["field"] for block in content["section_blocks"]] == [
        "education", "experience", "projects", "additional", "additional", "additional"]
    assert "Research Intern" in content["experience"]
    assert "Community Data Project" in content["projects"]
    assert "Transit Mapping Project" in content["projects"]
    assert "RESEARCH QUESTION" in content["projects"]
    assert "Student Committee Coordinator" in content["additional"]
    assert "Cycling and community workshops" in content["additional"]
    assert "Community Data Project" not in content["experience"]
    assert "Student Committee Coordinator" not in content["experience"]
    profile = {**content, "links": " | ".join(content["links"]),
               "original_fields": {field: content[field] for field in
                                   ("summary", "education", "experience", "projects", "skills", "additional")}}
    output = "\n".join(p.text for p in Document(BytesIO(build_resume_docx(profile))).paragraphs)
    assert output.index("Research Intern") < output.index("Community Data Project")
    assert output.index("Transit Mapping Project") < output.index("Student Committee Coordinator")
