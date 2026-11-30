from src.resume_profile import extract_profile_evidence, parse_sections
from src.resume_studio import build_resume_docx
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
