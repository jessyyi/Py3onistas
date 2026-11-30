"""Editable, private in-session resume templates with DOCX export."""

from __future__ import annotations

from io import BytesIO
from docx import Document
from docx.shared import Inches, Pt, RGBColor

TEMPLATES = {
    "Technical Classic": {"color": (33, 49, 70), "font": "Aptos", "size": 10},
    "Editorial Modern": {"color": (81, 56, 69), "font": "Aptos", "size": 10},
    "Research Minimal": {"color": (47, 82, 72), "font": "Aptos", "size": 10},
}
SECTION_TITLES = {"summary": "Professional Summary", "education": "Education",
                  "experience": "Experience", "projects": "Projects", "skills": "Skills",
                  "additional": "Additional Information"}


def ordered_resume_sections(profile: dict) -> list[tuple[str, str]]:
    """Keep imported section order, using edited field text when it changes."""
    headings = SECTION_TITLES
    blocks = profile.get("section_blocks", [])
    originals = profile.get("original_fields", {})
    by_field = {}
    for block in blocks:
        by_field.setdefault(block.get("field"), []).append(block)
    edited_blocks = {}
    for field, originals_for_field in by_field.items():
        current = profile.get(field, "")
        if (field not in headings or len(originals_for_field) < 2
                or current == originals.get(field)):
            continue
        lines = current.splitlines()
        # An accepted cleanup can remove the first redundant heading. Later
        # anchors still recover the interleaved blocks, including an empty first block.
        positions = [0]
        start = 0
        first_anchor = originals_for_field[0]["text"].splitlines()[0].strip()
        for index, line in enumerate(lines):
            if line.strip():
                start = index + 1 if line.strip() == first_anchor else index
                break
        for block in originals_for_field[1:]:
            heading_line = block["text"].splitlines()[0].strip()
            position = next((index for index in range(start, len(lines))
                             if lines[index].strip() == heading_line), None)
            if position is None:
                break
            positions.append(position)
            start = position + 1
        if len(positions) == len(originals_for_field):
            edited_blocks[field] = [
                "\n".join(lines[(0 if index == 0 else position):
                                (positions[index + 1] if index + 1 < len(positions) else len(lines))]).strip()
                for index, position in enumerate(positions)
            ]
    output = []
    used = set()
    block_index = {}
    for block in blocks:
        field = block.get("field")
        if field not in headings or not profile.get(field, "").strip():
            continue
        index = block_index.get(field, 0)
        block_index[field] = index + 1
        if profile[field] == originals.get(field):
            output.append((headings[field], block["text"]))
        elif field in edited_blocks:
            if edited_blocks[field][index]:
                output.append((headings[field], edited_blocks[field][index]))
        elif field not in used:
            output.append((headings[field], profile[field]))
        used.add(field)
    for field in profile.get("section_order", []):
        if field in headings and field not in used and profile.get(field, "").strip():
            output.append((headings[field], profile[field]))
            used.add(field)
    for field, heading in headings.items():
        if field not in used and profile.get(field, "").strip():
            output.append((heading, profile[field]))
    return output


def build_resume_docx(profile: dict, template: str = "Technical Classic") -> bytes:
    """Generate a simple single-column resume using only user-confirmed content."""
    if template not in TEMPLATES:
        raise ValueError("Unknown resume template")
    settings = TEMPLATES[template]
    document = Document()
    sec = document.sections[0]
    sec.top_margin = Inches(0.65)
    sec.bottom_margin = Inches(0.65)
    sec.left_margin = Inches(0.78)
    sec.right_margin = Inches(0.78)
    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = settings["font"]
    normal.font.size = Pt(settings["size"])
    normal.paragraph_format.space_after = Pt(3)

    def add_header(title: str) -> None:
        """Add the candidate heading and contact information to the resume document."""
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_before = Pt(10)
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(title.upper())
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(*settings["color"])

    name = (profile.get("name") or "Your Name").strip()
    name_p = document.add_paragraph()
    name_p.alignment = 1
    r = name_p.add_run(name)
    r.bold = True
    r.font.size = Pt(18 if template != "Editorial Modern" else 20)
    r.font.color.rgb = RGBColor(*settings["color"])
    contact = " | ".join(filter(None, [profile.get("email", "").strip(), profile.get("phone", "").strip(), profile.get("location", "").strip(), profile.get("links", "").strip()]))
    if contact:
        p = document.add_paragraph(contact)
        p.alignment = 1
    for heading, value in ordered_resume_sections(profile):
        value = value.strip()
        if not value:
            continue
        add_header(heading)
        for line in value.splitlines():
            cleaned = line.strip().lstrip("•*- ").strip()
            if not cleaned:
                continue
            if heading in {"Experience", "Projects"} and line.lstrip().startswith(("•", "-", "*")):
                document.add_paragraph(cleaned, style="List Bullet")
            else:
                document.add_paragraph(cleaned)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()
