"""Conservative, evidence-based resume section parsing for JobScope.

These utilities extract possible education and experience evidence. They do not
verify credentials, employment history, dates, or hiring eligibility.
"""

from __future__ import annotations

import re
import unicodedata

MATCHING_SECTION_HEADERS = {
    "education": {"education", "academic background", "academic history", "educational background"},
    "experience": {"experience", "work experience", "professional experience", "employment history", "work history", "internships", "professional background"},
    "skills": {"skills", "technical skills", "core competencies", "skills and tools"},
    "projects": {"projects", "selected projects", "academic projects", "personal projects"},
    "summary": {"professional summary", "summary", "profile", "career summary", "about me", "objective"},
    "other": {"awards", "certifications", "publications", "leadership", "activities", "research"},
}
STUDIO_SECTION_HEADERS = {
    **MATCHING_SECTION_HEADERS,
    "projects": MATCHING_SECTION_HEADERS["projects"] | {
        "research and projects", "research & projects", "research projects",
        "selected research projects",
    },
    "experience": MATCHING_SECTION_HEADERS["experience"] | {
        "internship experience", "research experience", "relevant experience",
        "professional and research experience", "professional & research experience",
        "leadership experience",
    },
    "other": MATCHING_SECTION_HEADERS["other"] | {
        "honors and awards", "licenses and certifications", "extracurricular activities",
        "volunteer experience", "community service", "languages", "patents",
        "professional memberships", "interests", "additional information",
        "other information", "interests and activities",
    },
}

EDUCATION_PATTERN = re.compile(
    r"\b(?:bachelor(?:'s)?|master(?:'s)?|ph\.?d\.?|doctorate|"
    r"b\.?s\.?|b\.?a\.?|m\.?s\.?|m\.?a\.?|m\.?b\.?a\.?|"
    r"university|college|institute of technology|degree|b\.eng|m\.eng)\b",
    flags=re.IGNORECASE,
)
EXPERIENCE_PATTERN = re.compile(
    r"\b(?:intern|analyst|engineer|scientist|research assistant|researcher|"
    r"developer|manager|consultant|associate|coordinator|lead|director|"
    r"assistant|specialist|accountant|designer)\b",
    flags=re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\w)")
URL_PATTERN = re.compile(r"(?i)(?:https?://)?(?:www\.)?(?:linkedin\.com/in|github\.com)/[A-Za-z0-9][A-Za-z0-9_./-]*|https?://[A-Za-z0-9][A-Za-z0-9.-]*\.[A-Za-z]{2,}(?:/[A-Za-z0-9_./-]*)?")
LOCATION_PATTERN = re.compile(r"\b[A-Z][A-Za-z]+(?:[ -][A-Z][A-Za-z]+){0,3},\s*[A-Z]{2}\b")
GENERIC_HEADER = {"resume", "curriculum vitae", "cv"}
ROLE_WORDS = {"analyst", "engineer", "developer", "scientist", "manager", "designer",
              "consultant", "director", "assistant", "specialist", "intern", "coordinator",
              "student", "researcher", "accountant", "software", "senior", "junior", "lead"}
COMPANY_WORDS = {"inc", "llc", "corp", "corporation", "company", "university", "college", "ltd"}


def _name_segment(segment: str) -> str:
    """Accept a plausible personal name while rejecting common header impostors."""
    value = re.sub(r"(?i)^(?:name|full name)\s*:\s*", "", segment.strip()).strip()
    if not value or _heading(value) or value.casefold() in GENERIC_HEADER:
        return ""
    if any(character in value for character in "@/:,0123456789"):
        return ""
    words = value.split()
    if len(words) == 1:
        # A compact CJK full name can appear without spaces.
        if not 2 <= len(value) <= 4 or not all("CJK" in unicodedata.name(char, "") for char in value):
            return ""
    elif not 2 <= len(words) <= 4:
        return ""
    cjk_name = len(words) == 1
    for word in words:
        core = word.strip("()")
        if not core or not all(char.isalpha() or char in "-'’" for char in core):
            return ""
        if len(core) == 1 and not word.endswith("."):
            return ""
        if core.casefold() in ROLE_WORDS | COMPANY_WORDS:
            return ""
        if not cjk_name and not core[0].isupper():
            return ""
    return value


def _contact(text: str, *, studio: bool = False) -> dict[str, object]:
    """Read unlabeled header contacts and cautiously identify the first name."""
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if studio and _heading(line, studio=True):
            break
        lines.append(line)
        if len(lines) == 5:
            break
    header = "\n".join(lines)
    email = EMAIL_PATTERN.search(header)
    phone = PHONE_PATTERN.search(header)
    links = list(dict.fromkeys(match.group(0).rstrip(".,;)") for match in URL_PATTERN.finditer(header)))
    location = LOCATION_PATTERN.search(header)
    location_text = location.group(0) if location else ""
    name = ""
    for raw in lines:
        if _heading(raw) or raw.strip().casefold() in GENERIC_HEADER:
            continue
        segment = re.split(r"[|•·]", raw, maxsplit=1)[0].strip()
        for pattern in (EMAIL_PATTERN, PHONE_PATTERN, URL_PATTERN, LOCATION_PATTERN):
            match = pattern.search(segment)
            if match:
                segment = segment[:match.start()].strip(" ,;-")
        candidate = _name_segment(segment)
        if candidate:
            name = candidate
            break
        # Whitespace-separated name and city/state need a clear two-word prefix.
        if location and location.group(0) in raw and raw.find(location.group(0)) == 0:
            prefix, state = location.group(0).rsplit(",", 1)
            words = prefix.split()
            if len(words) >= 4 and (candidate := _name_segment(" ".join(words[:2]))):
                name = candidate
                location_text = " ".join(words[2:]) + "," + state
                break
    return {"name": name, "email": email.group(0) if email else "",
            "phone": phone.group(0) if phone else "",
            "location": location_text, "links": links}


def _heading(text: str, *, studio: bool = False) -> str | None:
    """Identify recognized resume section headings."""
    normalized = re.sub(r"[\s:—–\-]+", " ", text.strip()).casefold()
    normalized = normalized.strip(" •_|*#.;" if studio else " •_|*#")
    if studio:
        normalized = normalized.replace("&", "and")
    if len(normalized.split()) > 3 and all(len(part) == 1 for part in normalized.split()):
        normalized = "".join(normalized.split())
    for category, words in (STUDIO_SECTION_HEADERS if studio else MATCHING_SECTION_HEADERS).items():
        if normalized in words or normalized in {word.replace(" ", "") for word in words}:
            return category
    return None


def extract_resume_content(text: str) -> dict[str, object]:
    """Retain complete, editable resume sections without matching-summary limits.

    Matching continues to use ``extract_profile_evidence``. Unknown text and
    supported secondary sections remain available in Additional Information.
    """
    contact = _contact(text, studio=True)
    sections = {field: [] for field in ("summary", "education", "experience", "projects", "skills", "additional")}
    order = []
    blocks = []
    active = "additional"
    current_block = []
    saw_heading = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if sections[active] and sections[active][-1] != "":
                sections[active].append("")
                current_block.append("")
            continue
        category = _heading(line, studio=True)
        if (category is None and saw_heading and line.endswith(":")
                and line[:-1].isupper() and 1 <= len(line.split()) <= 5
                and not any(word.casefold().strip(":") in ROLE_WORDS | COMPANY_WORDS
                            for word in line.split())):
            category = "other"
        if category:
            if current_block:
                blocks.append({"field": active, "text": "\n".join(current_block).strip()})
                current_block = []
            active = "additional" if category == "other" else category
            saw_heading = True
            if active not in order:
                order.append(active)
            # Preserve specific headings, including internship and research
            # experience, as editable text inside the destination section.
            if active == "additional" or line.casefold().strip(" :.;—–-") not in {
                "summary", "professional summary", "education", "experience",
                "projects", "skills", "technical skills",
            }:
                sections[active].append(line)
                current_block.append(line)
            continue
        if not saw_heading and (line == contact["name"] or line.casefold() in GENERIC_HEADER
                                or EMAIL_PATTERN.search(line) or PHONE_PATTERN.search(line)
                                or URL_PATTERN.search(line) or LOCATION_PATTERN.fullmatch(line)):
            continue
        sections[active].append(line)
        current_block.append(line)
        if active not in order:
            order.append(active)
    if current_block:
        blocks.append({"field": active, "text": "\n".join(current_block).strip()})
    result = {field: "\n".join(lines).strip() for field, lines in sections.items()}
    return {**contact, **result, "section_order": order, "section_blocks": blocks}


def parse_sections(text: str) -> dict[str, list[str]]:
    """Group lines under explicit section headings, retaining unmatched lines."""
    result = {"education": [], "experience": [], "skills": [], "projects": [], "summary": [], "other": []}
    active = "other"
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip(" \t")
        if not line:
            continue
        found = _heading(line)
        if found is not None:
            active = found
            continue
        result[active].append(raw.strip() if active == "summary" else line)
    return result


def _unique(lines: list[str], limit: int = 12) -> list[str]:
    """Remove duplicate text entries while preserving their original order."""
    seen = set()
    output = []
    for line in lines:
        key = line.casefold()
        if key in seen:
            continue
        seen.add(key)
        output.append(line)
        if len(output) >= limit:
            break
    return output


def extract_profile_evidence(text: str) -> dict[str, object]:
    """Extract candidate evidence without inventing schools, employers or dates.

    Education/experience summaries always quote or closely retain source lines.
    Missing evidence is reported as unverified, not inferred from other text.
    """
    sections = parse_sections(text)
    all_lines = [re.sub(r"\s+", " ", s).strip() for s in text.splitlines() if s.strip()]
    education = sections["education"] or [s for s in all_lines if EDUCATION_PATTERN.search(s)]
    experience = sections["experience"] or [s for s in all_lines if EXPERIENCE_PATTERN.search(s)]
    education = _unique(education, 8)
    experience = _unique(experience, 12)
    contact = _contact(text)
    return {
        **contact,
        "summary": "\n".join(sections["summary"]),
        "education_lines": education,
        "experience_lines": experience,
        "project_lines": _unique(sections["projects"], 8),
        "skills_lines": _unique(sections["skills"], len(sections["skills"])),
        "education_summary": " · ".join(education[:2]) if education else "Not clearly identified — confirm manually",
        "experience_summary": " · ".join(experience[:2]) if experience else "Not clearly identified — confirm manually",
        "education_found": bool(education),
        "experience_found": bool(experience),
    }
