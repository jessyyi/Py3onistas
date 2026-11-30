"""Conservative, reviewable text revisions for Resume Studio."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

from src.feature_extraction import extract_skills
from src.resume_profile import _heading
from src.resume_studio import SECTION_TITLES


BULLET = re.compile(r"^\s*(?P<marker>[•●▪◦‣\uf0b7]|(?:[*\-–—]|\d{1,2}[.)])(?=\s))\s*(?P<body>\S.*)$")
_DATES = re.compile(r"\b(?:19|20)\d{2}\s*(?:[-–—]|to)\s*(?:(?:[A-Za-z]+\.?\s+)?(?:19|20)\d{2}|present)\b", re.I)
_ADDRESS = re.compile(r"\S+(?:@|://)\S+|\bwww\.\S+", re.I)
_TYPOS = {
    "acheived": "achieved", "analtyics": "analytics", "recieved": "received",
    "responsiblities": "responsibilities", "seperately": "separately",
    "statstical": "statistical", "sucessfully": "successfully",
}
_TYPO_PATTERN = re.compile(r"(?<![\w./@-])(" + "|".join(_TYPOS) + r")(?![\w/@-]|\.\w)")
_SKILL_GROUP_NAMES = {"tools", "software", "platforms", "languages", "programming languages",
                      "methods", "technical skills", "analytical skills"}


@dataclass(frozen=True)
class Revision:
    """An optional field-level edit tied to the exact text it would replace."""

    field: str
    title: str
    before: str
    after: str

    @property
    def key(self):
        return sha256(repr((self.field, self.title, self.before, self.after)).encode()).hexdigest()


def reflow_bullets(text, *, anchors=()):
    """Join probable PDF wraps within bullets while retaining blank lines and headings."""
    output = []
    in_bullet = False
    for raw in text.splitlines():
        line = raw.strip()
        if BULLET.fullmatch(raw):
            output.append(raw)
            in_bullet = True
            continue
        structural = (not line or line in anchors or _heading(line, studio=True) or
                      " | " in line or " — " in line or " – " in line or
                      (_DATES.search(line) and not line[:1].islower() and len(line.split()) <= 8) or
                      line.endswith(":") or
                      (line.isupper() and len(line.split()) > 1) or
                      (line.istitle() and len(line.split()) <= 7))
        if in_bullet and not structural:
            # Indentation or a sentence continuing in lower case can disambiguate
            # a wrap after a full stop. Otherwise preserve the original boundary.
            previous = output[-1].rstrip()
            if raw[:1].isspace() or line[0].islower() or line[0].isdigit() or not previous.endswith((".", "!", "?")):
                output[-1] = previous + " " + line
                continue
        output.append(raw)
        in_bullet = False
    return output


def _skill_reorder(text, target_skills):
    """Move existing target entries first in a plain list, retaining all entries."""
    if not target_skills or not text.strip():
        return text
    lines = text.splitlines()
    marker = ""
    if len(lines) == 1 and re.search(r"[,;]", text):
        if "," in text and ";" in text:
            return text
        delimiter = ";" if ";" in text else ","
        entries = [entry.strip() for entry in text.split(delimiter)]
        joiner = delimiter + " "
    elif len(lines) > 1:
        bullets = [BULLET.fullmatch(line) for line in lines]
        if all(bullets) and len({match["marker"] for match in bullets}) == 1:
            marker = bullets[0]["marker"] + " "
            entries = [match["body"] for match in bullets]
        elif not any(bullets):
            entries = [line.strip() for line in lines]
        else:
            return text
        joiner = "\n"
    else:
        return text
    if any(not entry or len(entry.split()) > 8 or re.search(r"[:,;|()[\]•]", entry)
           or re.search(r"\b(?:no|not|never|without|learning)\b", entry, re.I)
           or entry.casefold() in _SKILL_GROUP_NAMES or _heading(entry, studio=True) for entry in entries):
        return text
    prioritized = sorted(entries, key=lambda entry: not (
        entry.casefold() in target_skills
        or target_skills.intersection(skill.casefold() for skill in extract_skills(entry))
    ))
    return joiner.join(marker + entry for entry in prioritized) if prioritized != entries else text


def _spellcheck(text, anchors):
    """Replace a small allowlist of clear typos, excluding addresses and anchors."""
    lines = []
    for line in text.splitlines():
        if line.strip() not in anchors and not _heading(line, studio=True):
            spans = re.split(r"(\S+(?:@|://)\S+|\bwww\.\S+)", line, flags=re.I)
            line = "".join(part if _ADDRESS.fullmatch(part) else
                           _TYPO_PATTERN.sub(lambda match: _TYPOS[match[0]], part) for part in spans)
        lines.append(line)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def _format_text(text, anchors, *, reflow):
    """Normalize bullet markers and whitespace while preserving paragraph breaks."""
    lines = reflow_bullets(text, anchors=anchors) if reflow else text.splitlines()
    output = []
    for raw in lines:
        if raw.strip() in anchors:
            output.append(raw)
            continue
        line = re.sub(r"[ \t\u00a0]+", " ", raw.strip())
        bullet = BULLET.fullmatch(line)
        if bullet and not bullet["marker"][0].isdigit():
            line = "- " + bullet["body"]
        output.append(line)
    return "\n".join(output).strip()


def proposed_revisions(fields, *, target_skills=(), explicit_skills=True):
    """Offer minimal wording-safe edits that users can review independently."""
    proposals = []
    grouped = defaultdict(list)
    for block in fields.get("section_blocks", []):
        first_line = block["text"].split("\n", 1)[0].strip()
        if first_line:
            grouped[block["field"]].append(first_line)
    counts = Counter(block["field"] for block in fields.get("section_blocks", []))
    target_skills = {label.strip().casefold() for label in target_skills}
    for field, heading in SECTION_TITLES.items():
        text = fields[field]
        if not text.strip():
            continue
        anchors = set(grouped[field]) if counts[field] > 1 else set()
        if field == "skills" and explicit_skills and counts[field] <= 1:
            proposals.append(Revision(field, "Put target skills first", text, _skill_reorder(text, target_skills)))
        if field != "skills":
            proposals.append(Revision(field, "Correct clear spelling errors", text, _spellcheck(text, anchors)))
        proposals.append(Revision(field, "Normalize spacing and bullets", text,
                                  _format_text(text, anchors, reflow=field != "skills")))
        # Only remove the leading copy of the title generated by the exporter.
        # Keep distinct subsection titles and later anchors for interleaved blocks.
        lines = text.splitlines()
        first_body = next((i for i, line in enumerate(lines) if line.strip()), len(lines))
        rest = first_body
        while rest < len(lines) and lines[rest].strip(" :.—–-").casefold() == heading.casefold():
            rest += 1
        if rest > first_body:
            proposals.append(Revision(field, "Remove duplicated section heading", text,
                                      "\n".join(lines[:first_body] + lines[rest:]).lstrip("\n")))
    return [proposal for proposal in proposals if proposal.after != proposal.before]
