"""Session resume comparisons and evidence for a single historical posting."""

from dataclasses import dataclass
from difflib import SequenceMatcher
import re

import numpy as np
import pandas as pd

from src.feature_extraction import extract_skills
from src.matching import prepare_candidate
from src.recommendation import score_jobs
from src.resume_draft import FIELDS
from src.resume_profile import extract_resume_content
from src.resume_revisions import BULLET, reflow_bullets
from src.resume_studio import SECTION_TITLES


@dataclass(frozen=True)
class OriginalResume:
    """Keep the exact extracted text and the values initially shown in the editor."""

    text: str
    fields: tuple[tuple[str, str], ...]
    inferred_skills: str = ""


@dataclass(frozen=True)
class TargetJob:
    """Identify an aligned posting in the version of the index used to rank it."""

    job_id: str
    title: str
    dataset_mode: str
    index_version: tuple | str
    position: int
    skill_labels: tuple[str, ...]
    has_description: bool


def studio_import(text):
    """Prepare the complete editable fields and separate immutable original."""
    fields = extract_resume_content(text)
    fields["links"] = " | ".join(fields["links"])
    inferred_skills = "" if fields["skills"] else ", ".join(extract_skills(text))
    fields["skills"] = fields["skills"] or inferred_skills
    original = OriginalResume(text, tuple((field, fields[field]) for field in FIELDS), inferred_skills)
    return fields, original


def studio_candidate(fields):
    """Use the same confirmed fields as the existing Studio-to-Matching transfer."""
    return prepare_candidate(", ".join(extract_skills(fields["skills"])),
                             fields["education"], fields["experience"])


def resume_changes(original, edited):
    """Describe section changes with deterministic line-by-line before/after text."""
    labels = {"summary": "Professional Summary", "additional": "Additional Information",
              "name": "Full Name", "links": "LinkedIn / Portfolio"}
    changes = []
    for field, text in original.fields:
        before, after = text.splitlines(), edited[field].splitlines()
        matcher = SequenceMatcher(None, before, after, autojunk=False)
        for tag, first, last, edited_first, edited_last in matcher.get_opcodes():
            if tag != "equal":
                changes.append({
                    "Section": labels.get(field, field.title()),
                    "Change": {"insert": "Added", "delete": "Removed", "replace": "Modified"}[tag],
                    "Original": "\n".join(before[first:last]),
                    "Edited": "\n".join(after[edited_first:edited_last]),
                })
    return changes


def target_from_job(job, source, matcher):
    """Capture the posting selected from the rendered recommendations."""
    description = job.get("description")
    return TargetJob(
        job_id=str(job["job_id"]), title=str(job["title"]), dataset_mode=source,
        index_version=matcher.index_version,
        position=int(matcher.jobs.index.get_loc(job.name)),
        skill_labels=tuple(job["skill_labels"]),
        has_description=isinstance(description, str) and bool(description.strip()),
    )


def target_is_current(target, matcher, source):
    """Detect changes to the dataset, index version, or aligned posting."""
    return (source == target.dataset_mode and matcher.index_version == target.index_version
            and 0 <= target.position < len(matcher.jobs)
            and str(matcher.jobs.iloc[target.position]["job_id"]) == target.job_id)


_MEASURE = re.compile(
    r"(?<![\w.])(?:[$€£]\s*\d[\d,.]*(?:\s?(?:[kmb]|million|billion)\b)?"
    r"|\d[\d,.]*\s?(?:%|percent\b|[x×](?!\w)|bps\b|percentage points?\b)"
    r"|\d[\d,.]*(?:[kmb]|\s(?:thousand|million|billion))?\+?\s+"
    r"(?:seconds?|minutes?|hours?|days?|weeks?|months?|records?|claims?|patients?|members?|"
    r"providers?|hospitals?|cases?|visits?|rows?|datasets?|files?|reports?|dashboards?|"
    r"clients?|users?|participants?|stakeholders?|teams?|studies?|cohorts?|projects?|models?|queries?)(?!\w))",
    re.I,
)
_USAGE = re.compile(
    r"\b(?:used|using|applied|analy[sz]\w*|develop\w*|build\w*|built|creat\w*|designed|"
    r"implement\w*|automated|queried|wrote|programmed|modeled|modelled|evaluated|processed|"
    r"cleaned|validated|visualized|leveraged|measured|delivered|produced|performed|"
    r"completed|coursework|conducted|researched|managed|reduced|increased|improved|"
    r"maintained|prepared|worked|integrated|generated|forecast\w*|estimated|compared|"
    r"supported|assisted|simulated|optimized|tested|reported)\b", re.I,
)
_ASPIRATIONAL = re.compile(
    r"\b(?:no|not|never|without|seeking|plan(?:ned)? to (?:use|learn)|"
    r"will learn|want to learn|learning to|interested in learning|"
    r"familiar with|self[- ]studying)\b", re.I,
)


@dataclass(frozen=True)
class EvidenceBullet:
    """A complete quoted bullet with detected target skills and existing measures."""

    field: str
    text: str
    skills: tuple[str, ...]
    measures: tuple[str, ...]


def has_explicit_skill_list(fields, original):
    """Keep untouched import guesses distinct from text listed in the resume."""
    current = re.sub(r"\s+", "", fields["skills"]).casefold()
    inferred = re.sub(r"\s+", "", original.inferred_skills).casefold() if original else ""
    return bool(current) and current != inferred


def targeted_evidence(fields, target, *, explicit_skills=True):
    """Separate listed skills, evidence from resume bullets, and unverified labels."""
    labels = {label.strip().casefold() for label in target.skill_labels if label.strip()}
    listed = set()
    if explicit_skills:
        for item in re.split(r"[,;|\n]", fields["skills"]):
            bullet = BULLET.fullmatch(item)
            item = (bullet["body"] if bullet else item).strip()
            if not _ASPIRATIONAL.search(item):
                listed.add(item.casefold())
                listed.update(skill.casefold() for skill in extract_skills(item))
    listed_matches = listed & labels
    demonstrated = set()
    work = []
    seen = set()
    anchors = {block["text"].split("\n", 1)[0].strip()
               for block in fields.get("section_blocks", [])}
    for field in ("experience", "projects", "education"):
        for raw in reflow_bullets(fields[field], anchors=anchors):
            line = raw.strip()
            bullet = BULLET.fullmatch(line)
            body = bullet["body"] if bullet else line
            if not _USAGE.search(body) or _ASPIRATIONAL.search(body):
                continue
            detected = {skill.casefold() for skill in extract_skills(body)}
            demonstrated.update(detected)
            matched = tuple(sorted(detected & labels))
            identity = " ".join(body.casefold().split())
            if matched and identity not in seen:
                measures = tuple(dict.fromkeys(match[0] for match in _MEASURE.finditer(body)))
                work.append(EvidenceBullet(field, line, matched, measures))
                seen.add(identity)
    work.sort(key=lambda item: (-len(item.skills), -bool(item.measures)))
    return {
        "listed_matches": sorted(listed_matches),
        "demonstrated": sorted(demonstrated & labels),
        "unverified": sorted(labels - listed_matches - demonstrated),
        "bullets": work[:3],
    }


def evidence_action(bullet):
    """Suggest a concrete presentation edit using only the evidence in the bullet."""
    skills = ", ".join(bullet.skills)
    section = SECTION_TITLES[bullet.field]
    if bullet.measures:
        measures = ", ".join(bullet.measures)
        return (f"Bring this {section} evidence forward for the target's {skills} labels. "
                f"Keep the existing measure ({measures}) attached to the work it describes.")
    action = {
        "experience": "Move this bullet ahead of duties with less overlap within the same role.",
        "projects": "Put this method next to the project deliverable it supported, if the draft identifies one.",
        "education": "Keep this example under the coursework or research where you used the skill.",
    }
    return f"This {section} evidence connects your work to {skills}. {action[bullet.field]}"


class _SinglePostingMatcher:
    """Adapt one aligned sparse row to the same scoring API used by ranking."""

    def __init__(self, matcher, position):
        """Retain a matcher and select one posting without refitting its model.

        Args:
            matcher: Fitted matcher exposing jobs and score_row.
            position: Integer row position shared by jobs and the job vectors.

        Raises:
            IndexError: If position is outside the job table.
        """
        self.matcher = matcher
        self.position = position
        self.jobs = matcher.jobs.iloc[[position]]

    def score(self, candidate):
        """Delegate candidate scoring to the selected row without caching results.

        Args:
            candidate: Declared profile fields accepted by matcher.score_row.

        Returns:
            A one-element NumPy array containing the posting's text score,
            computed with the underlying matcher's existing scoring method.
        """
        return np.array([self.matcher.score_row(candidate, self.position)])


def compare_matching_scores(target, matcher, source, original_candidate, edited_candidate):
    """Score both versions on one posting using the existing hybrid and fallback."""
    if not target_is_current(target, matcher, source):
        raise ValueError("This target is unavailable in the current matching index. Select it again in Job Matching.")
    row_matcher = _SinglePostingMatcher(matcher, target.position)
    results = []
    for candidate in (original_candidate, edited_candidate):
        row = score_jobs(candidate, row_matcher.jobs, matcher=row_matcher,
                         skills_column="skill_labels").iloc[0]
        results.append({
            name: None if pd.isna(row[name]) else float(row[name])
            for name in ("text_score", "skill_score", "hybrid_score")
        } | {"matched": tuple(row["matched_skills"]), "unverified": tuple(row["unverified_skills"])})
    before, after = results
    return {
        "before": before,
        "after": after,
        "added": sorted(set(after["matched"]) - set(before["matched"])),
        "removed": sorted(set(before["matched"]) - set(after["matched"])),
    }


def format_score(score, *, signed=False):
    """Display missing, positive, negative, and effectively unchanged values."""
    if score is None:
        return "Unavailable"
    if signed and abs(score) >= 0.00005:
        return f"{score:+.4f}"
    return f"{0.0 if signed else score:.4f}"
