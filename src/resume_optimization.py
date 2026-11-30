"""Session resume comparisons and evidence for a single historical posting."""

from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import islice

import numpy as np
import pandas as pd

from src.feature_extraction import extract_skills
from src.matching import prepare_candidate, skill_coverage
from src.recommendation import score_jobs
from src.resume_draft import FIELDS
from src.resume_profile import extract_resume_content


@dataclass(frozen=True)
class OriginalResume:
    """Keep the exact extracted text and the values initially shown in the editor."""

    text: str
    fields: tuple[tuple[str, str], ...]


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
    fields["skills"] = fields["skills"] or ", ".join(extract_skills(text))
    original = OriginalResume(text, tuple((field, fields[field]) for field in FIELDS))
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


def targeted_evidence(fields, target):
    """Locate confirmed target skills in existing resume text."""
    candidate = studio_candidate(fields)
    coverage = skill_coverage(candidate["skills"], target.skill_labels)
    matched = set(coverage["matched_skills"])
    sections = {}
    for field in ("summary", "education", "experience", "projects", "additional"):
        text = fields[field]
        found = sorted(matched.intersection(skill.casefold() for skill in extract_skills(text)))
        if found:
            examples = (
                line.strip() for line in text.splitlines()
                if matched.intersection(skill.casefold() for skill in extract_skills(line))
            )
            sections[field] = {"skills": found, "lines": list(islice(examples, 2))}
    return coverage, sections


class _SinglePostingMatcher:
    """Adapt one aligned sparse row to the same scoring API used by ranking."""

    def __init__(self, matcher, position):
        self.matcher = matcher
        self.position = position
        self.jobs = matcher.jobs.iloc[[position]]

    def score(self, candidate):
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
