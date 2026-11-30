"""Deterministic career fit explanations from existing scored historical jobs."""

from collections import Counter, defaultdict

import pandas as pd


def _labels(value):
    if isinstance(value, (list, tuple)):
        return sorted({str(item).strip().casefold() for item in value if str(item).strip()})
    return []


def analyze_career_fit(candidate, scored, paths, *, preferred="All", source="Demonstration sample"):
    """Summarize observed evidence without inferring missing candidate qualifications."""
    skills = sorted({s.strip() for s in candidate.get("skills", []) if s.strip()}, key=str.casefold)
    confirmed = {s.casefold() for s in skills}
    categories = []
    unique_relevant = {}
    matched_across = defaultdict(set)
    for row in paths.loc[paths["category_score"] > 0].head(5).itertuples(index=False):
        category = str(row.category)
        mask = scored["job_function"].map(lambda value: category in value if isinstance(value, (list, tuple)) else False)
        relevant = scored.loc[mask & scored["text_score"].gt(0)].sort_values(
            ["text_score", "job_id"], ascending=[False, True]).head(5)
        observed = Counter(skill for value in relevant.get("skill_labels", []) for skill in _labels(value))
        for job_id, labels in zip(relevant["job_id"], relevant["skill_labels"]):
            unique_relevant.setdefault(job_id, labels)
        for skill in observed:
            if skill in confirmed:
                matched_across[skill].add(category)
        aligned = sorted(confirmed & observed.keys())
        gaps = sorted(observed.keys() - confirmed, key=lambda skill: (-observed[skill], skill))
        titles = list(dict.fromkeys(str(title) for title in relevant["title"].dropna()))[:3]
        explanation = (f"Top historical postings in {category} share confirmed skills: {', '.join(aligned[:3])}."
                       if aligned else f"Top historical postings in {category} have text similarity with the supplied profile; no skill overlap was verified.")
        categories.append({"category": category, "score": float(row.category_score),
                           "titles": titles, "matched": aligned, "gaps": gaps[:5],
                           "explanation": explanation, "jobs_used": len(relevant)})
    demand = Counter(skill for labels in unique_relevant.values() for skill in _labels(labels))
    aligned = sorted((skill for skill in demand if skill in confirmed), key=lambda skill: (-demand[skill], skill))
    unverified = sorted((skill for skill in demand if skill not in confirmed), key=lambda skill: (-demand[skill], skill))
    transferable = sorted((skill for skill, groups in matched_across.items() if len(groups) > 1),
                          key=lambda skill: (-len(matched_across[skill]), skill))
    direction = preferred if preferred != "All" else (categories[0]["category"] if categories else "the recommended paths")
    suggestions = [f"Verify and, if relevant, develop {skill}: it appears in {demand[skill]} top historical postings across recommended paths toward {direction}."
                   for skill in unverified[:3]]
    if not candidate.get("education", "").strip():
        suggestions.append("Clarify education and major in the resume if applicable; this profile has no confirmed education details.")
    if not candidate.get("experience", "").strip():
        suggestions.append("Clarify documented professional experience and relevant projects if applicable.")
    if not suggestions:
        suggestions.append("Keep the resume specific about where and how the confirmed skills were used.")
    return {"education": candidate.get("education", "").strip(),
            "experience": candidate.get("experience", "").strip(), "skills": skills,
            "domains": [item["category"] for item in categories if item["matched"]],
            "categories": categories, "aligned": aligned, "transferable": transferable,
            "unverified": unverified, "demand": demand, "suggestions": suggestions,
            "preferred": preferred, "source": source}
