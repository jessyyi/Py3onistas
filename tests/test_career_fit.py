"""Career analysis is reproducible and grounded in existing scored rows."""

import pandas as pd

from src.career_fit import analyze_career_fit
from src.recommendation import rank_job_categories


def fixture_data():
    scored = pd.DataFrame({"job_id": [1, 2, 3], "title": ["Analyst", "Engineer", "Researcher"],
                           "job_function": [["Data", "Engineering"], ["Engineering"], ["Data"]],
                           "skill_labels": [["Python", "SQL"], ["Python", "Cloud"], ["SQL", "Statistics"]],
                           "text_score": [.9, .8, .7]})
    links = scored[["job_id", "job_function"]].explode("job_function").rename(columns={"job_function": "category"})
    return scored, rank_job_categories(scored[["job_id", "text_score"]], links)


def test_complete_profile_and_categories():
    scored, paths = fixture_data()
    profile = {"skills": ["Python"], "education": "BS Computer Science", "experience": "Data analyst at Acme"}
    result = analyze_career_fit(profile, scored, paths, preferred="Data", source="Full historical dataset")
    assert result == analyze_career_fit(profile, scored, paths, preferred="Data", source="Full historical dataset")
    assert result["education"] == "BS Computer Science"
    assert result["experience"] == "Data analyst at Acme"
    assert [x["category"] for x in result["categories"]] == paths.category.tolist()
    assert result["transferable"] == ["python"]
    assert result["demand"]["python"] == 2
    assert result["demand"]["sql"] == 2
    assert result["unverified"][0] == "sql"
    assert result["categories"][0]["score"] == paths.iloc[0].category_score
    assert "Analyst" in result["categories"][0]["titles"]
    assert "Data" in result["suggestions"][0]


def test_skill_demand_counts_unique_jobs_across_overlapping_categories():
    scored, paths = fixture_data()
    result = analyze_career_fit({"skills": ["Python"]}, scored, paths)
    assert sum(result["demand"].values()) == 6
    assert "2 top historical postings" in result["suggestions"][0]


def test_incomplete_profile_and_empty_skills():
    scored, paths = fixture_data()
    result = analyze_career_fit({"skills": []}, scored, paths)
    assert not result["aligned"] and not result["transferable"]
    assert result["education"] == result["experience"] == ""
    assert any("education" in suggestion for suggestion in result["suggestions"])
    assert any("experience" in suggestion for suggestion in result["suggestions"])
    assert all(not x["matched"] for x in result["categories"])


def test_sample_and_full_labels_do_not_change_analysis():
    scored, paths = fixture_data()
    candidate = {"skills": ["Python"]}
    full = analyze_career_fit(candidate, scored, paths, source="Full historical dataset")
    sample = analyze_career_fit(candidate, scored, paths, source="Demonstration sample")
    assert full["categories"] == sample["categories"]
    assert full["source"] != sample["source"]


def test_zero_similarity_produces_no_unsupported_paths():
    scored, paths = fixture_data()
    scored["text_score"] = 0.0
    paths["category_score"] = 0.0
    result = analyze_career_fit({"skills": ["Python"]}, scored, paths)
    assert result["categories"] == []
    assert result["demand"] == {}
    assert result["domains"] == []
