"""Regression checks for web helper behavior using synthetic labels."""

import pandas as pd
import numpy as np

from app import counts, label_options, subset, to_labels
from src.app_data import normalize_labels
from src.market_filters import filter_labels, label_counts
from src.recommendation import rank_job_categories
from src.career_fit import analyze_career_fit


def test_to_labels_parses_csv_list_and_plain_text():
    assert to_labels("['Data Science', 'Finance']") == ["Data Science", "Finance"]
    assert to_labels("Python") == ["Python"]
    assert to_labels(None) == []


def test_multilabel_filters_and_counts():
    jobs = pd.DataFrame({
        "job_id": [1, 2],
        "job_function": [["Data Science", "Finance"], ["Finance"]],
        "skill_labels": [["Python", "SQL"], ["SQL"]],
    })
    assert len(subset(jobs, "job_function", "Data Science")) == 1
    assert counts(jobs, "skill_labels").loc["SQL"] == 2


def test_shared_multilabel_normalization():
    expected = ["Analyst", "Finance"]
    values = [" Analyst ; Finance; Analyst ; ", "['Analyst', 'Finance', 'Analyst']",
              ["Analyst; Finance", "", "Analyst"], np.array(["Analyst", "Finance", "Analyst"])]
    for value in values:
        assert normalize_labels(value) == expected
        assert to_labels(value) == expected
    assert normalize_labels(None) == []
    assert normalize_labels(np.array([])) == []


def test_normalized_categories_flow_through_filters_and_career_analysis():
    jobs = pd.DataFrame({
        "job_id": [1, 2], "title": ["Analyst", "Finance Analyst"],
        "job_function": [to_labels("Analyst; Finance; Analyst"), to_labels("Finance")],
        "skill_labels": [["SQL"], ["Excel"]], "text_score": [.8, .6],
    })
    assert label_options(jobs, "job_function") == ["Analyst", "Finance"]
    assert label_counts(jobs, "job_function").to_dict() == {"Finance": 2, "Analyst": 1}
    assert filter_labels(jobs, "job_function", specific="Analyst", kind="role").job_id.tolist() == [1]
    assert subset(jobs, "job_function", "Finance").job_id.tolist() == [1, 2]
    links = jobs[["job_id", "job_function"]].explode("job_function").rename(columns={"job_function": "category"})
    paths = rank_job_categories(jobs[["job_id", "text_score"]], links, m=5)
    assert paths.set_index("category").loc["Finance", "jobs_available"] == 2
    analysis = analyze_career_fit({"skills": ["SQL"], "education": "", "experience": ""},
                                  jobs, paths)
    assert {item["category"] for item in analysis["categories"]} == {"Analyst", "Finance"}
