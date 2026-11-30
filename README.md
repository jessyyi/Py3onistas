
# JobScope

**Job Market Intelligence & Personalized Career Recommendation System**

NYU DS-GA 1007 — Programming for Data Science, Fall 2026

**Team:** Py3onistas  
**Members:** Jessy, Aileen, Damir

## Project Overview

JobScope analyzes historical U.S. job postings and develops an interpretable content-based recommendation system.

## Research Questions

1. Job Market Intelligence
2. Candidate–Job Matching
3. Personalized Job and Career Category Recommendation

## Methodology

- Data cleaning and exploratory analysis
- Skill extraction and TF-IDF
- Cosine similarity and hybrid matching
- Top-K job recommendations
- Career category discovery
- Human relevance evaluation

## Dataset

LinkedIn Job Postings (2023–2024), available on Kaggle.

## Team Responsibilities

- Damir: Matching, Recommendation, Integration
- Aileen: Data Engineering, Market Analytics
- Jessy: NLP, Feature Extraction, Evaluation

## Website and local demo

The Streamlit website has Market Explorer, Job Matching, and Resume Studio pages.
Job Matching uses the validated precomputed full index when its eight resources are
available and compatible; otherwise it labels and uses the demonstration sample.
After matching, Career Fit Analysis summarizes confirmed profile details and
historical posting evidence. Matching scores are relevance signals, not hiring
probabilities or current openings. Resume Studio extracts an editable draft from
pasted text or a text-based PDF/DOCX, opens its preview, and offers a Word download.
The current local suite has **168 passing tests**. Browser validation confirmed
cross-page resume draft preservation and opened the exported DOCX against a
complete synthetic resume.

```sh
python -m pip install -r requirements.txt -c deployment/matching-constraints.txt
python -m streamlit run app.py
```

See [matching deployment and demonstration](docs/matching-deployment.md) for artifact
installation, sample mode, integrity checks, permissions, and rollback.
