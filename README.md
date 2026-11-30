# JobScope

JobScope is a historical U.S. job-market explorer and an interpretable, content-based career recommendation system. It was built by **Py3onistas** for NYU DS-GA 1007, Programming for Data Science (Fall 2026). Postings in this project are research records, not current vacancies. Matching scores measure relative relevance, not hiring probability or eligibility.

## Research questions and scope

1. **Market intelligence:** How do mentioned skills, posted pay, education, experience, and job characteristics vary across job functions, industries, and locations?
2. **Candidate-to-job matching:** How can declared candidate evidence and job descriptions be compared with transparent TF-IDF similarity and detected-skill coverage?
3. **Career discovery:** Which historical jobs and job-function categories rank highest for a profile, independently of the candidate's selected category?

These questions come from the [original proposal](docs/JobScope_Proposal_Final_English.docx). The implementation covers descriptive market analysis, Top-K matching, and independent category ranking. It does not verify professional licenses or other mandatory qualifications, and it does not implement the proposed location or work-arrangement preference filters in job ranking. The exploratory RQ3 category comparison has no separate human outcome evaluation.

## Website

[Open the JobScope website](https://jobscope-py3onistas.streamlit.app/). Its three pages are:

| Page | What it shows |
| --- | --- |
| Market Explorer | Filterable charts for the 119,055-posting historical research table when the verified compact market artifact is available. |
| Job Matching | Editable candidate evidence, TF-IDF, skill-only or fixed-weight hybrid ranking, historical job explanations, Career Fit Analysis, and independently ranked career categories. The page labels whether it uses the full index or the 500-posting demonstration sample. |
| Resume Studio | PDF, DOCX, or pasted-text extraction, a session draft, preview, and editable DOCX export. Resume Optimization compares edits and scores against a selected historical job. |

The supported [public Streamlit configuration](https://jobscope-py3onistas.streamlit.app/) uses the 500-posting demonstration sample for Job Matching and the compact 119,055-posting artifact for Market Explorer. Local full matching uses a separately provisioned, verified index. The imported resume, draft, target, and revision history remain in the user's Streamlit session. Explicitly listed resume skills remain in Studio, while matching uses recognized dictionary skills.

To try Resume Optimization, upload a synthetic or personal resume in your local Job Matching session and choose **Find Matching Jobs**. Open a historical job card and select **Tailor Resume for This Job**. Review the suggestions, edit the Studio draft, and use **Compare Matching Scores** to compare its Education, Experience, and detected Skills with the original Studio import. **Download Tailored Resume** exports the entire edited draft. If you already have a Studio draft, choosing a target keeps that draft and its original snapshot.

Tailored Suggestions rank complete resume bullets by overlap with the target's detected skills and point out measurements you already documented. **Optional Revisions** shows the current and proposed text for skill reordering, spelling, formatting, and duplicate heading cleanup. **Accept** updates the editable draft, **Keep Original** dismisses the proposal, and **Undo Last Accepted Revision** restores the prior field while it still matches the accepted edit.

The local benchmark for comparing both resume versions against one selected posting was **3.0 ms** in sample mode and **6.5 ms** in full mode. These were warm medians over 30 runs, excluding index loading, whole-pool ranking, and browser rendering. The [technical guide](docs/matching-deployment.md#resume-studio-and-targeted-optimization) explains the scoring inputs and parser limits.

## Architecture and repository map

The source LinkedIn tables are joined and cleaned by `scripts/prepare_data.py` and `src/data_processing.py`. `src/text_signals.py`, `src/feature_extraction.py`, and the market modules derive documented signals and summaries. `src/matching.py` and `src/recommendation.py` define the scoring and ranking rules. `src/matching_index.py` validates and loads the precomputed sparse TF-IDF index; normal application startup does not refit it. `src/career_fit.py` explains existing scored results. `src/resume_profile.py`, `src/resume_draft.py`, and `src/resume_studio.py` support the editor and DOCX export. `app.py` is the three-page interface; `streamlit_cloud.py` is the sample-first Community Cloud entry point.

| Location | Purpose |
| --- | --- |
| `notebooks/01_data_eda.ipynb` and `04_market_story.ipynb` | RQ1 exploration and the seven final market figures. |
| `notebooks/02_feature_extraction.ipynb` and `03_recommendation.ipynb` | Skill extraction review and matching baseline demonstrations. |
| `src/` and `scripts/` | Reusable analysis, scoring, evaluation, artifact validation, and build commands. |
| `tests/` | Synthetic fixtures and application integration tests. |
| `data/reference/`, `data/summary/`, `figures/final/`, `figures/evaluation/` | Reference material, aggregate outputs, and saved figures. |
| `data/raw/`, `data/processed/`, `data/app/` | Source and derived resources; see the data restrictions below. |
| `deployment/` and `docs/` | Version pins, artifact manifest, methods, evaluation findings, and deployment instructions. |

## Install and run

Use Python **3.12** from the repository root. The requirements file applies the compatibility constraints, including NumPy 1.26.4 and PyArrow 25.0.1.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python -m streamlit run app.py
```

The last verified Python 3.12 run passed **194 tests**. `app.py` loads the local full matching bundle only if its files, metadata, checksums, dimensions, and job IDs validate; otherwise Job Matching explicitly uses the 500-posting sample. To force that mode, run `JOBSCOPE_MATCHING_MODE=sample python -m streamlit run app.py`. To rehearse the sample-first Cloud entry point, run `python -m streamlit run streamlit_cloud.py`. Its full mode requires an approved public Release and `JOBSCOPE_CLOUD_FULL=1`; no such Release has been published. See [matching deployment and demonstration](docs/matching-deployment.md) for the artifact manifest, rollback, and resource limits.

The four notebooks require their documented local inputs. Place the source CSVs under `data/raw/` as described in [data/raw/README.md](data/raw/README.md), then run `python scripts/prepare_data.py --input data/raw/linkedin_kaggle --output data/processed` when the source is available. Open the notebooks with their working directory set to `notebooks/`, because their data paths start with `../data/`. Run notebook 01 before 04 to prepare cached signals. The seven saved RQ1 figures and their summary CSVs are already versioned; rebuilding the full dataset or TF-IDF index is unnecessary for an ordinary website run.

The evaluation script `python -m scripts.evaluate_jobscope_rankings` requires the three local `data/processed/annotation_batches/annotations_*.csv` files. Figure regeneration with `python -m scripts.analyze_evaluation_results` also requires local `data/processed/evaluation_results/*.csv`. Those judged files and derived evaluation CSVs are absent from Git, so a public clone can run the unit tests and inspect the saved figures and findings, but cannot regenerate the reported human evaluation metrics without the original reviewed annotation files.

See the [final submission reproducibility note](docs/submission_reproducibility.md) for the minimum evaluation inputs, exact commands, permission review, and the sample category-normalization comparison.

## Research findings

The [seven RQ1 summary tables](data/summary/rq1_takeaways.csv) and [final figures](figures/final/) report conditional shares and posted-pay comparisons. Among postings that name a numerical requirement, 34% of entry-level postings request at least three years of experience; the median is two years. Skill mentions differ by industry: Agile appears in 14% of the CS/IT group and Patient Care in 41% of Health care postings. Missing requirements are not treated as absent, multi-label categories can overlap, and salary comparisons use only comparable disclosed annual USD pay. These are descriptive results for the study data, not U.S. market-wide estimates.

The [evaluation findings](docs/evaluation_findings.md) cover **45 judged candidate-job pairs**, 15 for each of three synthetic profiles. All three annotators used AI-assisted initial ratings and reviewed them individually; the median label is a provisional reference, not independent blind human ground truth. All three agreed on 31 pairs (68.9%). Exact pairwise agreement ranged from 73.3% to 82.2%. NDCG@5 for TF-IDF versus hybrid was **0.798 vs 0.596** for Data Science, **0.516 vs 0.650** for Finance, and **0.463 vs 0.670** for Healthcare. Hybrid helped two evaluated profiles and hurt one. Skill-only NDCG@5 is unavailable for Data Science and Healthcare because their judged pools had incomplete skill rankings. The 45-pair design, AI-assisted judgments, and candidate-specific results do not support broad performance claims.

## Engineering evidence

The validated local market contains **119,055 unique job IDs** dated March 24 to April 20, 2024. The optimized sparse TF-IDF matrix has **119,055 rows × 383,799 features** in float32. The [saved benchmark metadata](docs/benchmarks/optimized_matching_metadata.json) records a 136.70 MiB optimized file and 216.79 MiB sparse arrays, versus 242.32 MiB and 324.96 MiB for the retained local float64 baseline. Mean text scoring across seven local profiles fell from 0.259 to 0.045 seconds; all seven exact Top-10 orders agreed, with maximum absolute score difference below `6.17e-8`. These are local observations, not Cloud latency guarantees. The original float64 matrix remains local and is not a deployment asset.

## Data provenance and limitations

The research source is [LinkedIn Job Postings (2023–2024) on Kaggle](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings). The Kaggle page lists CC BY-SA 4.0, but redistribution of posting-derived files or model artifacts also requires confirmation of rights in the underlying content. **Do not publish the eight-artifact Release or copy full posting data into another public location until that is resolved.** A compact market parquet and a 500-posting sample were committed earlier; their presence in repository history does not itself establish redistribution permission. The public app currently uses the compact market for Market Explorer and a labeled sample for Job Matching. The full matching bundle remains local.

Resume parsing is text based: scanned PDFs need OCR or pasted text. Resume Studio now retains complete recognized sections and places common secondary or clearly marked unsupported sections in an editable Additional Information field. Complex tables, columns, images, and ambiguous unlabeled headings may still require manual review; the DOCX export preserves text and section order, not source layout. The skill dictionary is incomplete. Career Fit Analysis describes observed historical posting evidence; unverified skills are not proven deficiencies. The website does not verify education, experience, licenses, or current vacancies. See [deployment limitations](docs/matching-deployment.md), [market methods](docs/market_eda.md), and [evaluation limitations](docs/evaluation_findings.md).

## Team contributions

- **Aileen:** data cleaning and integration, market analytics, RQ1 notebooks, summary tables, and figures.
- **Damir:** matching and recommendation methods and integration.
- **Jessy:** NLP skill extraction, evaluation, Resume Studio, Career Fit Analysis, website integration, and deployment preparation.

The [original proposal](docs/JobScope_Proposal_Final_English.docx), [market methods](docs/market_eda.md), [matching baseline](docs/MATCHING_BASELINE.md), and [evaluation findings](docs/evaluation_findings.md) provide the detailed record. Planning documents under `docs/` describe earlier intended work and should not be read as final evaluation evidence.
