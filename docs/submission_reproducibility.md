# Final submission reproducibility note

Run commands from the repository root with Python 3.12 and `requirements.txt` installed.

## Category normalization audit

The committed 500-posting sample has 271 semicolon-separated `job_function` cells. Previously the website treated each whole cell as one category. The corrected loader splits semicolons, trims blanks, and deduplicates labels in strings, serialized lists, Python lists, and NumPy arrays. The same normalization is used by Market Explorer, preferred-function filtering, Career Discovery, and Career Fit Analysis. It changes category interpretation, not job IDs, TF-IDF scores, hybrid weights, or ranking formulas.

| Check | Before | After |
| --- | ---: | ---: |
| Sample unique job IDs | 500 | 500 |
| Sample distinct displayed job functions | 83, including compound labels | 35 individual labels |
| Sample Information Technology postings | 42 | 98 |
| Sample Engineering postings | 6 | 50 |
| Sample Sales postings | 9 | 91 |
| Sample Finance postings | 1 | 41 |
| Full market unique job IDs | 119,055 | 119,055 |
| Full market distinct job functions | 35 | 35 |

For an illustrative Data Analyst profile (`Python`, `SQL`, `Data Analysis`; BS Computer Science; Data analyst experience), the sample RQ3 top five changed from Information Technology, `Engineering; Information Technology`, `Analyst; Engineering; Research`, `Analyst; Information Technology; Research`, and `Accounting/Auditing; Administrative; Finance` to Information Technology, Engineering, Research, Analyst, and Sales. The Information Technology category score changed from 0.244777 to 0.253236 because its correctly linked job pool grew from 42 to 98. The full market parquet already contained individual category arrays; its 35 category counts did not change. Full-mode recommendation scores were not recomputed for this audit. Existing RQ1 saved figures and tables were not overwritten, and the evaluation CSV files were byte-identical after the correction.

## Evaluation inputs and commands

The local files are:

- `data/processed/annotation_batches/annotations_{jessy,aileen,damir}.csv` (45 rows each). The evaluation command uses `candidate_id`, `job_id`, `relevance_score`, and the synthetic `candidate_skills`, `candidate_education`, and `candidate_experience` fields. These files also contain original posting descriptions and annotator notes; do **not** add the original files to Git.
- `data/sample/sample_jobs.csv` (tracked). The evaluation script fits its fixed baseline on this 500-posting sample, then scores the 15 judged jobs per synthetic profile.
- `data/processed/evaluation_results/provisional_consensus.csv` and `ranked_judged_jobs.csv` (local, ignored). For independent metric recalculation, the minimum fields are `candidate_id`, `job_id`, the three annotator scores, and, for each method, ordered `job_id` and `rank`. Posting titles, descriptions, notes, and raw candidate prose are unnecessary for that calculation.

With the three original local annotation files in place, regenerate the reported metrics and saved local CSVs:

```sh
python -m scripts.evaluate_jobscope_rankings
```

This prints three-way and pairwise agreement, Precision@5, and NDCG@5, and writes to `data/processed/evaluation_results/`. To regenerate the evaluation figures using those outputs:

```sh
python -m scripts.analyze_evaluation_results
```

The public repository omits the annotation and derived evaluation CSVs, so a fresh clone cannot run those two commands to completion. The three annotation CSVs must first be supplied privately by their owners. A permission-reviewed, stripped input set containing only anonymized pair keys, the three ordinal labels, and ordered rankings could support a separate metric-only reproduction package. Do not assume the current source job IDs or candidate prose are cleared for public redistribution. A private course submission can include only material authorized under the course's access controls and the underlying data rights; review it before transfer. No such package was added in this audit.

The local reproduction produced 31/45 unanimous pairs (68.9%). Jessy–Aileen, Jessy–Damir, and Aileen–Damir exact agreement was 73.3%, 82.2%, and 82.2%; quadratic weighted kappa was 0.750, 0.800, and 0.816. The nine Precision@5 and NDCG@5 rows matched `docs/evaluation_findings.md`; unavailable skill-only rows remained unavailable. The generated consensus, comparison, and ranked-job CSV SHA-256 hashes were unchanged from their pre-run values. No annotation labels or reported metrics were edited.
