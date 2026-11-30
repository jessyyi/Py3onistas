# Optimized matching integration

## Local demonstration

Use the existing `jessy-nlp` checkout. No build or optimization command is needed.

```sh
cd /Users/jessy/Documents/nyu/career/github_project/Py3onistas
python -m pip install -r requirements.txt -c deployment/matching-constraints.txt
python -m pytest -q
python -m streamlit run app.py
```

Open **Job Matching** in the unchanged three-page navigation. Its pool label should
show **Full historical dataset · 119,055 historical postings**. Enter `Python, SQL`
in Confirmed Skills, choose Hybrid and Top Jobs 10, then Find Matching Jobs.
Inspect skill coverage, unknown-skill fallback, and Alternative Career Paths.
Resume Studio and Market Explorer retain their existing navigation and design.

To demonstrate the sample without renaming or deleting local files:

```sh
JOBSCOPE_MATCHING_MODE=sample python -m streamlit run app.py
```

To demonstrate automatic fallback:

```sh
JOBSCOPE_MATCHING_DIR=/nonexistent/jobscope-index python -m streamlit run app.py
```

The warning explains the unavailable resource and the pool label explicitly says
Demonstration sample. Matching never loads raw/processed full data or fits the full
index, even if the legacy `JOBSCOPE_DATA_MODE=full` market option is present.
Only the small committed sample is fitted when full resources cannot be used.

## Artifact contract and caching

`src/matching_index.py` loads the eight files listed in `FILES`. It does not need
`tfidf_matrix.npz`, descriptions, or raw datasets. Validation checks metadata mode,
row/feature counts, nonzero counts, float32 CSR storage, finite nonnegative values,
L2 row normalization, shared source/market fingerprints, original-to-optimized
checksum linkage, runtime versions, and checksums of all five binary data assets.
The ordered job IDs must agree across matching jobs, the ID array, and market jobs.
The fitted vectorizer must have the expected contiguous vocabulary and finite IDF.
Raw-source fingerprints establish cross-artifact provenance; the raw source is
intentionally not needed or rehashed at runtime.

Streamlit resource caching shares one matcher rather than serializing/copying its
matrix on every rerun. The cache key includes the resolved directory, all file
sizes and nanosecond modification/change times, and all three metadata hashes.
Checksums run on cold loads or invalidation. Deploy immutable bundles and restart
workers on upgrades; concurrent file replacement is unsupported and changes during
loading are rejected. Treat the shared job table and vectorizer as read-only.
Scoring produces only a length-N dense score vector, never a dense job-feature
matrix. Float32 dot products are returned as float64 scores for compatibility with
the existing hybrid calculation. Default hybrid weighting remains 0.5/0.5;
unknown skill evidence uses text alone. Existing ranking and career aggregation
functions are unchanged.

## Versioned deployment

Preferred delivery is a project-controlled GitHub Release. The optimized matrix is
136.70 MiB (216.79 MiB for its sparse arrays in memory), exceeding ordinary Git's
single-file limit but fitting GitHub's release asset limit of under 2 GiB per file.
See [GitHub release documentation](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).
The connected GitHub repository lookup reported `jessyyi/Py3onistas` as public on
November 29, 2026. Public release assets would therefore expose the data publicly.
The README identifies Kaggle as the dataset source but does not establish
redistribution rights. A maintainer must verify the source license, terms, and
permission for distributing these derived resources before publishing. Until then,
use existing authorized local resources or deploy the demonstration sample.
No release was created and no files were uploaded by this integration.

`deployment/matching-release.json` is the reviewed trust anchor: a proposed immutable
release tag `matching-2024-v1`, a fixed project repository, and SHA-256 digests for
all eight current artifacts, including metadata. It is not a claim that the release
already exists. Do not replace these assets in place; changes require a new tag,
new reviewed hashes, and matching runtime constraints. The original float64 matrix,
raw datasets, test bundles, and credentials must never be release assets or commits.
Publish only the eight manifest entries after redistribution and code review.

Once the approved release exists, install at deployment/build time:

```sh
python scripts/fetch_matching_artifacts.py --destination data/releases/matching-2024-v1
JOBSCOPE_MATCHING_DIR="$PWD/data/releases/matching-2024-v1" python -m streamlit run app.py
```

The installer requires GitHub CLI (`gh`). It uses the CLI's existing authentication
for private repositories; configure credentials in the hosting secret store, never
in code or URLs. A deployment must be able to access the release using its own
identity. Download failure leaves the destination absent; checksum failure prevents
promotion. All eight files are verified against the checked-in manifest before the
staging directory is atomically renamed. Existing destinations are never overwritten.
The app performs no network requests or release downloads. Roll back by selecting a
previous immutable bundle and restarting the app.

Local artifact directories are trusted inputs. Checksums alone do not authenticate
an attacker-controlled manifest. Install only from this reviewed project manifest
and restrict write access to the artifact directory. Joblib can execute code during
loading, so never accept user-supplied model files or manifests. See
[scikit-learn model persistence](https://scikit-learn.org/1.4/model_persistence.html).
Use Python 3.11 or 3.12 and `deployment/matching-constraints.txt` with the main
requirements to reproduce the recorded numerical-library versions. An incompatible
runtime rejects full matching before deserializing the model and falls back to sample.

## Validation and limitations

The original 115 tests remain intact. New synthetic bundles test missing files,
invalid metadata, checksums before deserialization, runtime mismatch, matrix and ID
alignment, vectorizer configuration, cache invalidation, text scores, exact top-10
rankings, missing skill fallback, full/sample selection, sample UI submission, and
download verification. All tests run without the historical dataset.

A separate local check loaded the existing full artifacts without refitting, reused
the cached object, and compared seven profiles (five domains, empty and out-of-vocabulary)
against the retained float64 index. All exact top-10 orders agreed; maximum absolute
error was 6.166188809553219e-08. Initial validated load took approximately 2.34 seconds;
observed text scoring took 0.035–0.082 seconds per profile on this machine. These are
integration observations, not changes to research evaluation labels or metrics.

Float32 can reorder sufficiently close scores on untested profiles; the sort rules
remain score descending then job ID ascending. Full structured metadata omits original
job descriptions, so the existing description panel reports Description unavailable.
Full matching requires more memory than the 216.79 MiB sparse arrays alone: pandas,
vocabulary, query results, and concurrent user scoring also consume memory. Measure
peak memory on the target host before choosing its capacity. Skill scoring and career
aggregation still run across the full pool and can dominate text scoring latency.
The live Release upload/download path awaits an authorized published release; integrity
verification is covered with synthetic fixtures. Local Streamlit AppTest checks do not
replace a browser review on the deployment host.

## Career Fit Analysis

After a candidate submits a profile, the matching page reuses the existing category
ranking and scored historical jobs. It displays confirmed education, experience and
skills; up to five categories with positive text similarity; representative titles;
observed skill overlap and unverified labels; a skill-demand chart; and prioritized
suggestions. All displayed category scores are the existing category text-similarity
means, not hiring probabilities. Missing education, experience or skills remain
unknown, not disqualifying. Category labels are historical posting labels, not claims
about a candidate's professional background. If text similarity is zero for every
category, no career path is recommended. No new NLP processing or matching fit occurs.

## Submission review

Run the full suite and both UI modes before submission:

```sh
python -m pytest -q
python -m streamlit run app.py
JOBSCOPE_MATCHING_MODE=sample python -m streamlit run app.py
JOBSCOPE_MATCHING_DIR=/nonexistent/jobscope-index python -m streamlit run app.py
```

Verify the pool label and Career Fit Analysis after entering confirmed skills and
selecting Find Matching Jobs. To roll back an approved release, point
`JOBSCOPE_MATCHING_DIR` at the previous verified immutable bundle and restart.
The Release tag in the manifest is proposed; artifact publication depends on
redistribution permission and review.
