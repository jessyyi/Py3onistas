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

The page displays a plain sample-mode notice, and the pool label explicitly says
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

The final Python 3.12 suite has **194 passing tests** and can run without the
local matching bundle. It covers artifact integrity, exact top-10 comparison on
synthetic indexes, skill fallback, full and sample selection, category and skill
aggregation, matching score comparisons, and the Studio editor and DOCX export.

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
The skill-demand chart counts unique job IDs across the recommended categories, so a
posting with several category labels contributes once per detected skill. Resume
Studio preserves the wording of explicitly listed skills, including terms outside
the matching dictionary; only detected dictionary skills transfer into matching.

## Resume Studio and targeted optimization

Studio imports text from a text-based PDF, DOCX paragraphs, or pasted input. It
keeps complete education, experience, project, and skill sections, including the
original order of interleaved sections. Common secondary sections such as awards,
certifications, and activities go into Additional Information. The editor, preview,
and DOCX export use the same ordering metadata. Scans need OCR or pasted text.
Complex columns, tables, headers, text boxes, and ambiguous headings may require
manual cleanup. The Word templates lay out the text in a single column.

**Tailor Resume for This Job** opens Studio with the selected historical posting.
The original import and its extracted fields, the editable draft, the target, and
revision history live in the current Streamlit session. A target change preserves
existing edits. **Start New Resume** clears the resume and optimization state.
The text comparison shows additions, modifications, and removals by field.

Suggestions rank complete resume bullets by overlap with detected target skills
and give priority to existing measurements. Studio distinguishes listed skills,
skills evidenced in education, work or projects, and unverified job skill labels.
Full matching has no original posting text, so the suggestions use the available
title and labels. The rules join likely PDF wraps and can miss ambiguous layouts
or metrics. Optional revisions preview skill reordering, allowlisted spelling
corrections, spacing and bullet cleanup, and redundant heading removal. **Accept**
applies a proposed edit, **Keep Original** dismisses it, and **Undo Last Accepted
Revision** restores the previous field while it still matches the accepted value.
**Download Tailored Resume** exports the full current draft as an editable DOCX.

**Compare Matching Scores** uses the original and edited Education, Experience,
and recognized Skills fields. It checks the dataset, index version, and posting ID,
then scores both profiles against one aligned sparse row using the existing TF-IDF
and hybrid formulas. It reports signed score changes and matched or unverified
skills. The baseline uses the Studio fields and can differ from the shorter
profile used to rank recommendation cards. Scores measure model relevance.

An earlier local benchmark on the same comparison implementation measured warm
two-profile medians of **3.0 ms** for the 500-posting sample and **6.5 ms** for the
119,055-posting index over 30 runs per mode. These timings exclude index loading,
browser rendering, and the initial ranking across the job pool.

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

## Streamlit Community Cloud feasibility (November 29, 2026)

Community Cloud deploys a GitHub branch and Python entrypoint, installs the root
`requirements.txt`, and lets the deployer select Python in Advanced settings. Select
**Python 3.12**. The requirements now include `-c deployment/matching-constraints.txt`,
so Cloud installs the index-compatible NumPy, pandas, SciPy, scikit-learn, and joblib
versions, plus a PyArrow version compatible with the pinned NumPy. The local
development environment's `python -m pip check` reports an unrelated installed
`thinc`/NumPy conflict; a clean Cloud
installation should be checked in its build logs. Cloud may use uv before pip for
requirements, so inspect the resolved versions in those logs. No `packages.txt` is
needed for the Python public-release path.

The existing `gh` installer is suitable for a separately provisioned host with the
GitHub CLI and authentication. It is **not** a reliable Community Cloud startup
step: Cloud's documented build flow installs Python and apt dependencies and runs
the selected Streamlit entrypoint; it provides no documented arbitrary prestart
command. `gh` is not declared as an apt dependency. The Cloud entrypoint
`streamlit_cloud.py` instead uses Python's standard library to fetch the eight
assets from a **public, approved** project Release, verifies every asset against the
checked-in manifest, and atomically promotes the bundle. It sets
`JOBSCOPE_MATCHING_DIR` before loading `app.py`. Provisioning runs only when
`JOBSCOPE_CLOUD_FULL=1`; without that setting it explicitly selects sample matching.
If provisioning fails, it logs the reason and selects sample matching. The successful
install is cached within the process and the immutable directory is reverified on a
cold restart. It does not load the model until the app's validation has completed.
The public downloader is not a private-release client; a private release requires
an approved authenticated delivery mechanism, and credentials must be Cloud secrets.

The supported configuration for the existing public app is **sample Job Matching
with 500 postings**, with the full matching Release disabled. The committed
`data/app/market_jobs.parquet` and `market_metadata.json` serve Market
Explorer from the repository on Cloud. Their market checksum is checked on load.
The full matching bundle has matching copies of those files, checked against its own
metadata and the reviewed manifest. They do not need to be copied into `data/app`.
Market Explorer and Job Matching therefore have independent paths and explicit data
source labels. Matching sample mode does **not** force Market Explorer into sample
mode; the committed compact market remains its full historical source.

### Exact deployment procedure

1. **Before any public deployment:** confirm the Kaggle/LinkedIn dataset license and
   terms permit redistribution of the already tracked 3.55 MiB compact market
   parquet and the eight proposed derived Release assets. The compact market is
   already in the public branch history; do not assume that its small size makes it
   redistributable. If permission cannot be confirmed, do not deploy this public
   branch or publish the matching Release. Prepare a separate permission-cleared
   sample-only branch or a private controlled deployment after review.
2. After permission and review, publish only the eight hashes in
   `deployment/matching-release.json` to the immutable tag it names. This step is
   **not done**. The original float64 matrix and raw data stay local.
3. Push the reviewed branch only when authorized. In Community Cloud, create an app
   from `jessyyi/Py3onistas`, branch `jessy-nlp`, entrypoint `streamlit_cloud.py`.
   Select Python 3.12 in Advanced settings. For the approved full bundle, set the
   environment variable `JOBSCOPE_CLOUD_FULL=1` in Cloud secrets/settings. Without
   it, Job Matching uses the demonstration sample. Keep secrets out of Git.
4. Check build logs for dependency versions. Open Market Explorer and confirm the
   full historical label and 119,055 rows; open Job Matching and confirm the full
   pool label, submit a profile, and inspect recommendations and Career Fit Analysis.
   On a failed artifact fetch, Job Matching must say Demonstration sample. Reboot
   the app and check that the immutable bundle is reverified.

For a local rehearsal of the Cloud entrypoint with sample matching:

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_cloud.py
```

For local full matching without a Release, use `python -m streamlit run app.py` with
the already validated local `data/app` artifacts. To roll back an approved Cloud
Release, restore the previous reviewed manifest (tag and hashes), redeploy/reboot,
and verify the pool label and checksums. Rolling back the app code follows the
normal Community Cloud Git branch deploy workflow. Never reuse a Release tag with
changed bytes.

### Memory and capacity

A local Python 3.12 process using `psutil` measured resident memory at 191.9 MiB
after imports, 516.4 MiB after Market Explorer data load, 687.6 MiB after the
validated index load, 775.5 MiB after scoring all 119,055 jobs, 787.0 MiB after
career ranking, and 792.3 MiB after Career Fit Analysis. This is an observed
single-process checkpoint maximum, **not** a guaranteed transient or concurrent
user peak. The matrix itself is about 216.79 MiB in sparse arrays. Community Cloud
currently documents an approximate 690 MiB minimum and 2.7 GiB maximum memory
allocation; the lower end is below the observed working set. Full mode therefore
requires a live Cloud memory and latency test. Multiple sessions, chart rendering,
cache copies, downloading, and decompression can raise the peak. Use the explicit
sample matching mode for a reliable demonstration if the app approaches its limit.

Local browser validation used synthetic documents in sample and full matching
modes. It exercised target selection, score comparisons, cross-page persistence,
and opened the downloaded Word files to check their content and section order.
A synthetic PDF regression for the Healthcare Economics Analyst target verified
wrapped evidence, existing metrics, and the Accept, Keep Original, and Undo
actions. Public full matching and Release delivery remain pending redistribution
clearance and live capacity testing.
