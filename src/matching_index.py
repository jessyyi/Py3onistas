"""Read trusted, offline-built matching resources without fitting an index."""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import streamlit as st
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.app_data import DATA, LIST_COLUMNS, file_hash, normalize_labels
from src.matching import profile_to_text

FILES = (
    "market_jobs.parquet", "market_metadata.json", "matching_jobs.parquet",
    "matching_job_ids.npy", "matching_metadata.json",
    "optimized_matching_metadata.json", "tfidf_vectorizer.joblib",
    "tfidf_matrix_float32.npz",
)


class PrecomputedTextMatcher:
    """Shared read-only job resources; each query allocates only its score vector."""

    def __init__(self, jobs, vectorizer, matrix):
        """Retain precomputed resources by reference without fitting or copying.

        Args:
            jobs: Job table in the same row order as matrix.
            vectorizer: Fitted TF-IDF vectorizer aligned with matrix columns.
            matrix: L2-normalized float32 sparse job vectors.
        """
        self.jobs = jobs
        self.vectorizer = vectorizer
        self.job_vectors = matrix

    def score(self, candidate):
        """Use the persisted L2-normalized vectors and float32 sparse dot product."""
        query = self.vectorizer.transform([profile_to_text(candidate)]).astype(np.float32)
        product = (self.job_vectors @ query.T).tocoo()
        scores = np.zeros(self.job_vectors.shape[0], dtype=np.float64)
        np.add.at(scores, product.row, product.data)
        return scores

    def score_row(self, candidate, position):
        """Compare the query with one aligned row using the full index dtype."""
        query = self.vectorizer.transform([profile_to_text(candidate)]).astype(np.float32)
        return float((self.job_vectors[position] @ query.T).sum())


def full_matching_available(directory=DATA):
    """Check all required files, excluding the original benchmarking matrix."""
    return all((Path(directory) / name).is_file() for name in FILES)


def artifact_version(directory):
    """Include metadata contents and every file's identity in the cache key."""
    directory = Path(directory)
    return tuple(
        (name, (directory / name).stat().st_size,
         (directory / name).stat().st_mtime_ns,
         (directory / name).stat().st_ctime_ns,
         file_hash(directory / name) if name.endswith('.json') else '')
        for name in FILES
    )


def read_matching_index(directory):
    """Validate local project-controlled artifacts before deserializing the model.

    Checksums detect corruption, not malicious replacement of both files and
    metadata. Provision this directory only from a reviewed, pinned manifest.
    """
    directory = Path(directory)
    if not full_matching_available(directory):
        raise FileNotFoundError("Full matching resources are unavailable.")
    try:
        metadata, optimized, market = [
            json.loads((directory / name).read_text(encoding="utf-8"))
            for name in ("matching_metadata.json", "optimized_matching_metadata.json",
                         "market_metadata.json")
        ]
        shape = metadata["matrix_shape"]
        if (metadata["mode"] != "full" or market["mode"] != "full"
                or len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape)
                or shape != optimized["matrix_shape"]
                or shape[0] != metadata["row_count"]
                or shape[0] != optimized["row_count"]
                or shape[0] != market["row_count"]
                or shape[0] != market["unique_job_ids"]
                or shape[1] != metadata["vocabulary_size"]
                or optimized["dtype"] != "float32"
                or metadata["matrix_dtype"] != "float64"
                or metadata["matrix_nnz"] != optimized["matrix_nnz"]
                or metadata["source_sha256"] != market["source_sha256"]
                or metadata["market_sha256"] != market["market_sha256"]
                or optimized["market_sha256"] != market["market_sha256"]
                or optimized["original_matrix_sha256"] != metadata["assets"]["tfidf_matrix.npz"]["sha256"]):
            raise ValueError("Inconsistent matching metadata or data fingerprints.")
        for package, version in (("sklearn", sklearn.__version__), ("scipy", scipy.__version__),
                                 ("numpy", np.__version__), ("pandas", pd.__version__),
                                 ("joblib", joblib.__version__)):
            if metadata[f"{package}_version"] != version:
                raise ValueError(f"Matching artifacts require {package}=={metadata[f'{package}_version']}.")
        checksums = {
            name: metadata["assets"][name]["sha256"] for name in
            ("matching_jobs.parquet", "matching_job_ids.npy", "tfidf_vectorizer.joblib")
        }
        checksums.update({"tfidf_matrix_float32.npz": optimized["matrix_sha256"],
                          "market_jobs.parquet": market["market_sha256"]})
        for name, expected in checksums.items():
            if file_hash(directory / name) != expected:
                raise ValueError(f"Checksum mismatch: {name}")
    except (KeyError, TypeError, IndexError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid matching metadata.") from exc

    jobs = pd.read_parquet(directory / "matching_jobs.parquet")
    market_ids = pd.read_parquet(directory / "market_jobs.parquet", columns=["job_id"])
    ids = np.load(directory / "matching_job_ids.npy", allow_pickle=False)
    matrix = load_npz(directory / "tfidf_matrix_float32.npz")
    if not {"job_id", "title", "skill_labels", "job_function"}.issubset(jobs.columns):
        raise ValueError("Missing matching job fields.")
    if (ids.ndim != 1 or len(jobs) != shape[0] or jobs.job_id.isna().any()
            or not jobs.job_id.is_unique
            or not np.array_equal(ids, jobs.job_id.to_numpy())
            or not np.array_equal(ids, market_ids.job_id.to_numpy())):
        raise ValueError("Job ID alignment mismatch.")
    if (list(matrix.shape) != shape or matrix.format != "csr"
            or matrix.dtype != np.float32 or matrix.nnz != optimized["matrix_nnz"]):
        raise ValueError("Matrix dimensions, format, dtype or nonzero count mismatch.")
    matrix.check_format(full_check=True)
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError("Invalid matrix values.")
    # Row norms require only O(rows) output and no copy of the sparse matrix.
    for start in range(0, shape[0], 2048):
        chunk = matrix[start:start + 2048]
        squared = np.asarray(chunk.multiply(chunk).sum(axis=1)).ravel()
        if not np.all((squared == 0) | np.isclose(squared, 1, atol=1e-5)):
            raise ValueError("Matrix rows must be L2-normalized.")
    vectorizer = joblib.load(directory / "tfidf_vectorizer.joblib")
    if (not isinstance(vectorizer, TfidfVectorizer) or vectorizer.norm != "l2"
            or len(vectorizer.vocabulary_) != shape[1]
            or set(vectorizer.vocabulary_.values()) != set(range(shape[1]))
            or len(vectorizer.idf_) != shape[1]
            or not np.isfinite(vectorizer.idf_).all()):
        raise ValueError("Vectorizer feature alignment mismatch.")
    for column in LIST_COLUMNS:
        if column in jobs:
            jobs[column] = jobs[column].map(normalize_labels)
    for column in jobs.select_dtypes(include=["category"]):
        jobs[column] = jobs[column].astype(object)
    for array in (matrix.data, matrix.indices, matrix.indptr):
        array.flags.writeable = False
    return PrecomputedTextMatcher(jobs, vectorizer, matrix)


@st.cache_resource(show_spinner="Loading full matching index...", max_entries=1)
def _cached_matching_index(directory, version):
    """Load a validated index, caching one resource by directory and version.

    Args:
        directory: Path to trusted, offline-built matching artifacts.
        version: Expected artifact_version tuple, included in the cache key.

    Returns:
        A shared PrecomputedTextMatcher with index_version set to version.
        Cache hits reuse the resource without reloading or revalidating files.

    Raises:
        FileNotFoundError: If required matching artifacts are unavailable.
        ValueError: If artifact validation fails or the version changes while
            loading on a cache miss.
    """
    matcher = read_matching_index(directory)
    if artifact_version(directory) != version:
        raise ValueError("Matching artifacts changed while loading.")
    matcher.index_version = version
    return matcher


def load_matching_index(directory=DATA):
    """Reuse a validated index until any artifact or metadata changes."""
    directory = str(Path(directory).resolve())
    return _cached_matching_index(directory, artifact_version(directory))


@st.cache_resource(show_spinner="Preparing demonstration matching...", max_entries=1)
def _sample_matcher(path, version):
    """Fit a sample matcher, caching one resource by CSV path and content hash.

    Args:
        path: Job CSV path with job_id, title, and description columns.
        version: Expected file_hash value, included in the cache key.

    Returns:
        A shared fitted TextMatcher with index_version set to version, missing
        and duplicate job IDs removed, and skill labels normalized or extracted.
        Cache hits reuse the matcher without rereading or refitting the sample.

    Raises:
        FileNotFoundError: If the CSV is unavailable.
        KeyError: If columns needed for preprocessing are missing.
        SyntaxError: If a bracket-prefixed label contains invalid Python syntax.
        ValueError: If labels cannot be parsed, fitting fails, or the file hash
            changes while loading on a cache miss.
    """
    from src.feature_extraction import extract_skills
    from src.matching import TextMatcher
    jobs = pd.read_csv(path).dropna(subset=["job_id"]).drop_duplicates("job_id").reset_index(drop=True)
    from ast import literal_eval
    for column in LIST_COLUMNS:
        if column in jobs:
            jobs[column] = jobs[column].map(
                lambda v: normalize_labels(literal_eval(v))
                if isinstance(v, str) and v.strip().startswith("[") else normalize_labels(v))
    if "skill_labels" not in jobs:
        jobs["skill_labels"] = jobs.description.fillna("").map(extract_skills)
    matcher = TextMatcher().fit(jobs)
    if file_hash(Path(path)) != version:
        raise ValueError("Demonstration data changed while loading.")
    matcher.index_version = version
    return matcher


def load_matching_resources(directory=None, sample_path=None, mode="auto"):
    """Prefer validated full resources; return an explicit reason for sample fallback."""
    if mode not in {"auto", "sample"}:
        raise ValueError("Matching mode must be auto or sample.")
    directory = Path(directory or os.getenv("JOBSCOPE_MATCHING_DIR", str(DATA)))
    reason = None
    if mode == "auto":
        try:
            return load_matching_index(directory), "Full historical dataset", None
        except Exception as exc:
            reason = f"Full matching unavailable: {exc}"
    sample_path = Path(sample_path or DATA.parent / "sample/sample_jobs.csv")
    matcher = _sample_matcher(str(sample_path.resolve()), file_hash(sample_path))
    return matcher, "Demonstration sample", reason
