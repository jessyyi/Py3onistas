"""Synthetic offline bundles exercise loading, scoring, and safe fallback."""

import json
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
import scipy
import sklearn
from scipy.sparse import save_npz

from src.app_data import file_hash
from src.matching import TextMatcher
from src.matching_index import (FILES, full_matching_available, load_matching_index,
                                load_matching_resources, read_matching_index)
from src.recommendation import recommend_top_k, score_jobs
from scripts.fetch_matching_artifacts import verify_assets


@pytest.fixture
def bundle(tmp_path):
    jobs = pd.DataFrame({
        "job_id": np.arange(20), "title": [f"Role {i}" for i in range(20)],
        "description": ["python " * (i + 1) + "finance " * (20 - i) for i in range(20)],
        "skill_labels": [["python"] if i % 2 else [] for i in range(20)],
        "job_function": [["Technology"]] * 20,
    })
    baseline = TextMatcher().fit(jobs)
    for name in ("matching_jobs.parquet", "market_jobs.parquet"):
        jobs.to_parquet(tmp_path / name, index=False)
    np.save(tmp_path / "matching_job_ids.npy", jobs.job_id.to_numpy(), allow_pickle=False)
    joblib.dump(baseline.vectorizer, tmp_path / "tfidf_vectorizer.joblib")
    save_npz(tmp_path / "tfidf_matrix_float32.npz", baseline.job_vectors.astype(np.float32))
    market_hash = file_hash(tmp_path / "market_jobs.parquet")
    metadata = dict(mode="full", row_count=20, matrix_shape=list(baseline.job_vectors.shape),
                    matrix_nnz=baseline.job_vectors.nnz, matrix_dtype="float64",
                    vocabulary_size=len(baseline.vectorizer.vocabulary_), source_sha256="a" * 64,
                    market_sha256=market_hash,
                    sklearn_version=sklearn.__version__, scipy_version=scipy.__version__,
                    numpy_version=np.__version__, pandas_version=pd.__version__, joblib_version=joblib.__version__,
                    assets={name: {"sha256": file_hash(tmp_path / name)} for name in
                            ("matching_jobs.parquet", "matching_job_ids.npy", "tfidf_vectorizer.joblib")})
    metadata["assets"]["tfidf_matrix.npz"] = {"sha256": "b" * 64}
    optimized = dict(row_count=20, matrix_shape=metadata["matrix_shape"], matrix_nnz=metadata["matrix_nnz"],
                     dtype="float32", market_sha256=market_hash, original_matrix_sha256="b" * 64,
                     matrix_sha256=file_hash(tmp_path / "tfidf_matrix_float32.npz"))
    market = dict(mode="full", row_count=20, unique_job_ids=20, market_sha256=market_hash, source_sha256="a" * 64)
    for name, value in (("matching_metadata.json", metadata), ("optimized_matching_metadata.json", optimized),
                        ("market_metadata.json", market)):
        (tmp_path / name).write_text(json.dumps(value))
    return tmp_path, baseline


def edit_metadata(path, name, change):
    data = json.loads((path / name).read_text())
    change(data)
    (path / name).write_text(json.dumps(data))


@pytest.mark.parametrize("name", FILES)
def test_missing_artifact(bundle, name):
    path, _ = bundle
    assert full_matching_available(path)
    (path / name).unlink()
    assert not full_matching_available(path)
    with pytest.raises(FileNotFoundError):
        read_matching_index(path)


@pytest.mark.parametrize("candidate", [{"skills": ["python"]}, {}, {"skills": ["unknownword"]}])
def test_scores_top10_and_hybrid(bundle, candidate):
    path, baseline = bundle
    with patch.object(TextMatcher, "fit", side_effect=AssertionError("Must not fit")):
        matcher = load_matching_index(path)
        assert load_matching_index(path) is matcher
        np.testing.assert_allclose(matcher.score(candidate), baseline.score(candidate), rtol=1e-5, atol=1e-6)
    for method in ("text", "skill", "hybrid"):
        expected = recommend_top_k(candidate, baseline.jobs, matcher=baseline, method=method, skills_column="skill_labels")
        actual = recommend_top_k(candidate, matcher.jobs, matcher=matcher, method=method, skills_column="skill_labels")
        assert actual.job_id.tolist() == expected.job_id.tolist()
    scores = score_jobs(candidate, matcher.jobs, matcher=matcher, skills_column="skill_labels")
    unknown = scores.skill_score.isna()
    assert (scores.loc[unknown, "hybrid_score"] == scores.loc[unknown, "text_score"]).all()
    assert not scores.loc[unknown, "hybrid_uses_skills"].any()
    np.testing.assert_allclose(scores.loc[~unknown, "hybrid_score"],
                               .5 * scores.loc[~unknown, "text_score"] + .5 * scores.loc[~unknown, "skill_score"])


@pytest.mark.parametrize("name", ["matching_metadata.json", "optimized_matching_metadata.json", "market_metadata.json"])
def test_invalid_metadata(bundle, name):
    path, _ = bundle
    (path / name).write_text('{broken')
    with pytest.raises(ValueError, match="metadata"):
        read_matching_index(path)


@pytest.mark.parametrize("field,value", [("matrix_shape", [21, 2]), ("market_sha256", "bad"), ("dtype", "float64"), ("original_matrix_sha256", "bad")])
def test_inconsistent_metadata(bundle, field, value):
    path, _ = bundle
    edit_metadata(path, "optimized_matching_metadata.json", lambda d: d.update({field: value}))
    with pytest.raises(ValueError, match="metadata"):
        read_matching_index(path)


@pytest.mark.parametrize("name", ["tfidf_vectorizer.joblib", "tfidf_matrix_float32.npz", "matching_jobs.parquet", "matching_job_ids.npy"])
def test_checksum_before_deserialization(bundle, name):
    path, _ = bundle
    (path / name).write_bytes(b"corrupt")
    with patch("src.matching_index.joblib.load", side_effect=AssertionError("Unsafe load")):
        with pytest.raises(ValueError, match="Checksum"):
            read_matching_index(path)


def test_job_alignment(bundle):
    path, _ = bundle
    np.save(path / "matching_job_ids.npy", np.arange(20)[::-1])
    edit_metadata(path, "matching_metadata.json", lambda d: d["assets"]["matching_job_ids.npy"].update(sha256=file_hash(path / "matching_job_ids.npy")))
    with pytest.raises(ValueError, match="alignment"):
        read_matching_index(path)


def test_matrix_alignment(bundle):
    path, baseline = bundle
    save_npz(path / "tfidf_matrix_float32.npz", baseline.job_vectors[:-1].astype(np.float32))
    edit_metadata(path, "optimized_matching_metadata.json", lambda d: d.update(matrix_sha256=file_hash(path / "tfidf_matrix_float32.npz")))
    with pytest.raises(ValueError, match="Matrix dimensions"):
        read_matching_index(path)


def test_cache_invalidates_corruption(bundle):
    path, _ = bundle
    load_matching_index(path)
    (path / "matching_job_ids.npy").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Checksum"):
        load_matching_index(path)


@pytest.mark.parametrize("mode,corrupt", [("auto", False), ("auto", True), ("sample", False)])
def test_sample_fallback(bundle, mode, corrupt):
    path, baseline = bundle
    sample = path / "sample.csv"
    baseline.jobs.to_csv(sample, index=False)
    if corrupt:
        (path / "matching_metadata.json").write_text("bad")
    else:
        (path / "tfidf_matrix_float32.npz").unlink()
    matcher, source, reason = load_matching_resources(path, sample, mode)
    assert source == "Demonstration sample"
    assert isinstance(matcher, TextMatcher)
    assert bool(reason) == (mode == "auto")


def test_download_integrity(bundle):
    path, _ = bundle
    manifest = {"assets": {name: file_hash(path / name) for name in FILES}}
    verify_assets(path, manifest)
    (path / "tfidf_vectorizer.joblib").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Checksum"):
        verify_assets(path, manifest)


def test_version_mismatch_before_model_load(bundle):
    path, _ = bundle
    edit_metadata(path, "matching_metadata.json", lambda d: d.update(sklearn_version="0.0"))
    with patch("src.matching_index.joblib.load", side_effect=AssertionError("Unsafe load")):
        with pytest.raises(ValueError, match="require sklearn"):
            read_matching_index(path)


def test_vectorizer_alignment(bundle):
    path, baseline = bundle
    baseline.vectorizer.norm = "l1"
    joblib.dump(baseline.vectorizer, path / "tfidf_vectorizer.joblib")
    edit_metadata(path, "matching_metadata.json", lambda d: d["assets"]["tfidf_vectorizer.joblib"].update(sha256=file_hash(path / "tfidf_vectorizer.joblib")))
    with pytest.raises(ValueError, match="Vectorizer"):
        read_matching_index(path)


def test_full_resource_selection(bundle):
    path, _ = bundle
    matcher, source, reason = load_matching_resources(path)
    assert source == "Full historical dataset"
    assert reason is None
    assert len(matcher.jobs) == 20


def test_matching_page_sample_submission(bundle):
    from streamlit.testing.v1 import AppTest
    path, baseline = bundle
    sample = path / "sample.csv"
    baseline.jobs.to_csv(sample, index=False)
    app = AppTest.from_string(f'''
from app import matching_page
from src.matching_index import load_matching_resources
matcher, source, reason = load_matching_resources(sample_path={str(sample)!r}, mode="sample")
matching_page(matcher.jobs, source, "#32645b", matcher)
''').run()
    assert not app.exception
    assert any("Demonstration sample" in item.value for item in app.caption)
    app.text_area(key="resume_matching_skills").set_value("python")
    app.button(key="find_matching_jobs").click().run()
    assert not app.exception
    assert any(item.value == "Alternative Career Paths" for item in app.subheader)
