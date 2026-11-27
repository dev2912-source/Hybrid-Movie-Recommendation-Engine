"""Unit and API tests for Hybrid Movie Recommendation Engine."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from api.app import app  # noqa: E402
from src.recommender import HybridMovieRecommender  # noqa: E402


@pytest.fixture(scope="module")
def fitted_engine():
    return HybridMovieRecommender().fit()


def test_recommender_fit_and_recommend(fitted_engine):
    assert fitted_engine.movies is not None
    assert len(fitted_engine.movies) > 4000

    recs = fitted_engine.recommend("The Dark Knight", top_n=5, content_weight=0.75)
    assert len(recs) == 5
    assert all(r["title"] != "The Dark Knight" for r in recs)


def test_cold_start_discovery(fitted_engine):
    res = fitted_engine.discover_cold_start(genres=["Action"], min_rating=7.0, min_year=2000, top_n=5)
    assert len(res) == 5
    assert all("Action" in r["genres"] for r in res)


def test_offline_evaluation(fitted_engine):
    metrics = fitted_engine.evaluate_offline(sample_size=25, k=5)
    assert 0.0 < metrics["genre_precision_at_k"] <= 1.0
    assert metrics["catalog_coverage_pct"] > 0


def test_api_endpoints():
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert r.json()["catalog_size"] > 4000

        rec = client.get("/recommend", params={"title": "Avatar", "top_n": 5})
        assert rec.status_code == 200
        assert len(rec.json()["recommendations"]) == 5

        disc = client.get("/discover", params={"genres": ["Science Fiction"], "top_n": 5})
        assert disc.status_code == 200
        assert len(disc.json()["results"]) == 5
