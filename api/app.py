"""Hybrid Movie Recommendation REST API (FastAPI + Pydantic v2)."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.recommender import HybridMovieRecommender  # noqa: E402

state: dict[str, HybridMovieRecommender | None] = {"engine": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine = HybridMovieRecommender().fit()
    state["engine"] = engine
    yield
    state["engine"] = None


app = FastAPI(
    title="Hybrid Movie Recommendation API",
    description="Content-Based TF-IDF + Bayesian Weighted Rating hybrid recommender with cold-start discovery.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_engine() -> HybridMovieRecommender:
    if state["engine"] is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized.")
    return state["engine"]


@app.get("/", tags=["Health"])
def health():
    engine = state["engine"]
    return {
        "status": "ok",
        "service": "Hybrid Movie Recommendation API",
        "catalog_size": len(engine.movies) if engine and engine.movies is not None else 0,
    }


@app.get("/movies", tags=["Catalog"])
def list_movies(limit: int = Query(50, ge=1, le=500)):
    engine = _get_engine()
    titles = sorted(engine.movies["title"].tolist())[:limit]
    return {"count": len(titles), "movies": titles}


@app.get("/recommend", tags=["Recommendations"])
def recommend_movies(
    title: str = Query(..., description="Seed movie title"),
    top_n: int = Query(10, ge=1, le=25),
    content_weight: float = Query(0.75, ge=0.0, le=1.0),
):
    engine = _get_engine()
    try:
        recs = engine.recommend(title=title, top_n=top_n, content_weight=content_weight)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"seed_movie": title, "content_weight": content_weight, "recommendations": recs}


@app.get("/discover", tags=["Cold Start"])
def discover_movies(
    genres: list[str] = Query(default=[]),
    min_rating: float = Query(6.5, ge=0.0, le=10.0),
    min_year: int = Query(2000, ge=1920, le=2025),
    top_n: int = Query(10, ge=1, le=25),
):
    engine = _get_engine()
    results = engine.discover_cold_start(
        genres=genres or None,
        min_rating=min_rating,
        min_year=min_year,
        top_n=top_n,
    )
    return {"count": len(results), "results": results}


@app.get("/metrics", tags=["Evaluation"])
def offline_metrics():
    engine = _get_engine()
    return engine.evaluate_offline(sample_size=100, k=10)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8001))
    uvicorn.run("api.app:app", host="0.0.0.0", port=port, reload=True)
