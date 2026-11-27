# Hybrid Movie Recommendation & Discovery Engine

A standalone **Recommendation System & Catalog Analytics** project built on the TMDB 5000 dataset (`4,800+` films), combining **TF-IDF metadata similarity** with **IMDB Bayesian Weighted Rating**, cold-start discovery, offline ranking evaluation, FastAPI serving, and an interactive Plotly/Streamlit UI.

## Live Demo

- **Interactive App (Streamlit):** https://hybrid-movie-recommendation-engine.streamlit.app/
- **REST API & Swagger Docs (FastAPI):** https://hybrid-movie-recommendation-engine.onrender.com/docs

---

## Architecture

```mermaid
flowchart LR
    A[tmdb_5000_movies.csv<br/>tmdb_5000_credits.csv] --> B[src/recommender.py<br/>TF-IDF + Bayesian Weighted Rating]
    B --> C[api/app.py<br/>FastAPI REST Endpoints]
    B --> D[streamlit_app/app.py<br/>Interactive Discovery & Analytics]
    B --> E[Offline Evaluator<br/>Genre Precision@K & Coverage]
```

---

## How the Hybrid Ranking Works

1. **Content Similarity (`TF-IDF + Cosine Similarity`):** Builds a weighted metadata soup from genres, top-5 keywords, top-3 cast members, director (3x weight), and plot overview.
2. **Bayesian Quality Score (`IMDB Weighted Rating`):** Prevents low-vote-count films from dominating recommendations:
   $$WR = \frac{v}{v + m} R + \frac{m}{v + m} C$$
   where $R$ is the movie's average rating, $v$ is vote count, $m$ is the 70th-percentile vote threshold, and $C$ is the catalog mean rating.
3. **Hybrid Score:** Blends content similarity and normalized quality score via a tunable `content_weight` ($\alpha \in [0, 1]$).
4. **Cold-Start Discovery:** Allows new users with no watch history to filter by genre, minimum rating, and release year.

---

## Key Features

- **Hybrid Recommender (`src/recommender.py`):** Tunable balance between plot/cast similarity and audience quality.
- **Offline Evaluation:** Computes **Genre Precision@K** and **Catalog Coverage (%)** across sampled queries.
- **FastAPI Backend (`api/app.py`):** `/recommend`, `/discover`, `/movies`, `/metrics`, and `/` health endpoints.
- **Interactive Dashboard (`streamlit_app/app.py`):** 3-page Streamlit + Plotly app for hybrid recommendations, cold-start filtering, and catalog analytics.
- **Engineering Rigor:** `pytest` suite (`tests/test_recommender.py`), `Dockerfile`, and GitHub Actions CI.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run automated tests
pytest -v

# 3. Launch FastAPI server
uvicorn api.app:app --reload --port 8001

# 4. Launch Streamlit dashboard
streamlit run streamlit_app/app.py
```

### Docker

```bash
docker build -t movie-recommender-api .
docker run -p 8001:8001 movie-recommender-api
```

---

## Project Structure

```text
movie-recommendation-engine/
├── api/app.py                    # FastAPI REST service
├── data/                         # TMDB 5000 movies & credits CSVs
├── notebooks/                    # Exploration notebook
├── src/recommender.py            # HybridMovieRecommender + offline eval
├── streamlit_app/app.py          # Interactive Plotly & Streamlit UI
├── tests/test_recommender.py     # Unit & API tests
├── Dockerfile
└── requirements.txt
```
