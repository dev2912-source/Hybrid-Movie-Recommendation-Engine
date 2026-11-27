"""Hybrid Movie Recommender (TF-IDF Cosine Similarity + Bayesian Weighted Rating)."""

from __future__ import annotations

import ast
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


def _safe_eval(val: object) -> list:
    if isinstance(val, list):
        return val
    if not isinstance(val, str):
        return []
    try:
        parsed = ast.literal_eval(val)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def _extract_names(val: object, limit: int | None = None) -> list[str]:
    names = [item["name"] for item in _safe_eval(val) if isinstance(item, dict) and "name" in item]
    return names[:limit] if limit else names


def _extract_director(val: object) -> str:
    for item in _safe_eval(val):
        if isinstance(item, dict) and item.get("job") == "Director":
            return str(item.get("name", "")).replace(" ", "")
    return ""


class HybridMovieRecommender:
    """Two-signal hybrid recommender combining metadata similarity and IMDB weighted rating."""

    def __init__(self, data_dir: Path | str = DATA_DIR, max_features: int = 8000):
        self.data_dir = Path(data_dir)
        self.max_features = max_features
        self.movies: pd.DataFrame | None = None
        self.sim_matrix: np.ndarray | None = None
        self.title_to_idx: pd.Series | None = None

    def fit(self) -> "HybridMovieRecommender":
        movies = pd.read_csv(self.data_dir / "tmdb_5000_movies.csv")
        credits = pd.read_csv(self.data_dir / "tmdb_5000_credits.csv").rename(
            columns={"movie_id": "id"}
        )
        df = movies.merge(credits[["id", "cast", "crew"]], on="id", how="left")
        df["title"] = df["title"].fillna("").astype(str)
        df = df[df["title"] != ""].drop_duplicates(subset=["title"]).reset_index(drop=True)

        df["genres_list"] = df["genres"].apply(_extract_names)
        df["keywords_list"] = df["keywords"].apply(lambda x: _extract_names(x, limit=5))
        df["cast_list"] = df["cast"].apply(lambda x: _extract_names(x, limit=3))
        df["director"] = df["crew"].apply(_extract_director)
        df["overview"] = df["overview"].fillna("")
        df["release_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year

        # IMDB Bayesian Weighted Rating: (v/(v+m))*R + (m/(v+m))*C
        c_mean = float(df["vote_average"].mean())
        m_min = float(df["vote_count"].quantile(0.70))
        v = df["vote_count"].astype(float)
        r = df["vote_average"].astype(float)
        df["weighted_rating"] = (v / (v + m_min)) * r + (m_min / (v + m_min)) * c_mean
        wr_min, wr_max = df["weighted_rating"].min(), df["weighted_rating"].max()
        df["quality_score"] = (df["weighted_rating"] - wr_min) / max(wr_max - wr_min, 1e-9)

        df["metadata_soup"] = df.apply(
            lambda row: " ".join(
                [
                    " ".join(g.replace(" ", "") for g in row["genres_list"]),
                    " ".join(k.replace(" ", "") for k in row["keywords_list"]),
                    " ".join(c.replace(" ", "") for c in row["cast_list"]),
                    (row["director"] + " ") * 3,
                    row["overview"],
                ]
            ),
            axis=1,
        )

        tfidf = TfidfVectorizer(stop_words="english", max_features=self.max_features)
        tfidf_matrix = tfidf.fit_transform(df["metadata_soup"])

        self.movies = df
        self.sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
        self.title_to_idx = pd.Series(df.index, index=df["title"]).drop_duplicates()
        return self

    def recommend(self, title: str, top_n: int = 10, content_weight: float = 0.75) -> list[dict]:
        """Return top-N hybrid recommendations for a given movie title."""
        if self.movies is None or self.sim_matrix is None or self.title_to_idx is None:
            raise RuntimeError("Recommender must be fitted before calling recommend().")
        if title not in self.title_to_idx:
            raise KeyError(f"Movie '{title}' not found in catalog.")

        idx = int(self.title_to_idx[title])
        sim_scores = self.sim_matrix[idx]
        quality_scores = self.movies["quality_score"].values
        hybrid_scores = content_weight * sim_scores + (1.0 - content_weight) * quality_scores

        ranked_indices = np.argsort(hybrid_scores)[::-1]
        results = []
        for i in ranked_indices:
            if i == idx:
                continue
            row = self.movies.iloc[i]
            results.append(
                {
                    "title": row["title"],
                    "genres": row["genres_list"],
                    "release_year": int(row["release_year"]) if pd.notna(row["release_year"]) else None,
                    "vote_average": round(float(row["vote_average"]), 2),
                    "weighted_rating": round(float(row["weighted_rating"]), 2),
                    "content_similarity": round(float(sim_scores[i]), 4),
                    "hybrid_score": round(float(hybrid_scores[i]), 4),
                    "overview": row["overview"],
                }
            )
            if len(results) >= top_n:
                break
        return results

    def discover_cold_start(
        self,
        genres: list[str] | None = None,
        min_rating: float = 6.0,
        min_year: int = 1990,
        top_n: int = 10,
    ) -> list[dict]:
        """Cold-start discovery by genre, minimum rating, and release year."""
        if self.movies is None:
            raise RuntimeError("Recommender must be fitted first.")

        subset = self.movies.copy()
        if genres:
            genre_set = set(genres)
            subset = subset[subset["genres_list"].apply(lambda g: bool(genre_set.intersection(g)))]
        subset = subset[
            (subset["vote_average"] >= min_rating)
            & (subset["release_year"].fillna(0) >= min_year)
        ].sort_values("weighted_rating", ascending=False)

        records = []
        for _, row in subset.head(top_n).iterrows():
            records.append(
                {
                    "title": row["title"],
                    "genres": row["genres_list"],
                    "release_year": int(row["release_year"]) if pd.notna(row["release_year"]) else None,
                    "vote_average": round(float(row["vote_average"]), 2),
                    "weighted_rating": round(float(row["weighted_rating"]), 2),
                    "overview": row["overview"],
                }
            )
        return records

    def evaluate_offline(self, sample_size: int = 100, k: int = 10, content_weight: float = 0.75) -> dict:
        """Compute offline ranking quality: Genre Precision@K and Catalog Coverage."""
        if self.movies is None:
            raise RuntimeError("Recommender must be fitted first.")

        rng = np.random.default_rng(42)
        valid = self.movies[self.movies["genres_list"].apply(len) > 0]
        sample_titles = rng.choice(valid["title"].values, size=min(sample_size, len(valid)), replace=False)

        precisions = []
        recommended_titles = set()

        for title in sample_titles:
            seed_genres = set(self.movies.loc[self.title_to_idx[title], "genres_list"])
            recs = self.recommend(title, top_n=k, content_weight=content_weight)
            hits = sum(1 for r in recs if seed_genres.intersection(r["genres"]))
            precisions.append(hits / k)
            recommended_titles.update(r["title"] for r in recs)

        return {
            "catalog_size": int(len(self.movies)),
            "sample_queries": int(len(sample_titles)),
            "k": k,
            "genre_precision_at_k": round(float(np.mean(precisions)), 4),
            "catalog_coverage_pct": round(len(recommended_titles) / len(self.movies) * 100, 2),
        }
