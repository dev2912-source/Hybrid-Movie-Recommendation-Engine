"""Hybrid Movie Recommendation & Catalog Analytics Dashboard (Streamlit + Plotly)."""

from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.recommender import HybridMovieRecommender  # noqa: E402

st.set_page_config(
    page_title="Hybrid Movie Recommendation Engine",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_engine():
    return HybridMovieRecommender().fit()


with st.spinner("Initializing TF-IDF + Weighted Rating engine..."):
    engine = load_engine()

movies_df = engine.movies
all_genres = sorted({g for glist in movies_df["genres_list"] for g in glist})

with st.sidebar:
    st.title("Movie Recommender")
    st.caption("TF-IDF Similarity · Bayesian Weighted Rating")
    page = st.radio(
        "Mode",
        ["Hybrid Recommender", "Cold-Start Discovery", "Catalog & Offline Metrics"],
    )
    st.divider()
    st.metric("Catalog Size", f"{len(movies_df):,} movies")
    st.metric("Unique Genres", len(all_genres))

# ── Page 1: Hybrid Recommender ────────────────────────────────────────────────
if page == "Hybrid Recommender":
    st.title("Hybrid Movie Recommendation Engine")
    st.markdown(
        "Combines **Content Similarity (TF-IDF on genres, keywords, cast, director, overview)** "
        "with **IMDB Bayesian Weighted Rating**."
    )

    titles = sorted(movies_df["title"].tolist())
    default_idx = titles.index("The Dark Knight") if "The Dark Knight" in titles else 0

    c1, c2, c3 = st.columns([3, 1, 1])
    selected = c1.selectbox("Choose a seed movie:", titles, index=default_idx)
    top_n = c2.slider("Top N", 5, 20, 10)
    content_weight = c3.slider("Content vs Quality", 0.0, 1.0, 0.75, 0.05)

    recs = engine.recommend(selected, top_n=top_n, content_weight=content_weight)
    seed_row = movies_df.loc[engine.title_to_idx[selected]]

    with st.expander(f"Seed Movie: {selected}", expanded=True):
        s1, s2, s3 = st.columns([2, 1, 1])
        s1.markdown(f"**Genres:** {', '.join(seed_row['genres_list'])}")
        s2.metric("TMDB Rating", f"{seed_row['vote_average']:.1f}/10")
        s3.metric("Weighted Rating", f"{seed_row['weighted_rating']:.2f}/10")
        st.caption(seed_row["overview"])

    st.subheader(f"Top {top_n} Recommendations")
    rec_df = pd.DataFrame(recs)
    rec_df["genres"] = rec_df["genres"].apply(lambda g: ", ".join(g[:3]))
    st.dataframe(
        rec_df[
            [
                "title",
                "genres",
                "release_year",
                "vote_average",
                "weighted_rating",
                "content_similarity",
                "hybrid_score",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

# ── Page 2: Cold-Start Discovery ──────────────────────────────────────────────
elif page == "Cold-Start Discovery":
    st.title("Cold-Start Movie Discovery")
    st.markdown("For new users with no watch history — filter by genre, quality, and era.")

    c1, c2, c3 = st.columns(3)
    chosen_genres = c1.multiselect("Preferred Genres", all_genres, default=["Action", "Science Fiction"])
    min_rating = c2.slider("Minimum TMDB Rating", 4.0, 9.0, 7.0, 0.1)
    min_year = c3.slider("Released After Year", 1950, 2020, 2005, 5)

    results = engine.discover_cold_start(
        genres=chosen_genres or None,
        min_rating=min_rating,
        min_year=min_year,
        top_n=15,
    )
    if not results:
        st.info("No movies matched those filters. Try lowering the minimum rating.")
    else:
        res_df = pd.DataFrame(results)
        res_df["genres"] = res_df["genres"].apply(lambda g: ", ".join(g[:3]))
        st.dataframe(
            res_df[["title", "genres", "release_year", "vote_average", "weighted_rating"]],
            use_container_width=True,
            hide_index=True,
        )

# ── Page 3: Catalog & Offline Metrics ─────────────────────────────────────────
elif page == "Catalog & Offline Metrics":
    st.title("Catalog Analytics & Offline Evaluation")
    eval_metrics = engine.evaluate_offline(sample_size=100, k=10)

    m1, m2, m3 = st.columns(3)
    m1.metric("Genre Precision@10", f"{eval_metrics['genre_precision_at_k'] * 100:.1f}%")
    m2.metric("Catalog Coverage (100 queries)", f"{eval_metrics['catalog_coverage_pct']:.1f}%")
    m3.metric("Total Movies", f"{eval_metrics['catalog_size']:,}")

    col1, col2 = st.columns(2)
    with col1:
        genre_counts = (
            movies_df.explode("genres_list")["genres_list"]
            .value_counts()
            .head(12)
            .reset_index()
        )
        genre_counts.columns = ["Genre", "Count"]
        fig = px.bar(genre_counts, x="Count", y="Genre", orientation="h", title="Top 12 Genres in Catalog")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.scatter(
            movies_df.sample(min(1500, len(movies_df)), random_state=42),
            x="vote_count",
            y="weighted_rating",
            hover_data=["title"],
            title="Vote Count vs. Bayesian Weighted Rating",
            opacity=0.6,
        )
        st.plotly_chart(fig, use_container_width=True)
