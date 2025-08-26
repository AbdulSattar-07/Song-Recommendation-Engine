import streamlit as st
import pandas as pd
import numpy as np
import joblib
from scipy.sparse import load_npz

# ================================
# Load Artifacts
# ================================
@st.cache_resource
def load_artifacts():
    import joblib
    import pandas as pd
    from scipy.sparse import load_npz

    # Load features + models
    X_songs = load_npz("X_songs.npz")   # ⬅️ no ["X_songs"]
    transformer = joblib.load("feature_transformer.pkl")
    nn_model = joblib.load("nn_model.pkl")

    # Load metadata
    df_songs = pd.read_csv("songs_meta.csv")
    df_pop = pd.read_csv("song_popularity.csv")

    return df_songs, X_songs, transformer, nn_model, df_pop


df_songs, X_songs, transformer, nn_model, df_pop = load_artifacts()


# ================================
# Recommend Function
# ================================
def recommend_songs(song_name, top_n=10):
    """Find similar songs by Nearest Neighbors."""
    try:
        idx = df_songs[df_songs["name"].str.lower() == song_name.lower()].index[0]
    except IndexError:
        return None

    distances, indices = nn_model.kneighbors(X_songs[idx], n_neighbors=top_n+1)
    recs = df_songs.iloc[indices[0][1:]].copy()
    recs["similarity"] = 1 - distances[0][1:]
    return recs


# ================================
# Streamlit UI
# ================================
st.title("🎵 Music Recommendation System")
st.write("Discover songs similar to your favorite track!")

# Song input
song_input = st.text_input("Enter a song name:")

if song_input:
    recs = recommend_songs(song_input, top_n=10)

    if recs is None:
        st.error("❌ Song not found in the database. Try another one.")
    else:
        st.success(f"Top 10 recommendations for **{song_input}**:")
        st.dataframe(
            recs[["name", "artist", "year", "genre", "similarity"]]
            .reset_index(drop=True)
        )

# Fallback: show popular songs
st.subheader("🔥 Popular Songs")
if df_pop is not None:
    top_pop = df_songs.merge(df_pop.head(10), on="track_id")
    st.table(top_pop[["name", "artist", "playcount"]])
else:
    st.info("Popularity data not available.")

#  streamlit run app.py