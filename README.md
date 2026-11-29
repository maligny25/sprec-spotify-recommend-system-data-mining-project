# SP-REC 🎵
**Hybrid Music Recommendation System Powered by K-Means Clustering & Euclidean Similarity**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sprec-spotify-recommend-system-data-mining-project.streamlit.app)

**SP-REC** is an interactive, content-based music recommendation engine built with Python and Streamlit. It analyzes 9 core Spotify audio features across **81,343 tracks** to generate personalized song recommendations in real time, complete with an integrated Spotify preview player.

🔗 **Live Demo:** [Try SP-REC on Streamlit Cloud](https://sprec-spotify-recommend-system-data-mining-project.streamlit.app)

---

## ✨ Key Features

- **Real-Time Search & Pagination:** Instantly search across 81,000+ tracks by song title or artist name with paginated browsing.
- **Hybrid Recommendation Engine:** Combines unsupervised clustering (**K-Means**, $K=5$) with **Euclidean Distance** and **Genre Weighting** to deliver accurate, diverse recommendations.
- **Interactive Playlist Builder:** Add or remove seed tracks dynamically to shape your live taste profile vector.
- **Built-in Sticky Spotify Player:** Preview any track from the search list, recommendation card, or selected playlist without leaving the app.
- **Match Transparency:** Displays the recommended track's genre, assigned K-Means cluster, and similarity match percentage.

---

## 🧠 How the Recommendation Engine Works

When you select one or more tracks and click **New Recommend**, SP-REC executes a 5-stage data mining pipeline:

1. **Dominant Cluster Filtering (Macro Filter):** Identifies the most frequent K-Means cluster (`cluster` 0–4) among your selected songs to narrow the search space to stylistically coherent candidates.
2. **User Taste Profile Vector:** Computes the centroid (mean vector) of your selected tracks across 9 normalized $[0, 1]$ audio features:
   - `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`
3. **Euclidean Distance Scoring:** Measures the straight-line distance $d$ between your profile vector and every candidate track in the dominant cluster, converting it into a similarity score:
   $$\text{Similarity} = \frac{1}{1 + d}$$
4. **Genre Affinity Bonus:** Applies a `+0.05` similarity boost (capped at `1.0`) to candidate tracks that share a genre (`track_genre`) with your selected tracks, balancing acoustic similarity with genre consistency.
5. **Top-15 Diversity Sampling:** Ranks the top 15 closest matches and randomly samples one track so repeated clicks yield fresh discoveries within your top affinity band.

---

## 🗂️ Project Structure

```text
sprec-spotify-recommend-system-data-mining-project/
├── app.py                                    # Streamlit web UI & hybrid recommendation engine
├── spotify_clustered.csv                     # Final K-Means clustered dataset (K=5)
├── requirements.txt                          # Python dependencies for deployment
├── README.md                                 # Project documentation & live demo link
└── pipeline/                                 # End-to-end data mining pipeline
    ├── 01_data_cleaning.py                   # Null handling, deduplication & string cleaning
    ├── 02_exploratory_data_analysis.py       # Correlation heatmap & audio feature distributions
    ├── 03_feature_selection_and_scaling.py   # MinMaxScaler normalization [0, 1] for 9 audio features
    └── 04_kmeans_clustering.py               # Elbow method analysis & K-Means (K=5) clustering
```

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/maligny25/sprec-spotify-recommend-system-data-mining-project.git
   cd sprec-spotify-recommend-system-data-mining-project
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## 🛠️ Tech Stack

- **Frontend & Deployment:** Streamlit, Custom CSS, Spotify Embed Iframe API
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`KMeans`, `MinMaxScaler`, `euclidean_distances`)
