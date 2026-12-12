# SP-REC 🎵
**Hybrid Music Recommendation System Powered by K-Means Clustering, Sub-Profile Euclidean Similarity & Jaccard Genre Weighting**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sprec-spotify-recommend-system-data-mining-project.streamlit.app)

**SP-REC** is an interactive, content-based music recommendation engine built with Python and Streamlit for the **CEN 416 Data Mining** course. It processes **114,000 raw Spotify tracks** into a deduplicated, multi-genre dataset of **81,343 unique tracks** across 9 normalized audio features, generating real-time personalized recommendations with an integrated Spotify preview player.

🔗 **Live Demo:** [Try SP-REC on Streamlit Cloud](https://sprec-spotify-recommend-system-data-mining-project.streamlit.app)  
📊 **Dataset Source:** [Spotify Tracks Dataset on Kaggle (Maharshi Pandya)](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

---

## ✨ Key Features

- **Multi-Genre Preservation (`114,000 -> 81,343`):** Aggregates duplicate `(track_name, artists)` records instead of discarding secondary genres, preserving full multi-genre tags (e.g., `"rock, indie, alt-rock"`) across all **114 Spotify genres**.
- **Cluster-Aware Sub-Profiling Engine:** Avoids the "global centroid trap" (where mixing polar-opposite tastes like Classical and Heavy Metal produces an unrelated mid-tempo average) by sampling a target K-Means cluster weighted by user selection counts and computing a local audio profile strictly within that cluster.
- **Bounded Linear Euclidean Similarity ($1 - d/3$):** Normalizes 9-dimensional Euclidean distance against the theoretical maximum hypercube diagonal ($\sqrt{9} = 3$) so similarity scores map cleanly to the full $[0, 1]$ range.
- **Jaccard Multi-Genre Similarity Bonus:** Calculates set overlap ($J(A, B) = |A \cap B| / |A \cup B|$) between the target cluster's seed genres and candidate multi-genre tags, applying a weighted similarity boost.
- **Remix / Mix Exclusion & Version Filtering:** Includes a one-click **Exclude Remix / Mix** toggle to filter out remixes, club edits, dubs, mashups, and bootlegs, alongside exact `(track_name, artists)` deduplication to prevent alternate album re-releases of seed songs from appearing.
- **Real-Time Search & Sticky Spotify Player:** Search across 81,343 tracks by title or artist with paginated browsing and preview any track directly inside the app via the sticky bottom Spotify Embed player.

---

## 📊 Dataset & Data Mining Pipeline

The project uses the [Kaggle Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (`114,000` rows, `21` columns, `114` genres) and processes it through a reproducible 4-stage pipeline:

### 1. Data Cleaning & Multi-Genre Aggregation (`01_data_cleaning.py`)
- **Missing Value Removal:** Dropped records with null `track_name` or `artists` (`114,000 -> 113,999`).
- **Column & String Normalization:** Removed non-analytical metadata (`explicit`, `release_date` if present) and stripped formatting brackets/quotes from artist strings.
- **Multi-Genre Deduplication (`113,999 -> 81,343`):** Because the raw dataset pulls 1,000 tracks per genre, popular cross-genre tracks appeared multiple times under different `track_genre` labels. Rather than dropping secondary genres with `keep='first'`, the pipeline groups by `(track_name, artists)` and merges all unique genres into a comma-separated string before deduplicating.

### 2. Exploratory Data Analysis (`02_exploratory_data_analysis.py`)
- Generated 5 core diagnostic visualizations on the cleaned dataset (`81,343` tracks):
  1. Feature correlation matrix heatmap
  2. Distributions of the 9 numerical audio features
  3. Energy vs. Acousticness structural scatter relationship
  4. Top 10 genres frequency distribution (exploding multi-genre tags so secondary genres are accurately counted)
  5. Popularity vs. Danceability distribution

### 3. Feature Selection & Scaling (`03_feature_selection_and_scaling.py`)
- Selected **9 core acoustic and musical attributes** representing rhythm, energy, timbre, and mood:
  - `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`
- Applied **Min-Max Normalization** (`MinMaxScaler`) to scale all 9 features into the uniform $[0, 1]$ range so high-magnitude features like `tempo` (BPM) and `loudness` (dB) do not dominate distance calculations.

### 4. Unsupervised Clustering (`04_kmeans_clustering.py`)
- Evaluated inertia across candidate cluster counts using the **Elbow Method** and partitioned the 81,343 tracks into **$K = 5$ acoustic clusters** (`cluster` `0`–`4`) using `KMeans`.

---

## 🧠 How the Recommendation Engine Works (`app.py`)

When a user builds a seed list and clicks **New Recommend**, SP-REC executes a 6-stage hybrid pipeline:

1. **Weighted Target Cluster Selection:** Groups the user's selected tracks by their assigned K-Means `cluster` (`0`–`4`) and performs a weighted random draw proportional to cluster frequency. For example, if a user selects 3 Metal tracks and 1 Classical track, there is a 75% probability of targeting the Metal cluster and a 25% probability of targeting the Classical cluster—preserving minority tastes without averaging them together.
2. **Candidate Filtering & Mix Toggle:** Restricts the candidate pool to tracks within the chosen `target_cluster`, excluding already-selected `track_id`s, matching `(track_name, artists)` pairs across different albums, and (if **Exclude Remix / Mix** is checked) tracks matching regex keywords (`remix`, `mix`, `edit`, `club`, `dub`, `radio edit`, `vip`, `mashup`, `rework`, `bootleg`).
3. **Local Sub-Profile Vector:** Computes the mean 9-dimensional audio vector $\mathbf{p}$ exclusively from the seed tracks belonging to `target_cluster`.
4. **Linear Normalized Euclidean Similarity:** Computes the Euclidean distance $d(\mathbf{p}, \mathbf{x}) = \sqrt{\sum_{i=1}^{9} (p_i - x_i)^2}$ between the local profile vector $\mathbf{p}$ and each candidate track $\mathbf{x}$. Since all 9 features lie in $[0, 1]$, the theoretical maximum distance is $d_{\max} = \sqrt{9} = 3$, yielding a bounded linear similarity score in $[0, 1]$:
   $$\text{Similarity} = 1 - \frac{d}{3}$$
5. **Jaccard Multi-Genre Affinity Bonus:** Extracts the set of all genres $G_{\text{seed}}$ from the seed tracks in `target_cluster` and compares it against each candidate's genre set $G_{\text{cand}}$:
   $$J(G_{\text{seed}}, G_{\text{cand}}) = \frac{|G_{\text{seed}} \cap G_{\text{cand}}|}{|G_{\text{seed}} \cup G_{\text{cand}}|}$$
   Adds a weighted genre bonus proportional to $J(G_{\text{seed}}, G_{\text{cand}})$ (capped at `1.0`), rewarding multi-genre overlap without locking users into a strict filter bubble.
6. **Top-15 Diversity Sampling:** Ranks the top 15 highest-scoring candidates and randomly samples one track so repeated clicks deliver fresh discoveries within the user's top affinity band.

---

## 🗂️ Project Structure

```text
sprec-spotify-recommend-system-data-mining-project/
├── app.py                                    # Streamlit web UI & hybrid recommendation engine
├── spotify_clustered.csv                     # Final K-Means clustered multi-genre dataset (81,343 tracks, K=5)
├── requirements.txt                          # Python dependencies for deployment
├── README.md                                 # Project documentation, methodology & live demo link
└── pipeline/                                 # End-to-end data mining pipeline
    ├── 01_data_cleaning.py                   # Null handling, multi-genre groupby aggregation & deduplication
    ├── 02_exploratory_data_analysis.py       # Correlation heatmap, distributions & exploded top-10 genres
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
- **Data Processing:** Pandas, NumPy, Regular Expressions (`re`)
- **Machine Learning:** Scikit-learn (`KMeans`, `MinMaxScaler`, `euclidean_distances`)