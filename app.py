import random
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.metrics.pairwise import euclidean_distances


st.set_page_config(page_title="SP-REC", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("spotify_clustered.csv")
    df["display_name"] = df["track_name"] + " - " + df["artists"]
    return df

df = load_data()

FEATURE_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]

MIX_KEYWORDS = r"\b(?:remix|mix|edit|club|dub|radio edit|vip|mashup|rework|bootleg)\b"

if "selected_songs" not in st.session_state:
    st.session_state.selected_songs = []

if "current_page" not in st.session_state:
    st.session_state.current_page = 1

if "active_track" not in st.session_state:
    st.session_state.active_track = None

if "recommended_song" not in st.session_state:
    st.session_state.recommended_song = None

PAGE_SIZE = 10


def add_song(song_dict):
    if not any(s["track_id"] == song_dict["track_id"] for s in st.session_state.selected_songs):
        st.session_state.selected_songs.append(song_dict)


def remove_song(track_id):
    st.session_state.selected_songs = [
        s for s in st.session_state.selected_songs if s["track_id"] != track_id
    ]


def parse_genres(genre_series):
    genres = set()
    for entry in genre_series.dropna():
        for g in str(entry).split(","):
            cleaned = g.strip().lower()
            if cleaned:
                genres.add(cleaned)
    return genres


def generate_recommendation(df, selected_songs, exclude_mixes=False, top_n=15):
    selected_ids = [s["track_id"] for s in selected_songs]
    selected_df = df[df["track_id"].isin(selected_ids)]

    if selected_df.empty:
        return

    cluster_counts = selected_df["cluster"].value_counts()
    target_cluster = random.choices(
        population=cluster_counts.index.tolist(),
        weights=cluster_counts.values.tolist(),
        k=1
    )[0]

    sub_selected_df = selected_df[selected_df["cluster"] == target_cluster]

    selected_pairs = set(
        zip(
            selected_df["track_name"].str.strip().str.lower(),
            selected_df["artists"].str.strip().str.lower()
        )
    )

    candidates_df = df[
        (df["cluster"] == target_cluster) & (~df["track_id"].isin(selected_ids))
    ].copy()

    if exclude_mixes:
        mask_mix = candidates_df["track_name"].str.contains(
            MIX_KEYWORDS, case=False, regex=True, na=False
        )
        candidates_df = candidates_df[~mask_mix]

    candidates_df = candidates_df[
        ~candidates_df.apply(
            lambda r: (
                str(r["track_name"]).strip().lower(),
                str(r["artists"]).strip().lower()
            ) in selected_pairs,
            axis=1
        )
    ]

    if candidates_df.empty:
        candidates_df = df[~df["track_id"].isin(selected_ids)].copy()

    local_profile = sub_selected_df[FEATURE_COLS].mean().values.reshape(1, -1)
    candidate_features = candidates_df[FEATURE_COLS].values
    distances = euclidean_distances(local_profile, candidate_features).flatten()

    candidates_df["similarity"] = (1 - (distances / 3.0)).clip(0.0, 1.0)

    target_genres = parse_genres(sub_selected_df["track_genre"])
    if target_genres:
        def genre_jaccard(genre_str):
            cand_genres = {g.strip().lower() for g in str(genre_str).split(",") if g.strip()}
            if not cand_genres:
                return 0.0
            overlap = len(target_genres & cand_genres)
            return overlap / len(target_genres | cand_genres)

        overlap_scores = candidates_df["track_genre"].apply(genre_jaccard)
        candidates_df["similarity"] = (
            candidates_df["similarity"] + (overlap_scores * 0.06)
        ).clip(upper=1.0)

    top_candidates = candidates_df.sort_values(by="similarity", ascending=False).head(top_n)
    chosen = top_candidates.sample(n=1).iloc[0]

    st.session_state.recommended_song = {
        "track_id": chosen["track_id"],
        "track_name": chosen["track_name"],
        "artists": chosen["artists"],
        "track_genre": chosen["track_genre"],
        "cluster": int(chosen["cluster"]),
        "similarity": float(chosen["similarity"])
    }


st.title("SP-REC 🎵", text_alignment="center")
st.subheader("Spotify Recommender", text_alignment="center")

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🔍 Song Search")
    search_query = st.text_input("Write an artist or a song name:", "")

    if search_query.strip():
        display_df = df[df["display_name"].str.contains(search_query, case=False, na=False)]
    else:
        display_df = df

    total_songs = len(display_df)
    total_pages = max(1, (total_songs - 1) // PAGE_SIZE + 1)

    if st.session_state.current_page > total_pages:
        st.session_state.current_page = 1

    start_idx = (st.session_state.current_page - 1) * PAGE_SIZE
    end_idx = start_idx + PAGE_SIZE
    page_tracks = display_df.iloc[start_idx:end_idx]

    st.caption(f"{total_songs:,} songs - Page {st.session_state.current_page} / {total_pages}")

    for _, row in page_tracks.iterrows():
        r_play, r_info, r_add = st.columns([0.8, 5, 1])

        is_already_added = any(s["track_id"] == row["track_id"] for s in st.session_state.selected_songs)

        with r_play:
            is_playing = (st.session_state.active_track == row["track_id"])
            play_icon = "🔊" if is_playing else "▶️"
            if st.button(play_icon, key=f"play_left_{row['track_id']}"):
                st.session_state.active_track = row["track_id"]
                st.rerun()
        with r_info:
            st.write(f"**{row['track_name']}** - *{row['artists']}*")
        with r_add:
            if st.button("➕" if not is_already_added else "✅", disabled=is_already_added, key=f"add_{row['track_id']}"):
                add_song({
                    "track_id": row["track_id"],
                    "track_name": row["track_name"],
                    "artists": row["artists"],
                    "track_genre": row["track_genre"],
                })
                st.rerun()

    st.divider()
    nav1, nav2, nav3 = st.columns([1, 2, 1])
    with nav1:
        if st.button("◀ Previous", disabled=st.session_state.current_page <= 1):
            st.session_state.current_page -= 1
            st.rerun()
    with nav2:
        st.markdown(f"<div style='text-align: center; padding-top: 5px;'>Page <b>{st.session_state.current_page}</b> / {total_pages}</div>", unsafe_allow_html=True)
    with nav3:
        if st.button("Next ▶", disabled=(st.session_state.current_page >= total_pages)):
            st.session_state.current_page += 1
            st.rerun()

with col2:
    st.subheader("Recommendation", text_alignment="center")

    mincol1, mincol2, mincol3 = st.columns([1, 1.4, 1])

    with mincol2:
        exclude_mixes = st.checkbox("Exclude Remix / Mix", value=False, key="exclude_mix_toggle")
        if st.button("New Recommend", use_container_width=True):
            if not st.session_state.selected_songs:
                st.warning("You must select at least one song. You can select the songs from the list on left side.")
            else:
                generate_recommendation(df, st.session_state.selected_songs, exclude_mixes=exclude_mixes)
                st.rerun()

    if st.session_state.recommended_song:
        rec = st.session_state.recommended_song
        with st.container(border=True):
            st.write(f"**{rec['track_name']}**")
            st.write(f"*{rec['artists']}*")
            st.caption(f"Genre: {rec['track_genre']}  •  Cluster: {rec['cluster']}  •  Match: %{rec['similarity'] * 100:.2f}")

            minplay, minadd = st.columns([1, 1])

            is_already_added = any(s["track_id"] == rec["track_id"] for s in st.session_state.selected_songs)

            with minplay:
                is_playing = (st.session_state.active_track == rec["track_id"])
                play_icon = "🔊" if is_playing else "▶️"
                if st.button(play_icon, key=f"play_middle_{rec['track_id']}"):
                    st.session_state.active_track = rec["track_id"]
                    st.rerun()

            with minadd:
                if st.button("➕" if not is_already_added else "✅", disabled=is_already_added,
                             key=f"add_middle_{rec['track_id']}"):
                    add_song({
                        "track_id": rec["track_id"],
                        "track_name": rec["track_name"],
                        "artists": rec["artists"],
                        "track_genre": rec["track_genre"],
                    })
                    st.rerun()


with col3:
    st.subheader("📋 Selected Songs")

    if not st.session_state.selected_songs:
        st.info("You must select at least one song. You can select the songs from the list on left side.")
    else:
        st.write(f"Selected Songs Count: **{len(st.session_state.selected_songs)}**")

        for song in st.session_state.selected_songs:
            s_play, s_info, s_del = st.columns([0.8, 5, 1])

            with s_play:
                is_playing = (st.session_state.active_track == song["track_id"])
                play_icon = "🔊" if is_playing else "▶️"
                if st.button(play_icon, key=f"play_right_{song['track_id']}"):
                    st.session_state.active_track = song["track_id"]
                    st.rerun()
            with s_info:
                st.write(f"🎵 **{song['track_name']}** - **{song['artists']}**")
            with s_del:
                if st.button("❌", key=f"del_{song['track_id']}"):
                    remove_song(song["track_id"])
                    st.rerun()

st.markdown("<div style='height: 120px;'></div>", unsafe_allow_html=True)

if st.session_state.active_track:
    st.markdown(
        """
        <style>
        .st-key-sticky_player {
            position: fixed !important;
            bottom: 0 !important;
            left: 0 !important;
            right: 0 !important;
            width: 100% !important;
            background-color: #0e1117 !important;
            border-top: 1px solid #2b2d3e !important;
            padding: 10px 24px 6px 24px !important;
            z-index: 999999 !important;
            box-shadow: 0 -4px 12px rgba(0, 0, 0, 0.5) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    active_row = df[df["track_id"] == st.session_state.active_track].iloc[0]
    is_already_added = any(s["track_id"] == st.session_state.active_track for s in st.session_state.selected_songs)

    player_box = st.container(key="sticky_player")
    with player_box:
        p_col1, p_col2 = st.columns([11, 1])
        with p_col1:
            embed_url = f"https://open.spotify.com/embed/track/{st.session_state.active_track}?utm_source=generator&theme=0"
            components.iframe(embed_url, height=80)
        with p_col2:
            if st.button("✖️", key="close_bottom_player", help="Close the music player"):
                st.session_state.active_track = None
                st.rerun()

            add_icon = "✅" if is_already_added else "➕"
            if st.button(add_icon, key="add_from_bottom_player", disabled=is_already_added,
                         help="Add to list" if not is_already_added else "It's already added"):
                add_song({
                    "track_id": active_row["track_id"],
                    "track_name": active_row["track_name"],
                    "artists": active_row["artists"],
                    "track_genre": active_row["track_genre"],
                })
                st.rerun()
