import pandas as pd

RAW_DATA_PATH = "dataset.csv"
CLEANED_DATA_PATH = "spotify_cleaned.csv"

FEATURE_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]

META_COLS = ["track_id", "track_name", "artists", "track_genre"]


def clean_dataset(raw_path: str, output_path: str):
    df = pd.read_csv(raw_path)
    print(f"Raw dataset row count: {len(df):,}")

    df = df.dropna(subset=META_COLS + FEATURE_COLS)
    df = df.drop_duplicates(subset=["track_id"], keep="first").reset_index(drop=True)

    cleaned_df = df[META_COLS + FEATURE_COLS]
    cleaned_df.to_csv(output_path, index=False)

    print(f"Cleaned unique tracks count: {len(cleaned_df):,}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    clean_dataset(RAW_DATA_PATH, CLEANED_DATA_PATH)
