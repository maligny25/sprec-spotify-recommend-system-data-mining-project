import pandas as pd
from sklearn.preprocessing import MinMaxScaler

CLEANED_DATA_PATH = "spotify_cleaned.csv"
SCALED_DATA_PATH = "spotify_features_scaled.csv"

FEATURE_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]

META_COLS = ["track_id", "track_name", "artists", "track_genre"]


def scale_features(input_path: str, output_path: str):
    df = pd.read_csv(input_path)

    scaler = MinMaxScaler()
    scaled_values = scaler.fit_transform(df[FEATURE_COLS])

    scaled_features_df = pd.DataFrame(scaled_values, columns=FEATURE_COLS)
    final_df = pd.concat([df[META_COLS], scaled_features_df], axis=1)

    final_df.to_csv(output_path, index=False)
    print(f"9 audio features scaled to [0, 1] -> {output_path}")


if __name__ == "__main__":
    scale_features(CLEANED_DATA_PATH, SCALED_DATA_PATH)
