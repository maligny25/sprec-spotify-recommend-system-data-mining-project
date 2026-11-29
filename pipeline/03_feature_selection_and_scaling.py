import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv('spotify_cleaned.csv')

feature_cols = [
    'danceability', 'energy', 'loudness', 'speechiness',
    'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
]

scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(df[feature_cols])

df_scaled = pd.DataFrame(scaled_features, columns=feature_cols)

df_scaled['track_id'] = df['track_id'].values
df_scaled['track_name'] = df['track_name'].values
df_scaled['artists'] = df['artists'].values
df_scaled['track_genre'] = df['track_genre'].values

meta_cols = ['track_id', 'track_name', 'artists', 'track_genre']
final_df = df_scaled[meta_cols + feature_cols]

print("--- Feature Ranges After Normalization ---")
print(final_df[feature_cols].describe().T[['min', 'max']])

final_df.to_csv('spotify_features_scaled.csv', index=False)
print("\nProcess successful! 'spotify_features_scaled.csv' has been created.")
