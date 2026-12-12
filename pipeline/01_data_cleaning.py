import pandas as pd

df = pd.read_csv('data.csv')

print(f"Track count before cleaning: {len(df)}")

drop_cols = ['release_date', 'explicit']
df = df.drop(columns=[col for col in drop_cols if col in df.columns])

df = df.dropna(subset=['track_name', 'artists'])

df['artists'] = df['artists'].astype(str).str.replace(r"[\[\]']", "", regex=True)

genre_map = (
    df.groupby(['track_name', 'artists'])['track_genre']
    .apply(lambda x: ', '.join(sorted(set(x.dropna()))))
    .reset_index()
)

df = df.drop_duplicates(subset=['track_name', 'artists'], keep='first').drop(columns=['track_genre'])
df = df.merge(genre_map, on=['track_name', 'artists'], how='left')

print(f"Track count after cleaning: {len(df)}")

df.to_csv('spotify_cleaned.csv', index=False)
print("Process complete! 'spotify_cleaned.csv' with multi-genre tags has been created.")
