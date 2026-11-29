import pandas as pd

df = pd.read_csv('data.csv')

print(f"Track count before cleaning: {len(df)}")

drop_cols = ['release_date', 'explicit']
df = df.drop(columns=[col for col in drop_cols if col in df.columns])

df = df.dropna(subset=['name', 'artists'])

df = df.drop_duplicates(subset=['name', 'artists'], keep='first')

df['artists'] = df['artists'].astype(str).str.replace(r"[\[\]']", "", regex=True)

print(f"Track count after cleaning: {len(df)}")

df.to_csv('spotify_cleaned.csv', index=False)
print("Process complete! 'spotify_cleaned.csv' has been created.")
