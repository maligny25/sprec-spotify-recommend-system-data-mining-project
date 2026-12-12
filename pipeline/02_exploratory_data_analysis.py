import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('spotify_cleaned.csv')

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

numeric_cols = ['popularity', 'danceability', 'energy', 'loudness',
                'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']

plt.figure(figsize=(10, 8))
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', cbar=True)
plt.title("Correlation Matrix of Audio Features", fontsize=14, weight='bold')
plt.tight_layout()
plt.savefig("1_correlation_matrix.png")
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df['danceability'], kde=True, ax=axes[0], color='teal')
axes[0].set_title('Danceability Distribution')
axes[0].set_xlabel('Danceability')
axes[0].set_ylabel('Count')

sns.histplot(df['energy'], kde=True, ax=axes[1], color='coral')
axes[1].set_title('Energy Distribution')
axes[1].set_xlabel('Energy')
axes[1].set_ylabel('Count')

sns.histplot(df['valence'], kde=True, ax=axes[2], color='purple')
axes[2].set_title('Valence (Positivity) Distribution')
axes[2].set_xlabel('Valence')
axes[2].set_ylabel('Count')

plt.tight_layout()
plt.savefig("2_feature_distributions.png")
plt.show()

plt.figure(figsize=(8, 6))
sns.scatterplot(data=df.sample(2000, random_state=42), x='energy', y='acousticness', alpha=0.5, color='crimson')
plt.title("Energy vs. Acousticness Inverse Relationship (2000 Sample)", fontsize=13)
plt.xlabel("Energy")
plt.ylabel("Acousticness")
plt.tight_layout()
plt.savefig("3_energy_vs_acousticness.png")
plt.show()

top_genres = (
    df['track_genre']
    .dropna()
    .str.split(', ')
    .explode()
    .value_counts()
    .head(10)
)
plt.figure(figsize=(10, 5))
sns.barplot(x=top_genres.values, y=top_genres.index, palette="viridis")
plt.title("Top 10 Genres by Track Count in Dataset", fontsize=13)
plt.xlabel("Number of Tracks")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig("4_top_genres.png")
plt.show()

pop_bins = pd.cut(df['popularity'], bins=10)
pop_agg = df.groupby(pop_bins, observed=False)['danceability'].mean().reset_index()
pop_agg['popularity_range'] = pop_agg['popularity'].astype(str)

plt.figure(figsize=(8, 5))
sns.lineplot(data=pop_agg, x='popularity_range', y='danceability', color='darkgreen', marker='o')
plt.title("Average Danceability across Popularity Levels", fontsize=13)
plt.xlabel("Popularity Range (0-100)")
plt.ylabel("Average Danceability")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("5_popularity_vs_danceability.png")
plt.show()

print("All charts have been successfully generated and saved as PNG files!")
