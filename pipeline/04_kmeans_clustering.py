import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

df = pd.read_csv('spotify_features_scaled.csv')

feature_cols = [
    'danceability', 'energy', 'loudness', 'speechiness',
    'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
]
X = df[feature_cols].values

inertias = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_range, inertias, marker='o', color='purple', linewidth=2)
plt.title('Elbow Method for Optimal Number of Clusters (k)', fontsize=13, weight='bold')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia (Within-Cluster Sum of Squares)')
plt.xticks(k_range)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('elbow_method.png')
plt.show()

optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X)

cluster_summary = df.groupby('cluster')[feature_cols].mean()
print("--- Mean Audio Feature Values by Cluster ---")
print(cluster_summary)

plt.figure(figsize=(10, 5))
sns.heatmap(cluster_summary, annot=True, fmt='.2f', cmap='YlGnBu')
plt.title('Cluster Profiles by Audio Features (Mean Values)', fontsize=13, weight='bold')
plt.ylabel('Cluster ID')
plt.tight_layout()
plt.savefig('cluster_profiles_heatmap.png')
plt.show()

df.to_csv('spotify_clustered.csv', index=False)
print("\nProcess complete! 'spotify_clustered.csv', 'elbow_method.png', and 'cluster_profiles_heatmap.png' are ready.")
