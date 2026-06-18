import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("customer_data.csv")

# Features for clustering
X = df[['Income', 'SpendingScore']]

# Create K-Means Model
kmeans = KMeans(n_clusters=4, random_state=42)

# Train model and assign clusters
df['Cluster'] = kmeans.fit_predict(X)

# Plot clusters
plt.figure(figsize=(8,6))

plt.scatter(
    df['Income'],
    df['SpendingScore'],
    c=df['Cluster']
)

# Plot centroids
plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=200,
    marker='X'
)

plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using K-Means")

plt.show()
# After training K-Means

kmeans.fit(X)

df["Cluster"] = kmeans.labels_

print(df)
print(df.groupby("Cluster")[["Income", "SpendingScore"]].mean())
df.to_csv("customer_segments.csv", index=False)

print("File Saved Successfully!")
plt.figure(figsize=(8,6))

for i in range(4):
    plt.scatter(
        X[df["Cluster"] == i, 0],
        X[df["Cluster"] == i, 1],
        label=f"Cluster {i}"
    )

plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=300,
    marker="X",
    label="Centroids"
)

plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")
plt.legend()
plt.show()