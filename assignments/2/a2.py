import pandas as pd
import numpy as np
import sys
import os

kmeans_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../models/k-means")
)
sys.path.append(kmeans_dir)
from kmeans import KMeans

def kmeans_clustering():
    data = pd.read_feather("../../data/external/word-embeddings.feather")
    embeddings = np.array(data["vit"].tolist())
    k = 30
    model = KMeans(k=k)
    model.fit(embeddings)
    cluster_labels = model.predict(embeddings)
    data["cluster"] = cluster_labels
    for cluster in range(k):
        words_in_cluster = data[data["cluster"] == cluster]["words"].tolist()
        print(f"Cluster {cluster}:")
        print(", ".join(words_in_cluster))
        print("-" * 50)


kmeans_clustering()
