import pandas as pd
import numpy as np
import sys
import os


def normalize_and_save(X, y, features, file_path):
    X_normalized = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
    normalized_df = pd.DataFrame(X_normalized, columns=features)
    normalized_df["track_genre"] = y
    normalized_df.to_csv(file_path, index=False)


def load_data(file_path, features, target):
    df = pd.read_csv(file_path)
    X = df[features].copy().values
    y = df[target].copy().values
    return X, y


def preprocess_data(X, y, features, normalized_file_path):
    mask = ~np.isnan(X).any(axis=1)
    X = X[mask]
    y = y[mask]
    return X, y


def train_val_test_split(X, y, train_size, val_size):
    train_size /= 100.0
    val_size /= 100.0
    n = X.shape[0]
    indices = np.random.permutation(n)
    train_end = int(train_size * n)
    val_end = int((train_size + val_size) * n)
    X_train, y_train = X[indices[:train_end]], y[indices[:train_end]]
    X_val, y_val = X[indices[train_end:val_end]], y[indices[train_end:val_end]]
    X_test, y_test = X[indices[val_end:]], y[indices[val_end:]]
    return X_train, y_train, X_val, y_val, X_test, y_test


# csv_file_path = "../../data/external/spotify.csv"
normalized_csv_file_path = "../../data/interim/spotify_normalized.csv"
features = [
    "loudness",
    "danceability",
    "popularity",
    "tempo",
    "energy",
    "valence",
    "instrumentalness",
    "acousticness",
    "duration_ms",
    "speechiness",
    "liveness",
]
target = "track_genre"

# Load, preprocess, and save data
X, y = load_data(normalized_csv_file_path, features, target)
X, y = preprocess_data(X, y, features, normalized_csv_file_path)

# Load the normalized data for further processing
df_normalized = pd.read_csv(normalized_csv_file_path)
X_normalized = df_normalized[features].values
y_normalized = df_normalized[target].values

# Splitting the data
X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(
    X_normalized, y_normalized, 80, 10
)

# Modify the path as needed for the knn.py import
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/knn"))
)
from knn import KNN, Metrics

# Define k and distance metric
k = 35
distance_metric = "manhattan"  # Change this to "cosine" or "euclidean" if desired

# Initialize KNN
knn = KNN(k, distance_metric)
knn.fit(X_train, y_train)

# Initialize Metrics class
metrics_class = Metrics()

# Evaluate on validation set
metrics = knn.evaluate(X_val, y_val, metrics_class)
print("Accuracy:", metrics["accuracy"])
print("Precision_micro:", metrics["precision_micro"])
print("Precision_macro:", metrics["precision_macro"])
print("Recall_micro:", metrics["recall_micro"])
print("Recall_macro:", metrics["recall_macro"])
print("f1_micro:", metrics["f1_micro"])
print("f1_macro:", metrics["f1_macro"])
