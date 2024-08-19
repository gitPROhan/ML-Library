import pandas as pd
import numpy as np
import sys
import os


def normalize_and_save(X, y, features, file_path):
    # Randomly shuffle the data before normalizing
    indices = np.random.permutation(X.shape[0])
    X = X[indices]
    y = y[indices]

    # Normalize the features
    X_normalized = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

    # Create a DataFrame and save to CSV
    normalized_df = pd.DataFrame(X_normalized, columns=features)
    normalized_df["track_genre"] = y
    normalized_df.to_csv(file_path, index=False)


def load_data(file_path, features, target):
    df = pd.read_csv(file_path)

    # Drop rows with missing values
    df.dropna(subset=features + [target], inplace=True)

    # Keep only the first occurrence of each track_id
    df = df.drop_duplicates(subset="track_id", keep="first")

    X = df[features].copy().values
    y = df[target].copy().values
    return X, y


def preprocess_data(X, y, features, normalized_file_path):
    # Handle missing values and duplicates in load_data already
    normalize_and_save(X, y, features, normalized_file_path)
    return X, y


def train_val_test_split(X, y, train_size, val_size):
    train_size /= 100.0
    val_size /= 100.0
    n = X.shape[0]

    # Calculate split points
    train_end = int(train_size * n)
    val_end = int((train_size + val_size) * n)

    # Split data serially since it's already shuffled
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    return X_train, y_train, X_val, y_val, X_test, y_test


# File paths
csv_file_path = "../../data/external/spotify.csv"
normalized_csv_file_path = "../../data/interim/spotify_normalized.csv"

# Features and target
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

# Load, preprocess, and save the shuffled and normalized data
X, y = load_data(csv_file_path, features, target)
X, y = preprocess_data(X, y, features, normalized_csv_file_path)

# Load the normalized data for further processing
df_normalized = pd.read_csv(normalized_csv_file_path)
X_normalized = df_normalized[features].values
y_normalized = df_normalized[target].values

# Splitting the data serially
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
distance_metric = "manhattan"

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
