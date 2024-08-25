import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from PIL import Image
import time
from sklearn.neighbors import KNeighborsClassifier


def normalize_and_save(x, y, features, file_path):
    indices = np.random.permutation(x.shape[0])
    x = x[indices]
    y = y[indices]
    x_norm = (x - x.min(axis=0)) / (x.max(axis=0) - x.min(axis=0))
    normalized = pd.DataFrame(x_norm, columns=features)
    normalized["track_genre"] = y
    normalized.to_csv(file_path, index=False)
    return x, y


def load_data(file_path, features, target):
    df = pd.read_csv(file_path)
    df.dropna(subset=features + [target], inplace=True)
    df = df.drop_duplicates(subset="track_id", keep="first")
    x = df[features].copy().values
    y = df[target].copy().values
    return x, y


def train_val_test_split(x, y, train_size, val_size):
    train_size /= 100.0
    val_size /= 100.0
    n = x.shape[0]
    train_end = int(train_size * n)
    val_end = int((train_size + val_size) * n)
    x_train, y_train = x[:train_end], y[:train_end]
    x_val, y_val = x[train_end:val_end], y[train_end:val_end]
    x_test, y_test = x[val_end:], y[val_end:]
    return x_train, y_train, x_val, y_val, x_test, y_test


def run_knn():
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
    # x, y = load_data(csv_file_path, features, target)
    # x, y = normalize_and_save(x, y, features, normalized_csv_file_path)
    df_normalized = pd.read_csv(normalized_csv_file_path)
    X_normalized = df_normalized[features].values
    y_normalized = df_normalized[target].values
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(
        X_normalized, y_normalized, 80, 10
    )
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/knn"))
    )
    from knn import KNN, Metrics

    # k_values = range(1, 50)
    # distance_metric = "manhattan"
    # accuracy_values = []
    # for k in k_values:
    #     knn = KNN(k, distance_metric)
    #     knn.fit(X_train, y_train)
    #     metrics_class = Metrics()
    #     metrics = knn.evaluate(X_val, y_val, metrics_class)
    #     accuracy_values.append(metrics["accuracy"])
    #     print("k =", k,"Accuracy=", metrics["accuracy"])

    # plt.figure(figsize=(10, 6))
    # plt.plot(k_values, accuracy_values, marker='o', linestyle='-', color='b')
    # plt.xlabel("k")
    # plt.ylabel("Accuracy (%)")
    # plt.title("k vs Accuracy for Manhattan Distance")
    # plt.grid(True)
    # plot_file_path = "figures/k_vs_accuracy(manhattan).png"
    # plt.savefig(plot_file_path)
    # plt.show()

    # # Define k and distance metric
    k = 14
    distance_metric = "cosine"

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


def run_linreg():
    sys.path.insert(
        0,
        os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../models/linear-regression")
        ),
    )
    from linear_regression import Regression

    data = np.loadtxt("../../data/external/linreg.csv", delimiter=",", skiprows=1)
    np.random.shuffle(data)
    X = data[:, 0]
    y = data[:, 1]
    train_size = int(0.8 * len(X))
    val_size = int(0.1 * len(X))
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = (
        X[train_size : train_size + val_size],
        y[train_size : train_size + val_size],
    )
    X_test, y_test = X[train_size + val_size :], y[train_size + val_size :]
    frames = []
    output_gif_path = "figures/regression_gifs/animated_presentation.gif"
    image_folder = "figures/regression_gifs/"
    best_k = None
    best_mse = float("inf")
    best_model = None
    num_iterations = 1000
    learning_rate = 0.01
    for k in range(1, 30):
        model = Regression(
            degree=k, learning_rate=learning_rate, n_iterations=num_iterations
        )
        model.fit(X_train, y_train)
        y_test_pred = model.predict(X_test)
        test_mse = model.mse(y_test, y_test_pred)
        print(f"Degree {k}: Test MSE = {test_mse}")
        if test_mse < best_mse:
            best_mse = test_mse
            best_k = k
            best_model = model
        fig, axs = plt.subplots(2, 2, figsize=(10, 8))
        axs[0, 0].scatter(X_train, y_train, color="blue", label="Train Data")
        axs[0, 0].scatter(X_test, y_test, color="red", label="Test Data")
        x_line = np.linspace(min(X), max(X), 100)
        y_line = model.predict(x_line)
        axs[0, 0].plot(x_line, y_line, color="black", label=f"Degree {k}")
        axs[0, 0].set_title(f"Polynomial Degree {k}")
        axs[0, 0].legend()
        axs[0, 1].plot(
            range(len(model.history["mse"])), model.history["mse"], color="red"
        )
        axs[0, 1].set_title("MSE over Iterations")
        axs[0, 1].set_xlabel("Iteration")
        axs[0, 1].set_ylabel("MSE")
        axs[1, 0].plot(
            range(len(model.history["std_dev"])),
            model.history["std_dev"],
            color="green",
        )
        axs[1, 0].set_title("Standard Deviation over Iterations")
        axs[1, 0].set_xlabel("Iteration")
        axs[1, 0].set_ylabel("Standard Deviation")
        axs[1, 1].plot(
            range(len(model.history["variance"])),
            model.history["variance"],
            color="blue",
        )
        axs[1, 1].set_title("Variance over Iterations")
        axs[1, 1].set_xlabel("Iteration")
        axs[1, 1].set_ylabel("Variance")
        image_path = os.path.join(image_folder, f"degree_{k}.png")
        plt.savefig(image_path)
        plt.close(fig)
        img = Image.open(image_path)
        frames.append(img)
    frames[0].save(
        output_gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=500,
        loop=0,
    )
    print(f"GIF saved at {output_gif_path}")
    best_model.save_model("best_polynomial_model.npy")
    print(f"Best degree: {best_k} with Test MSE = {best_mse}")
    best_model_loaded = Regression(degree=best_k)
    best_model_loaded.load_model("best_polynomial_model.npy")
    plt.figure(figsize=(10, 6))
    plt.scatter(X_train, y_train, color="blue", label="Train Data")
    plt.scatter(X_test, y_test, color="red", label="Test Data")
    x_line = np.linspace(min(X), max(X), 100)
    y_line = best_model_loaded.predict(x_line)
    plt.plot(x_line, y_line, color="black", label=f"Best Polynomial (degree {best_k})")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Polynomial Regression: Best Model")
    plt.legend()
    plt.show()


def save_gif(frames, filename, duration=500):
    frames[0].save(
        filename,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0,
    )


def regularize():
    sys.path.insert(
        0,
        os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../models/linear-regression")
        ),
    )
    from linear_regression import Regression

    data = np.loadtxt(
        "../../data/external/regularisation.csv", delimiter=",", skiprows=1
    )
    np.random.shuffle(data)
    X = data[:, 0]
    y = data[:, 1]
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X, y, 80, 10)
    plt.figure(figsize=(10, 6))
    plt.scatter(X_train, y_train, color="blue", label="Train Data")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Training Data")
    plt.legend()
    plt.show()
    degrees = range(5, 30)
    gif_dir = "figures/regularized_graphs/"
    os.makedirs(gif_dir, exist_ok=True)
    for reg_type in [None, "l1", "l2"]:
        frames = []
        reg_label = "No Regularization" if reg_type is None else reg_type.upper()
        for degree in degrees:
            model = Regression(degree=degree, regularization=reg_type)
            model.fit(X_train, y_train)
            y_val_pred = model.predict(X_val)
            mse = model.mse(y_val, y_val_pred)
            plt.figure(figsize=(10, 6))
            plt.scatter(X_val, y_val, color="red", label="Validation Data")
            x_line = np.linspace(min(X_val), max(X_val), 100)
            y_line = model.predict(x_line)
            plt.plot(
                x_line, y_line, color="black", label=f"Polynomial (degree {degree})"
            )
            plt.xlabel("x")
            plt.ylabel("y")
            plt.title(f"Polynomial Regression (degree {degree}) - {reg_label}")
            plt.legend()
            plt_path = f"{gif_dir}/plot_degree_{degree}_{reg_label}.png"
            plt.savefig(plt_path)
            plt.close()
            frames.append(Image.open(plt_path))
            print(f"Degree {degree} with {reg_label}: MSE = {mse}")
        gif_filename = f"{gif_dir}/{reg_label.lower().replace(' ', '_')}_regression.gif"
        save_gif(frames, gif_filename)
        print(f"Saved GIF: {gif_filename}")


def normalize_features(df, features):
    normalized_df = df.copy()
    for feature in features:
        min_val = df[feature].min()
        max_val = df[feature].max()
        normalized_df[feature] = (df[feature] - min_val) / (max_val - min_val)
    return normalized_df


def preprocess_spotify2_data():
    base_path = "../../data/external/spotify-2/"
    save_path = "../../data/interim/"
    files = ["train.csv", "validate.csv", "test.csv"]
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
    for file in files:
        df = pd.read_csv(os.path.join(base_path, file))
        df = df.drop_duplicates(subset=["track_id"])
        df = df[features + [target]]
        df = normalize_features(df, features)
        df.to_csv(os.path.join(save_path, file), index=False)


def load_processed_data():
    preprocess_spotify2_data()
    base_path = "../../data/interim/"
    train_df = pd.read_csv(os.path.join(base_path, "train.csv"))
    val_df = pd.read_csv(os.path.join(base_path, "validate.csv"))
    test_df = pd.read_csv(os.path.join(base_path, "test.csv"))
    features = [
        "loudness",
        "danceability",
        "popularity",
        "tempo",
        "energy",
        "valence",
        "instrumentalness",
        "acousticness",
    ]
    target = "track_genre"
    X_train = train_df[features].values
    y_train = train_df[target].values
    X_val = val_df[features].values
    y_val = val_df[target].values
    X_test = test_df[features].values
    y_test = test_df[target].values
    return X_train, y_train, X_val, y_val, X_test, y_test


def apply_best_knn_on_processed_spotify2(optimal_k, optimal_distance_metric):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/knn")))
    from knn import KNN, Metrics
    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data()
    knn_best = KNN(k=optimal_k, distance_metric=optimal_distance_metric)
    knn_best.fit(X_train, y_train)
    metrics_class = Metrics()
    val_metrics = knn_best.evaluate(X_val, y_val, metrics_class)
    print("Validation Metrics on Processed Spotify-2:")
    for metric, value in val_metrics.items():
        print(f"{metric}: {value}")
    test_metrics = knn_best.evaluate(X_test, y_test, metrics_class)
    print("Test Metrics on Processed Spotify-2:")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value}")

def measure_inference_time(model, X_test):
    start_time = time.time()
    model.predict(X_test)
    end_time = time.time()
    inference_time = end_time - start_time
    return inference_time

def plot_inference_time_vs_model_type():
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
    df_normalized = pd.read_csv(normalized_csv_file_path)
    X_normalized = df_normalized[features].values
    y_normalized = df_normalized[target].values
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X_normalized, y_normalized, 80, 10)
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/knn")))
    from knn import KNN, Metrics
    initial_knn = KNN(k=265, distance_metric="cosine")
    best_knn = KNN(k=40, distance_metric="euclidean")
    optimized_knn = KNN(k=14, distance_metric="manhattan")
    initial_knn.fit(X_train, y_train)
    best_knn.fit(X_train, y_train)
    optimized_knn.fit(X_train, y_train)
    sklearn_knn = KNeighborsClassifier(n_neighbors=265, metric="cosine")
    sklearn_knn.fit(X_train, y_train)
    initial_time = measure_inference_time(initial_knn, X_test)
    best_time = measure_inference_time(best_knn, X_test)
    optimized_time = measure_inference_time(optimized_knn, X_test)
    sklearn_time = measure_inference_time(sklearn_knn, X_test)
    model_types = ["Initial KNN", "Best KNN", "Optimized KNN", "Sklearn KNN"]
    inference_times = [initial_time, best_time, optimized_time, sklearn_time]
    plt.figure(figsize=(10, 6))
    plt.bar(model_types, inference_times, color=["blue", "green", "orange", "red"])
    plt.xlabel("Model Type")
    plt.ylabel("Inference Time (seconds)")
    plt.title("Inference Time vs Model Type")
    plt.savefig("figures/inference_time_vs_model_type.png")
    plt.show()

plot_inference_time_vs_model_type()
# optimal_k = 14
# optimal_distance_metric = "manhattan"

# apply_best_knn_on_processed_spotify2(optimal_k, optimal_distance_metric)

# run_knn()
# run_linreg()
# regularize()
