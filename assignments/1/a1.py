import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from PIL import Image
import time
from sklearn.neighbors import KNeighborsClassifier


def normalize_data(x, y, features, file_path):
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


def split_data(x, y, train_size, val_size):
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
    # x, y = normalize_data(x, y, features, normalized_csv_file_path)
    df_normalized = pd.read_csv(normalized_csv_file_path)
    X_normalized = df_normalized[features].values
    y_normalized = df_normalized[target].values
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(
        X_normalized, y_normalized, 80, 10
    )
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/knn"))
    )
    from knn import KNN

    sys.path.insert(
        0,
        os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../performance-measures")
        ),
    )
    from metrics import Metrics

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

    k = 14
    distance_metric = "manhattan"
    knn = KNN(k, distance_metric)
    knn.fit(X_train, y_train)
    metrics_class = Metrics()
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
    x = data[:, 0]
    y = data[:, 1]
    x_train, y_train, x_val, y_val, x_test, y_test = split_data(x, y, 80, 10)

    # Visualize data
    plt.figure(figsize=(10, 6))
    plt.scatter(x_train, y_train, color="blue", label="Train Data")
    plt.scatter(x_val, y_val, color="green", label="Validation Data")
    plt.scatter(x_test, y_test, color="red", label="Test Data")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Data Splits")
    plt.legend()
    plt.savefig("figures/regression_data_splits.png")
    plt.show()

    # Make gifs
    output_folder = "figures/regression_gifs/"
    num_iterations = 1000
    learning_rate = 0.01
    k_values = [1, 2, 3, 4, 5]
    for k in k_values:
        frames = []
        output_gif_path = os.path.join(output_folder, f"gif_degree_{k}.gif")
        model = Regression(degree=k, learning_rate=learning_rate, epochs=num_iterations)
        x_poly = model.features(x_train)
        n_samples, n_features = x_poly.shape
        model.coefficients = np.random.randn(n_features)
        for iteration in range(num_iterations):
            y_pred = x_poly.dot(model.coefficients)
            error = y_pred - y_train
            mse = np.mean(error**2)
            variance = np.var(error)
            std_dev = np.std(error)
            model.measures["mse"].append(mse)
            model.measures["variance"].append(variance)
            model.measures["std_dev"].append(std_dev)
            gradients = (2 / n_samples) * x_poly.T.dot(error)
            model.coefficients -= learning_rate * gradients
            if (iteration + 1) % 100 == 0:
                fig, axs = plt.subplots(2, 2, figsize=(10, 8))
                axs[0, 0].scatter(x_train, y_train, color="blue", label="Train Data")
                axs[0, 0].scatter(x_test, y_test, color="red", label="Test Data")
                x_line = np.linspace(min(x), max(x), 100)
                y_line = model.predict(x_line)
                axs[0, 0].plot(
                    x_line, y_line, color="black", label=f"Iteration {iteration + 1}"
                )
                axs[0, 0].set_title(f"Polynomial Degree {k}, Iteration {iteration + 1}")
                axs[0, 0].legend()
                axs[0, 1].plot(
                    range(len(model.measures["mse"])),
                    model.measures["mse"],
                    color="red",
                )
                axs[0, 1].set_title("MSE over Iterations")
                axs[0, 1].set_xlabel("Iteration")
                axs[0, 1].set_ylabel("MSE")
                axs[1, 0].plot(
                    range(len(model.measures["std_dev"])),
                    model.measures["std_dev"],
                    color="green",
                )
                axs[1, 0].set_title("Standard Deviation over Iterations")
                axs[1, 0].set_xlabel("Iteration")
                axs[1, 0].set_ylabel("Standard Deviation")
                axs[1, 1].plot(
                    range(len(model.measures["variance"])),
                    model.measures["variance"],
                    color="blue",
                )
                axs[1, 1].set_title("Variance over Iterations")
                axs[1, 1].set_xlabel("Iteration")
                axs[1, 1].set_ylabel("Variance")
                image_path = os.path.join(
                    output_folder, f"degree_{k}_iteration_{iteration + 1}.png"
                )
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

    # Perform linear regression
    print("Linear Regression (Degree 1):-")
    linear_model = Regression(
        degree=1, learning_rate=learning_rate, epochs=num_iterations
    )
    linear_model.fit(x_train, y_train)
    y_train_pred = linear_model.predict(x_train)
    y_test_pred = linear_model.predict(x_test)
    train_mse = linear_model.mse(y_train, y_train_pred)
    test_mse = linear_model.mse(y_test, y_test_pred)
    train_std = np.std(y_train - y_train_pred)
    test_std = np.std(y_test - y_test_pred)
    train_var = np.var(y_train - y_train_pred)
    test_var = np.var(y_test - y_test_pred)
    print(
        f"Train MSE: {train_mse}, Train Std Dev: {train_std}, Train Variance: {train_var}"
    )
    print(f"Test MSE: {test_mse}, Test Std Dev: {test_std}, Test Variance: {test_var}")
    plt.figure(figsize=(10, 6))
    plt.scatter(x_train, y_train, color="blue", label="Train Data")
    plt.scatter(x_test, y_test, color="red", label="Test Data")
    x_line = np.linspace(min(x), max(x), 100)
    y_line = linear_model.predict(x_line)
    plt.plot(x_line, y_line, color="black", label="Fitted Line (Degree 1)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Linear Regression (Degree 1)")
    plt.legend()
    plt.savefig("figures/linear_regression_degree_1.png")
    plt.show()

    # Perform regression for degree > 1
    print("Polynomial Regression (Degree > 1)")
    best_k = None
    best_mse = float("inf")
    best_model = None
    for k in range(2, 31):
        model = Regression(degree=k, learning_rate=learning_rate, epochs=num_iterations)
        model.fit(x_train, y_train)
        y_train_pred = model.predict(x_train)
        y_test_pred = model.predict(x_test)
        train_mse = model.mse(y_train, y_train_pred)
        test_mse = model.mse(y_test, y_test_pred)
        train_std = np.std(y_train - y_train_pred)
        test_std = np.std(y_test - y_test_pred)
        train_var = np.var(y_train - y_train_pred)
        test_var = np.var(y_test - y_test_pred)
        print(f"Degree {k}: Train MSE: {train_mse}, Test MSE: {test_mse}")
        print(f"Degree {k}: Train Std Dev: {train_std}, Test Std Dev: {test_std}")
        print(f"Degree {k}: Train Variance: {train_var}, Test Variance: {test_var}")
        if test_mse < best_mse:
            best_mse = test_mse
            best_k = k
            best_model = model
    print(f"\nBest degree: {best_k}, MSE = {best_mse}")

    # Saving the coeffecients of the best model in a text file
    if best_model is not None:
        with open("best_model.txt", "w") as f:
            f.write(f"Degree: {best_k}\n")
            f.write(f"Learning Rate: {best_model.learning_rate}\n")
            f.write(f"Number of Iterations: {num_iterations}\n")
            f.write(f"Mean Squared Error: {best_mse}\n")
            f.write(f"Coefficients: {best_model.coefficients}\n")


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
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, 80, 10)

    # Visualize training data
    plt.figure(figsize=(10, 6))
    plt.scatter(X_train, y_train, color="blue", label="Train Data")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Training Data")
    plt.legend()
    plt.savefig("figures/regularization_data_visualization.png")
    plt.show()

    # Start comparing with regularization
    degrees = range(5, 30)
    parent_directory = "figures/regularized_graphs/"
    for reg_type in [None, "L1", "L2"]:
        frames = []
        reg_label = reg_type
        if reg_label == None:
            reg_label = "None"
        best_mse = float("inf")
        for degree in degrees:
            model = Regression(degree=degree, reg_type=reg_type)
            model.fit(X_train, y_train)
            y_val_pred = model.predict(X_val)
            residuals = y_val - y_val_pred
            mse = model.mse(y_val, y_val_pred)
            std_dev = np.std(residuals)
            variance = np.var(residuals)
            best_mse = min(best_mse, mse)

            plt.figure(figsize=(10, 6))
            plt.scatter(X_val, y_val, color="red", label="Validation Data")
            x_line = np.linspace(min(X_val), max(X_val), 100)
            y_line = model.predict(x_line)
            plt.plot(x_line, y_line, color="black", label=f"Polynomial degree {degree}")
            plt.xlabel("x")
            plt.ylabel("y")
            plt.title(f"Polynomial Regression degree {degree} - {reg_label}")
            plt.legend()

            plt_path = f"{parent_directory}/plot_degree_{degree}_{reg_label}.png"
            plt.savefig(plt_path)
            plt.close()
            frames.append(Image.open(plt_path))

            print(f"Degree = {degree} with {reg_label}:")
            print(f"Regularization = {reg_label}:")
            print(f"MSE = {mse}")
            print(f"Standard Deviation = {std_dev}")
            print(f"Variance = {variance}")
            print()

        gif_filename = f"{parent_directory}{reg_label}_regression.gif"
        frames[0].save(
            gif_filename,
            save_all=True,
            append_images=frames[1:],
            duration=500,
            loop=0,
        )
        print(f"Saved GIF: {gif_filename}")


def preprocess_spotify2_data():
    parent_directory = "../../data/external/spotify-2/"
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
        df = pd.read_csv(os.path.join(parent_directory, file))
        df = df.drop_duplicates(subset=["track_id"])
        df = df[features + [target]]
        for feature in features:
            min_val = df[feature].min()
            max_val = df[feature].max()
            df[feature] = (df[feature] - min_val) / (max_val - min_val)
        df.to_csv(os.path.join(save_path, file), index=False)


def load_processed_data():
    # preprocess_spotify2_data()
    parent_directory = "../../data/interim/"
    train_df = pd.read_csv(os.path.join(parent_directory, "train.csv"))
    val_df = pd.read_csv(os.path.join(parent_directory, "validate.csv"))
    test_df = pd.read_csv(os.path.join(parent_directory, "test.csv"))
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
    x_train = train_df[features].values
    y_train = train_df[target].values
    x_val = val_df[features].values
    y_val = val_df[target].values
    x_test = test_df[features].values
    y_test = test_df[target].values
    return x_train, y_train, x_val, y_val, x_test, y_test


def apply_best_knn_on_processed_spotify2(optimal_k, optimal_distance_metric):
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/knn"))
    )
    from knn import KNN

    sys.path.insert(
        0,
        os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../performance-measures")
        ),
    )
    from metrics import Metrics

    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data()
    knn_best = KNN(k=optimal_k, distance_metric=optimal_distance_metric)
    knn_best.fit(X_train, y_train)
    metrics_class = Metrics()
    val_metrics = knn_best.evaluate(X_val, y_val, metrics_class)
    print("Validation Metrics for Spotify-2:")
    for metric, value in val_metrics.items():
        print(f"{metric}: {value}")
    test_metrics = knn_best.evaluate(X_test, y_test, metrics_class)
    print("Test Metrics for Spotify-2:")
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
    x_normalized = df_normalized[features].values
    y_normalized = df_normalized[target].values
    x_train, y_train, x_val, y_val, x_test, y_test = split_data(
        x_normalized, y_normalized, 80, 10
    )
    sys.path.insert(
        0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/knn"))
    )
    from knn import KNN

    initial_knn = KNN(k=265, distance_metric="cosine")
    best_knn = KNN(k=40, distance_metric="euclidean")
    optimized_knn = KNN(k=14, distance_metric="manhattan")
    initial_knn.fit(x_train, y_train)
    best_knn.fit(x_train, y_train)
    optimized_knn.fit(x_train, y_train)
    sklearn_knn = KNeighborsClassifier(n_neighbors=265, metric="cosine")
    sklearn_knn.fit(x_train, y_train)
    initial_time = measure_inference_time(initial_knn, x_test)
    best_time = measure_inference_time(best_knn, x_test)
    optimized_time = measure_inference_time(optimized_knn, x_test)
    sklearn_time = measure_inference_time(sklearn_knn, x_test)
    model_types = ["Initial KNN", "Best KNN", "Optimized KNN", "Sklearn KNN"]
    inference_times = [initial_time, best_time, optimized_time, sklearn_time]
    plt.figure(figsize=(10, 6))
    plt.bar(model_types, inference_times, color=["blue", "green", "orange", "red"])
    plt.xlabel("Model Type")
    plt.ylabel("Inference Time (seconds)")
    plt.title("Inference Time vs Model Type")
    plt.savefig("figures/inference_time_vs_model_type.png")
    plt.show()


best_k = 14
best_metric = "manhattan"
# apply_best_knn_on_processed_spotify2(best_k, best_metric)
run_knn()
run_linreg()
regularize()
