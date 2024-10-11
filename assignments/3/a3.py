import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import (
    MinMaxScaler,
    StandardScaler,
    LabelEncoder,
    OneHotEncoder,
)
from sklearn.impute import SimpleImputer
import sys
import numpy as np
import wandb

figures_dir = "figures"
interim_dir = "../../data/interim"

wine_dataset_path = "../../data/external/WineQT.csv"
wine_data = pd.read_csv(wine_dataset_path)
processed_wine_dataset_path = "../../data/interim/WineQT_processed.csv"
processed_wine_data = pd.read_csv(processed_wine_dataset_path)

advertisement_dataset_path = "../../data/external/advertisement.csv"
advertisement_data = pd.read_csv(advertisement_dataset_path)
processed_advertisement_dataset_path = "../../data/interim/advertisement_processed.csv"
processed_advertisement_data = pd.read_csv(processed_advertisement_dataset_path)

housing_dataset_path = "../../data/external/HousingData.csv"
housing_data = pd.read_csv(housing_dataset_path)
processed_housing_dataset_path = "../../data/interim/HousingData_processed.csv"
processed_housing_data = pd.read_csv(processed_housing_dataset_path)

diabetes_dataset_path = "../../data/external/diabetes.csv"
diabetes_data = pd.read_csv(diabetes_dataset_path)
processed_diabetes_dataset_path = "../../data/interim/diabetes_processed.csv"
processed_diabetes_data = pd.read_csv(processed_diabetes_dataset_path)

spotify_dataset_path = "../../data/interim/spotify_normalized.csv"
spotify_data = pd.read_csv(spotify_dataset_path)
processed_spotify_dataset_path = "../../data/interim/spotify_reduced_autoencoder.csv"
processed_spotify_data = pd.read_csv(processed_spotify_dataset_path)
spotify_normalized_path = "../../data/interim/spotify_normalized.csv"
spotify_normalized = pd.read_csv(spotify_normalized_path)

MLP_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/MLP"))

sys.path.append(MLP_dir)
from MLP import MLPClassifierMultiLabel

sys.path.append(MLP_dir)
from MLP import MLP

Metrics_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../performance-measures")
)
sys.path.append(Metrics_dir)
from metrics import Metrics

AutoEncoders_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../models/AutoEncoders")
)
sys.path.append(AutoEncoders_dir)
from AutoEncoders import AutoEncoder

KNN_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/knn"))
sys.path.append(KNN_dir)
from knn import KNN


def plot_label_distribution(df):
    for column in df.columns:
        plt.figure(figsize=(10, 6))
        plt.hist(
            df[column].dropna(),
            bins=30,
            color="skyblue",
            edgecolor="black",
            alpha=0.7,
        )
        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")
        plt.grid(True)
        path = os.path.join("figures/wine", f"{column}_distribution.png")
        plt.savefig(path)
        plt.tight_layout()


def normalize_and_standardize_data(df):
    imputer = SimpleImputer(strategy="mean")
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    features = df_imputed.drop(columns=["quality", "Id"])
    scaler_minmax = MinMaxScaler()
    normalized_data = scaler_minmax.fit_transform(features)
    scaler_standard = StandardScaler()
    standardized_data = scaler_standard.fit_transform(normalized_data)
    standardized_df = pd.DataFrame(standardized_data, columns=features.columns)
    final_df = pd.concat([standardized_df, df_imputed[["quality"]]], axis=1)
    return final_df


def analysis_and_preprocessing_wine():
    stats = wine_data.describe().loc[["mean", "std", "min", "max"]]
    print("Dataset Stats:\n", stats)
    plot_label_distribution(wine_data)
    processed_wine_data = normalize_and_standardize_data(wine_data)
    processed_file_path = os.path.join(interim_dir, "WineQT_processed.csv")
    processed_wine_data.to_csv(processed_file_path, index=False)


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


def classify_wine_data():
    wandb.init()
    X = processed_wine_data.iloc[:, :-1].values
    y = processed_wine_data.iloc[:, -1].values
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, 80, 10)
    encoder = OneHotEncoder(sparse=False)
    y_train_one_hot = encoder.fit_transform(y_train.reshape(-1, 1))
    y_val_one_hot = encoder.transform(y_val.reshape(-1, 1))
    y_test_one_hot = encoder.transform(y_test.reshape(-1, 1))
    mlp = MLP(
        n_input=X_train.shape[1],
        n_neurons_per_layer=[32, 64],
        n_output=y_train_one_hot.shape[1],
        learning_rate=0.01,
        activation_functions=["sigmoid", "sigmoid"],
        optimizer="mini-batch",
        batch_size=16,
        epochs=200,
    )
    mlp.fit(X_train, y_train_one_hot, X_val, y_val_one_hot)
    y_pred_test = mlp.predict(X_test)
    y_pred_test = encoder.categories_[0][y_pred_test]

    # count_pred = {}
    # for i in range(len(y_test)):
    #     if y_test[i] == y_pred_test[i]:
    #         if y_test[i] not in count_pred:
    #             count_pred[y_test[i]] = 0
    #         count_pred[y_test[i]] += 1
    # for key, value in count_pred.items():
    #     print(key, ":", value)

    metrics_class = Metrics()
    metrics = metrics_class.calculate_metrics(y_test, y_pred_test)
    print("Accuracy:", metrics["accuracy"])
    print("Precision_micro:", metrics["precision_micro"])
    print("Precision_macro:", metrics["precision_macro"])
    print("Recall_micro:", metrics["recall_micro"])
    print("Recall_macro:", metrics["recall_macro"])
    print("f1_micro:", metrics["f1_micro"])
    print("f1_macro:", metrics["f1_macro"])
    mlp.gradient_check(X_test, y_test_one_hot)


def train_model_wine():
    wandb.init()
    config = wandb.config
    X = processed_wine_data.iloc[:, :-1].values
    y = processed_wine_data.iloc[:, -1].values
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, 80, 10)
    encoder = OneHotEncoder(sparse=False)
    y_train_one_hot = encoder.fit_transform(y_train.reshape(-1, 1))
    y_val_one_hot = encoder.transform(y_val.reshape(-1, 1))
    y_test_one_hot = encoder.transform(y_test.reshape(-1, 1))
    mlp = MLP(
        n_input=X_train.shape[1],
        n_neurons_per_layer=config.n_neurons_per_layer,
        n_output=y_train_one_hot.shape[1],
        learning_rate=config.learning_rate,
        activation_functions=config.activation_functions,
        optimizer=config.optimizer,
        batch_size=32,
        epochs=100,
    )
    mlp.fit(X_train, y_train_one_hot, X_val, y_val_one_hot)
    y_pred_train = mlp.predict(X_train)
    y_pred_val = mlp.predict(X_val)
    y_pred_train = encoder.categories_[0][y_pred_train]
    y_pred_val = encoder.categories_[0][y_pred_val]
    metrics_class = Metrics()
    val_metrics = metrics_class.calculate_metrics(y_val, y_pred_val)
    print("Accuracy:", val_metrics["accuracy"])
    print("Precision_micro:", val_metrics["precision_micro"])
    print("Precision_macro:", val_metrics["precision_macro"])
    print("Recall_micro:", val_metrics["recall_micro"])
    print("Recall_macro:", val_metrics["recall_macro"])
    print("f1_micro:", val_metrics["f1_micro"])
    print("f1_macro:", val_metrics["f1_macro"])


def save_params_wine(sweep_id):
    api = wandb.Api()
    sweep_runs = api.runs(
        path="rohanshridhar1-iiit-hyderabad/mlp_classification_hyperparameter_tuning",
        filters={"sweep": sweep_id},
    )
    best_run = sorted(sweep_runs, key=lambda run: run.summary["val_acc"], reverse=True)[
        0
    ]
    best_params = best_run.config
    with open("best_model_params_wine.txt", "w") as f:
        f.write("Best Model Hyperparameters:\n")
        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")
    print("Best sweep model parameters saved to best_model_params_wine.txt")


def tune_hyperparameters_wine():
    sweep_config = {
        "method": "grid",
        "metric": {
            "name": "val_acc",
            "goal": "maximize",
        },
        "parameters": {
            "learning_rate": {"values": [0.01, 0.05, 0.1]},
            "n_neurons_per_layer": {"values": [[32, 64], [32, 32], [64, 64]]},
            "activation_functions": {
                "values": [["sigmoid", "sigmoid"], ["relu", "relu"], ["tanh", "tanh"]]
            },
            "optimizer": {"values": ["sgd", "batch", "mini-batch"]},
        },
    }
    sweep_id = wandb.sweep(
        sweep_config, project="mlp_classification_hyperparameter_tuning"
    )
    wandb.agent(sweep_id, function=train_model_wine)
    save_params_wine(sweep_id)


def analyze_hyperparameters_effects():
    wandb.init()
    X = processed_wine_data.iloc[:, :-1].values
    y = processed_wine_data.iloc[:, -1].values
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, 80, 10)
    encoder = OneHotEncoder(sparse=False)
    y_train_one_hot = encoder.fit_transform(y_train.reshape(-1, 1))
    y_val_one_hot = encoder.transform(y_val.reshape(-1, 1))
    y_test_one_hot = encoder.transform(y_test.reshape(-1, 1))

    activation_variants = {}
    for activation in ["sigmoid", "tanh", "relu", "linear"]:
        mlp = MLP(
            n_input=X_train.shape[1],
            n_neurons_per_layer=[32, 64],
            n_output=y_train_one_hot.shape[1],
            learning_rate=0.01,
            activation_functions=[activation, activation],
            optimizer="mini-batch",
            batch_size=16,
            epochs=200,
        )
        mlp.fit(X_train, y_train_one_hot, X_val, y_val_one_hot)
        activation_variants[activation] = mlp.history["loss"]
    plt.figure(figsize=(10, 6))
    for activation, loss_history in activation_variants.items():
        plt.plot(
            np.arange(1, len(loss_history) + 1),
            loss_history,
            label=f"{activation} Activation",
        )
    plt.title("Loss vs Epochs for Different Activation Functions")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    path = os.path.join(figures_dir, "hyperparameter_analysis/activation.png")
    plt.savefig(path)
    plt.tight_layout()
    plt.show()

    lr_variants = {}
    for lr in [0.01, 0.05, 0.1, 0.005]:
        mlp = MLP(
            n_input=X_train.shape[1],
            n_neurons_per_layer=[32, 64],
            n_output=y_train_one_hot.shape[1],
            learning_rate=lr,
            activation_functions=["sigmoid", "sigmoid"],
            optimizer="mini-batch",
            batch_size=16,
            epochs=200,
        )
        mlp.fit(X_train, y_train_one_hot, X_val, y_val_one_hot)
        lr_variants[lr] = mlp.history["loss"]
    plt.figure(figsize=(10, 6))
    for lr, loss_history in lr_variants.items():
        plt.plot(
            np.arange(1, len(loss_history) + 1),
            loss_history,
            label=f"{lr} Learning Rate",
        )
    plt.title("Loss vs Epochs for Different Learning Rates")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    path = os.path.join(figures_dir, "hyperparameter_analysis/learning_rate.png")
    plt.savefig(path)
    plt.tight_layout()
    plt.show()

    batch_variants = {}
    for batch in [8, 16, 32, 64]:
        mlp = MLP(
            n_input=X_train.shape[1],
            n_neurons_per_layer=[32, 64],
            n_output=y_train_one_hot.shape[1],
            learning_rate=0.01,
            activation_functions=["sigmoid", "sigmoid"],
            optimizer="mini-batch",
            batch_size=batch,
            epochs=200,
        )
        mlp.fit(X_train, y_train_one_hot, X_val, y_val_one_hot)
        batch_variants[batch] = mlp.history["loss"]
    plt.figure(figsize=(10, 6))
    for batch, loss_history in batch_variants.items():
        plt.plot(
            np.arange(1, len(loss_history) + 1),
            loss_history,
            label=f"{batch} Batch Size",
        )
    plt.title("Loss vs Epochs for Different Batch Sizes")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    path = os.path.join(figures_dir, "hyperparameter_analysis/batch_size.png")
    plt.savefig(path)
    plt.tight_layout()
    plt.show()


def analysis_and_preprocessing_advertisement(df):
    label_encoder = LabelEncoder()
    categorical_columns = [
        "gender",
        "education",
        "married",
        "city",
        "occupation",
        "most bought item",
    ]
    for column in categorical_columns:
        df[column] = label_encoder.fit_transform(df[column])
    df["labels"] = df["labels"].str.split()
    all_labels = set([label for sublist in df["labels"] for label in sublist])
    for label in all_labels:
        df[label] = df["labels"].apply(lambda x: 1 if label in x else 0)
    df = df.drop("labels", axis=1)
    # scaler = MinMaxScaler()
    # df = scaler.fit_transform(
    #     df[["income", "purchase_amount", "age", "children", "city"]]
    # )
    non_standardized = [
        "age",
        "income",
        "education",
        "children",
        "city",
        "occupation",
        "purchase_amount",
        "most bought item",
    ]
    standard_scaler = StandardScaler()
    df[non_standardized] = standard_scaler.fit_transform(df[non_standardized])
    df.to_csv("../../data/interim/advertisement_processed.csv", index=False)


def calculate_metrics_multilabel(y_true, y_pred):
    metrics = {}
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    true_positive = np.sum(np.all(y_true == y_pred, axis=1))
    false_positive = np.sum(np.all((y_pred != y_true), axis=1))
    false_negative = y_true.shape[0] - true_positive
    metrics["micro_precision"] = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) > 0
        else 0
    )
    metrics["micro_recall"] = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) > 0
        else 0
    )
    metrics["micro_f1"] = (
        2
        * (metrics["micro_precision"] * metrics["micro_recall"])
        / (metrics["micro_precision"] + metrics["micro_recall"])
        if (metrics["micro_precision"] + metrics["micro_recall"]) > 0
        else 0
    )
    num_classes = y_true.shape[1]
    precision_list = []
    recall_list = []
    for i in range(num_classes):
        true_positive = np.sum((y_true[:, i] == 1) & (y_pred[:, i] == 1))
        false_positive = np.sum((y_pred[:, i] == 1) & (y_true[:, i] == 0))
        false_negative = np.sum((y_true[:, i] == 1) & (y_pred[:, i] == 0))
        precision = (
            true_positive / (true_positive + false_positive)
            if (true_positive + false_positive) > 0
            else 0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if (true_positive + false_negative) > 0
            else 0
        )
        precision_list.append(precision)
        recall_list.append(recall)
    metrics["macro_precision"] = np.mean(precision_list)
    metrics["macro_recall"] = np.mean(recall_list)
    metrics["macro_f1"] = (
        2
        * (metrics["macro_precision"] * metrics["macro_recall"])
        / (metrics["macro_precision"] + metrics["macro_recall"])
        if (metrics["macro_precision"] + metrics["macro_recall"]) > 0
        else 0
    )
    metrics["hamming_loss"] = np.mean(np.any(y_true != y_pred, axis=1))
    return metrics


def classify_advertisement_data():
    wandb.init()
    X = processed_advertisement_data.iloc[:, :-8].values
    y = processed_advertisement_data.iloc[:, -8:].values
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, 80, 10)
    mlp = MLPClassifierMultiLabel(
        n_input=X_train.shape[1],
        n_neurons_per_layer=[48, 16],
        n_output=y_train.shape[1],
        learning_rate=0.5,
        activation_functions=["tanh", "tanh"],
        optimizer="mini-batch",
        epochs=100,
    )
    mlp.fit(X_train, y_train, X_val, y_val)
    y_pred = mlp.predict(X_val)
    correct_predictions = np.sum(np.all(y_pred == y_val, axis=1))
    total_samples = y_val.shape[0]
    accuracy = (correct_predictions / total_samples) * 100
    print(f"Accuracy: {accuracy:.4f}")
    metrics = calculate_metrics_multilabel(y_val, y_pred)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


def train_model_advertisement():
    wandb.init()
    config = wandb.config
    X = processed_advertisement_data.iloc[:, :-8].values
    y = processed_advertisement_data.iloc[:, -8:].values
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, 80, 10)
    mlp = MLPClassifierMultiLabel(
        n_input=X_train.shape[1],
        n_neurons_per_layer=config.n_neurons_per_layer,
        n_output=y_train.shape[1],
        learning_rate=config.learning_rate,
        activation_functions=config.activation_functions,
        optimizer=config.optimizer,
        epochs=100,
    )
    mlp.fit(X_train, y_train, X_val, y_val)
    y_pred = mlp.predict(X_val)
    correct_predictions = np.sum(np.all(y_pred == y_val, axis=1))
    total_samples = y_val.shape[0]
    accuracy = (correct_predictions / total_samples) * 100
    print(f"Accuracy: {accuracy:.4f}")
    metrics = calculate_metrics_multilabel(y_val, y_pred)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


def save_params_advertisement(sweep_id):
    api = wandb.Api()
    sweep_runs = api.runs(
        path="rohanshridhar1-iiit-hyderabad/mlp_classification_multilabel_hyperparameter_tuning",
        filters={"sweep": sweep_id},
    )
    best_run = sorted(sweep_runs, key=lambda run: run.summary["val_acc"], reverse=True)[
        0
    ]
    best_params = best_run.config
    with open("best_model_params_advertisement.txt", "w") as f:
        f.write("Best Model Hyperparameters:\n")
        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")
    print("Best sweep model parameters saved to best_model_params_advertisement.txt")


def tune_hyperparameters_advertisement():
    sweep_config = {
        "method": "grid",
        "metric": {
            "name": "val_acc",
            "goal": "maximize",
        },
        "parameters": {
            "learning_rate": {"values": [0.5, 0.1, 0.05]},
            "n_neurons_per_layer": {"values": [[48, 16], [16, 32], [48, 48]]},
            "activation_functions": {
                "values": [["sigmoid", "sigmoid"], ["relu", "relu"], ["tanh", "tanh"]]
            },
            "optimizer": {"values": ["sgd", "batch", "mini-batch"]},
        },
    }
    sweep_id = wandb.sweep(
        sweep_config, project="mlp_classification_multilabel_hyperparameter_tuning"
    )
    wandb.agent(sweep_id, function=train_model_advertisement)
    save_params_advertisement(sweep_id)


def analysis_and_preprocessing_housing(housing_data):
    description = housing_data.describe().loc[["mean", "std", "min", "max"]]
    print(description)

    for column in housing_data.columns:
        plt.figure(figsize=(10, 6))
        plt.hist(
            housing_data[column].dropna(),
            bins=30,
            color="skyblue",
            edgecolor="black",
            alpha=0.7,
        )
        plt.title(f"Distribution of {column}")
        plt.xlabel(column)
        plt.ylabel("Frequency")
        plt.grid(True)
        path = os.path.join("figures/housing", f"{column}_distribution.png")
        plt.savefig(path)
        plt.tight_layout()

    housing_data.replace("NA", pd.NA, inplace=True)
    housing_data = housing_data.apply(pd.to_numeric, errors="coerce")
    housing_data.fillna(housing_data.mean(), inplace=True)
    X = housing_data.drop(columns=["MEDV"])
    y = housing_data["MEDV"]
    standard_scaler = StandardScaler()
    X_standardized = pd.DataFrame(standard_scaler.fit_transform(X), columns=X.columns)
    min_max_scaler = MinMaxScaler()
    X_normalized = pd.DataFrame(
        min_max_scaler.fit_transform(X_standardized), columns=X.columns
    )
    processed_data = pd.concat([X_normalized, y.reset_index(drop=True)], axis=1)
    processed_data.to_csv("../../data/interim/HousingData_processed.csv", index=False)


def perform_regression_housing(df):
    wandb.init()
    X = df.drop(columns=["MEDV"]).values
    y = df["MEDV"].values.reshape(-1, 1)
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, 80, 10)
    # y_train_std = scaler_y.fit_transform(y_train)
    # y_test_std = scaler_y.transform(y_test)
    model = MLP(
        n_input=X_train.shape[1],
        n_neurons_per_layer=[16, 8],
        n_output=1,
        learning_rate=0.0005,
        activation_functions=["relu", "relu"],
        optimizer="mini-batch",
        batch_size=32,
        epochs=200,
        task="regression",
    )
    model.fit(X_train, y_train, X_val, y_val)
    y_pred = model.predict(X_test).reshape(-1, 1)
    # y_pred = scaler_y.inverse_transform(y_pred.reshape(-1, 1))
    errors = y_test - y_pred
    mse = np.mean(errors**2)
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(mse)
    ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
    ss_residual = np.sum(errors**2)
    r2 = 1 - (ss_residual / ss_total)
    print(f"Metrics: MSE: {mse}, MAE: {mae}, RMSE: {rmse}, R2: {r2}")
    # model.gradient_check(X_test, y_test)
    # Calculate individual MSE for each data point
    # print(errors.shape)
    # mse_per_point = (errors ** 2).flatten()
    # for i, mse in enumerate(mse_per_point):
    #     if mse < 1:
    #         print(X_test[i])
    # print("...........................................")
    # for i, mse in enumerate(mse_per_point):
    #     if mse > 15:
    #         print(X_test[i])


def train_model_housing():
    wandb.init()
    config = wandb.config
    X = processed_housing_data.iloc[:, :-1].values
    y = processed_housing_data.iloc[:, -1].values.reshape(-1, 1)
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, 80, 10)
    mlp = MLP(
        n_input=X_train.shape[1],
        n_neurons_per_layer=config.n_neurons_per_layer,
        n_output=1,
        learning_rate=config.learning_rate,
        activation_functions=config.activation_functions,
        optimizer=config.optimizer,
        batch_size=32,
        epochs=100,
        task="regression",
    )
    mlp.fit(X_train, y_train, X_val, y_val)
    y_pred_train = mlp.predict(X_train).reshape(-1, 1)
    y_pred_val = mlp.predict(X_val).reshape(-1, 1)

    errors_train = y_train - y_pred_train
    mse_train = np.mean(errors_train**2)
    mae_train = np.mean(np.abs(errors_train))
    rmse_train = np.sqrt(mse_train)
    ss_total_train = np.sum((y_train - np.mean(y_train)) ** 2)
    ss_residual_train = np.sum(errors_train**2)
    r2_train = 1 - (ss_residual_train / ss_total_train)

    errors_val = y_val - y_pred_val
    mse_val = np.mean(errors_val**2)
    mae_val = np.mean(np.abs(errors_val))
    rmse_val = np.sqrt(mse_val)
    ss_total_val = np.sum((y_val - np.mean(y_val)) ** 2)
    ss_residual_val = np.sum(errors_val**2)
    r2_val = 1 - (ss_residual_val / ss_total_val)

    wandb.log(
        {
            "mse_train": mse_train,
            "mae_train": mae_train,
            "rmse_train": rmse_train,
            "r2_train": r2_train,
            "mse_val": mse_val,
            "mae_val": mae_val,
            "rmse_val": rmse_val,
            "r2_val": r2_val,
        }
    )

    print(
        f"Training Metrics: MSE: {mse_train}, MAE: {mae_train}, RMSE: {rmse_train}, R2: {r2_train}"
    )
    print(
        f"Validation Metrics: MSE: {mse_val}, MAE: {mae_val}, RMSE: {rmse_val}, R2: {r2_val}"
    )


def save_params_housing(sweep_id):
    api = wandb.Api()
    sweep_runs = api.runs(
        path="rohanshridhar1-iiit-hyderabad/mlp_regression_hyperparameter_tuning",
        filters={"sweep": sweep_id},
    )
    best_run = sorted(sweep_runs, key=lambda run: run.summary["val_loss"])[0]
    best_params = best_run.config
    with open("best_model_params_housing.txt", "w") as f:
        f.write("Best Model Hyperparameters:\n")
        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")
    print("Best sweep model parameters saved to best_model_params_housing.txt")


def tune_hyperparameters_housing():
    sweep_config = {
        "method": "grid",
        "metric": {
            "name": "val_loss",
            "goal": "minimize",
        },
        "parameters": {
            "learning_rate": {"values": [0.0005, 0.001, 0.01]},
            "n_neurons_per_layer": {"values": [[16, 8], [16, 16], [32, 16]]},
            "activation_functions": {
                "values": [["sigmoid", "sigmoid"], ["relu", "relu"], ["tanh", "tanh"]]
            },
            "optimizer": {"values": ["sgd", "batch", "mini-batch"]},
        },
    }
    sweep_id = wandb.sweep(sweep_config, project="mlp_regression_hyperparameter_tuning")
    wandb.agent(sweep_id, function=train_model_housing)
    save_params_housing(sweep_id)


def preprocessing_diabetes(diabetes_data):
    diabetes_data.replace("NA", pd.NA, inplace=True)
    diabetes_data = diabetes_data.apply(pd.to_numeric, errors="coerce")
    diabetes_data.fillna(diabetes_data.mean(), inplace=True)
    X = diabetes_data.drop(columns=["Outcome"])
    y = diabetes_data["Outcome"]
    standard_scaler = StandardScaler()
    X_standardized = pd.DataFrame(standard_scaler.fit_transform(X), columns=X.columns)
    min_max_scaler = MinMaxScaler()
    X_normalized = pd.DataFrame(
        min_max_scaler.fit_transform(X_standardized), columns=X.columns
    )
    processed_data = pd.concat([X_normalized, y.reset_index(drop=True)], axis=1)
    processed_data.to_csv("../../data/interim/diabetes_processed.csv", index=False)


def perform_regression_diabetes(df):
    wandb.init()
    X = df.drop(columns=["Outcome"]).values
    y = df["Outcome"].values.reshape(-1, 1)
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, 80, 10)

    model_mse = MLP(
        n_input=X_train.shape[1],
        n_neurons_per_layer=[16, 8],
        n_output=1,
        learning_rate=0.0005,
        activation_functions=["relu", "relu"],
        optimizer="mini-batch",
        batch_size=32,
        epochs=200,
        task="regression",
        regression_loss="mse",
    )

    model_mse.fit(X_train, y_train, X_val, y_val)
    y_pred_mse = model_mse.predict(X_test).reshape(-1, 1)
    y_pred_thresholded_mse = (y_pred_mse >= 0.5).astype(int)
    mse = np.mean((y_test - y_pred_mse) ** 2)
    print(f"MSE: {mse}")
    accuracy_mse = np.mean(y_pred_thresholded_mse == y_test) * 100
    print(f"Accuracy for MSE model: {accuracy_mse:.2f}%")

    plt.figure(figsize=(12, 6))
    plt.plot(model_mse.history["loss"], label="Training Loss (MSE)", color="blue")
    if "val_loss" in model_mse.history:
        plt.plot(
            model_mse.history["val_loss"], label="Validation Loss (MSE)", color="orange"
        )
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Loss vs Epochs (MSE Model)")
    plt.legend()
    plt.grid(True)
    path = os.path.join(figures_dir, "loss_vs_epochs(MSE).png")
    plt.savefig(path)
    plt.show()

    model_bce = MLP(
        n_input=X_train.shape[1],
        n_neurons_per_layer=[16, 8],
        n_output=1,
        learning_rate=0.0005,
        activation_functions=["relu", "relu"],
        optimizer="mini-batch",
        batch_size=32,
        epochs=200,
        task="regression",
        regression_loss="bce",
    )

    model_bce.fit(X_train, y_train, X_val, y_val)
    y_pred_bce = model_bce.predict(X_test).reshape(-1, 1)
    y_pred_thresholded_bce = (y_pred_bce >= 0.5).astype(int)
    bce = -np.mean(
        np.sum(
            y_test * np.log(y_pred_bce) + (1 - y_test) * np.log(1 - y_pred_bce),
            axis=1,
        )
    )
    print(f"BCE: {bce}")
    accuracy_bce = np.mean(y_pred_thresholded_bce == y_test) * 100
    print(f"Accuracy for BCE model: {accuracy_bce:.2f}%")

    plt.figure(figsize=(12, 6))
    plt.plot(model_bce.history["loss"], label="Training Loss (BCE)", color="green")
    if "val_loss" in model_bce.history:
        plt.plot(
            model_bce.history["val_loss"], label="Validation Loss (BCE)", color="red"
        )
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Loss vs Epochs (BCE Model)")
    plt.legend()
    plt.grid(True)
    path = os.path.join(figures_dir, "loss_vs_epochs(BCE).png")
    plt.savefig(path)
    plt.show()


def autoencode_spotify(df):
    wandb.init()
    features = df.drop(columns=["track_genre"])
    track_genre = df["track_genre"]
    latent_size = 6
    autoencoder = AutoEncoder(
        input_size=features.shape[1],
        latent_size=latent_size,
        hidden_layers=[64, 32],
        learning_rate=0.01,
        epochs=500,
        batch_size=32,
    )
    autoencoder.fit(features, X_val=None)
    features_encoded = autoencoder.get_latent(features)
    encoded_df = pd.DataFrame(
        features_encoded, columns=[f"latent_dim_{i+1}" for i in range(latent_size)]
    )
    encoded_df["track_genre"] = track_genre
    output_path = "../../data/interim/spotify_reduced_autoencoder.csv"
    encoded_df.to_csv(output_path, index=False)
    print(f"Reduced dataset saved to {output_path}")


def knn_on_reduced(df):
    features = df.drop(columns=["track_genre"])
    track_genre = df["track_genre"]
    X = features.values
    y = track_genre.values
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, 80, 10)
    k = 90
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


def mlp_on_reduced(df):
    wandb.init()
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, 80, 10)
    encoder = OneHotEncoder(sparse=False)
    y_train_one_hot = encoder.fit_transform(y_train.reshape(-1, 1))
    y_val_one_hot = encoder.transform(y_val.reshape(-1, 1))
    y_test_one_hot = encoder.transform(y_test.reshape(-1, 1))
    mlp = MLP(
        n_input=X_train.shape[1],
        n_neurons_per_layer=[64, 32],
        n_output=y_train_one_hot.shape[1],
        learning_rate=0.01,
        activation_functions=["tanh", "tanh"],
        optimizer="mini-batch",
        batch_size=32,
        epochs=1000,
    )
    mlp.fit(X_train, y_train_one_hot, X_val, y_val_one_hot)
    y_pred_test = mlp.predict(X_test)
    y_pred_test = encoder.categories_[0][y_pred_test]
    metrics_class = Metrics()
    metrics = metrics_class.calculate_metrics(y_test, y_pred_test)
    print("Accuracy:", metrics["accuracy"])
    print("Precision_micro:", metrics["precision_micro"])
    print("Precision_macro:", metrics["precision_macro"])
    print("Recall_micro:", metrics["recall_micro"])
    print("Recall_macro:", metrics["recall_macro"])
    print("f1_micro:", metrics["f1_micro"])
    print("f1_macro:", metrics["f1_macro"])


if __name__ == "__main__":
    # analysis_and_preprocessing_wine()
    # classify_wine_data()
    # tune_hyperparameters_wine()
    # analyze_hyperparameters_effects()
    # analysis_and_preprocessing_advertisement(advertisement_data)
    # classify_advertisement_data()
    # tune_hyperparameters_advertisement()
    # analysis_and_preprocessing_housing(housing_data)
    perform_regression_housing(processed_housing_data)
    # tune_hyperparameters_housing()
    # preprocessing_diabetes(diabetes_data)
    # perform_regression_diabetes(processed_diabetes_data)
    # autoencode_spotify(spotify_data)
    # knn_on_reduced(processed_spotify_data)
    # mlp_on_reduced(processed_spotify_data)
