import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer

figures_dir = "figures"
interim_dir = "../../data/interim"
wine_dataset_path = "../../data/external/WineQT.csv"
wine_data = pd.read_csv(wine_dataset_path)
processed_wine_dataset_path = "../../data/interim/WineQT_processed.csv"
processed_wine_data = pd.read_csv(processed_wine_dataset_path)


def describe_dataset(df):
    description = df.describe().loc[["mean", "std", "min", "max"]]
    return description


def plot_label_distribution(df):
    label_counts = df["quality"].value_counts().sort_index()
    plt.figure(figsize=(8, 6))
    plt.bar(label_counts.index, label_counts.values, color="skyblue")
    plt.xlabel("Quality")
    plt.ylabel("Count")
    plt.title("Distribution of Wine Quality")
    plt.xticks(label_counts.index)
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    path = os.path.join(figures_dir, "label_distribution.png")
    plt.savefig(path)
    plt.show()
    plt.close()


def normalize_and_standardize_data(df):
    imputer = SimpleImputer(strategy="mean")
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    features = df_imputed.drop(columns=["quality", "Id"])
    scaler_minmax = MinMaxScaler()
    normalized_data = scaler_minmax.fit_transform(features)
    scaler_standard = StandardScaler()
    standardized_data = scaler_standard.fit_transform(normalized_data)
    standardized_df = pd.DataFrame(standardized_data, columns=features.columns)
    final_df = pd.concat([standardized_df, df_imputed[["quality", "Id"]]], axis=1)
    return final_df


def analysis_and_preprocessing():
    stats = describe_dataset(wine_data)
    print("Dataset Stats:\n", stats)
    plot_label_distribution(wine_data)
    processed_wine_data = normalize_and_standardize_data(wine_data)
    processed_file_path = os.path.join(interim_dir, "WineQT_processed.csv")
    processed_wine_data.to_csv(processed_file_path, index=False)


if __name__ == "__main__":
    analysis_and_preprocessing()
