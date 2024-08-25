import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

dataset = "../../data/external/spotify.csv"
data = pd.read_csv(dataset)
data = data.drop(columns=data.columns[0])


def analyze_data():
    print("Null Values:")
    print({data.isnull().sum()})
    # 3 missing values - 1 album name, 1 track name, 1 artist
    print(f"Number of Duplicates: {data.duplicated().sum()}")
    # No duplicate values


def plot_graphs_for_features():
    # HISTOGRAM
    sns.set_theme(style="whitegrid")
    numeric_cols = data.select_dtypes(include=["int64", "float64"]).columns
    num_plots, plot_axes = plt.subplots(
        nrows=len(numeric_cols), ncols=1, figsize=(10, len(numeric_cols) * 3)
    )
    for index, col in enumerate(numeric_cols):
        axis = plot_axes[index]
        data[col].hist(bins=15, ax=axis)
        axis.set_xlabel(col)
        axis.set_ylabel("Frequency")
        axis.set_title(f"{col} Distribution")
    plt.tight_layout()
    plt.savefig("figures/numeric_features_histogram.png", dpi=300)

    # features = [
    #     "popularity",
    #     "duration_ms",
    #     "danceability",
    #     "energy",
    #     "key",
    #     "loudness",
    #     "mode",
    #     "speechiness",
    #     "acousticness",
    #     "instrumentalness",
    #     "liveness",
    #     "valence",
    #     "tempo",
    #     "time_signature",
    # ]
    # for i in range(len(features)):
    #     for j in range(i + 1, len(features)):
    #         pair_x = features[i]
    #         pair_y = features[j]
    #         plt.figure(figsize=(12, 8))
    #         sns.scatterplot(
    #             data=data, x=pair_x, y=pair_y, hue="track_genre", palette="Set1", s=70
    #         )
    #         plt.title(f"Scatterplot of {pair_y} vs {pair_x}")
    #         plt.xlabel(pair_x)
    #         plt.ylabel(pair_y)
    #         plt.legend([], [], frameon=False)
    #         plt.savefig(
    #             f"figures/scatterplots/{pair_x}_vs_{pair_y}.png",
    #             dpi=300,
    #             bbox_inches="tight",
    #         )
    #         plt.close()

    # print("Scatter plots saved successfully.")


def normalize_column(column):
    return (column - column.min()) / (column.max() - column.min())

def normalize_data(df):
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in numeric_cols:
        df[col] = normalize_column(df[col])
    return df

# Normalize the data
normalized_data = normalize_data(data.copy())

def plot_box_and_violin():
    # Boxplot
    plt.figure(figsize=(12, 8))
    sns.boxplot(data=normalized_data)
    plt.xticks(rotation=90)
    plt.title("Boxplot of Normalized Features")
    plt.tight_layout()
    plt.savefig("figures/normalized_features_boxplot.png", dpi=300)
    plt.show()

    # Violin plot
    plt.figure(figsize=(12, 8))
    sns.violinplot(data=normalized_data)
    plt.xticks(rotation=90)
    plt.title("Violin Plot of Normalized Features")
    plt.tight_layout()
    plt.savefig("figures/normalized_features_violinplot.png", dpi=300)
    plt.show()

# Call the plotting function
analyze_data()
plot_box_and_violin()
plot_graphs_for_features()
