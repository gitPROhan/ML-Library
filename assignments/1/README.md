# Assignment 1 Report

## KNN

### Exploratory Data Analytics

There are 3 missing values in the given dataset, which include 1 artist, 1 album name and 1 track name.
There are no duplicate rows in the given dataset.

Most songs (around 80000) have an 'instrumentalness' value <= 0.067, as seen from the histogram plotted for the numeric features.

The scatterplots for all possible pairs of numerical variables have been plotted and stored in figures/scatterplots.
From the scatterplots, it is clear that key, mode and time_signature have no significance and hence should not be considered as features.
The significance of features has been decided based on how distinctly clusters can be seen in the scatterplots.

An approximate (manual) topoligical sort like algorithm has been used to generate the following hierarchy of features in determining the genre:-
(First is the best feature and last is the worst)  
1. Loudness
2. Danceability
3. Popularity
4. Tempo
5. Energy
6. Valence, Instrumentalness
7. Acousticness
8. Duration, Speechiness, Liveness

### HyperParameter Tuning

Manhattan distance always gives the best accuracy.
{35, "manhattan"} was the best pair, giving the highest accuracy of 31.56%.
Top 10 pairs:-
1. {35, "manhattan"} - 31.56%
2. {32, "manhattan"} - 31.28%
3. {37, "manhattan"} - 30.53%
4. {29, "manhattan"} - 30.21%
5. {46, "manhattan"} - 30.08%
6. {48, "manhattan"} - 29.99%
7. {51, "manhattan"} - 29.87%
8. {12, "manhattan"} - 29.58%
9. {5, "manhattan"}  - 29.46%
10. {1, "manhattan"} - 29.44%

Highest accuracy for "euclidean" distance was x%, at k = y.
Highest accuracy for "cosine" distance was x%, at k = y.

The combination giving the best accuarcy was {Loudness, Danceability, Popularity, Tempo, Energy, Valence, Instrumentalness, Acousticness}

This matches the analysis made during data exploration as the only columns not present in the best combination are the ones at the bottom of the hierarchy made during exploration.

### Optimization

The code was written in a vectorized form, using numpy, from the beginning.
The graph for inference time has been plotted and saved as figures/inference_time.png
The graph for inference time vs train dataset size has been plotted and saved 