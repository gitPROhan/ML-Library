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


