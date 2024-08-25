# Assignment 1 Report

## KNN

### Exploratory Data Analytsis

There are 3 missing values in the given dataset, which include 1 artist, 1 album name and 1 track name.  
There are about 30000 duplicate rows based on the track_id in the dataset.  

Boxplot, Violin Plot, Histograms and Scatterplots have been plotted for this data and saved in figures.  

Most songs (around 80000) have an 'instrumentalness' value <= 0.067, as seen from the histogram, boxplot and the violin plot plotted for the numeric features.  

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
{14, "manhattan"} was the best pair, giving the highest accuracy of 30.65%.

Top 10 pairs:-
1. {14, "manhattan"} - 30.65%
2. {15, "manhattan"} - 30.62%
3. {17, "manhattan"} - 30.57%
4. {27, "manhattan"} - 30.49%
5. {16, "manhattan"} - 30.48%
6. {9, "manhattan"}  - 30.44%
7. {13, "manhattan"} - 30.38%
8. {12, "manhattan"} - 30.37%
9. {11, "manhattan"} - 30.36%
10. {28, "manhattan"}- 30.32%

[Accuracy was tested for k = 1 to 50 as it was the range that gave the best results in prior testing]  

Highest accuracy for "euclidean" distance was 28.01%, at k = 43.  
Highest accuracy for "cosine" distance was 27.23%, at k = 65.  

k vs accuarcy has been plotted in figures/k_vs_accuracy(manhattan).png  

The combination giving the best accuarcy was {Loudness, Danceability, Popularity, Tempo, Energy, Valence, Instrumentalness, Acousticness}  

This matches the analysis made during data exploration as the only columns not present in the best combination are the ones at the bottom of the hierarchy made during exploration.  



### Optimization

The code was written in a vectorized form, using numpy, from the beginning.  
The graph for inference time has been plotted and saved as figures/inference_time.png  
The graph for inference time vs train dataset size has been plotted and saved as figures/knn_inference_time_comparison.png

### Second Dataset

Using the best pair - {14, "manhattan"}, the following was observed:-
Validation Metrics:
accuracy: 22.369488774682175
precision_macro: 21.372104017853513
recall_macro: 22.237369637613916
f1_macro: 21.796152860421312
precision_micro: 22.369488774682175
recall_micro: 22.369488774682175
f1_micro: 22.369488774682175

Test Metrics:  
accuracy: 22.547161296145863  
precision_macro: 21.695086448526006
recall_macro: 22.433447127952142
f1_macro: 22.058089645597594
precision_micro: 22.547161296145863
recall_micro: 22.547161296145863
f1_micro: 22.547161296145863

This has a lower accuracy than for the dataset the model was trained on. (spotify.csv)
This suggests that spotify_2.csv has a slightly different data distribution. Probably, a different combination of features and a different {k, distance_metric} pair would work better here.  

This helps in inferring that different datasets can have different behaviour of data and patterns. Thus, training a model on a dataset would give good results for testing on that dataset, but could have a worse performance on another dataset, which it was not trained on.  

## Linear Regression

The dataset has been split and plotted in figures/regression_data_splits.png  
Metrics for all 3 sets for linear regression (degree 1) is as follows:-  
Train MSE: 0.3140476402397542, Train Std Dev: 0.5603995190339842, Train Variance: 0.31404762093352084  
Test MSE: 0.7222401579268235, Test Std Dev: 0.8445399933393904, Test Variance: 0.7132478003496976  

##### Degree 1

The performance metrics are as above.  
The best fit line has been plotted and saved in figures/linear_regression_degree_1.png  

##### Degree > 1  

The metrics are displayed on running the code a1.py  
The k that minimizes the error on the test set is 16, with an MSE = 0.024696866069986324  
The parameters for the best model have been saved in best_model.txt  

##### Animation

The GIFs and images generated have been saved in figures/regression_gifs  
Random initialization affects the results as the time taken to converge changes. Gradient descent depends on the initial value, using which it changes the slope of the curve and makes it fit. A very large initial value takes alot of time to converge.  

## Regularization  

The data in regularization.csv has been visualized and has been plotted in figures/regularization_data_visualization.png  
The data plotted appears as a U-shaped curve, close to a quadratic polynomial's grah.  
The metrics are shown on running the code a1.py  
The graphs along with gifs for all degrees have been plotted and saved in figures/regularized_graphs. 

Both L1 and L2 regularization decrease the MSE for some degrees of polynomials, as seen from the graphs plotted.  
The relation between the impact of L1 and L2 regualrization is not uniform. L1 gives better results for some cases, whereas L2 gives better results for some other cases.  (Here, L2 is giving a slightly better result for higher degree polynomials, but this may vary.)  


