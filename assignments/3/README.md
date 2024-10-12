# MLP Classification and Regression Report

## Table of Contents
1. [MLP Classification](#mlp-classification)
   - [Dataset Analysis and Preprocessing](#dataset-analysis-and-preprocessing)
   - [Hyperparameter Tuning](#hyperparameter-tuning)
   - [Evaluating the Single-Label Classification Model](#evaluating-the-single-label-classification-model)
   - [Analyzing Hyperparameters Effects](#analyzing-hyperparameters-effects)
   - [Multi-Label Classification](#multi-label-classification)
   - [Analysis](#analysis)
2. [MLP Regression](#mlp-regression)
   - [Data Preprocessing](#data-preprocessing)
   - [Hyperparameter Tuning](#hyperparameter-tuning-1)
   - [Evaluating the Model](#evaluating-the-model)
   - [MSE vs BCE](#mse-vs-bce)
   - [Analysis](#analysis-1)
3. [Autoencoders](#autoencoders)
   - [Autoencoder + KNN](#autoencoder--knn)
   - [MLP Classification](#mlp-classification-1)

## MLP Classification

### Dataset Analysis and Preprocessing

The dataset statistics are as follows:

| Statistic | fixed acidity | volatile acidity | citric acid | residual sugar | chlorides | ... | pH | sulphates | alcohol | quality | Id |
|-----------|---------------|------------------|-------------|----------------|-----------|-----|-----|-----------|---------|---------|-----|
| mean      | 8.311111      | 0.531339         | 0.268364    | 2.532152       | 0.086933  | ... | 3.311015 | 0.657708 | 10.442111 | 5.657043 | 804.969379 |
| std       | 1.747595      | 0.179633         | 0.196686    | 1.355917       | 0.047267  | ... | 0.156664 | 0.170399 | 1.082196 | 0.805824 | 463.997116 |
| min       | 4.600000      | 0.120000         | 0.000000    | 0.900000       | 0.012000  | ... | 2.740000 | 0.330000 | 8.400000 | 3.000000 | 0.000000 |
| max       | 15.900000     | 1.580000         | 1.000000    | 15.500000      | 0.611000  | ... | 4.010000 | 2.000000 | 14.900000 | 8.000000 | 1597.000000 |

The distribution of the label 'quality' is shown in the following image:

![Quality Distribution](figures/wine/quality_distribution.png)  

The distributions of other attributes have been saved in `figures/wine`.  

The processed data has been stored in `../../data/interim/WineQT_processed.csv`.

### Hyperparameter Tuning

- Wandb sweep link: [MLP Classification Hyperparameter Tuning](https://wandb.ai/rohanshridhar1-iiit-hyderabad/mlp_classification_hyperparameter_tuning/sweeps/xaw3ryfb?nw=nwuserrohanshridhar1)
- Hyperparameter tuning results: `hyperparameter_tuning_results_wine.csv`
- Best model parameters: `best_model_params_wine.txt`

Best model parameters:
- Optimizer: mini-batch
- Learning rate: 0.01
- Neurons per layer: [32, 64]
- Activation functions: ['sigmoid', 'sigmoid']

### Evaluating the Single-Label Classification Model

Metrics for the best model on the test set:

| Metric | Value |
|--------|-------|
| Accuracy | 60.87% |
| Precision (micro) | 60.87% |
| Precision (macro) | 33.05% |
| Recall (micro) | 60.87% |
| Recall (macro) | 27.61% |
| F1 (micro) | 0.6087 |
| F1 (macro) | 0.3008 |

Gradient check results:
- Layer 1 - Weight Gradients: Relative Difference = 1.61e-07
- Layer 1 - Bias Gradients: Relative Difference = 2.48e-07
- Layer 2 - Weight Gradients: Relative Difference = 3.19e-07
- Layer 2 - Bias Gradients: Relative Difference = 1.92e-07
- Layer 3 - Weight Gradients: Relative Difference = 4.28e-08
- Layer 3 - Bias Gradients: Relative Difference = 2.40e-08

### Analyzing Hyperparameters Effects

#### Effect of Non-Linearity
![Effect of Non-Linearity](figures/hyperparameter_analysis/activation.png)

#### Effect of Learning Rate
![Effect of Learning Rate](figures/hyperparameter_analysis/learning_rate.png)

#### Effect of Batch Size
![Effect of Batch Size](figures/hyperparameter_analysis/batch_size.png)

#### Observations

1. **Activation Function**: ReLU performs best in terms of convergence speed and final loss. Linear and sigmoid perform slightly worse.
2. **Learning Rate**: 
   - 0.1: Quick convergence but prone to instability
   - 0.01: Smooth and stable convergence, slower pace
3. **Batch Size**: Smaller batch sizes (8 and 16) lead to faster convergence, while larger batch sizes slow down the training process.

### Multi-Label Classification

- Processed data: `../../data/interim/advertisement_processed.csv`
- Wandb sweep link: [MLP Multi-Label Classification Hyperparameter Tuning](https://wandb.ai/rohanshridhar1-iiit-hyderabad/mlp_classification_multilabel_hyperparameter_tuning/sweeps/1145v6lz?nw=nwuserrohanshridhar1)
- Hyperparameter tuning results: `hyperparameter_tuning_results_advertisement.csv`
- Best model parameters: `best_model_params_advertisement.txt`

Metrics for the best model on the test set:

| Metric | Value |
|--------|-------|
| Accuracy | 4.0000 |
| Micro Precision | 1.0000 |
| Micro Recall | 0.0400 |
| Micro F1 | 0.0769 |
| Macro Precision | 0.5061 |
| Macro Recall | 0.3220 |
| Macro F1 | 0.3936 |
| Hamming Loss | 0.9600 |

### Analysis

- The model performs well on classifying points belonging to classes with outputs 5 and 6.
- Poor performance on classifying points belonging to classes with outputs 3 and 8.
- This trend correlates with the frequency distribution of wine quality in the dataset.
- Classes with higher frequencies have higher chances of being predicted correctly.  

The above observations were made using the following code segment in the classify_wine_data() function :-  

```python
count_pred = {}
for i in range(len(y_test)):
    if y_test[i] == y_pred_test[i]:
        if y_test[i] not in count_pred:
            count_pred[y_test[i]] = 0
        count_pred[y_test[i]] += 1
for key, value in count_pred.items():
    print(key, ":", value)
```

## MLP Regression

### Data Preprocessing

Dataset statistics:

| Statistic | CRIM | ZN | INDUS | CHAS | NOX | RM | ... | RAD | TAX | PTRATIO | B | LSTAT | MEDV |
|-----------|------|----|----|------|-----|----|----|-----|-----|---------|---|-------|------|
| mean | 3.611874 | 11.211934 | 11.083992 | 0.069959 | 0.554695 | 6.284634 | ... | 9.549407 | 408.237154 | 18.455534 | 356.674032 | 12.715432 | 22.532806 |
| std | 8.720192 | 23.388876 | 6.835896 | 0.255340 | 0.115878 | 0.702617 | ... | 8.707259 | 168.537116 | 2.164946 | 91.294864 | 7.155871 | 9.197104 |
| min | 0.006320 | 0.000000 | 0.460000 | 0.000000 | 0.385000 | 3.561000 | ... | 1.000000 | 187.000000 | 12.600000 | 0.320000 | 1.730000 | 5.000000 |
| max | 88.976200 | 100.000000 | 27.740000 | 1.000000 | 0.871000 | 8.780000 | ... | 24.000000 | 711.000000 | 22.000000 | 396.900000 | 37.970000 | 50.000000 |

Distribution of the label 'MEDV':

![MEDV Distribution](figures/housing/MEDV_distribution.png)  

Distributions of all other attributes are stored in `figures/housing`.  

Processed data: `../../data/interim/HousingData_processed.csv`

### Hyperparameter Tuning

- Wandb sweep link: [MLP Regression Hyperparameter Tuning](https://wandb.ai/rohanshridhar1-iiit-hyderabad/mlp_regression_hyperparameter_tuning/sweeps/d6lloofc?nw=nwuserrohanshridhar1)
- Hyperparameter tuning results: `hyperparameter_tuning_results_housing.csv`
- Best model parameters: `best_model_params_housing.txt`

Best model parameters:
- Optimizer: mini-batch
- Learning rate: 0.001
- Neurons per layer: [16, 16]
- Activation functions: ['tanh', 'tanh']

### Evaluating the Model

Metrics for the best model on the test set:

| Metric | Value |
|--------|-------|
| MSE | 12.8399 |
| MAE | 2.7657 |
| RMSE | 3.5833 |
| R2 | 0.3213 |

Gradient check results:
- Layer 1 - Weight Gradients Check: Relative Difference = 1.26e-09
- Layer 1 - Bias Gradients Check: Relative Difference = 9.90e-10
- Layer 2 - Weight Gradients Check: Relative Difference = 1.35e-09
- Layer 2 - Bias Gradients Check: Relative Difference = 6.04e-10
- Layer 3 - Weight Gradients Check: Relative Difference = 9.36e-10
- Layer 3 - Bias Gradients Check: Relative Difference = 1.26e-09

### MSE vs BCE

Comparison of Mean Squared Error (MSE) and Binary Cross-Entropy (BCE):

- MSE = (1/n) * Σ(y_i - ŷ_i)²
- BCE = -(1/n) * Σ[y_i * log(ŷ_i) + (1 - y_i) * log(1 - ŷ_i)]

MSE vs Epochs:
![MSE vs Epochs](figures/loss_vs_epochs(MSE).png)

BCE vs Epochs:
![BCE vs Epochs](figures/loss_vs_epochs(BCE).png)

Final loss values:
- MSE: 0.2376618136905178
- BCE: 0.6646861720886023

### Observations and Differences: MLP Regression Using MSE and BCE Loss

#### 1. **Convergence Behavior:**
   - **BCE Loss (First Graph):**
     - The graph starts at a relatively high loss value (around 0.69), which is common for Binary Cross-Entropy (BCE) loss, given its range.
     - The training loss steadily decreases over 2000 epochs, indicating good convergence.
     - The validation loss follows a similar decreasing trend, which suggests that the model is generalizing well to the validation data without significant overfitting.
   - **MSE Loss (Second Graph):**
     - The Mean Squared Error (MSE) loss starts at a lower value (~0.27), and both training and validation losses decrease smoothly.
     - The gap between the training and validation losses remains relatively consistent across epochs, indicating stable convergence and minimal overfitting.

#### 2. **Differences Between BCE and MSE Loss:**
   - **Initial Loss Value:**
     - BCE starts at a higher loss (due to its nature of dealing with probabilities and binary outputs), while MSE starts lower since it measures direct numerical error (squared difference between predicted and actual values).
   - **Rate of Convergence:**
     - BCE shows a slightly quicker initial decline in loss but maintains a smooth downward trajectory.
     - MSE demonstrates a similar decline across all epochs, and almost converges at the end.
   - **Validation Loss Behavior:**
     - Both models show improvement in validation loss, but the BCE model exhibits a more substantial reduction in validation loss, which might suggest better generalization for binary classification tasks compared to MSE.

#### 3. **Final Observations:**
   - Both loss functions lead to convergence, but BCE may be better suited for classification tasks due to its more significant drop in validation loss.
   - The MSE model, though converging smoothly, may be more appropriate for regression tasks where continuous values are predicted.


### Analysis

MSE is low for points for which the MEDV value is in a high frequency range. The following plot shows the frequency distribution of MEDV values:-  

![](figures/housing/MEDV_distribution.png)  

The following plot shows the plot of MSE vs MEDV:-  

![](figures/MSE_vs_MEDV.png)  

As can be seen from the above 2 plots, the density of points with low MSE is highest in the range [15, 25], which is the range with the highest frequency.  

This happens because points having higher frequency affect the model more, and the model trains slightly inclined towards the distribution of these frequencies.  

The code segment used to perform the above analysis is as follows:-  

```python
squared_errors = (y_test - y_pred) ** 2
plt.figure(figsize=(10, 6))
plt.scatter(y_test, squared_errors, color='blue', alpha=0.6)
plt.title('MSE vs y_test values')
plt.xlabel('y_test values')
plt.ylabel('MSE (squared errors)')
plt.grid(True)
path = os.path.join("figures", "MSE_vs_MEDV.png")
plt.savefig(path)
plt.show()
```

## Autoencoders

### Autoencoder + KNN

- Reduced dataset (6 dimensions): `../data/interim/spotify_reduced_autoencoder.csv`

KNN model metrics on reduced dataset:

| Metric | Value |
|--------|-------|
| Accuracy | 21.40% |
| Precision (micro) | 21.40% |
| Precision (macro) | 19.04% |
| Recall (micro) | 21.40% |
| Recall (macro) | 19.06% |
| F1 (micro) | 0.2140 |
| F1 (macro) | 0.1905 |

Comparison with previous results:

1. KNN after PCA (Assignment-2):
   - Accuracy: 23.59%
   - F1 (macro): 0.2257

2. KNN on entire dataset (Assignment-1):
   - Accuracy: 30.66%
   - F1 (macro): 0.2901

The accuracy after MLP reduction and KNN is lower than KNN on the entire dataset due to information loss during dimensionality reduction. It's slightly lower than PCA reduction, possibly due to dominant linear relationships in the dataset.

### MLP Classification

Metrics for classifying the reduced dataset using MLP:

| Metric | Value |
|--------|-------|
| Accuracy | 28.67% |
| Precision (micro) | 28.67% |
| Precision (macro) | 25.30% |
| Recall (micro) | 28.67% |
| Recall (macro) | 25.77% |
| F1 (micro) | 0.2867 |
| F1 (macro) | 0.2554 |

The higher accuracy compared to KNN is due to:
1. Neural network's ability to model nonlinear decision boundaries
2. Less sensitivity to noise
3. Better efficiency for large datasets
4. KNN's random means initialization impact
