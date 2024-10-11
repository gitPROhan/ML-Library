# REPORT  

## MLP CLASSIFICATION  

### DATASET ANALYSIS AND PREPROCESSING  

The statistics of the dataset are as follows:-  

       fixed acidity  volatile acidity  citric acid  residual sugar  chlorides  ...        pH  sulphates    alcohol   quality           Id
mean       8.311111          0.531339     0.268364        2.532152   0.086933  ...  3.311015   0.657708  10.442111  5.657043   804.969379
std        1.747595          0.179633     0.196686        1.355917   0.047267  ...  0.156664   0.170399   1.082196  0.805824   463.997116
min        4.600000          0.120000     0.000000        0.900000   0.012000  ...  2.740000   0.330000   8.400000  3.000000     0.000000
max       15.900000          1.580000     1.000000       15.500000   0.611000  ...  4.010000   2.000000  14.900000  8.000000  1597.000000  

The graphs that show the distributions of all the attributes of the dataset have been plotted and saved in the 'figures' directory.  

The distribution of the label 'quality' is as follows:-  

![](figures/wine/quality_distribution.png)  

The data has been processed and stored in '../../data/interim/WineQT_processed.csv'.  

### HYPERPARAMETER TUNING  

Link to wandb sweep - 'https://wandb.ai/rohanshridhar1-iiit-hyderabad/mlp_classification_hyperparameter_tuning/sweeps/xaw3ryfb?nw=nwuserrohanshridhar1'  

All the metrics have been logged and reported in wandb.  
The table has also been generated in wandb. The exported CSV file which lists the hyperparameters tested and their corresponding metrics is saved as 'hyperparameter_tuning_results.csv'.  

The parameters for the best model have been stored in 'best_model_params_wine.txt'.  

The parameters stored are as follows:-  
optimizer: mini-batch  
learning_rate: 0.01  
n_neurons_per_layer: [32, 64]  
activation_functions: ['sigmoid', 'sigmoid']  

### EVALUATING THE SINGLE-LABEL CLASSIFICATION MODEL  

The metrics for the best model on the test set are as follows:-  
Accuracy: 60.86956521739131  
Precision_micro: 60.86956521739131  
Precision_macro: 33.05403556771546  
Recall_micro: 60.86956521739131  
Recall_macro: 27.605019094380793  
f1_micro: 0.6086956521739132  
f1_macro: 0.3008478414561545  

The results for gradient check are as follows:-  
Layer 1 - Weight Gradients Check: Relative Difference = 1.6055663199063704e-07  
Layer 1 - Bias Gradients Check: Relative Difference = 2.475780854814501e-07  
Layer 2 - Weight Gradients Check: Relative Difference = 3.1913652341429157e-07  
Layer 2 - Bias Gradients Check: Relative Difference = 1.9199077354049004e-07  
Layer 3 - Weight Gradients Check: Relative Difference = 4.281839891860824e-08  
Layer 3 - Bias Gradients Check: Relative Difference = 2.3976598247221066e-08  

### ANALYZING HYPERPARAMETERS EFFECTS  

#### Effect of Non Linearity  

![](figures/hyperparameter_analysis/activation.png)  

#### Effect of Learning Rate  

![](figures/hyperparameter_analysis/learning_rate.png)  

#### Effect of Batch Size  

![](figures/hyperparameter_analysis/batch_size.png)  

#### Observations  

Activation Function: ReLU performs the best in terms of convergence speed and final loss, while linear and sigmoid perform slightly poorly.  

Learning Rate: A learning rate of 0.1 provides the quickest convergence but is prone to instability, while 0.01 offers smooth and stable convergence at a slower pace.  

Batch Size: Smaller batch sizes (like 8 and 16) lead to faster convergence, while larger batch sizes slow down the training process.  

### MULTI-LABEL CLASSIFICATION  

The data has been preprocessed and stored in '../../data/interim/advertisement_processed.csv'.  

Hyperparameter tuning has been performed using wandb. Following is the link to the wandb sweep:-  

https://wandb.ai/rohanshridhar1-iiit-hyderabad/mlp_classification_multilabel_hyperparameter_tuning/sweeps/1145v6lz?nw=nwuserrohanshridhar1  

The parameters for the best model are stored in 'best_model_params_advertisement.txt'.  

Metrics obtained for the best model on the test set are as follows:-  

Accuracy: 4.0000  
micro_precision: 1.0000  
micro_recall: 0.0400  
micro_f1: 0.0769  
macro_precision: 0.5061  
macro_recall: 0.3220  
macro_f1: 0.3936  
hamming_loss: 0.9600  

### ANALYSIS  

The model does well on classifying points belonging to the class with the outputs 5 and 6, and does bad on classifying points belonging to the class with the outputs 3 and 8.  
This is because as seen from the plot of distribution of wine quality in the dataset, frequencies for labels 5 and 6 are highest, while those for 3 and 8 are least.  
The classes with higher frequencies have higher chances of being predicted correctly, which explains this trend seen above.  

The above observations and inferences have been made through the following code segment in the function classify_wine_data():-  
count_pred = {}  
for i in range(len(y_test)):  
    if y_test[i] == y_pred_test[i]:  
        if y_test[i] not in count_pred:  
            count_pred[y_test[i]] = 0  
        count_pred[y_test[i]] += 1  
for key, value in count_pred.items():  
    print(key, ":", value)  

## MLP REGRESSION  

### DATA PREPROCESSING  

The statistics of the dataset are as follows:-  

           CRIM          ZN      INDUS      CHAS       NOX        RM  ...        RAD         TAX    PTRATIO           B      LSTAT       MEDV
mean   3.611874   11.211934  11.083992  0.069959  0.554695  6.284634  ...   9.549407  408.237154  18.455534  356.674032  12.715432  22.532806  
std    8.720192   23.388876   6.835896  0.255340  0.115878  0.702617  ...   8.707259  168.537116   2.164946   91.294864   7.155871   9.197104  
min    0.006320    0.000000   0.460000  0.000000  0.385000  3.561000  ...   1.000000  187.000000  12.600000    0.320000   1.730000   5.000000  
max   88.976200  100.000000  27.740000  1.000000  0.871000  8.780000  ...  24.000000  711.000000  22.000000  396.900000  37.970000  50.000000  

The graphs for distributions of the attributes in the dataset have been plotted and saved in 'figures/housing'.  

The graph for the distribution of the label 'MEDV' is as follows:-  
![](figures/housing/MEDV_distribution.png)  

The data has been processed and saved in '../../data/interim/HousingData_processed.csv'.  

### HYPERPARAMETER TUNING  

Link to wandb sweep - 'https://wandb.ai/rohanshridhar1-iiit-hyderabad/mlp_regression_hyperparameter_tuning/sweeps/d6lloofc?nw=nwuserrohanshridhar1'  

All the metrics have been logged and reported in wandb.  
The table has also been generated in wandb. The exported CSV file which lists the hyperparameters tested and their corresponding metrics is saved as 'hyperparameter_tuning_results.csv'.  

The parameters for the best model have been stored in 'best_model_params_housing.txt'.  

The parameters stored are as follows:-  
optimizer: mini-batch  
learning_rate: 0.001  
n_neurons_per_layer: [16, 16]  
activation_functions: ['tanh', 'tanh']    

### EVALUATING THE MODEL  

The metrics obtained on running the best model on the test set are as follows:-  

Metrics: MSE: 12.839868463485518, MAE: 2.7657287508561064, RMSE: 3.583276219255992, R2: 0.32134181392399386  

### MSE vs BCE  

MSE = (1/n) * Σ(y_i - ŷ_i)²  
BCE = -(1/n) * Σ[y_i * log(ŷ_i) + (1 - y_i) * log(1 - ŷ_i)]  

The plot for MSE vs epochs is as follows:-  
![](figures/loss_vs_epochs(MSE).png)  

The plot for BCE vs epochs is as follows:-  
![](figures/loss_vs_epochs(BCE).png)  

MSE = 0.22914248659916248  
BCE: 0.6703372096098774  

#### Observations:  
##### MSE Model:  
Both training and validation loss start high and decrease rapidly in the first 25-50 epochs.  
The curves are smooth, indicating stable learning.  
Both losses plateau after about 75-100 epochs, suggesting convergence.  
Final loss values are around 0.20-0.21.  
No signs of overfitting, as validation loss doesn't increase.  

##### BCE Model:  
Initial loss values are much higher (around 12 for training, 10.5 for validation).  
The decrease in loss is more dramatic and occurs in distinct steps.  
Training loss (green) starts higher but ends up slightly lower than validation loss (red).  
Convergence occurs around 75-100 epochs, similar to the MSE model.  
Final loss values are approximately 0.75-0.8.  
Some fluctuations in the validation loss early on, but it stabilizes later.  

##### Key Differences:  
Scale: BCE loss starts and ends at much higher values than MSE loss.  
Curve shape: BCE shows step-like decreases, while MSE is smoother.  
Training vs Validation: In MSE, training loss remains higher; in BCE, it ends lower than validation loss.  
Stability: BCE shows more fluctuations, especially in validation loss.  

##### Convergence observations:  
Both models converge around 75-100 epochs.  
Neither shows clear signs of overfitting.  
BCE model seems to have more distinct learning phases, while MSE learns more gradually.  
Both models show good convergence, with losses stabilizing in later epochs.  
These differences likely stem from the nature of the loss functions.  

### ANALYSIS  

No particular pattern is observed in the MSE loss across points in the dataset.  

## AUTOENCODERS  

### AUTOENCODER + KNN  

The dataset has been reduced to 6 dimensions (from PCA from previous assignment) and stored in '../data/interim/spotify_reduced_autoencoder.csv'.  

Running the KNN model on the reduced dataset gives the following metrics:-  

Accuracy: 21.395141519946513  
Precision_micro: 21.395141519946513  
Precision_macro: 19.041683508888404  
Recall_micro: 21.395141519946513  
Recall_macro: 19.05737717893824  
f1_micro: 0.21395141519946512  
f1_macro: 0.1904952711166461  

The metrics on performing KNN after doing PCA (Assignment-2) were as follows:-  
Accuracy: 23.590372186316024  
Precision_micro: 23.590372186316024  
Precision_macro: 23.312748271708056  
Recall_micro: 23.590372186316024  
Recall_macro: 21.86859060653421  
f1_micro: 0.23590372186316022  
f1_macro: 0.22567589209388444  

The metrics on performing KNN on the entire dataset (Assignment-1) were as follows:-  
Accuracy: 30.655226209048365  
Precision_micro: 30.655226209048365  
Precision_macro: 29.68902832856857  
Recall_micro: 30.655226209048365  
Recall_macro: 28.356908257521802  
f1_micro: 0.30655226209048364  
f1_macro: 0.2900768260736197  

The accuracy on reducing using MLP and then performing KNN is less than that of performing KNN on the entire dataset because some information has been lost in dimensionality reduction.  
The accuracy is slightly less (almost equal) to that of reduction via PCA. The slight difference might be due to dominating linear relationships in the dataset. (PCA is linear, so it might perform better in such datasets, whereas autoencoder would perform better where there are complex, non-linear relations.)  

### MLP Classification  

The metrics obtained on classifying the reduced dataset using MLP are as follows:-  

Accuracy: 28.668523676880227  
Precision_micro: 28.668523676880227  
Precision_macro: 25.304615134309927  
Recall_micro: 28.668523676880227  
Recall_macro: 25.770855976333536  
f1_micro: 0.2866852367688023  
f1_macro: 0.25535607522843085  

The accuracy is higher than that obtained on performing KNN because in classification, the neural network can model nonlinear decision boundaries. It is also less sensitive to noise and more effecient for large datasets. KNN's random means initialization also causes an impact, which may decrease the accuracy.  
