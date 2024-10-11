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

The metrics for the best model on the dataset are as follows:-  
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

### MULTI-LABEL CLASSIFICATION  


