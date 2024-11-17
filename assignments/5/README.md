# REPORT  

## 2 KDE  

### 2.2 Generate Synthetic Data  

The dataset has been generated and its plot is as follows:-  

![](figures/synthetic_data_plot.png)  

### 2.3 KDE vs GMM  

The plot for KDE is as follows:-   

![](figures/kde_density_plot.png)  

The plots for GMM are as follows:-  

- 2 components  
![](figures/gmm_2_components.png)  

- 3 components  
![](figures/gmm_3_components.png)  

- 4 components  
![](figures/gmm_4_components.png)  

- 5 components  
![](figures/gmm_5_components.png)  

For GMM with 2 components, the model clearly identifies 2 different clusters - the small dense one and the large sparse one.  

As the number of components is increased after 2, GMM keeps identifying different clusters. The small dense cluster is always identified, but the larger one is split into different clusters because we force the model to split the data into different components.  

The KDE model consistently fits the data because the smaller cluster is shown with very high density and the bigger cluster is shown with a uniform smaller density.  

## 3 HMMs  

### 3.2 Dataset  

The dataset has been downloaded and stored in "../../data/external/spoken_digit_dataset".  

Following are the heatmaps of the MFCC features of all the digits:-  

  <div style="display: flex; flex-wrap: wrap; gap: 10px;">
    <img src="figures/digit_0_mfcc_heatmap.png" alt="MFCC Features Digit-0" width="500">
    <img src="figures/digit_1_mfcc_heatmap.png" alt="MFCC Features Digit-1" width="500">
    <img src="figures/digit_2_mfcc_heatmap.png" alt="MFCC Features Digit-2" width="500">
    <img src="figures/digit_3_mfcc_heatmap.png" alt="MFCC Features Digit-3" width="500">
    <img src="figures/digit_4_mfcc_heatmap.png" alt="MFCC Features Digit-4" width="500">
    <img src="figures/digit_5_mfcc_heatmap.png" alt="MFCC Features Digit-5" width="500">
    <img src="figures/digit_6_mfcc_heatmap.png" alt="MFCC Features Digit-6" width="500">
    <img src="figures/digit_7_mfcc_heatmap.png" alt="MFCC Features Digit-7" width="500">
    <img src="figures/digit_8_mfcc_heatmap.png" alt="MFCC Features Digit-8" width="500">
    <img src="figures/digit_9_mfcc_heatmap.png" alt="MFCC Features Digit-9" width="500">
  </div>  

From these plots distinct temporal progression from left to right in the MFCC feature values with time. For ex. Digit 0 shows strong features in the first coefficients that evolve over 8 frames, Digit 1 shows more compact pattern over ~5 frames and similarly for other digits.  

Since HMMs are designed to model such sequetial data where the current state depends on previous states. The MFCC patterns shows such sequetial progression. Hence HMMs are suitable for this task.  

### 3.4 Metrics

Evaluating the model on the test set gives an accuracy of **94.22 %**.  

Personal recordings have been saved in ../../data/external/personal_recordings.  

Evaluating the model on the personal recordings gives an accuracy of 20%.  

The predictions on the personal recordings are as follows:-  

  |  Actual | Predicted | 
  |---------|-----------|
  |   0     |    0      |
  |   1     |    2      |
  |   2     |    1      |
  |   3     |    2      |
  |   4     |    5      |
  |   5     |    5      |
  |   6     |    7      |
  |   7     |    6      |
  |   8     |    8      |
  |   9     |    9      | 

The model performs much better on the test set than on the personal recordings because of noise present in the recordings and the higher difference from the training set.  

## 4 RNNs  

### 4.1 Counting Bits  

#### 4.1.1 Task 1: Dataset  

The dataset has been generated and split in the ratio 8:1:1.  
Few examples of (sequence, label) pairs are as follows:-  

(1101010101, 6)  
(00110, 2)  
(011111, 5)  
(10, 1)  
(10111100001101, 8)  

#### 4.1.3 Task 3: Training 
After training the model, following are the metrics obtained:-  
- **MAE on Test Set** : 0.0282
- **MAE with Random Baseline** : 5.4756

As can be seen, the MAE with a randon baseline is much higher than that of the trained model, which shows that the model is performing well.  

#### 4.1.4 Task 4: Generalization 

Following plot shows the generalization of the model on the data:-  

![](figures/generalization_curve.png)  
Figure:Sequence Length v/s MAE  

The MAE is small for sequences of length 1 to 16 because our model has been trained on these length sequences. However, it increases from length 17 onwards because the model hasn't been trained on these lengths and it gets higher as the length goes far away from the trained lengths.  

### 4.2 Optical Character Recognition  

#### 4.2.1 Dataset  

The dataset has been generated and stored in ../../data/external/word_images.  

#### 4.2.3 Task 3: Training  

Following are the results after training the model for 10 epochs with adam optimizer and a learning rate of 0.001.  
  - **ANCC On Validation Set** : 0.8754
  - **ANCC with Random Baseline** : 0.0412

Here, ANCC is the "Average Number of Correct Characters".  

Following are some examples of the actual words and the words predicted by the model:-  

  |  Actual Word | Predicted Word | 
  |--------------|----------------|
  | deoppilative |   deoppilative |
  | idiopathic   |   idiopathic   |
  | undefinableness   |   undefinableness   |
  | palaeesthnologip   |  palaeoethnologic   |
  | palaeesthnologip   |  palaeoethnologic   |
  | Colosseum   |  Colosseum   |
