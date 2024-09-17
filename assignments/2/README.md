# REPORT  

## K-MEANS CLUSTERING  

The elbow plot for k-means clustering is as follows:-  

![](figures/elbow_plot.png)  

As observed from above, the elbow point is at k(number of clusters) = 6  
This is because the slope increases from k = 5 to k = 6.  The values of WCSS after k = 6 decrease gradually.  
So, kkmeans1 = 6  

On performing k-means clustering on the dataser for k = kkmeans1, the following clusters are formed:-  

### Cluster 0:
rose, needle, eraser, carrot, fishing, spider, bullet, shark, grass, giraffe, lizard, brush, feather, spoon, bend, frog, puppet, lake, climb, kneel, monkey, plant, knit, cigarette, pear, fish, saturn, flute, scissor, grape, badminton, mouse, finger, candle, goldfish, bird, spiderman, beetle, hammer, toothbrush, screwdriver, snake, teaspoon, length, rain, airplane, dragonfly, butterfly, sword, telephone, rainy, knife, toothpaste, bicycle, arrow, comb, fork, paintbrush  

--------------------------------------------------  

### Cluster 1:
table, roof, stairs, bed, starfish, sweater, jacket, bench, feet, boat, peacock, fruit, chair, ladder, igloo, tree, throne, tent, lantern, stove, windmill, crocodile, suitcase  

--------------------------------------------------
### Cluster 2:  
panda, ape, helicopter, sit, cat, mug, eat, gym, rifle, cow, pencil, dig, run, pull, van, microphone, sun, calendar, ant, calculator, bee, ambulance, television, camera, zip, tomato, parachute, car, elephant, pant, potato  

--------------------------------------------------
### Cluster 3:
deer, forest, scream, microwave, hollow, empty, oven, pillow, toaster  

--------------------------------------------------
### Cluster 4:  
drive, sing, dive, exit, brick, smile, bear, bury, postcard, fly, face, kiss, passport, selfie, catch, paint, notebook, baseball, bucket, puppy, basket, drink, laptop, door, draw, clock, envelope, skate, book, tattoo, earth, fingerprints, dustbin, tank, pizza, key, swim, loudspeaker, cook, basketball, wheel, recycle, shoe, walk, keyboard, sunny, radio, truck  

--------------------------------------------------
### Cluster 5:  
listen, flame, knock, download, hard, fight, call, hit, far, cry, clap, sleep, clean, sad, slide, pray, arrest, email, buy, burn, fire, close, angry, lazy, scary, hang, enter, happy, loud, love, cut  

--------------------------------------------------


## GAUSSIAN MIXTURE MODELS  

Yes, the GMM class works and gives the following clusters as output:-    

### Cluster 0:  
drive, sing, listen, dive, flame, knock, exit, brick, smile, bullet, bury, download, brush, hard, fight, call, scream, catch, hit, paint, pull, cigarette, hollow, bucket, puppy, clean, empty, slide, flute, draw, pray, finger, bird, burn, fire, angry, hang, hammer, tattoo, fingerprints, dustbin, tank, enter, swim, zip, sword, happy, loud, knife, arrow, recycle, cut, walk, paintbrush  

--------------------------------------------------
### Cluster 1:  
postcard, microwave, clap, baseball, laptop, calendar, email, buy, oven, calculator, scary, book, television, throne, camera, loudspeaker, telephone, stove, basketball, toaster, shoe, radio  

--------------------------------------------------
### Cluster 2:  
helicopter, needle, eraser, fishing, spider, lizard, fly, lake, climb, roof, stairs, microphone, boat, saturn, scissor, badminton, ladder, goldfish, spiderman, beetle, skate, screwdriver, teaspoon, airplane, ambulance, dragonfly, parachute, butterfly, wheel, bicycle, windmill, truck  

--------------------------------------------------
### Cluster 3:  
deer, panda, ape, sit, cat, bear, shark, grass, giraffe, forest, eat, frog, gym, monkey, rifle, cow, pencil, starfish, dig, run, van, sun, feet, sad, peacock, fish, fruit, ant, bee, tree, tomato, car, lantern, elephant, pant, potato, crocodile, fork  

--------------------------------------------------
### Cluster 4:  
rose, face, kiss, selfie, plant, far, cry, pear, basket, drink, grape, door, mouse, arrest, candle, close, snake, earth, rain, pizza, key, love, rainy, cook, sunny  

--------------------------------------------------
### Cluster 5:  
table, carrot, mug, feather, spoon, bend, puppet, kneel, passport, bed, notebook, sleep, knit, sweater, jacket, bench, chair, igloo, clock, pillow, lazy, envelope, toothbrush, length, tent, toothpaste, comb, keyboard, suitcase  

--------------------------------------------------  

### The SkLearn GMM class also works and gives the following output:-  

### Cluster 0:  
table, passport, bed, notebook, jacket, bench, laptop, igloo, pillow, envelope, pizza, tent, keyboard, suitcase  

--------------------------------------------------  

### Cluster 1:
helicopter, mug, gym, roof, stairs, rifle, microwave, van, sweater, microphone, calendar, chair, ladder, candle, oven, calculator, tree, ambulance, television, throne, camera, parachute, car, loudspeaker, telephone, stove, windmill, toaster, radio  

--------------------------------------------------
### Cluster 2:
deer, carrot, fishing, bear, spider, shark, grass, giraffe, forest, lizard, feather, frog, lake, monkey, knit, baseball, bucket, boat, basket, fish, saturn, flute, badminton, mouse, goldfish, bird, spiderman, beetle, skate, toothbrush, rain, airplane, swim, dragonfly, butterfly, rainy, toothpaste, basketball, bicycle, crocodile, walk, paintbrush  

--------------------------------------------------
### Cluster 3:
sing, listen, flame, sit, smile, bury, download, postcard, hard, fight, call, fly, face, selfie, hit, paint, far, cry, clap, sleep, clean, sad, empty, slide, drink, draw, pray, arrest, email, buy, burn, fire, close, angry, lazy, scary, hang, book, tattoo, earth, tank, enter, happy, loud, love, cook, recycle, cut, sunny  

--------------------------------------------------
### Cluster 4:
drive, rose, dive, knock, needle, exit, brick, bullet, brush, spoon, bend, puppet, climb, kneel, scream, kiss, catch, pull, cigarette, hollow, puppy, scissor, door, finger, clock, hammer, screwdriver, snake, fingerprints, teaspoon, length, dustbin, key, zip, sword, knife, wheel, arrow, comb, shoe, fork, truck  

--------------------------------------------------
### Cluster 5:  
panda, ape, cat, eraser, eat, cow, pencil, starfish, plant, dig, run, sun, feet, pear, peacock, fruit, grape, ant, bee, tomato, lantern, elephant, pant, potato  

--------------------------------------------------  

We can observe that the cluster putputs are simliar for both the GMM classes.  

Both the custom GMM class and the sklearn GMM class work but are not perfect due to problems within the dataset. Specifically:  

- The dataset leads to the creation of a singular matrix, which occurs when the data is too similar or dependent. To correct this, a small constant is added to avoid numerical instability.  
- Additionally, overflow occurs during calculations due to the presence of NaN and infinity values, which disrupts the model's performance. To mitigate this, logarithmic calculations are employed throughout the GMM process to prevent values from becoming too large.  

These issues, while correctable, still cause the GMM class to not perform optimally.  

### AIC and BIC  

The following formulae for AIC and BIC have been used to calculate the values:-  

AIC = 2k - 2ln(L)  
BIC = Kln(L) - 2ln(L),  
where k = number of parameters to be estimated, n = sample size and L = likelihood  

The following is the plot generated for AIC and BIC using my GMM class:-  
![](figures/aic_bic_gmm_custom.png)  

The following is the plot generated for AIC and BIC using SkLearn's GMM class:-  
![](figures/aic_bic_gmm_sklearn.png)  

Both the plots indicate show that the best number of clusters is 2, beacuse the alope increases after k = 2 and the line becomes almost straight.  
So, kgmm1 = 2  

Performing GMM using my custom class for kgmm1 = 2 gives the following output:-  

### Cluster 0:
sing, panda, ape, listen, flame, helicopter, knock, carrot, brick, smile, download, brush, mug, feather, eat, postcard, hard, spoon, bend, fight, call, fly, gym, face, kiss, selfie, roof, rifle, catch, cow, hit, pencil, starfish, paint, far, dig, cry, run, clap, pull, sleep, van, microphone, baseball, sun, clean, sad, empty, fish, fruit, drink, scissor, draw, calendar, mouse, pray, arrest, finger, email, candle, buy, bird, clock, calculator, burn, fire, close, angry, lazy, scary, tree, hang, hammer, toothbrush, book, tattoo, earth, teaspoon, length, rain, tank, pizza, enter, television, key, camera, zip, tomato, car, happy, telephone, loud, love, knife, cook, basketball, wheel, windmill, potato, comb, cut, crocodile, keyboard, fork, radio, paintbrush  

--------------------------------------------------
### Cluster 1:
drive, deer, rose, dive, sit, cat, needle, eraser, table, exit, fishing, bear, spider, bullet, shark, grass, giraffe, bury, forest, lizard, frog, puppet, lake, climb, kneel, scream, monkey, passport, stairs, bed, plant, microwave, notebook, knit, sweater, cigarette, hollow, jacket, bench, bucket, puppy, feet, boat, pear, basket, peacock, saturn, slide, flute, grape, laptop, door, badminton, chair, ladder, ant, igloo, goldfish, oven, spiderman, bee, pillow, beetle, envelope, skate, screwdriver, snake, fingerprints, dustbin, airplane, ambulance, throne, swim, tent, dragonfly, parachute, butterfly, sword, loudspeaker, lantern, elephant, pant, stove, rainy, toothpaste, bicycle, arrow, recycle, toaster, shoe, walk, sunny, truck, suitcase  

--------------------------------------------------  

## Principal Component Ananlysis  

### Dimensionality Reduction  

The data has been transformed to 2D and 3D in the pca() function.  
The checkPCA() method returns True for both 2D and 3D transformations, ensuring that PCA works correctly. This happens at a threshold tolerance of 1.1, where a little data is lost but the best representable information of the dataset in 2 and 3 dimensions is still preserved.  
To visualize the data, the data points' scatter plots for the reduced principal components have been plotted.  

The following is the plot for 2D reduced data:-  
![](figures/pca_2d_projection.png)  

The following is the plot for 3D reduced data:-  
![](figures/pca_3d_projection.png)  

### Data Analysis  

- The new axes obtained from PCA represent the principal components, which are linear combinations of the original features (in this case, the 512-dimensional word embeddings). These principal components capture the directions in the data that have the most variance, with the first component capturing the most variance, followed by the second, and so on. Each new axis is an orthogonal vector that maximizes the variance in the data, thereby reducing the dimensionality while preserving the most important patterns in the original dataset. The principal components may not correspond to easily interpretable features but provide insights into the underlying structure of the dataset.  

- Examining the 2D and 3D PCA plots, slight groupings or separations between points can be observed, suggesting that there are approximately 4 clusters in the dataset. Although no formal clustering has been performed, these visual separations suggest that the data points are naturally grouped into around 4 distinct clusters.  

So, k2 = 4  

## PCA and Clustering  






