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

We can observe that the cluster outputs are simliar for both the GMM classes.  

Both the custom GMM class and the sklearn GMM class work as expected but are not perfect due to problems within the dataset. Specifically:  

- The dataset leads to the creation of a singular matrix, which occurs when the data is too similar or dependent. To correct this, a small constant is added to avoid numerical instability.  
- Additionally, overflow occurs during calculations due to the generation of very large or 'inf' values, which disrupts the model's performance. To mitigate this, logarithmic calculations are employed throughout the GMM process to prevent values from becoming too large.  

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

## PRINCIPAL COMPONENT ANALYSIS  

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

## PCA AND CLUSTERING   

K-means clustering on the dataset using the number of clusters as k = k2 = 4 gives the following clusters as output:-  

### Cluster 0:
drive, deer, rose, dive, helicopter, needle, eraser, carrot, fishing, spider, bullet, shark, grass, giraffe, forest, lizard, brush, feather, spoon, frog, puppet, lake, climb, scream, monkey, microwave, notebook, knit, cigarette, microphone, baseball, hollow, pear, basket, fish, saturn, flute, scissor, grape, door, badminton, mouse, finger, candle, goldfish, bird, oven, spiderman, beetle, skate, toothbrush, screwdriver, snake, fingerprints, teaspoon, length, dustbin, rain, airplane, pizza, swim, dragonfly, parachute, butterfly, sword, loudspeaker, telephone, rainy, knife, toothpaste, basketball, bicycle, arrow, comb, walk, fork, suitcase, paintbrush  

--------------------------------------------------
### Cluster 1:
panda, cat, table, gym, roof, stairs, rifle, cow, pencil, bed, starfish, van, sweater, jacket, bench, sun, feet, boat, peacock, fruit, chair, ladder, ant, igloo, bee, pillow, tree, throne, tent, tomato, lantern, elephant, stove, windmill, crocodile  

--------------------------------------------------
### Cluster 2:
ape, sit, exit, brick, smile, bear, mug, eat, postcard, bend, fly, face, kneel, kiss, passport, selfie, catch, paint, plant, dig, run, clap, pull, bucket, puppy, slide, drink, laptop, calendar, arrest, clock, calculator, envelope, hammer, tattoo, tank, ambulance, television, key, camera, zip, car, pant, wheel, toaster, potato, shoe, keyboard, sunny, radio, truck  

--------------------------------------------------
### Cluster 3:
sing, listen, flame, knock, bury, download, hard, fight, call, hit, far, cry, sleep, clean, sad, empty, draw, pray, email, buy, burn, fire, close, angry, lazy, scary, hang, book, earth, enter, happy, loud, love, cook, recycle, cut  

--------------------------------------------------  

The following is the scree plot generated for the dataset:-  

![](figures/scree_plot.png)  

The following is the cumulative scree plot generated for the dataset:-  

![](figures/cumulative_scree_plot.png)  

Finding the optimal number of components from the scree plot using the elbow method is hard for the above plot, due to the large number of dimensions. So, the cumulative threshold method has been used to find the optimal number of dimensions. The threshold has been set at 90%. The optimal number of dimensions is 107, as can also be seen from the cumulative plot as a green dotted line parallel to the y axis.  

Therefore, optimal number of dimensions of reduced dataset = 107.  

Dimensionality reduction has been performed on the dataset using PCA for 107 dimensions and the reduced dataset is stored in the variable 'transformed'.  

The elbow plot for the reduced dataset is as follows:-  

![](figures/reduced_dataset_elbow_plot.png)  

From the above plot, the elbow point is at k=6 because the slope increases steeply at k = 6 and the WCSS values decrease only gradually after this point.  

Therefore, the optimal number of clusters for the reduced dataset = kkmeans3 = 6  

Performing k-means clustering on the reduced dataset with k=kkmeans3 = 6 gives the following clusters as output:-  

### Cluster 0:
needle, eraser, carrot, fishing, spider, shark, grass, giraffe, lizard, brush, feather, spoon, frog, puppet, monkey, starfish, knit, cigarette, pear, saturn, flute, fruit, scissor, grape, badminton, mouse, finger, candle, goldfish, spiderman, tree, beetle, hammer, toothbrush, screwdriver, snake, teaspoon, length, airplane, dragonfly, butterfly, sword, telephone, knife, toothpaste, bicycle, windmill, arrow, comb, crocodile, fork, paintbrush  

--------------------------------------------------
### Cluster 1:  
table, roof, stairs, bed, sweater, jacket, bench, feet, boat, peacock, chair, ladder, igloo, throne, tent, lantern, suitcase  

--------------------------------------------------
### Cluster 2:
panda, ape, helicopter, sit, cat, mug, eat, gym, rifle, cow, pencil, dig, run, pull, van, microphone, sun, laptop, calendar, ant, calculator, bee, ambulance, television, camera, zip, tomato, parachute, car, elephant, pant, potato  

--------------------------------------------------
### Cluster 3:
deer, forest, scream, microwave, hollow, oven, pillow, loudspeaker, stove, toaster  

--------------------------------------------------
### Cluster 4:
drive, sing, rose, dive, exit, brick, smile, bear, bullet, postcard, bend, fly, lake, face, climb, kneel, kiss, passport, selfie, catch, paint, plant, notebook, baseball, bucket, puppy, basket, empty, fish, drink, door, draw, bird, clock, envelope, skate, book, tattoo, earth, fingerprints, dustbin, rain, tank, pizza, key, swim, rainy, cook, basketball, wheel, recycle, shoe, walk, keyboard, sunny, radio, truck  

--------------------------------------------------
### Cluster 5:
listen, flame, knock, bury, download, hard, fight, call, hit, far, cry, clap, sleep, clean, sad, slide, pray, arrest, email, buy, burn, fire, close, angry, lazy, scary, hang, enter, happy, loud, love, cut  

--------------------------------------------------

### Performing GMM clustering on the dataset for k = k2 = 4 gives the following clusters as the output:-  

### Cluster 0:
drive, sing, dive, sit, knock, needle, eraser, exit, brick, bury, bend, fly, climb, kneel, roof, stairs, plant, far, dig, run, clap, pull, empty, slide, ladder, bird, close, lazy, hang, hammer, airplane, enter, throne, swim, zip, loudspeaker, rainy, wheel, arrow, comb, walk, sunny  

--------------------------------------------------
### Cluster 1:
deer, panda, ape, helicopter, cat, carrot, bear, spider, shark, grass, giraffe, forest, lizard, feather, spoon, frog, puppet, scream, monkey, rifle, cow, starfish, microwave, knit, sweater, microphone, jacket, sun, bucket, feet, pear, peacock, saturn, flute, fruit, scissor, grape, chair, mouse, finger, candle, ant, igloo, goldfish, spiderman, bee, tree, beetle, toothbrush, screwdriver, snake, length, pizza, tent, tomato, dragonfly, butterfly, lantern, telephone, elephant, stove, toothpaste, bicycle, windmill, toaster, crocodile, fork, suitcase, paintbrush  

--------------------------------------------------
### Cluster 2:
fishing, brush, fight, call, lake, catch, hit, baseball, bench, clean, boat, basket, fish, door, badminton, email, oven, calculator, skate, earth, teaspoon, ambulance, television, key, parachute, car, sword, loud, basketball, potato, radio  

--------------------------------------------------
### Cluster 3:
listen, rose, flame, table, smile, bullet, download, mug, eat, postcard, hard, gym, face, kiss, passport, selfie, pencil, bed, paint, cry, notebook, sleep, van, cigarette, hollow, puppy, sad, drink, laptop, draw, calendar, pray, arrest, buy, clock, burn, pillow, fire, angry, scary, envelope, book, tattoo, fingerprints, dustbin, rain, tank, camera, happy, love, pant, knife, cook, recycle, cut, shoe, keyboard, truck  

-------------------------------------------------- 

The AIC and BIC plots on the reduced dataset using my custom GMM class is as follows:-  

![](figures/reduced_dataset_aic_bic_gmm_custom.png)

The AIC and BIC plots on the reduced dataset using SkLearn's GMM class is as follows:-  

![](figures/reduced_dataset_aic_bic_gmm_sklearn.png)  

From both the above plots, the optimal number of clusters is 5 beacuse the minimum for both AIC and BIC graphs is approximately at k = 5. (This may change on running the code multiple times, but at an average, the elbow point is observed to be at k = 5)

Therefore, kgmm3 = 5.  

Applying GMM clustering on the reduced dataset with k = kgmm3 = 5 with my custom GMM class gives the following clusters as output:-  

### Cluster 0:
listen, flame, sit, knock, bear, bury, download, eat, hard, bend, fight, call, fly, face, scream, catch, hit, paint, far, dig, cry, run, clap, pull, sleep, puppy, clean, sad, empty, fish, slide, drink, pray, arrest, email, buy, bird, calculator, burn, fire, close, angry, lazy, scary, hang, snake, earth, enter, television, key, zip, car, happy, loud, love, recycle, potato, cut, shoe, keyboard  

--------------------------------------------------
### Cluster 1:
needle, brick, bullet, shark, brush, mug, spoon, puppet, kneel, roof, stairs, plant, microwave, bench, bucket, boat, basket, grape, chair, ladder, candle, igloo, clock, oven, pillow, tree, hammer, screwdriver, dustbin, rain, tank, airplane, throne, tent, loudspeaker, lantern, stove, rainy, wheel, bicycle, toaster, fork, truck, suitcase  

--------------------------------------------------
### Cluster 2:
fishing, feather, gym, knit, sweater, baseball, saturn, flute, door, badminton, skate, toothbrush, teaspoon, swim, parachute, basketball, windmill, comb, paintbrush  

--------------------------------------------------  

### Cluster 3:
deer, panda, ape, helicopter, cat, eraser, carrot, spider, grass, giraffe, lizard, frog, monkey, rifle, cow, pencil, bed, starfish, van, microphone, sun, feet, pear, peacock, fruit, scissor, mouse, finger, ant, goldfish, spiderman, bee, beetle, length, ambulance, tomato, dragonfly, butterfly, elephant, pant, toothpaste, crocodile  

--------------------------------------------------
### Cluster 4:
drive, sing, rose, dive, table, exit, smile, forest, postcard, lake, climb, kiss, passport, selfie, notebook, cigarette, hollow, jacket, laptop, draw, calendar, envelope, book, tattoo, fingerprints, pizza, camera, sword, telephone, knife, cook, arrow, walk, sunny, radio  

--------------------------------------------------  

## CLUSTER ANALYSIS  

### K-Means

Clusters for kkmeans1 = kkmeans3 = 6:-  

### Cluster 0:
rose, needle, eraser, carrot, fishing, spider, bullet, shark, grass, giraffe, lizard, brush, feather, spoon, bend, frog, puppet, lake, climb, kneel, monkey, plant, knit, cigarette, pear, fish, saturn, flute, scissor, grape, badminton, mouse, finger, candle, goldfish, bird, spiderman, beetle, hammer, toothbrush, screwdriver, snake, teaspoon, length, rain, airplane, dragonfly, butterfly, sword, telephone, rainy, knife, toothpaste, bicycle, arrow, comb, fork, paintbrush  

Objects, animals, and tools associated with nature, daily use, and physical activities.

--------------------------------------------------  

### Cluster 1:
table, roof, stairs, bed, starfish, sweater, jacket, bench, feet, boat, peacock, fruit, chair, ladder, igloo, tree, throne, tent, lantern, stove, windmill, crocodile, suitcase  

Furniture, structures, and objects related to domestic or outdoor settings.  

--------------------------------------------------
### Cluster 2:  
panda, ape, helicopter, sit, cat, mug, eat, gym, rifle, cow, pencil, dig, run, pull, van, microphone, sun, calendar, ant, calculator, bee, ambulance, television, camera, zip, tomato, parachute, car, elephant, pant, potato  

A mix of animals, actions, and everyday objects, including vehicles and tools.  

--------------------------------------------------
### Cluster 3:
deer, forest, scream, microwave, hollow, empty, oven, pillow, toaster  

Forest and home-related items with a focus on nature and emptiness.  

--------------------------------------------------
### Cluster 4:  
drive, sing, dive, exit, brick, smile, bear, bury, postcard, fly, face, kiss, passport, selfie, catch, paint, notebook, baseball, bucket, puppy, basket, drink, laptop, door, draw, clock, envelope, skate, book, tattoo, earth, fingerprints, dustbin, tank, pizza, key, swim, loudspeaker, cook, basketball, wheel, recycle, shoe, walk, keyboard, sunny, radio, truck  

Actions and objects related to creativity, sports, and daily activities, often involving human interaction.  

--------------------------------------------------
### Cluster 5:  
listen, flame, knock, download, hard, fight, call, hit, far, cry, clap, sleep, clean, sad, slide, pray, arrest, email, buy, burn, fire, close, angry, lazy, scary, hang, enter, happy, loud, love, cut  

Emotions, actions, and sounds, focusing on sensory experiences and expressions.  

--------------------------------------------------  

Clusters for k2 = 4:-  

### Cluster 0:
drive, deer, rose, dive, helicopter, needle, eraser, carrot, fishing, spider, bullet, shark, grass, giraffe, forest, lizard, brush, feather, spoon, frog, puppet, lake, climb, scream, monkey, microwave, notebook, knit, cigarette, microphone, baseball, hollow, pear, basket, fish, saturn, flute, scissor, grape, door, badminton, mouse, finger, candle, goldfish, bird, oven, spiderman, beetle, skate, toothbrush, screwdriver, snake, fingerprints, teaspoon, length, dustbin, rain, airplane, pizza, swim, dragonfly, parachute, butterfly, sword, loudspeaker, telephone, rainy, knife, toothpaste, basketball, bicycle, arrow, comb, walk, fork, suitcase, paintbrush  

A mix of animals, nature elements, household objects, and tools related to physical activities, outdoor scenarios, and practical use in day-to-day life.  

--------------------------------------------------
### Cluster 1:
panda, cat, table, gym, roof, stairs, rifle, cow, pencil, bed, starfish, van, sweater, jacket, bench, sun, feet, boat, peacock, fruit, chair, ladder, ant, igloo, bee, pillow, tree, throne, tent, tomato, lantern, elephant, stove, windmill, crocodile  

Primarily composed of animals, furniture, and nature-related items, with a focus on domestic and outdoor environments.  

--------------------------------------------------
### Cluster 2:
ape, sit, exit, brick, smile, bear, mug, eat, postcard, bend, fly, face, kneel, kiss, passport, selfie, catch, paint, plant, dig, run, clap, pull, bucket, puppy, slide, drink, laptop, calendar, arrest, clock, calculator, envelope, hammer, tattoo, tank, ambulance, television, key, camera, zip, car, pant, wheel, toaster, potato, shoe, keyboard, sunny, radio, truck  

Actions and objects connected to daily human activities, such as communication, movement, and using tools, along with animals and transportation.  

--------------------------------------------------
### Cluster 3:
sing, listen, flame, knock, bury, download, hard, fight, call, hit, far, cry, sleep, clean, sad, empty, draw, pray, email, buy, burn, fire, close, angry, lazy, scary, hang, book, earth, enter, happy, loud, love, cook, recycle, cut  

Verbs and emotions associated with human interactions, sensory experiences, and activities, including expressions of feelings and actions involving objects.  

--------------------------------------------------  

k = kkmeans1 = kkmeans3 = 6 gives better results  because of high coherence in most clusters, like clusters 3, 4 and 5. This is because the words are closely related to each other as seen by the description of each cluster.  
Therefore, kkmeans = kbest1 = 6.  

### GMM  

Clusters for kgmm1 = 2:-  

### Cluster 0:
sing, panda, ape, listen, flame, helicopter, knock, carrot, brick, smile, download, brush, mug, feather, eat, postcard, hard, spoon, bend, fight, call, fly, gym, face, kiss, selfie, roof, rifle, catch, cow, hit, pencil, starfish, paint, far, dig, cry, run, clap, pull, sleep, van, microphone, baseball, sun, clean, sad, empty, fish, fruit, drink, scissor, draw, calendar, mouse, pray, arrest, finger, email, candle, buy, bird, clock, calculator, burn, fire, close, angry, lazy, scary, tree, hang, hammer, toothbrush, book, tattoo, earth, teaspoon, length, rain, tank, pizza, enter, television, key, camera, zip, tomato, car, happy, telephone, loud, love, knife, cook, basketball, wheel, windmill, potato, comb, cut, crocodile, keyboard, fork, radio, paintbrush  

--------------------------------------------------
### Cluster 1:
drive, deer, rose, dive, sit, cat, needle, eraser, table, exit, fishing, bear, spider, bullet, shark, grass, giraffe, bury, forest, lizard, frog, puppet, lake, climb, kneel, scream, monkey, passport, stairs, bed, plant, microwave, notebook, knit, sweater, cigarette, hollow, jacket, bench, bucket, puppy, feet, boat, pear, basket, peacock, saturn, slide, flute, grape, laptop, door, badminton, chair, ladder, ant, igloo, goldfish, oven, spiderman, bee, pillow, beetle, envelope, skate, screwdriver, snake, fingerprints, dustbin, airplane, ambulance, throne, swim, tent, dragonfly, parachute, butterfly, sword, loudspeaker, lantern, elephant, pant, stove, rainy, toothpaste, bicycle, arrow, recycle, toaster, shoe, walk, sunny, truck, suitcase  

--------------------------------------------------  

Clusters for k2 = 4:-  

### Cluster 0:
drive, sing, dive, sit, knock, needle, eraser, exit, brick, bury, bend, fly, climb, kneel, roof, stairs, plant, far, dig, run, clap, pull, empty, slide, ladder, bird, close, lazy, hang, hammer, airplane, enter, throne, swim, zip, loudspeaker, rainy, wheel, arrow, comb, walk, sunny  

--------------------------------------------------
### Cluster 1:
deer, panda, ape, helicopter, cat, carrot, bear, spider, shark, grass, giraffe, forest, lizard, feather, spoon, frog, puppet, scream, monkey, rifle, cow, starfish, microwave, knit, sweater, microphone, jacket, sun, bucket, feet, pear, peacock, saturn, flute, fruit, scissor, grape, chair, mouse, finger, candle, ant, igloo, goldfish, spiderman, bee, tree, beetle, toothbrush, screwdriver, snake, length, pizza, tent, tomato, dragonfly, butterfly, lantern, telephone, elephant, stove, toothpaste, bicycle, windmill, toaster, crocodile, fork, suitcase, paintbrush  

--------------------------------------------------
### Cluster 2:
fishing, brush, fight, call, lake, catch, hit, baseball, bench, clean, boat, basket, fish, door, badminton, email, oven, calculator, skate, earth, teaspoon, ambulance, television, key, parachute, car, sword, loud, basketball, potato, radio  

--------------------------------------------------
### Cluster 3:
listen, rose, flame, table, smile, bullet, download, mug, eat, postcard, hard, gym, face, kiss, passport, selfie, pencil, bed, paint, cry, notebook, sleep, van, cigarette, hollow, puppy, sad, drink, laptop, draw, calendar, pray, arrest, buy, clock, burn, pillow, fire, angry, scary, envelope, book, tattoo, fingerprints, dustbin, rain, tank, camera, happy, love, pant, knife, cook, recycle, cut, shoe, keyboard, truck  

--------------------------------------------------  

Clusters for kgmm3 = 5:-  

### Cluster 0:
listen, flame, sit, knock, bear, bury, download, eat, hard, bend, fight, call, fly, face, scream, catch, hit, paint, far, dig, cry, run, clap, pull, sleep, puppy, clean, sad, empty, fish, slide, drink, pray, arrest, email, buy, bird, calculator, burn, fire, close, angry, lazy, scary, hang, snake, earth, enter, television, key, zip, car, happy, loud, love, recycle, potato, cut, shoe, keyboard  

--------------------------------------------------
### Cluster 1:
needle, brick, bullet, shark, brush, mug, spoon, puppet, kneel, roof, stairs, plant, microwave, bench, bucket, boat, basket, grape, chair, ladder, candle, igloo, clock, oven, pillow, tree, hammer, screwdriver, dustbin, rain, tank, airplane, throne, tent, loudspeaker, lantern, stove, rainy, wheel, bicycle, toaster, fork, truck, suitcase  

--------------------------------------------------
### Cluster 2:
fishing, feather, gym, knit, sweater, baseball, saturn, flute, door, badminton, skate, toothbrush, teaspoon, swim, parachute, basketball, windmill, comb, paintbrush  

--------------------------------------------------  

### Cluster 3:
deer, panda, ape, helicopter, cat, eraser, carrot, spider, grass, giraffe, lizard, frog, monkey, rifle, cow, pencil, bed, starfish, van, microphone, sun, feet, pear, peacock, fruit, scissor, mouse, finger, ant, goldfish, spiderman, bee, beetle, length, ambulance, tomato, dragonfly, butterfly, elephant, pant, toothpaste, crocodile  

--------------------------------------------------
### Cluster 4:
drive, sing, rose, dive, table, exit, smile, forest, postcard, lake, climb, kiss, passport, selfie, notebook, cigarette, hollow, jacket, laptop, draw, calendar, envelope, book, tattoo, fingerprints, pizza, camera, sword, telephone, knife, cook, arrow, walk, sunny, radio  

--------------------------------------------------  

The best results are obtained for k = kgmm3 = 5 because its clusters are more tightly organized around clear themes. Cluster 0 focuses on sensory and emotional actions. Cluster 1 groups natural elements, animals, and nature-related objects.Cluster 2 focuses on recreational activities and tools. Cluster 3 zeroes in on emotions and expressions.  

Clusters for k = k2 = 4 is also quite strong, but it mixes too many categories within clusters. Clusters for k = kgmm1 = 2 is the broadest and most general, which dilutes its effectiveness in categorizing words into distinct themes.  

Therefore, k = kgmm = kbest2 = 5.  

### Comparing K-Means and GMM  

On comparing the clustering results for k = kmeans = 6 using K-Means clustering and k = kgmm = 5 using GMM clustering, the following results are obtained:-  

K-means clustering appears to provide more interpretable and cohesive clusters in this case.  
- #### Cluster Interpretability and Cohesion :-
   K-means clusters are more interpretable. Each cluster has a clear, consistent theme. For example, Cluster 0 in K-means includes items related to nature, daily use, and physical activities, which makes it easier to understand and analyze. GMM clusters are more mixed and diverse, with each cluster containing a broad range of items. This can make interpretation more challenging as the clusters do not have a distinct, easily identifiable theme.  

- #### Clear Boundaries :-  
   K-means provides non-overlapping clusters, which means each item belongs to one specific cluster. This is useful for clear categorization and understanding how items relate to one another within a defined group.GMM allows for overlapping clusters, which can be advantageous in some cases but may result in less clear-cut boundaries. For instance, GMM Cluster 0 includes a wide variety of items, making it less straightforward to distinguish between different types of items.


## HIERARCHIAL CLUSTERING  

The dendograms for all combinations of linkage methods and distance metrics have been plotted and saved in figures/dendograms.  

The best linkage metric with Euclidean distance is the ward metric.  This is because the dendogram for this combination clearly shows distinct, meaningful clusters. The clusters are well-separated, and there are clear cuts where merging occurs at higher distances. These significant gaps between the clusters at higher levels indicate strong cluster separation.  

This can be observed from the dendogram as shown below:-  

![](figures/dendograms/ward_euclidean.png)  

The following clusters are printed for kbest1 = kkmeans = 6:-  

### Cluster 0:
sing, listen, dive, flame, knock, exit, brick, smile, bury, download, hard, bend, fight, face, scream, kiss, selfie, catch, hit, paint, far, cry, sleep, hollow, clean, sad, empty, slide, drink, door, draw, pray, arrest, buy, burn, fire, close, angry, lazy, scary, hang, tattoo, earth, enter, key, swim, happy, loud, love, cook, cut  

--------------------------------------------------
### Cluster 1:
deer, spider, shark, giraffe, lizard, feather, frog, fly, starfish, peacock, fish, ant, goldfish, bird, spiderman, bee, beetle, snake, dragonfly, butterfly, crocodile  

--------------------------------------------------
### Cluster 2:
panda, ape, sit, cat, eraser, carrot, bear, grass, forest, eat, puppet, gym, kneel, monkey, cow, pencil, plant, dig, run, clap, pull, sun, puppy, feet, pear, fruit, grape, finger, tree, fingerprints, rain, zip, tomato, elephant, pant, rainy, potato, shoe, sunny  

--------------------------------------------------
### Cluster 3:
brush, spoon, scissor, hammer, toothbrush, screwdriver, teaspoon, length, sword, knife, toothpaste, comb, fork, paintbrush  

--------------------------------------------------
### Cluster 4:
postcard, call, passport, microwave, notebook, microphone, laptop, calendar, email, oven, calculator, envelope, book, dustbin, television, camera, loudspeaker, telephone, stove, recycle, toaster, keyboard, radio, suitcase  

--------------------------------------------------
### Cluster 5:
drive, rose, helicopter, needle, table, fishing, bullet, mug, lake, climb, roof, stairs, rifle, bed, knit, van, sweater, cigarette, baseball, jacket, bench, bucket, boat, basket, saturn, flute, badminton, chair, mouse, ladder, candle, igloo, clock, pillow, skate, tank, airplane, ambulance, pizza, throne, tent, parachute, car, lantern, basketball, wheel, bicycle, windmill, arrow, walk, truck  

--------------------------------------------------  

This clustering has a  minor overlap or  similarity with that of K-Means clustering because we can observe few words in the same cluster for both clustering techniques. However, the level of similarity is low because:- 
- K-means appears to form more action and interaction-oriented clusters, while hierarchical clustering tends to group based on object similarity and categories like tools or animals.
- K-means tends to form more homogeneous, spherical clusters, based on minimizing variance, which is why the results from K-means focus more on physical categories like objects and tools in defined clusters.
Hierarchical clustering can capture more subtle relationships or overlapping categories (e.g., emotions, actions mixed with objects), leading to more granular clusters where elements are grouped based on shared attributes at different levels of similarity.

The following clusters are printed for kbest2 = kgmm = 5:-  

### Cluster 0:
sing, listen, dive, flame, knock, exit, brick, smile, bury, download, hard, bend, fight, face, scream, kiss, selfie, catch, hit, paint, far, cry, sleep, hollow, clean, sad, empty, slide, drink, door, draw, pray, arrest, buy, burn, fire, close, angry, lazy, scary, hang, tattoo, earth, enter, key, swim, happy, loud, love, cook, cut  

--------------------------------------------------
### Cluster 1:
deer, spider, shark, giraffe, lizard, feather, frog, fly, starfish, peacock, fish, ant, goldfish, bird, spiderman, bee, beetle, snake, dragonfly, butterfly, crocodile  

--------------------------------------------------
### Cluster 2:
panda, ape, sit, cat, eraser, carrot, bear, grass, forest, eat, puppet, gym, kneel, monkey, cow, pencil, plant, dig, run, clap, pull, sun, puppy, feet, pear, fruit, grape, finger, tree, fingerprints, rain, zip, tomato, elephant, pant, rainy, potato, shoe, sunny  

--------------------------------------------------
### Cluster 3:
brush, spoon, scissor, hammer, toothbrush, screwdriver, teaspoon, length, sword, knife, toothpaste, comb, fork, paintbrush  

--------------------------------------------------
### Cluster 4:
drive, rose, helicopter, needle, table, fishing, bullet, mug, postcard, call, lake, climb, passport, roof, stairs, rifle, bed, microwave, notebook, knit, van, sweater, cigarette, microphone, baseball, jacket, bench, bucket, boat, basket, saturn, flute, laptop, calendar, badminton, chair, mouse, ladder, email, candle, igloo, clock, oven, calculator, pillow, envelope, skate, book, dustbin, tank, airplane, ambulance, pizza, television, throne, tent, camera, parachute, car, loudspeaker, lantern, telephone, stove, basketball, wheel, bicycle, windmill, arrow, recycle, toaster, walk, keyboard, radio, truck, suitcase  

--------------------------------------------------

This clustering using hierarchial and GMM methods are different, having very few overlaps or similarities. This is because:-  
- Hierarchical Clustering tends to group items based on proximity and hierarchical relationships, which can create more distinct and rigid clusters based on similarity metrics.  
- GMM clusters data assuming a mixture of Gaussian distributions, allowing for flexible, overlapping clusters with varying densities and shapes.  

Note: Hierarchial clustering seems to give more meaningful results than both K-Means and GMM, which can be seen by manually observing and analyzing the clusters.  

## NEAREST NEIGHBOUR SEARCH  

The scree plot for the spotify dataset is as follows:-  

![](figures/knn_scree_plot.png)  

As seen from the above plot, the elbow point is at number of principal components = 6.  
PCA has been applied to reduce this dataset to 6 dimensions.  
KNN is then applied for this reduced dataset using the best {k, distance_metric} as obtained previously = {14, "manhattan"}  

The following are the metrics obtained for the validation set:-  
Accuracy: 23.590372186316024  
Precision_micro: 23.590372186316024  
Precision_macro: 23.312748271708056  
Recall_micro: 23.590372186316024  
Recall_macro: 21.86859060653421  
f1_micro: 0.23590372186316022  
f1_macro: 0.22567589209388444  

The metrics for assignment 1 were the following:-  
Accuracy: 30.655226209048365  
Precision_micro: 30.655226209048365  
Precision_macro: 29.68902832856857  
Recall_micro: 30.655226209048365  
Recall_macro: 28.356908257521802  
f1_micro: 0.30655226209048364  
f1_macro: 0.2900768260736197  

It can be observed that all metrics (accuracy, precision, recall and f1-score) have decreased slightly for the reduced dataset. The decrease is because of loss of some amount of information as we reduce the dimensions of the data. However, the decrease is not huge because the principal 6 components are used, which contain the most information collectable.  

The plot for inference times of both the complete and reduced datasets is as follows:-  

![](figures/inference_times_knn.png)  

As observed from the above plot, the inference time for the reduced dataset is smaller than the inference time for the complete dataset because the reduced dataset has only 6 features, so training and testing the data takes less time (calculation of distances and selection of majority takes less time due to less number of features).  

The implication is that reducing the dimensionality of the data using PCA and then applying KNN has a tradeoff of time and accuracy. The accuracy might decrease a bit, but the inference time reduces.  
