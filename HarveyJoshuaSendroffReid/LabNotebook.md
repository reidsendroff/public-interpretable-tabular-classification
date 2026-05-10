# HW3
## Names: Joshua Harvey and Reid Sendroff

# "Lab" Notebook

### Experiment 1: Simply fit a Random Forest

File: [RF Attempt](./RF%20Attempt.ipynb)

The experiment, and goal of this, is to simply see how a "basic" random forest will do on the classification problem. Since it's pretty immune to overfitting, it'll give us a quick guide to what to expect going forward.

Additionally, we'll be able to use the feature importance plot to start getting a handle on the dataset, since there's a ton of columns.

##### Performance: 0.59246 AUC

Learnings:
![alt text](image.png)

Feature importance:

Feature Importance (Top 4):
| feature |  importance |
| ---- | ---- |
| subject  |  0.042882  |
|     z205  |  0.013999 |
|     z206  |  0.008880 |
|    phase  |  0.008546 |
| ... | ...|

Subject is very important, but missing from the training set! It's a trap!

As a whole, we beat the "benchmark", but clearly overfit - training AUC of 0.93 vs. a test score of 0.59. Also, we need to figure out the subject issue. That should come next.

### Experiment 2: EDA and PCA

File: [PCA](./PCA.ipynb)

The goal of this experiment is to start learning a bit more about the data, now that we have a few insights from the random forest to work with. Specifically, we want to understand how the subject distribution, being the most important variable, changes between train and test sets.  

Finally, we want to also learn how the projection of the unseen subjects aligns with known subjects - we'll somehow need to do imputation of unseen classes.

#### Performance: N/A

Learnings:

![alt text](image-1.png)

There's the problem in a nutshell. PCA captures a reasonable amount (73%) of the variance. However, one of the unseen classes (E) projects perpendicular to the rest of them. We don't have information on that class, and it's also a large portion of the test set. 

![alt text](image-2.png)

This is the same picture, but for train and test sets. 

Finally, to look at the same picture, but colored by output:
![alt text](image-3.png)

So, we've figured out that imputation is going to be critically important to improving the model performance, and that we have that unseen class. 

### Experiment 3: Elastic Net with Probe Features (aka Boruta)

File: [Probe Features](./ProbeFeatures.ipynb)

The goal here is to use probe features - injected noise, to do unsupervised feature selection. Once we have a smaller share of features, use elastic net to fit on that feature set and see how it performs.

We don't expect it to outperform the baseline RF, but it should not do much worse.

#### Performance: 0.54912 AUC

We were wrong. This model does not beat the benchmark at all.

The probe feature procedure removed 184 features from the dataset. This feels significant, but really did not do much for our performance. Even after CV and fitting, ~220 of the features kept a non-zero coefficient.

Training Set Classification Report:

| | precision |    recall |   f1-score |    support |
| --- | ---- | ----| ---- | ---- |
|0  |     0.28 |      0.72   |   0.41 |      711|
|1 |      0.93  |    0.67   |   0.78   |   3873|

### Experiment 4: Encoding + RF (and tuning)

Using what we've learnt so far, we want to hit a homerun with this experiment.

We know: Random forest performs decently well - a quick test with removing the missing class entirely improved performance to 0.63908 AUC on kaggle. But we also need to handle the missing classes. 

We have two ways to do this: 

- Target encode, and leak information
  - Instead of a categorical feature, use the weighted mean of the frequency of the class with a "smoothing" factor that applies a value to unseen values
    - This is sourced experience from doing geodemographic smoothing in insurance pricing at the census block level.
  - Formula: (n * category_mean + smoothing * global_mean) / (n + smoothing)

- Simpler: Frequency encode the subject. Missing values get 0. 
  - So we still get some information, but largely ignore the missing class entirely.

#### Performance: 0.68334 AUC

It worked!

![alt text](image-4.png)

![alt text](image-5.png)

We appear to have managed to keep lots of the importances, especially in the subject (which is the missing case)

To push this even further, we can tune how much "leakage" we encode in the target encoding:

![alt text](image-6.png)

This pushed us to:

#### Performance 0.71756 AUC

However, all of this was with Random Forest. Time to move to XGBoost:

### Experiment 5: XGBoost, basic

As a baseline, how does XGboost perform on the dataset (prior to any encoding)

File: [XGBoost](./xgboosthw3.ipynb)

#### Performance: 0.59567 AUC

Slightly better than Random Forest, but not much.
Tuning will help, going forward, as well as layering in the encoding.

### Experiment 6: XGBoost, Tuned, with the Encoding

Pulling it all together. With bayesian optimization to get the best hyperparameters.

#### Performance: 0.73141 AUC!

Big win. Proper jump in performance with the increased complexity.

Some cool plots from it:

Shapley global feature impacts:

![alt text](image-7.png)

Shapley feature importance:

![alt text](image-8.png)

On the whole, it builds nicely on the earlier learnings!