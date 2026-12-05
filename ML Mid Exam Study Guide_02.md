# ML Mid Exam Study Guide

Dec 3, 2026 · @pathan

## The big picture

Your 11 topics fall into three parts: clustering, model evaluation and ensemble learning.

&#91;embedded content: topic map · 11 exam topics\]

## 1. Clustering

Clustering is **unsupervised learning**: there are no labels, and the algorithm groups similar data points together.

### K-means

**Idea:** choose K centers, and every point joins its nearest center.

1. Choose K and pick K starting centroids.
2. Assign each point to the nearest centroid.
3. Move each centroid to the mean of its points.
4. Repeat 2 and 3 until assignments stop changing.

It minimizes the within-cluster sum of squares (WCSS):

```latex
J=\sum_{k=1}^{K}\sum_{x_i\in C_k}\lVert x_i-\mu_k\rVert^2
```

- **Advantages:** simple, fast, scales to large data, easy to explain.
- **Disadvantages:** K must be chosen first. It is sensitive to starting centroids, outliers and feature scale. It works poorly on non-round or very unequal clusters.
- **Applications:** customer segmentation, image color compression, document grouping.
- **Use when:** data is large and numeric, clusters are roughly round, and you can estimate K.
- **Choose K with:** the elbow method or silhouette score. **K-means++** gives better starting centroids.

**Mini numerical:** points 2, 4, 10, 12 with starting centroids 2 and 4. First pass: {2} and {4, 10, 12}, new centroids 2 and 8.67. Second pass: {2, 4} and {10, 12}, new centroids 3 and 11. Nothing changes after that.

### Hierarchical clustering

**Idea:** build a tree of clusters, called a **dendrogram**. Cut the tree at a chosen height to get the clusters.

- **Agglomerative (bottom-up):** each point starts alone, and the closest clusters merge.
- **Divisive (top-down):** all points start together, and clusters split.

| Linkage | Distance between two clusters | Behavior |
| --- | --- | --- |
| Single | Closest pair of points | Finds long shapes, suffers from chaining |
| Complete | Farthest pair of points | Compact clusters, affected by outliers |
| Average | Mean of all pairs | A balance of the two |
| Ward | Increase in within-cluster variance | Compact, similar-sized clusters |

- **Advantages:** no need to fix K first, dendrogram shows structure, repeatable result.
- **Disadvantages:** slow and memory-heavy (at least O(n²)), a merge or split cannot be undone, sensitive to noise and linkage choice.
- **Applications:** gene and species trees, topic taxonomy, social network grouping.
- **Use when:** data is small or medium and you need to see levels of grouping.

### Fuzzy C-means (FCM)

**Idea:** **soft clustering**. A point belongs to every cluster with a membership between 0 and 1, and its memberships add up to 1.

1. Choose C and the fuzzifier m (usually 2), then set starting memberships.
2. Compute each center as a weighted mean, using membership^m as the weight.
3. Update memberships from distances to the centers.
4. Repeat until the change is very small.

```latex
u_{ij}=\frac{1}{\sum_{k=1}^{C}\left(\frac{d_{ij}}{d_{ik}}\right)^{\frac{2}{m-1}}}
```

- **Advantages:** handles overlapping clusters, shows how uncertain each point is.
- **Disadvantages:** needs C, slower than K-means, sensitive to starting values, noise and m.
- **Applications:** medical image segmentation (MRI), pattern recognition, customers who fit several segments.
- **Use when:** cluster boundaries overlap.

**Mini numerical:** point 4, centers 3 and 11, m = 2. Distances are 1 and 7. Membership in the first cluster is 1 / (1 + (1/7)²) = 0.98, and in the second 0.02.

### DBSCAN

**Idea:** a cluster is a **dense region**. Sparse points are noise. It has two parameters: **eps** (radius) and **minPts** (minimum points inside that radius, counting the point itself).

| Point type | Rule |
| --- | --- |
| Core | Has at least minPts points within eps |
| Border | Not core, but within eps of a core point |
| Noise | Neither core nor border |

Steps: pick an unvisited point. If it is core, start a cluster and keep expanding through neighboring core points. Repeat for all points.

- **Advantages:** no K needed, finds any shape, detects outliers.
- **Disadvantages:** hard to choose eps and minPts, fails when densities differ a lot, weak in high dimensions.
- **Applications:** GPS hotspot detection, fraud and anomaly detection, spatial data.
- **Use when:** shapes are irregular, there is noise, and density is fairly even.
- **Choose eps with:** the k-distance plot (look for the knee). A common start for minPts is 2 × number of dimensions.

### HDBSCAN

**Idea:** hierarchical DBSCAN. It looks at **all density levels** and keeps the most stable clusters.

1. Compute each point's core distance (distance to its k-th neighbor).
2. Build the mutual reachability distance, which pushes sparse points farther away.
3. Build a minimum spanning tree.
4. Turn it into a cluster hierarchy and condense it using **min\_cluster\_size**.
5. Select the most stable clusters. The rest is noise.

- **Advantages:** handles varying density, no eps or K, gives membership strength, detects noise.
- **Disadvantages:** harder to understand, costlier than K-means, may mark many points as noise, weaker in very high dimensions.
- **Applications:** text embedding and topic clustering, biology cell data, location data from cities and villages together.
- **Use when:** data is noisy and cluster densities are different.

## 2. Cross-validation

Cross-validation (CV) is **not a model**. It is a way to estimate how well a model will perform on unseen data, by training and testing on different splits.

**K-fold steps:** split data into K equal folds. Train on K−1 folds and test on the remaining one. Repeat K times and average the scores.

Example: 100 samples with 5 folds gives 80 for training and 20 for testing each round, and 5 models in total.

| Type | How it works | Use when |
| --- | --- | --- |
| Hold-out | One train/test split | Data is very large |
| K-fold | K rounds, K = 5 or 10 | General default |
| Stratified K-fold | Each fold keeps the class ratio | Classification with imbalanced classes |
| Leave-one-out (LOOCV) | K = number of samples | Data is very small |
| Time series split | Train on past, test on future | Data is ordered in time |
| Group K-fold | A group stays in one fold only | Many rows per patient or user |
| Nested CV | Inner loop tunes, outer loop evaluates | Fair score while tuning |

- **Advantages:** more reliable score than one split, uses all data for both training and testing, helps detect overfitting, helps compare models and tune settings.
- **Disadvantages:** takes about K times longer, LOOCV is very costly, wrong splitting gives falsely high scores.
- **Applications:** model selection, hyperparameter tuning, performance reporting.
- **Use when:** data is limited or you must choose between models.

> **Data leakage warning:** fit scaling, feature selection and oversampling on the training folds only, never on the full data before splitting.

## 3. Ensemble methods

An ensemble **combines many models** to get a better result than one model.

| Type | How it works | Mainly reduces | Example |
| --- | --- | --- | --- |
| Bagging | Models train in parallel on random samples, then vote or average | Variance | Random Forest |
| Boosting | Models train one after another, each fixing earlier errors | Bias (also variance) | AdaBoost, XGBoost, CatBoost |
| Stacking | A meta-model learns how to combine different models | Depends on base models | Tree + SVM + logistic regression |
| Voting | Majority or average of different models | Mostly variance | Hard or soft voting |

- **Advantages:** usually higher accuracy and more stable predictions.
- **Disadvantages:** slower, uses more memory, harder to explain.
- **Applications:** fraud detection, credit scoring, disease prediction, ranking.
- **Use when:** a single model underfits or overfits and accuracy matters.

### Random Forest

**Idea:** many decision trees. Each tree gets a **bootstrap sample** (sampling with replacement), and each split looks at a **random subset of features**. Classification uses voting, regression uses averaging.

About 37% of rows are left out of each tree's sample. These **out-of-bag (OOB)** rows give a built-in test score. A common feature subset size for classification is the square root of the total features.

- **Advantages:** much less overfitting than one tree, works well with little tuning, gives feature importance, trains in parallel.
- **Disadvantages:** large and slower to predict, hard to explain, regression cannot predict beyond the training target range.
- **Applications:** disease diagnosis, loan risk, crop prediction.
- **Use when:** you want a strong, safe baseline on tabular data.

### AdaBoost

**Idea:** a chain of weak learners, usually **decision stumps** (one-split trees). Misclassified points get **more weight**, so the next learner focuses on them.

1. Give all samples equal weight.
2. Train a stump and find its weighted error e.
3. Give the stump a voting power α.
4. Raise weights of wrong samples, lower weights of correct ones, then normalize.
5. Repeat, and combine stumps by weighted vote.

```latex
\alpha=\frac{1}{2}\ln\left(\frac{1-e}{e}\right)
```

**Mini numerical:** 5 samples, weight 0.2 each, 1 wrong. So e = 0.2 and α = 0.693. After update and normalization the wrong sample has weight 0.5 and each correct one 0.125.

- **Advantages:** simple, few settings, turns weak learners into a strong one.
- **Disadvantages:** sensitive to noisy labels and outliers, sequential training.
- **Applications:** face detection (Viola-Jones), churn prediction, text classification.
- **Use when:** data is clean and small or medium, often for binary classification.

### XGBoost (Extreme Gradient Boosting)

**Idea:** each new tree fits the **gradient of the loss** (roughly, the remaining error). It uses first and second derivatives, plus **regularization** to control overfitting.

- **Advantages:** very accurate, fast through parallel split finding, L1 and L2 regularization, handles missing values, tree pruning, early stopping.
- **Disadvantages:** many hyperparameters, can overfit noisy or small data, hard to explain. Categorical data often needs encoding, although newer versions support it natively.
- **Applications:** Kaggle competitions, fraud detection, sales forecasting.
- **Use when:** you have structured data and can spend time tuning.

Important settings: learning\_rate, n\_estimators, max\_depth, subsample, gamma, lambda.

### CatBoost (Categorical Boosting)

**Idea:** gradient boosting built to handle **categorical features** directly. It uses **ordered target statistics** and **ordered boosting** to reduce leakage, and builds **symmetric trees** (same split across a level).

- **Advantages:** little preprocessing for categories, good default settings, less overfitting, fast prediction.
- **Disadvantages:** training can be slow on some data, uses notable memory, advantage is small when all features are numeric.
- **Applications:** recommendation, e-commerce, credit and insurance data with city, job or product columns.
- **Use when:** there are many categorical columns, especially with many unique values.

## 4. Comparison: which one, and when

### Clustering

| Algorithm | Need cluster count? | Cluster shape | Noise handling | Assignment | Speed | Performs best when |
| --- | --- | --- | --- | --- | --- | --- |
| K-means | Yes (K) | Round | Poor | Hard | Fastest | Large data, well-separated blobs |
| Hierarchical | No, cut the tree | Depends on linkage | Poor | Hard | Slow | Small data, levels matter |
| Fuzzy C-means | Yes (C) | Round | Poor | Soft | Medium | Overlapping groups |
| DBSCAN | No | Any | Good | Hard + noise | Medium | Odd shapes, even density |
| HDBSCAN | No | Any | Very good | Hard + strength + noise | Medium | Odd shapes, mixed density |

### Ensembles

| Feature | Random Forest | AdaBoost | XGBoost | CatBoost |
| --- | --- | --- | --- | --- |
| Family | Bagging | Boosting (sample weights) | Gradient boosting | Gradient boosting |
| Tree style | Deep, independent | Stumps | Shallow, level-wise by default | Symmetric |
| Training | Parallel | Sequential | Sequential trees, parallel splits | Sequential trees, parallel splits |
| Overfitting risk | Low | Medium, high with noise | Medium, needs tuning | Lower with defaults |
| Noisy data | Robust | Weak | Moderate | Moderate to good |
| Categorical features | Library dependent, often encoded | Usually encoded | Encoding or native option | Excellent native handling |
| Tuning effort | Low | Low | High | Low to medium |
| Best for | Reliable baseline | Clean, simple problems | Maximum accuracy on tabular data | Category-heavy data |

### Bagging vs boosting

| Point | Bagging | Boosting |
| --- | --- | --- |
| Order | Parallel | Sequential |
| Data | Bootstrap samples | Focuses on previous errors |
| Main goal | Reduce variance | Reduce bias |
| Base model | Strong, overfitting trees | Weak, shallow trees |
| Final vote | Usually equal | Weighted or additive |

No algorithm wins on every dataset. Compare candidates with cross-validation.

## 5. Scenario examples

| Scenario | Best choice | Why |
| --- | --- | --- |
| A shop wants 4 customer groups from spending data of 100,000 people | K-means | Large numeric data, K is known |
| A biologist wants a family tree of 60 species | Hierarchical | Needs levels, small data |
| MRI pixels lie between two tissue types | Fuzzy C-means | Overlap needs partial membership |
| Find curved accident hotspots on a map and ignore random points | DBSCAN | Any shape, noise removal |
| Location data has a very dense city and sparse villages | HDBSCAN | Densities differ |
| 150 samples, need a trustworthy accuracy score | Stratified K-fold (classification) | Small data, keeps class ratio |
| Fraud data with only 1% fraud cases | Stratified K-fold, judged by recall, precision, F1 | Accuracy misleads here |
| Predict next month's sales | Time series split | Future must not leak into training |
| Quick disease prediction with little tuning | Random Forest | Robust default |
| Clean small yes/no dataset using weak learners | AdaBoost | Focuses on hard examples |
| Large numeric loan data, highest accuracy wanted | XGBoost | Strong and regularized |
| E-commerce data full of city, brand and product ID columns | CatBoost | Native categorical handling |
| A single decision tree gets 100% train but 65% test accuracy | Random Forest | Overfitting means high variance |
| Train and test accuracy are both low | Boosting | Underfitting means high bias |

## 6. Identification tricks and exam tips

### Keyword in question → answer

| If the question says | Think |
| --- | --- |
| "K given", "centroid", "mean" | K-means |
| "dendrogram", "linkage", "taxonomy" | Hierarchical |
| "membership degree", "overlap", "partially belongs" | Fuzzy C-means |
| "eps", "minPts", "arbitrary shape", "noise" | DBSCAN |
| "varying density", "stability", "min cluster size" | HDBSCAN |
| "unseen data estimate", "folds" | Cross-validation |
| "bootstrap", "OOB", "many trees voting" | Random Forest |
| "stumps", "increase weight of misclassified" | AdaBoost |
| "gradient", "second derivative", "regularization" | XGBoost |
| "categorical features", "ordered boosting", "symmetric trees" | CatBoost |

### Memory tricks

- **K-means:** Assign, Average, Again.
- **Fuzzy:** "a little bit of everything", memberships sum to 1.
- **DBSCAN:** Core, Border, Noise (CBN).
- **HDBSCAN:** H = hierarchy of densities.
- **Bagging:** friends answering separately, then voting.
- **Boosting:** a student revising past mistakes.
- **AdaBoost vs gradient boosting:** AdaBoost changes **sample weights**, gradient boosting fits **gradients or residuals**.
- **CatBoost:** Cat = Categorical.

### Common traps

- K-means (clustering, unsupervised) is not KNN (usually supervised classification).
- K in K-means is the number of clusters. K in K-fold is the number of splits.
- A border point can be near a core point but cannot expand the cluster.
- WCSS always tends to fall as K grows, so do not pick the smallest value. Pick the elbow.
- Scale features before distance-based clustering. Tree ensembles usually do not need it.
- Adding more trees to Random Forest does not usually increase overfitting. Too many boosting rounds can.
- Cross-validation evaluates a method. After choosing it, train the final model on all training data.

### How to write answers

1. For "explain": definition, idea, steps, small diagram, 2 advantages, 2 disadvantages, 1 application.
2. For "compare": draw a table with at least 4 points.
3. For scenarios: name the algorithm, point to the clue in the question, and say why one alternative fails.
4. For numericals: write the formula, show each iteration, state when it converges.

### Revision order

1. K-means, DBSCAN and AdaBoost numericals.
2. Comparison tables.
3. Scenario table, covering the answer column.

### Self-test

- [ ] Why does DBSCAN fail on varying density?
- [ ] How is Fuzzy C-means different from K-means?
- [ ] Why does Random Forest choose random features at each split?
- [ ] When is LOOCV a poor choice?
- [ ] Why is AdaBoost sensitive to outliers?

## 7. Self-test answers

**1. Why does DBSCAN fail on varying density?** It uses one eps and one minPts for the whole dataset. A small eps turns sparse clusters into noise. A large eps merges nearby dense clusters. HDBSCAN solves this by checking many density levels.

**2. How is Fuzzy C-means different from K-means?** K-means gives each point exactly one cluster (hard). FCM gives a membership from 0 to 1 for every cluster (soft), uses a fuzzifier m, and computes centers as weighted means.

**3. Why does Random Forest choose random features at each split?** Without it, most trees would split on the same strong feature and look alike. Random features make trees less correlated, so averaging reduces variance more.

**4. When is LOOCV a poor choice?** When data is large, because it trains one model per sample. Its score estimate can also have high variance.

**5. Why is AdaBoost sensitive to outliers?** Outliers are often misclassified, so their weights keep growing. Later learners spend their effort on these bad points.

## 8. Question bank: clustering

### Basics and K-means

**Q1. What is clustering? How is it different from classification?** Clustering groups unlabeled data by similarity (unsupervised). Classification predicts known labels (supervised).

**Q2. What makes a good clustering?** Points inside a cluster are close together, and different clusters are far apart.

**Q3. Name common distance measures.** Euclidean (straight line), Manhattan (sum of absolute differences), cosine (angle, common for text).

**Q4. Why is feature scaling needed?** A feature with a large range, such as salary, would dominate one with a small range, such as age.

**Q5. Does K-means always find the best solution?** No. It converges to a local minimum. Run it several times or use K-means++.

**Q6. Explain the elbow method.** Plot WCSS against K. Pick the point after which the drop becomes small.

**Q7. What is the silhouette score?** For each point, s = (b − a) / max(a, b). Here a is the mean distance within its own cluster and b is the mean distance to the nearest other cluster. Range is −1 to 1, and higher is better.

**Q8. Why are outliers bad for K-means? What can be used instead?** They pull the mean away. K-medoids uses a real data point as the center and is more robust.

### Hierarchical

**Q9. What is a dendrogram? How do you get K clusters from it?** A tree showing the merge order and distances. Cut it with a horizontal line that crosses K vertical branches.

**Q10. Agglomerative vs divisive?** Agglomerative merges from single points upward. Divisive splits one big cluster downward. Agglomerative is more common.

**Q11. What is the chaining effect?** In single linkage, a thin chain of points can join two separate clusters.

### Fuzzy C-means

**Q12. What does the fuzzifier m do?** It controls softness. Near 1 behaves like K-means. A very large m makes all memberships nearly equal.

**Q13. When does FCM stop?** When the change in memberships (or centers) is below a threshold, or the maximum iterations are reached.

### DBSCAN and HDBSCAN

**Q14. Define directly density-reachable, density-reachable and density-connected.** Directly reachable: q is within eps of core point p. Reachable: a chain of direct steps leads from p to q. Connected: p and q are both reachable from the same core point.

**Q15. What happens if eps is too small or too large?** Too small gives much noise and many tiny clusters. Too large merges clusters.

**Q16. What happens if minPts is increased?** Fewer core points, more noise, and only denser areas become clusters.

**Q17. What is core distance and mutual reachability distance?** Core distance is the distance to the k-th nearest neighbor. Mutual reachability of a and b is the maximum of core(a), core(b) and distance(a, b).

**Q18. What is cluster stability in HDBSCAN?** A measure of how long a cluster survives, with its points, as the density threshold changes. The most stable clusters are selected.

**Q19. DBSCAN vs HDBSCAN?** DBSCAN needs eps and uses one density level. HDBSCAN needs min\_cluster\_size mainly, handles varying density and gives membership strength.

## 9. Question bank: cross-validation and ensembles

### Cross-validation

**Q20. Define overfitting and underfitting.** Overfitting: high train score, low test score. Underfitting: both are low.

**Q21. Explain the bias-variance trade-off.** Bias is error from a too simple model. Variance is sensitivity to the training data. Lowering one often raises the other.

**Q22. Training, validation and test sets?** Training fits the model, validation tunes it, test gives the final score once.

**Q23. Effect of a large K in K-fold?** More training data per round and lower bias, but more computation.

**Q24. Does cross-validation prevent overfitting?** Not directly. It helps you detect it and choose settings that generalize better.

**Q25. Why stratified K-fold?** It keeps class ratios, so a rare class does not vanish from a fold.

### Ensembles and Random Forest

**Q26. Why does an ensemble beat one model?** Different models make different errors, and combining them cancels part of those errors.

**Q27. Hard voting vs soft voting?** Hard picks the majority class. Soft averages probabilities and picks the highest.

**Q28. What is bootstrap sampling and OOB error?** Sampling rows with replacement. OOB error tests each row using only the trees that never saw it.

**Q29. How is feature importance measured?** By total impurity reduction from a feature, or by the score drop when its values are shuffled (permutation importance).

**Q30. Random Forest vs a single decision tree?** The forest is more accurate and stable. The tree is faster and easy to explain.

### Boosting

**Q31. What is a weak learner?** A model only slightly better than random guessing, such as a stump.

**Q32. What if AdaBoost's weak learner has error 0.5 or more (binary)?** At 0.5, α = 0, so it adds nothing. Above 0.5, α is negative, which flips its vote. Many implementations stop.

**Q33. What is gradient boosting?** Each new tree predicts the negative gradient of the loss. For squared error this is the residual. The result is added with a learning rate.

**Q34. What is the role of the learning rate?** It shrinks each tree's contribution. A smaller rate needs more trees and often generalizes better.

**Q35. How does XGBoost control overfitting?** L1 and L2 regularization, gamma for pruning, max\_depth, row and column subsampling, early stopping.

**Q36. How does XGBoost handle missing values?** At each split it learns a default direction for missing values.

**Q37. What is target leakage, and how does CatBoost reduce it?** A row's own label influences its encoded feature. CatBoost uses a random order and computes each row's statistic from earlier rows only.

**Q38. One-hot encoding vs CatBoost's method?** One-hot makes one column per category, which explodes with many categories. CatBoost replaces categories with ordered target statistics.

**Q39. AdaBoost vs XGBoost?** AdaBoost reweights samples and has few settings. XGBoost fits gradients, uses regularization and is usually more accurate on complex data.

## 10. Solved numericals

### N1. K-means

Points 1, 2, 3, 8, 9, 10. K = 2, starting centroids 1 and 2.

| Iteration | Cluster 1 | Cluster 2 | New centroids |
| --- | --- | --- | --- |
| 1 | 1 | 2, 3, 8, 9, 10 | 1 and 6.4 |
| 2 | 1, 2, 3 | 8, 9, 10 | 2 and 9 |
| 3 | 1, 2, 3 | 8, 9, 10 | No change, stop |

Final WCSS = (1 + 0 + 1) + (1 + 0 + 1) = 4.

### N2. Hierarchical clustering

Points 1, 2, 5, 7, 12.

| Merge | Single linkage height | Complete linkage height |
| --- | --- | --- |
| {1} + {2} | 1 | 1 |
| {5} + {7} | 2 | 2 |
| {1,2} + {5,7} | 3 | 6 |
| add {12} | 5 | 11 |

### N3. Fuzzy C-means

Points 1, 3, 9. Memberships in cluster 1: 0.9, 0.6, 0.1 (cluster 2 gets the rest). m = 2.

- Center 1 = (0.81×1 + 0.36×3 + 0.01×9) / (0.81 + 0.36 + 0.01) = 1.68
- Center 2 = (0.01×1 + 0.16×3 + 0.81×9) / (0.01 + 0.16 + 0.81) = 7.94
- New membership of point 3 in cluster 1 = 1 / (1 + (1.32/4.94)²) = 0.93

### N4. DBSCAN

Points 1, 2, 3, 4, 7, 12, 13. eps = 1.5, minPts = 3 (including itself).

| Point type | Points | Reason |
| --- | --- | --- |
| Core | 2, 3 | 3 points within eps |
| Border | 1, 4 | Only 2 points, but near a core point |
| Noise | 7, 12, 13 | Not core and no core point nearby |

Result: one cluster {1, 2, 3, 4}.

### N5. K-fold

5-fold accuracies: 80%, 85%, 90%, 75%, 70%. Mean = 400 / 5 = **80%**.

### N6. AdaBoost

10 samples, weight 0.1 each, 3 misclassified.

- e = 0.3
- α = 0.5 × ln(0.7 / 0.3) = 0.424
- New weight of each wrong sample after normalizing = 0.167
- New weight of each correct sample = 0.071
- Check: 3 × 0.167 + 7 × 0.071 ≈ 1

### N7. Gradient boosting idea

Targets 10, 20, 30. The first prediction is the mean, 20. Residuals are −10, 0, 10. Suppose the next tree predicts them exactly and the learning rate is 0.1. New predictions are 19, 20, 21.

## 11. Quick-fire and scenario questions

### True or false

| Statement | Answer |
| --- | --- |
| K-means can find ring-shaped clusters well | False, it prefers round blobs |
| DBSCAN needs the number of clusters | False, it needs eps and minPts |
| Hierarchical merges can be undone later | False |
| FCM memberships of one point sum to 1 | True |
| Random Forest trains trees one after another | False, they are independent |
| Boosting mainly reduces bias | True |
| LOOCV on 200 samples trains 200 models | True |
| CatBoost always needs one-hot encoding | False |
| HDBSCAN can label points as noise | True |

### Scenario questions

**S1. Your K-means result changes every run. Why, and what do you do?** Random starting centroids. Use K-means++, several starts and a fixed random seed.

**S2. DBSCAN marks almost everything as noise. Fix?** Increase eps or lower minPts, and check feature scaling.

**S3. A model gets 99% accuracy on data with 1% fraud. Good?** Not necessarily. Predicting "no fraud" every time gives 99%. Check recall, precision and F1.

**S4. XGBoost has 99% train and 70% test accuracy. Fix?** Reduce max\_depth, lower the learning rate, add regularization and subsampling, use early stopping.

**S5. Labels contain many mistakes. AdaBoost or Random Forest?** Random Forest, because AdaBoost keeps increasing the weight of wrongly labeled points.

**S6. A dataset has 50 patients with 20 records each. Which CV?** Group K-fold, so one patient never appears in both train and test.

**S7. You do not know the number of clusters and shapes are strange. Choose?** HDBSCAN if densities differ, DBSCAN if density is fairly even.

### Long questions to practice

| Question | Points your answer needs |
| --- | --- |
| Explain K-means with an example | Idea, steps, objective, numerical N1, pros and cons |
| Compare K-means, hierarchical and DBSCAN | K needed, shape, noise, speed, use |
| Explain DBSCAN with point types | eps, minPts, core, border, noise, diagram |
| Compare bagging and boosting | Order, sampling, bias or variance, examples |
| Explain AdaBoost step by step | Weights, error, α, update, final vote |
| Explain K-fold cross-validation | Diagram of folds, steps, average, pros and cons |
| Compare XGBoost and CatBoost | Trees, categories, tuning, speed, use |

## 12. More theory questions (why and difference)

**Q40. Why is K-means unsupervised?** It uses no labels. It groups points only by distance.

**Q41. Why does K-means use the mean as the center?** For a fixed group of points, the mean gives the smallest sum of squared distances.

**Q42. K-means vs K-medoids?** K-means uses the average point and is faster. K-medoids uses a real data point and handles outliers better.

**Q43. What is mini-batch K-means?** It updates centers using small random batches. It is faster on huge data, with slightly lower quality.

**Q44. Hard vs soft clustering?** Hard: one point, one cluster. Soft: one point has a degree of membership in several clusters.

**Q45. Why can DBSCAN find ring shapes but K-means cannot?** DBSCAN follows connected dense points. K-means assigns each point to the nearest center, which gives straight boundaries.

**Q46. Can a border point belong to two clusters in DBSCAN?** It can be near core points of both, but it is assigned to only one, usually the first that reaches it.

**Q47. Internal vs external cluster evaluation?** Internal uses only the data (silhouette, Davies-Bouldin). External compares with true labels (Adjusted Rand Index).

**Q48. What is the curse of dimensionality?** With many features, distances become similar, so distance and density methods weaken. PCA can help.

**Q49. Parameter vs hyperparameter?** A parameter is learned from data, such as a centroid. A hyperparameter is set before training, such as K or eps.

**Q50. Grid search vs random search?** Grid tries every combination. Random tries a sample of them and is often cheaper for many settings.

**Q51. Why does bagging reduce variance but not much bias?** Averaging smooths out random differences between trees. An error shared by all trees stays.

**Q52. Can boosting overfit?** Yes, especially with too many rounds, deep trees or noisy labels.

**Q53. Random Forest vs XGBoost?** Random Forest builds independent deep trees and needs little tuning. XGBoost builds trees that correct errors, and often scores higher after tuning.

**Q54. What is stacking?** Base models make predictions, and a meta-model learns from them. Use out-of-fold predictions to avoid leakage.

## 13. More solved numericals

### N8. K-means in 2D

A(1,1), B(2,1), C(4,3), D(5,4). K = 2, start centers A and B, Euclidean distance.

| Iteration | Cluster 1 | Cluster 2 | New centers |
| --- | --- | --- | --- |
| 1 | A | B, C, D | (1,1), (3.67, 2.67) |
| 2 | A, B | C, D | (1.5, 1), (4.5, 3.5) |
| 3 | A, B | C, D | No change, stop |

### N9. Silhouette score

Clusters {1, 2} and {6, 8}. For point 1: a = 1, b = (5 + 7) / 2 = 6. s = (6 − 1) / 6 = **0.83**.

### N10. Hierarchical from a distance matrix

AB = 2, AC = 6, AD = 10, BC = 5, BD = 9, CD = 4. First merge A, B at 2. Then C, D at 4. The final merge height is:

- Single linkage: smallest of 6, 10, 5, 9 = **5**
- Complete linkage: largest = **10**
- Average linkage: 30 / 4 = **7.5**

### N11. HDBSCAN core distance

Points 1, 2, 4, 8 with k = 2 (not counting the point itself). Core distances are 3, 2, 3, 6. Mutual reachability of 1 and 2 = max(3, 2, 1) = **3**. Of 4 and 8 = max(3, 6, 4) = **6**.

### N12. XGBoost split gain

Squared error loss, residuals −10, 7, 8, −7, lambda = 1. Similarity = (sum of residuals)² / (count + lambda).

- Root: 4 / 5 = 0.8
- Split into {−10} and {7, 8, −7}: 100 / 2 = 50 and 64 / 4 = 16
- Gain = 50 + 16 − 0.8 = **65.2**
- Leaf outputs = sum / (count + lambda): −5 and 2
- If gamma = 70, gain − gamma is negative, so prune the split

### N13. CatBoost ordered target statistic

Value = (earlier target sum + a × prior) / (earlier count + a), with a = 1 and prior = 0.5. Four rows of city "Dhaka" in random order, with targets 1, 0, 1, 0.

| Row | Earlier targets | Encoded value |
| --- | --- | --- |
| 1 | none | 0.5 |
| 2 | 1 | 0.75 |
| 3 | 1, 0 | 0.5 |
| 4 | 1, 0, 1 | 0.625 |

### N14. Quick calculations

- Grid of 3 depths and 4 learning rates with 5-fold CV = 3 × 4 × 5 = **60 fits**, plus 1 final refit.
- Chance a row is out-of-bag when n = 10: 0.9¹⁰ = **0.35**.
- Three independent classifiers, each 70% accurate, majority vote: 0.7³ + 3 × 0.7² × 0.3 = **0.784**.
- TP = 8, FP = 2, FN = 12: precision 0.8, recall 0.4, F1 = **0.53**.

## 14. MCQ practice

Cover the answer column while you practice.

| Question | Options | Answer |
| --- | --- | --- |
| 1. Which needs K in advance? | a) DBSCAN b) K-means c) HDBSCAN | b |
| 2. A dendrogram belongs to | a) Hierarchical b) FCM c) AdaBoost | a |
| 3. Usual value of fuzzifier m | a) 0 b) 1 c) 2 | c |
| 4. A non-core point near a core point is | a) Noise b) Border c) Centroid | b |
| 5. Best for mixed densities | a) K-means b) DBSCAN c) HDBSCAN | c |
| 6. Linkage with chaining effect | a) Single b) Complete c) Ward | a |
| 7. LOOCV with 50 samples trains | a) 5 b) 49 c) 50 models | c |
| 8. Bagging mainly reduces | a) Bias b) Variance c) Features | b |
| 9. AdaBoost commonly uses | a) Stumps b) Deep forests c) K-means | a |
| 10. Ordered boosting belongs to | a) XGBoost b) CatBoost c) Random Forest | b |
| 11. Gamma in XGBoost controls | a) Minimum gain to split b) Number of folds c) Radius | a |
| 12. OOB score comes with | a) AdaBoost b) Random Forest c) FCM | b |

## 15. Model long answers

### Explain DBSCAN

DBSCAN is a density-based unsupervised clustering algorithm. It uses eps and minPts to mark points as core, border or noise. It starts a cluster from a core point and expands it through all density-reachable points. It needs no cluster count, finds any shape and detects noise. It struggles with varying density and high dimensions. Example use: finding accident hotspots from GPS data.

### Compare bagging and boosting

Both combine many models. Bagging trains them independently on bootstrap samples and votes, mainly reducing variance, as in Random Forest. Boosting trains them in sequence, each correcting earlier errors, mainly reducing bias, as in AdaBoost and XGBoost. Bagging is more robust to noise. Boosting is often more accurate but needs more care.

### Explain K-fold cross-validation

The data is split into K equal folds. In each of K rounds, one fold is for testing and the rest for training. The final score is the average. It gives a more reliable estimate than one split, but costs about K times more computation.

## 16. Self-test round 2

**1. Which clustering method would you use for overlapping customer groups?** Fuzzy C-means, because it gives partial memberships.

**2. Your K is 1 and your data has n points. What is the cluster center?** The mean of all points.

**3. What is WCSS when K = n?** Zero, if each point is its own center. This is why the lowest WCSS is not a good rule.

**4. Why is scaling less important for Random Forest?** Tree splits compare one feature with a threshold, so the feature's scale does not change the order.

**5. Why should oversampling happen inside each training fold?** Otherwise copies of a row can appear in both train and test, giving a falsely high score.
