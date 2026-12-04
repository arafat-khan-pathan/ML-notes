# K-Means Clustering

## Advantages

* Simple, fast, and easy to implement.

* Scales well to large datasets.

* Guarantees convergence.

* Easily adapts to new examples.

## Disadvantages

* Requires specifying the number of clusters ($K$) in advance.

* Sensitive to initial centroid placement and outliers.

* Assumes clusters are spherical and of similar size.

* Struggles with complex or non-convex cluster shapes.

## Applications

* Customer segmentation

* Image compression

* Document clustering

* Anomaly detection

* Market basket analysis

## When should you use K-Means Clustering?

* You have a general idea of how many clusters exist in the data.

* The dataset is large and computational speed is a priority.

* Clusters are expected to be roughly spherical and evenly sized.

---

# Hierarchical Clustering

## Advantages

* Does not require specifying the number of clusters beforehand.

* Produces a dendrogram, providing a clear visual hierarchy of clusters.

* Easy to understand and implement.

* Works with any distance metric.

## Disadvantages

* Computationally expensive ($O(n^3)$ time and $O(n^2)$ memory), making it slow for large datasets.

* Sensitive to noise and outliers.

* Once a merge or split is done, it cannot be undone.

* Difficult to identify the exact number of clusters purely from the dendrogram without domain knowledge.

## Applications

* Phylogenetic tree construction in biology

* Social network analysis

* Document and news categorization

* Gene expression data analysis

## When should you use Hierarchical Clustering?

* Your dataset is small to medium-sized.

* You want to visualize the nested structure and relationships between clusters.

* The optimal number of clusters is unknown.

---

# Fuzzy C-Means Clustering

## Advantages

* Allows data points to belong to multiple clusters with varying degrees of membership.

* Gives better results for overlapped datasets compared to K-Means.

* More flexible and informative than hard clustering methods.

## Disadvantages

* Requires specifying the number of clusters ($C$) in advance.

* Computationally more expensive than K-Means.

* Sensitive to initial cluster centers, noise, and outliers.

* Requires choosing an appropriate fuzziness parameter ($m$).

## Applications

* Medical image segmentation (e.g., MRI brain scans)

* Pattern recognition

* Customer profiling with overlapping preferences

* Bioinformatics and gene clustering

## When should you use Fuzzy C-Means Clustering?

* Boundaries between clusters are ambiguous or overlapping.

* You need probability or membership scores rather than strict cluster assignments.

---

# DBSCAN

## Advantages

* Does not require specifying the number of clusters beforehand.

* Can find arbitrarily shaped clusters.

* Robust to outliers and noise (explicitly labels noise points).

* Requires only two parameters ($\epsilon$ and `minPts`).

## Disadvantages

* Struggles with clusters of varying densities.

* Sensitive to the choice of $\epsilon$ and `minPts`.

* Performance degrades in high-dimensional spaces (curse of dimensionality).

* Not entirely deterministic for border points depending on data ordering.

## Applications

* Spatial and geographical data analysis

* Anomaly and outlier detection

* Image segmentation

* Fraud detection

## When should you use DBSCAN?

* Clusters have irregular, non-spherical shapes.

* The dataset contains significant noise or outliers.

* Clusters have roughly uniform density.

---

# HDBSCAN

## Advantages

* Handles clusters of varying densities effectively.

* Does not require specifying the number of clusters or a distance threshold ($\epsilon$).

* More robust to parameter selection than standard DBSCAN.

* Identifies noise and outliers automatically.

## Disadvantages

* Computationally more expensive and slower than DBSCAN and K-Means.

* Can be harder to interpret due to hierarchical condensation steps.

* May still struggle with extremely high-dimensional data without dimensionality reduction.

## Applications

* Topic modeling (e.g., BERTopic)

* Geospatial clustering with varying population densities

* Single-cell RNA sequencing analysis

* Complex anomaly detection

## When should you use HDBSCAN?

* Your dataset contains clusters with widely varying densities.

* Tuning $\epsilon$ in DBSCAN proves too difficult or unstable.

* You want a robust, hands-off density-based clustering algorithm.

---

# Random Forest

## Advantages

* High accuracy and strong performance out-of-the-box.

* Reduces overfitting compared to single decision trees.

* Handles both numerical and categorical data well.

* Provides feature importance rankings.

* Robust to outliers and missing values.

## Disadvantages

* Less interpretable than a single decision tree (black-box nature).

* Slower prediction time and higher memory usage when using many trees.

* Can struggle to extrapolate beyond the range of training data in regression tasks.

## Applications

* Credit scoring and loan default prediction

* Medical diagnosis and disease prediction

* Stock market and financial forecasting

* Fraud detection

* E-commerce recommendation systems

## When should you use Random Forest?

* You need a reliable, high-performing baseline for tabular classification or regression.

* The dataset has complex non-linear relationships and many features.

* You want to avoid heavy hyperparameter tuning while minimizing overfitting.