# AdaBoost

## Advantages

* Simple and easy to implement.

* Less prone to overfitting on low-noise datasets.

* Can be combined with any base classifier (commonly decision stumps).

* Automatically adjusts weights to focus on hard-to-classify instances.

* No need for extensive hyperparameter tuning.

## Disadvantages

* Sensitive to noisy data and outliers.

* Slower to train compared to some modern boosting algorithms (sequential nature).

* Performance depends heavily on the quality of the base learner.

* Less effective on very complex datasets without deeper base estimators.

## Applications

* Face detection (Viola-Jones framework)

* Binary classification tasks

* Customer churn prediction

* Fraud detection

* Medical diagnosis and disease prediction

* Text and image classification

## When should you use AdaBoost?

* Dataset is relatively clean with low noise and few outliers.

* You are solving a binary classification problem.

* You want a simple, interpretable boosting baseline.

* Weak learners (like shallow decision trees) are sufficient for the task.