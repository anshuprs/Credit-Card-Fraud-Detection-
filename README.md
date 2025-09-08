# Credit-Card-Fraud-Detection-
This project applies data mining and machine learning techniques to detect fraudulent credit card transactions. With the extreme class imbalance in fraud detection datasets, we implemented preprocessing, feature selection, outlier handling, and model building using multiple algorithms. Our focus was on maximizing recall and AUC-ROC while minimizing false positives to ensure secure and reliable fraud detection.

## Dataset

The data was taken from [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Size: 284,807 transactions

Features: 30 total


28 anonymized PCA-transformed features (V1–V28)

Time (seconds elapsed between transactions)

Amount (transaction value)

## Target variable:

0 → Legitimate (99.83%)

1 → Fraudulent (0.17%)

Challenge: Extreme class imbalance makes fraud detection difficult — most transactions are legitimate.

## Data Preprocessing

Imbalanced Data Handling: SMOTE (Synthetic Minority Oversampling) was applied to balance fraud and non-fraud classes.

Normalization: Feature scaling improved learning and convergence.

Outlier Detection: Noise reduction improved model robustness.

Data Splitting: 80/20 train-test split for model evaluation.

## Exploratory Data Analysis (EDA)

Transaction Amounts: Log transformation normalized skewed distribution.

Transaction Time: Converted to hours → revealed day-night cycles.

Fraud Percentage by Amount: Fraud probability increased for transactions in the $500–$1000 range (~42%).

Feature Clusters: Fraudulent points clustered distinctly in PCA space.

## Models Used
Naive Bayes

Baseline: Accuracy ~97%, AUC-ROC ~0.97, but poor recall (missed frauds).

With SMOTE: Recall ↑ to 74.6%, Precision 88.4%, F1-score 0.80, AUC ~0.98.

Decision Tree

Strong performer with recall ~97.9%, precision ~89%, F1-score 93.7%, and AUC ~0.994.

Hyperparameter tuning (depth ~9–10) gave best generalization.

With SMOTE → stable AUC ~0.99, improved minority detection.

## Clustering Approaches
K-Means

Optimal clusters: k=3 (Silhouette ~0.48).

Recall improved slightly, but high false positives → not reliable for fraud detection.

Gaussian Mixture Model (GMM)

Best clustering performance.

Recall ~80% on fraud cases.

Better separation of fraud vs. non-fraud clusters compared to K-Means.

## Evaluation Metrics

Accuracy – overall performance (misleading with imbalance).

Precision – proportion of predicted frauds that were truly fraud.

Recall – ability to catch actual frauds (critical in fraud detection).

F1-score – harmonic balance between precision & recall.

AUC-ROC – robust measure of separation across thresholds.

## Results Summary

Decision Tree (with SMOTE): Best performing classifier, balanced precision and recall, near-perfect AUC.

Naive Bayes (with SMOTE): Improved recall and F1, but not as strong as Decision Tree.

Clustering: GMM showed promise but not as reliable as supervised methods.
