# Online-Shoppers-Purchase-Intention-
Predicting whether an online shopping session ends in a purchase, using binary classification in Python (scikit-learn). Course project for CS345 Practical Machine Learning, Thammasat University.
## Problem
E-commerce sites want to identify visitors who are likely to buy. This project predicts the `Revenue` label (purchase / no purchase) for each browsing session from behavioral and session-level features, and studies the precision/recall trade-off for a business use case.
## Data
Dataset: Online Shoppers Purchasing Intention Dataset (UCI Machine Learning Repository)
12,330 sessions, 17 features (10 numeric, 6 categorical, 1 binary), no missing values
Target: `Revenue`, imbalanced: 15.5% purchase / 84.5% no purchase
125 duplicate rows were found and kept (they are low-activity sessions with no purchase signal)
The data file is not included in this repo. Download it from the source above.
## Approach
Split: stratified 60/20/20 train/validation/test (seed 42)
EDA on the training set: class balance, distributions, correlation, purchase rate by category
Preprocessing pipeline: log1p + standardization for numeric features, one-hot encoding for categorical features; every step is fit on the training set only
Baselines: Dummy classifiers and Logistic Regression
Models: Logistic Regression and Random Forest, 5-fold stratified CV, PR-AUC as the main metric
Experiment 1: imbalance handling (`class_weight='balanced'` vs none)
Experiment 2: feature selection (all features vs dropping `PageValues`, with and without L1)
Hyperparameter tuning: GridSearchCV for both models
Threshold selection on the validation set, then a single final evaluation on the test set
Error analysis, permutation importance, and a lift analysis** for targeting
