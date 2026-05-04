# Credit Card Fraud Detection

This project explores fraud detection on the Kaggle credit card transactions dataset using both supervised and unsupervised machine learning workflows.

## Overview

The repository contains two notebooks:

- [credit_card_fraud_detection_supervised.ipynb](credit_card_fraud_detection_supervised.ipynb) for labeled classification experiments.
- [credit_card_fraud_detection_unsupervised.ipynb](credit_card_fraud_detection_unsupervised.ipynb) for anomaly-detection approaches.

Saved model artifacts are included for quick reuse:

- [random_forest_model.joblib](random_forest_model.joblib)
- [isolation_forest_model.pkl](isolation_forest_model.pkl)
- [one_class_svm.pkl](one_class_svm.pkl)
- [local_outlier_factor.pkl](local_outlier_factor.pkl)

## Dataset

Source: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- 284,807 transactions
- 492 fraud cases, or 0.172%
- 30 anonymized PCA features plus `Time` and `Amount`
- Target column: `Class` where `1` means fraud and `0` means legitimate

## Methods

Supervised learning techniques used in the notebook:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Unsupervised learning techniques used in the notebook:

- Isolation Forest
- One-Class SVM
- Local Outlier Factor

## Requirements

- Python 3
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- imbalanced-learn
- Joblib

## How to Run

1. Open the notebook you want to explore in VS Code or Jupyter.
2. Make sure `creditcard.csv` is in the project folder.
3. Run the cells in order to reproduce the preprocessing, training, and evaluation steps.

## Notes

- The dataset is highly imbalanced, so accuracy alone is not a useful metric.
- Precision, recall, F1-score, and confusion matrix results are more informative for fraud detection.
