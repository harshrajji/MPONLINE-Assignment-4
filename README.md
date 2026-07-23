# Breast Cancer Classification using K-Nearest Neighbors (KNN)

**Author:** Harsh Raj
**Registration Number:** 23MIM10089
**Application Number:** IN26011390
**Batch:** 1A
**Email:** harsh.23mim10089@vitbhopal.ac.in

## Overview

This project implements a K-Nearest Neighbors (KNN) classifier to predict whether a breast
tumor is **malignant** or **benign**, based on diagnostic measurements taken from digitized
images of breast mass cell nuclei (the Wisconsin Breast Cancer Diagnostic dataset).

## Dataset

- **Source:** Wisconsin Breast Cancer Diagnostic dataset (loaded via `sklearn.datasets.load_breast_cancer`, the same data as the [Kaggle version](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data))
- **Samples:** 569
- **Features:** 30 numerical features (radius, texture, perimeter, area, smoothness, etc., each with mean, standard error, and "worst" values)
- **Target:** `diagnosis` — Malignant (`M` / `1`) or Benign (`B` / `0`)

## Pipeline

1. Load the dataset and inspect its structure
2. Check for missing values
3. Encode the target variable and split into train/test sets (80/20, stratified)
4. Standardize features with `StandardScaler` (required for distance-based models like KNN)
5. Train a `KNeighborsClassifier` with `k = 5`
6. Evaluate using accuracy, precision, recall, F1-score, and a confusion matrix

## Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.9561 |
| Precision | 0.9744 |
| Recall    | 0.9048 |
| F1-Score  | 0.9383 |

## Requirements

- Python 3.9+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

Install with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Running the Notebook

```bash
jupyter notebook breast_cancer_knn.ipynb
```

Run all cells top to bottom — no external API keys or credentials are required, since the
dataset is loaded directly through scikit-learn.

## Key Takeaways

- Feature scaling is critical for KNN because it relies on distance calculations; unscaled
  features with larger numeric ranges would dominate the distance metric.
- KNN is a non-parametric, lazy learner: it defers computation to prediction time, which
  makes inference slower and more memory-intensive as the dataset grows.
