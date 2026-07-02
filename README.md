# Wine Quality Prediction (R)

Predicting red wine quality from physicochemical properties using regression trees and Generalized Additive Models (GAMs) in R.

## Overview

This project explores which physicochemical properties of red wine (acidity, sugar, alcohol content, etc.) best predict its quality rating. Two modeling approaches are compared: a pruned regression tree and a GAM built through forward selection, evaluated on test data held out from training using RMSE, MAE, and correlation.

## Dataset

[UCI Machine Learning Repository: Wine Quality Dataset (Red Wine)](https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv)

The dataset contains 1,599 observations of red wine samples, each with 11 physicochemical input variables (fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free/total sulfur dioxide, density, pH, sulphates, alcohol) and a quality score (0 to 10) rated by wine tasters.

## Methods

1. **Exploratory Data Analysis**: distribution plots, histograms, and correlation matrix across all variables
2. **Regression Tree**: built using `rpart`, with complexity parameter (`cp`) tuned via cross validated error, comparing a fully grown pruned tree, a default pruned tree, and a tree tuned with `caret`
3. **Generalized Additive Model (GAM)**: built incrementally via forward selection using `mgcv`, adding smooth terms one at a time and testing significance with ANOVA, then validated with 10 fold cross validation
4. **Model Comparison**: both models evaluated on a test set (20% of data, held out from training) using RMSE, MAE, and correlation with true quality scores

## Results

### Exploratory plots

**Quality distribution across the dataset**

![Quality Distribution](plots/quality_distribution.png)

### Regression Tree

**Predicted vs. true values**

![Regression Tree Predicted vs True](plots/regression_tree_predicted_vs_true.png)

**Residuals**

![Regression Tree Residuals](plots/regression_tree_residuals.png)

### GAM

**Predicted vs. true values**

![GAM Predicted vs True](plots/gam_predicted_vs_true.png)

**Residuals**

![GAM Residuals](plots/gam_residuals.png)

### Model comparison

| Model | RMSE | MAE | Correlation |
|---|---|---|---|
| **GAM** | **0.634** | **0.482** | **0.646** |
| Regression Tree | 0.685 | 0.536 | 0.569 |

The GAM outperformed the regression tree on every metric: lower RMSE, lower MAE, and stronger correlation with true wine quality scores.

## Conclusion

The GAM outperformed the regression tree across all evaluation metrics (RMSE: 0.634 vs. 0.685, MAE: 0.482 vs. 0.536, correlation: 0.646 vs. 0.569). This suggests that the relationships between wine chemistry and quality are smoother and more continuous than the regression tree's step based splits can capture. The GAM's smooth terms (particularly for alcohol, volatile acidity, and sulphates) model these non linear effects more effectively. Alcohol content was consistently the strongest predictor identified across both approaches.

## Tech Stack

- **R**
- `rpart`, `rpart.plot`: regression tree modeling and visualization
- `mgcv`: Generalized Additive Models
- `caret`: cross validation and model tuning
- `ggplot2`, `GGally`, `gridExtra`: visualization
- `Metrics`: RMSE/MAE evaluation

## Getting Started

1. Clone this repository
2. Open `WineQualityPredictionR.r` in RStudio or VS Code
3. Install required packages if not already installed:
   ```r
   install.packages(c("rpart", "rpart.plot", "ggplot2", "gridExtra", "GGally", "caret", "mgcv", "Metrics", "rsq"))
   ```
4. Run the script. It downloads the dataset automatically and saves all plots to a `plots` folder

## Author

Built by [Nilofar Siddiqui](https://github.com/NilofarSiddiqui)