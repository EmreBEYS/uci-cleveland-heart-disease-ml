# UCI Cleveland Heart Disease Classification

### Interpretable and Calibrated Machine Learning

A machine learning research project focused on heart disease classification using the **UCI Cleveland Heart Disease Dataset**, with an emphasis on explainable artificial intelligence, probability calibration, model reliability, and reproducible experimentation.

> **Project Status:** Planned — Development will begin after the completion of the Earthquake Damage Analysis project.

## Project Objectives

- Develop and evaluate machine learning models for heart disease classification.
- Compare traditional and ensemble classification algorithms.
- Interpret model predictions using explainable AI techniques.
- Evaluate and improve predicted probability calibration.
- Build a reproducible machine learning experimentation pipeline.
- Investigate model limitations and potential sources of bias.

## Dataset

**Source:** UCI Machine Learning Repository

**Dataset:** Heart Disease — Cleveland subset

**Dataset Link:** https://archive.ics.uci.edu/dataset/45/heart+disease

The Cleveland dataset contains 303 records and 13 commonly used predictive attributes, along with a target variable describing heart disease status.

The initial experiments will focus on binary classification, while the original target labels will be preserved for possible additional analysis.

## Planned Machine Learning Models

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Interpretable baseline |
| Random Forest | Ensemble classification |
| XGBoost | Gradient boosting |
| Support Vector Machine | Margin-based classification |

Additional algorithms may be evaluated depending on experimental results.

## Proposed Methodology

### 1. Exploratory Data Analysis

- Data quality and missing-value analysis
- Class distribution analysis
- Feature distributions and correlations
- Outlier investigation

### 2. Data Preprocessing

- Missing-value handling
- Categorical feature encoding
- Numerical feature scaling
- Stratified data splitting
- Data leakage prevention using preprocessing pipelines

### 3. Model Training and Evaluation

Models will be evaluated using appropriate validation strategies, including stratified cross-validation.

Planned evaluation metrics:

- Accuracy, Precision, Recall and F1-score
- ROC-AUC
- Confusion Matrix
- Brier Score
- Log Loss

### 4. Explainable Artificial Intelligence

SHAP will be used to investigate feature contributions and model predictions.

The analysis will focus on global feature importance and local prediction explanations.

### 5. Probability Calibration

Planned calibration techniques include:

- Sigmoid Calibration (Platt Scaling)
- Isotonic Regression
- Reliability Diagrams

Calibration will be evaluated on data not used to fit the calibration model.

### 6. Reproducibility

Experiments will include fixed random seeds, documented dependencies, version-controlled configurations, and clearly separated training and evaluation data.

## Proposed Repository Structure

```text
uci-cleveland-heart-disease-ml/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── preprocessing/
│   ├── models/
│   ├── evaluation/
│   ├── explainability/
│   └── calibration/
├── tests/
├── results/
└── docs/
```

This structure represents the planned organization and may change during development.

## Development Roadmap

- [ ] Project environment and dataset setup
- [ ] Exploratory data analysis
- [ ] Preprocessing and validation pipelines
- [ ] Baseline model implementation
- [ ] Model comparison and hyperparameter tuning
- [ ] SHAP explainability analysis
- [ ] Probability calibration
- [ ] Final evaluation and visualizations
- [ ] Documentation and reproducibility review

## Technology Stack

**Language:** Python

**Planned libraries:** pandas, NumPy, scikit-learn, XGBoost, SHAP, Matplotlib and Seaborn.

## Research Limitations

The Cleveland dataset is relatively small and may not represent contemporary or diverse clinical populations. Experimental performance should not be interpreted as evidence of clinical effectiveness.

## Medical Disclaimer

This project is intended strictly for educational and research purposes. It is not a medical diagnostic tool and must not be used to make clinical decisions.

## License

MIT License — see the LICENSE file for details.
