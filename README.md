# Predicting Credit Default Risk Using Machine Learning

## Project Overview

This project develops and validates a machine learning pipeline for predicting whether a credit card customer will default on their payment in the following month.

The project began as a baseline comparison between Logistic Regression and Random Forest and was later upgraded into a more rigorous V2 modeling workflow focused on:

- Proper train/development/test separation
- Cross-validation
- Hyperparameter tuning
- Classification threshold optimization
- Probability calibration
- Business-cost sensitivity analysis
- Challenger model comparison
- Subgroup performance diagnostics
- Global and local SHAP explainability
- Final evaluation on a previously untouched holdout set

The final model is a tuned Random Forest using a locked probability threshold of **0.26**.

On the untouched 6,000-record final holdout set, the model achieved:

- **55.54% recall**
- **52.76% precision**
- **54.11% F1-score**
- **70.71% balanced accuracy**
- **0.7746 ROC-AUC**
- **0.5542 Average Precision**
- **0.1357 Brier Score**

---

## Business Problem

Credit default prediction is an imbalanced classification problem because most customers do not default.

As a result, raw accuracy can make a model appear strong even if it misses many of the customers who eventually default.

This project therefore evaluates models using:

- Recall
- Precision
- F1-score
- Balanced accuracy
- ROC-AUC
- Average Precision
- Brier Score
- Confusion matrices
- Classification threshold tradeoffs
- Probability calibration

For a credit-risk screening use case, false negatives can be particularly important because they represent actual defaulters that the model failed to identify.

The final operating threshold was therefore selected using development-set cross-validation rather than relying automatically on the standard 0.50 classification cutoff.

---

## Dataset

The project uses the **Default of Credit Card Clients** dataset from the UCI Machine Learning Repository.

The dataset contains **30,000 customer records** with financial and demographic variables including:

- Credit limit
- Sex
- Education
- Marriage status
- Age
- Repayment status
- Bill statement amounts
- Previous payment amounts
- Next-month default status

The target variable is:

```text
default_next_month
```

Where:

```text
0 = No default
1 = Default
```

Default (`1`) is the positive class.

---

## Development and Final Holdout Strategy

A permanent stratified 80/20 split was created before V2 model development:

```text
Development set: 24,000 records
Final holdout set: 6,000 records
```

The 24,000-record development set was used for:

- Cross-validation
- Hyperparameter tuning
- Threshold selection
- Calibration analysis
- Business-cost sensitivity
- Challenger-model comparison
- Subgroup diagnostics
- SHAP analysis

The final 6,000-record test set remained untouched until all model and threshold decisions were finalized.

The holdout set was then evaluated exactly once and was not used to retune the model afterward.

---

## Data Preprocessing

The initial preprocessing workflow included:

- Cleaning column names
- Removing the identifier column
- Renaming the target variable
- Checking for missing values
- Reviewing duplicate feature rows
- Saving a cleaned modeling dataset

V2 added explicit treatment of categorical variables.

### Categorical Cleanup

Education codes:

```text
0, 5, 6 -> 4
```

were consolidated into the dataset's "other/unknown" category.

Marriage code:

```text
0 -> 3
```

was consolidated into the "other" category.

The following nominal features were one-hot encoded:

- `sex`
- `education`
- `marriage`

Repayment-status variables such as:

- `pay_0`
- `pay_2`
- `pay_3`
- `pay_4`
- `pay_5`
- `pay_6`

were retained as numeric repayment-severity indicators.

---

## Modeling Workflow

### 1. Baseline Models

Two baseline models were evaluated with 5-fold stratified cross-validation on the 24,000-record development set.

#### Logistic Regression

Logistic Regression provided an interpretable baseline but had relatively low recall for customers who defaulted.

Development CV results:

| Metric | Logistic Regression |
|---|---:|
| Accuracy | 81.10% |
| Balanced Accuracy | 60.88% |
| Precision | 71.06% |
| Recall | 24.60% |
| F1 | 36.53% |
| ROC-AUC | 0.7272 |
| Average Precision | 0.5068 |

#### Random Forest

The baseline Random Forest improved minority-class detection and ranking performance.

Development CV results:

| Metric | Random Forest |
|---|---:|
| Accuracy | 81.70% |
| Balanced Accuracy | 65.73% |
| Precision | 65.20% |
| Recall | 37.09% |
| F1 | 47.28% |
| ROC-AUC | 0.7658 |
| Average Precision | 0.5352 |

---

### 2. Random Forest Hyperparameter Tuning

RandomizedSearchCV was performed using 5-fold stratified cross-validation.

The search optimized **Average Precision**, which is particularly useful for evaluating ranking performance on an imbalanced dataset.

The selected Random Forest configuration was:

```text
n_estimators      = 500
max_depth         = 8
min_samples_split = 10
min_samples_leaf  = 1
max_features      = 0.5
class_weight      = None
```

Development cross-validation performance at the default 0.50 threshold:

| Metric | Tuned Random Forest |
|---|---:|
| Accuracy | 82.19% |
| Balanced Accuracy | 65.61% |
| Precision | 68.70% |
| Recall | 35.86% |
| F1 | 47.12% |
| ROC-AUC | 0.7808 |
| Average Precision | 0.5637 |

Although ranking performance improved, the default 0.50 cutoff still missed many actual defaulters.

---

### 3. Out-of-Fold Threshold Optimization

Instead of selecting a threshold using the final test set, V2 generated out-of-fold probabilities across the 24,000-record development set.

Each probability therefore came from a model that had not trained on that observation.

Thresholds from 0.05 through 0.60 were evaluated.

The F1-maximizing threshold was:

```text
Threshold = 0.26
```

Development performance at the selected threshold:

| Metric | Threshold 0.26 |
|---|---:|
| Precision | 52.34% |
| Recall | 57.00% |
| F1 | 54.57% |
| Balanced Accuracy | 71.13% |
| False Positives | 2,755 |
| False Negatives | 2,283 |

Compared with the standard 0.50 threshold:

```text
Recall: 35.86% -> 57.00%
F1:     47.12% -> 54.57%
```

This threshold was locked before the final holdout set was evaluated.

---

### 4. Business-Cost Sensitivity Analysis

Because the appropriate decision threshold depends on the consequences of different errors, the project evaluated hypothetical relative false-negative costs.

False-positive cost was fixed at 1.

| Scenario | Optimal Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| FP = FN | 0.49 | 68.39% | 36.47% | 47.57% |
| FN = 2x FP | 0.31 | 57.02% | 51.27% | 53.99% |
| FN = 5x FP | 0.18 | 42.18% | 68.81% | 52.30% |
| FN = 10x FP | 0.10 | 28.29% | 91.18% | 43.18% |

These values represent sensitivity scenarios rather than real financial dollar costs.

The primary project threshold remains **0.26**, which was selected objectively by development-set F1.

---

### 5. Probability Calibration

Because predicted probabilities may be used as risk estimates rather than only classification labels, probability calibration was evaluated using out-of-fold predictions.

Random Forest development calibration:

```text
Observed default rate:      0.2212
Brier Score:                0.1336
Naive prevalence baseline:  0.1723
Brier Skill Score:          0.2243
```

Predicted and observed default rates were generally close across probability deciles.

For example, the highest-risk development decile had:

```text
Mean predicted probability: 71.56%
Observed default rate:      71.21%
```

Because calibration was already reasonably strong, no additional probability-calibration layer was added.

---

### 6. XGBoost Challenger Model

A tuned XGBoost classifier was developed as a challenger model.

Selected XGBoost parameters included:

```text
n_estimators      = 200
max_depth         = 5
learning_rate     = 0.02
subsample         = 0.9
colsample_bytree  = 0.8
min_child_weight  = 3
gamma             = 0
reg_lambda        = 5
scale_pos_weight  = 2.0
```

Development CV comparison:

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| ROC-AUC | 0.7808 | 0.7841 |
| Average Precision | **0.5637** | 0.5631 |
| Default-threshold F1 | 0.4712 | **0.5323** |

After optimizing each model's threshold:

| Model | Threshold | Precision | Recall | F1 | Balanced Accuracy |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.26 | **52.34%** | 57.00% | **54.57%** | 71.13% |
| XGBoost | 0.39 | 50.31% | **59.52%** | 54.53% | **71.41%** |

Classification performance was effectively tied.

However, probability calibration favored Random Forest:

| Calibration Metric | Random Forest | XGBoost |
|---|---:|---:|
| Brier Score ↓ | **0.1336** | 0.1448 |
| Brier Skill Score ↑ | **0.2243** | 0.1597 |

XGBoost tended to overestimate absolute default probability, while the Random Forest produced more reliable risk probabilities.

For this reason, Random Forest remained the final selected model.

---

### 7. Subgroup Performance Diagnostics

Model behavior was evaluated by sex and age group using development-set out-of-fold predictions at the locked 0.26 threshold.

These diagnostics are descriptive and are **not a formal determination that the model is fair or suitable for real-world lending decisions**.

#### Sex

Performance was relatively similar across the two sex-coded groups.

| Group | Recall | F1 | False Positive Rate |
|---|---:|---:|---:|
| Sex = 1 | 58.82% | 56.16% | 16.32% |
| Sex = 2 | 55.59% | 53.34% | 13.75% |

The recall difference was approximately 3.2 percentage points.

#### Age

| Age Group | Observations | Recall | F1 | False Positive Rate |
|---|---:|---:|---:|---:|
| Under 30 | 7,706 | 60.11% | 56.15% | 16.11% |
| 30–39 | 9,040 | 53.10% | 51.64% | 13.27% |
| 40–49 | 5,123 | 56.78% | 56.13% | 13.52% |
| 50–59 | 1,868 | 58.51% | 54.78% | 18.53% |
| 60+ | 263 | 72.60% | 60.92% | 25.26% |

The 60+ subgroup showed the largest differences but contained only 263 development observations, so those estimates should be interpreted cautiously.

A real financial implementation would require substantially broader fairness, legal, compliance, and population-level validation.

---

### 8. Model Interpretability with SHAP

SHAP was used for both global and local model explanations.

#### Global Feature Importance

The top V2 SHAP features were:

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | `pay_0` | 0.0719 |
| 2 | `pay_2` | 0.0324 |
| 3 | `limit_bal` | 0.0181 |
| 4 | `pay_3` | 0.0176 |
| 5 | `pay_amt3` | 0.0114 |
| 6 | `pay_amt2` | 0.0110 |
| 7 | `pay_4` | 0.0100 |
| 8 | `pay_amt1` | 0.0091 |
| 9 | `bill_amt1` | 0.0076 |
| 10 | `pay_5` | 0.0076 |

Recent repayment status was the strongest overall driver of model predictions.

`pay_0` had more than twice the mean absolute SHAP impact of the next-ranked feature.

#### Local SHAP Explanations

Three representative development cases were selected using out-of-fold predictions:

| Case | Probability | Actual | Prediction |
|---|---:|---:|---:|
| High-risk True Positive | 0.9155 | Default | Default |
| False Positive | 0.3877 | No Default | Default |
| False Negative | 0.1463 | Default | No Default |

Each local case was explained with a fold-specific model that had **not trained on that observation**.

Waterfall plots show which individual features pushed each customer's predicted default risk upward or downward.

---

# Final Holdout Evaluation

After all preprocessing, model selection, threshold selection, calibration, challenger comparison, subgroup diagnostics, and explainability analysis were complete, the final model was evaluated on the untouched 6,000-record holdout set.

The model and threshold were not changed after viewing these results.

## Final Random Forest V2 Results

```text
Final threshold: 0.26
Test records:    6,000
```

| Metric | Final Holdout |
|---|---:|
| Accuracy | 79.17% |
| Balanced Accuracy | 70.71% |
| Precision | 52.76% |
| Recall | **55.54%** |
| F1 | **54.11%** |
| ROC-AUC | **0.7746** |
| Average Precision | **0.5542** |
| Brier Score | **0.1357** |

### Final Confusion Matrix

| | Predicted No Default | Predicted Default |
|---|---:|---:|
| Actual No Default | 4,013 | 660 |
| Actual Default | 590 | 737 |

The model correctly identified:

```text
737 of 1,327 actual defaults
```

while incorrectly flagging:

```text
660 of 4,673 non-default customers
```

---

## Development vs Final Holdout

Final performance remained close to development cross-validation estimates.

| Metric | Development | Final Holdout |
|---|---:|---:|
| Precision | 52.34% | 52.76% |
| Recall | 57.00% | 55.54% |
| F1 | 54.57% | 54.11% |
| Balanced Accuracy | 71.13% | 70.71% |
| ROC-AUC | 0.7808 | 0.7746 |
| Average Precision | 0.5637 | 0.5542 |
| Brier Score | 0.1336 | 0.1357 |

The relatively small difference between development and final-holdout performance provides evidence that the cross-validation estimates generalized reasonably well to unseen records.

---

## Key Findings

- Logistic Regression provided a useful baseline but had limited recall for defaults.
- Random Forest substantially improved default detection and ranking performance.
- RandomizedSearchCV improved Random Forest Average Precision and ROC-AUC.
- Out-of-fold threshold optimization selected a **0.26 operating threshold**.
- Lowering the threshold from 0.50 to 0.26 increased development recall from **35.86% to 57.00%**.
- XGBoost did not meaningfully outperform Random Forest and produced less well-calibrated probabilities.
- Random Forest probabilities showed relatively strong calibration.
- Subgroup diagnostics showed modest differences by sex and somewhat greater variation across age groups.
- SHAP showed that recent repayment behavior was the dominant driver of default predictions.
- Final holdout performance remained close to development estimates.
- The final model achieved **55.54% recall and 0.7746 ROC-AUC on 6,000 previously untouched records**.

---

## V1 vs V2

The original version of the project used a single train/test split and evaluated tuning and thresholds using the same test data later used for reporting results.

V2 redesigned the methodology to avoid this leakage.

### V1

```text
Train/test split
-> Manual Random Forest tuning
-> Threshold analysis on test data
-> Report test performance
```

### V2

```text
Permanent train/holdout split
-> Categorical preprocessing
-> 5-fold cross-validation
-> RandomizedSearchCV
-> Out-of-fold threshold optimization
-> Business-cost sensitivity
-> Calibration analysis
-> XGBoost challenger
-> Subgroup diagnostics
-> Global and local SHAP
-> One-time final holdout evaluation
```

The main improvement in V2 is therefore not simply a higher metric.

It is a more defensible experimental design and a stronger estimate of how the model generalizes to unseen data.

---

## Responsible Use

This project is an educational machine learning portfolio project.

It is **not** a production credit-underwriting system.

The model should not be used as the sole basis for:

- Credit approval
- Credit denial
- Credit limits
- Pricing
- Lending eligibility
- Other consequential financial decisions

A real implementation would require:

- Legal and regulatory review
- Broader fairness testing
- Bias assessment
- Data-governance controls
- Population stability testing
- Model-risk management
- Human oversight
- Ongoing calibration and drift monitoring
- Validation on more recent and representative data

---

## Tools and Libraries

- Python
- pandas
- NumPy
- scikit-learn
- XGBoost
- SHAP
- matplotlib
- joblib
- Jupyter Notebook

---

## Important V2 Files

### Modeling

```text
src/data_split.py
src/feature_preprocessing.py
src/cv_evaluate.py
src/tune_random_forest_v2.py
src/threshold_analysis_v2.py
src/business_cost_analysis_v2.py
src/calibration_analysis_v2.py
src/tune_xgboost_v2.py
src/threshold_analysis_xgboost_v2.py
src/calibration_analysis_xgboost_v2.py
src/fairness_analysis_v2.py
src/shap_analysis_v2.py
src/final_evaluation_v2.py
```

### Final Model

```text
models/tuned_random_forest_v2_encoded.pkl
```

### Selected Outputs

```text
reports/final_test_metrics_v2.csv
reports/final_test_predictions_v2.csv
reports/subgroup_performance_v2.csv
reports/shap_feature_importance_v2.csv
reports/shap_local_cases_v2.csv

reports/figures/final_test_confusion_matrix_v2.png
reports/figures/calibration_curve_v2.png
reports/figures/shap_summary_random_forest_v2.png
reports/figures/shap_feature_importance_v2.png
reports/figures/shap_local_true_positive_high_risk_v2.png
reports/figures/shap_local_false_positive_v2.png
reports/figures/shap_local_false_negative_v2.png
```

---

## How to Run V2

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the main development analyses:

```bash
python src/cv_evaluate.py
python src/tune_random_forest_v2.py
python src/threshold_analysis_v2.py
python src/business_cost_analysis_v2.py
python src/calibration_analysis_v2.py
```

Run the challenger model:

```bash
python src/tune_xgboost_v2.py
python src/threshold_analysis_xgboost_v2.py
python src/calibration_analysis_xgboost_v2.py
```

Run diagnostics and explainability:

```bash
python src/fairness_analysis_v2.py
python src/shap_analysis_v2.py
```

The final holdout evaluation script is:

```bash
python src/final_evaluation_v2.py
```

The final holdout has already been evaluated for this completed experiment. The resulting test metrics should not be used to retune the model or threshold.

### macOS XGBoost Note

XGBoost requires the OpenMP runtime on macOS.

If XGBoost raises a `libomp.dylib` error, install OpenMP with:

```bash
conda install -c conda-forge llvm-openmp -y

---

## Project Status

**V2 modeling and final validation complete.**

Final selected model:

```text
Tuned Random Forest
Operating threshold: 0.26
Final holdout recall: 55.54%
Final holdout F1: 54.11%
Final holdout ROC-AUC: 0.7746
Final holdout Average Precision: 0.5542
```

The remaining repository work is documentation and artifact cleanup rather than additional model tuning.