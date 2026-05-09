# Predicting Credit Default Risk Using Machine Learning

## Project Overview

This project uses machine learning to predict whether a credit card client is likely to default on their payment next month. The goal is to support financial risk decision-making by identifying higher-risk customers before default occurs.

The project compares baseline and advanced classification models, evaluates performance using business-relevant metrics, improves model performance through class imbalance tuning and threshold analysis, and adds SHAP explainability to better understand model predictions.

## Business Problem

Credit default prediction is important for financial institutions because missed defaults can lead to financial losses and poor risk management. In this type of problem, accuracy alone can be misleading because most customers do not default.

For that reason, this project focuses on:

- Recall
- Precision
- F1-score
- ROC-AUC
- Confusion matrices
- Precision-recall tradeoffs
- Model interpretability

The final model prioritizes identifying more actual defaulters, even if that means accepting a small decrease in overall accuracy.

## Dataset

The dataset used is the **Default of Credit Card Clients** dataset from the UCI Machine Learning Repository.

The data includes customer financial and demographic features such as:

- Credit limit
- Sex
- Education
- Marriage status
- Age
- Past payment history
- Bill statement amounts
- Previous payment amounts
- Default status for the next month

The target variable is:

```text
default_next_month
```

Where:

```text
0 = No default
1 = Default
```

In this project, `1` is the class of interest because the business goal is to identify customers who are more likely to default.

## Tools Used

- Python
- pandas
- NumPy
- scikit-learn
- matplotlib
- seaborn
- SHAP
- joblib
- Jupyter Notebook

## Repository Structure

```text
credit-default-risk-ml/
│
├── data/
│   ├── raw/
│   │   └── default_of_credit_card_clients.csv
│   └── processed/
│       └── credit_default_cleaned.csv
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_logistic_regression.ipynb
│   └── 03_random_forest.ipynb
│
├── images/
│   ├── target_distribution.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix_logistic.png
│   ├── confusion_matrix_random_forest.png
│   ├── roc_curve_comparison.png
│   ├── feature_importance.png
│   ├── confusion_matrix_tuned_random_forest.png
│   ├── precision_recall_curve_tuned_random_forest.png
│   ├── feature_importance_tuned_random_forest.png
│   ├── shap_summary_tuned_random_forest.png
│   └── shap_feature_importance_bar.png
│
├── reports/
│   ├── final_project_report.pdf
│   ├── model_metrics.csv
│   ├── classification_reports.txt
│   ├── feature_importance.csv
│   ├── threshold_analysis.csv
│   ├── tuned_feature_importance.csv
│   └── shap_feature_importance.csv
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── tune_model.py
│   └── shap_analysis.py
│
├── models/
│   ├── logistic_regression_model.pkl
│   ├── random_forest_model.pkl
│   └── tuned_random_forest_model.pkl
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Data Preprocessing

The preprocessing workflow included:

- Loading the raw dataset
- Cleaning column names
- Removing the ID column
- Renaming the target variable
- Checking for missing values
- Checking for duplicate rows after removing ID
- Saving a cleaned dataset for modeling

The dataset had no missing values. Duplicate rows were identified after removing the ID column, but they were not removed because they may represent different customers with identical feature values.

## Exploratory Data Analysis

The exploratory data analysis focused on understanding the dataset structure, class balance, and relationships between features.

### Target Variable Distribution

![Target Distribution](images/target_distribution.png)

The dataset is imbalanced, with more non-default customers than default customers. This influenced the model evaluation strategy because accuracy alone would not fully reflect model performance on the default class.

### Correlation Heatmap

![Correlation Heatmap](images/correlation_heatmap.png)

The correlation heatmap was used to review relationships between financial variables, payment history, billing amounts, and repayment behavior.

## Modeling Approach

This project used a supervised machine learning approach for binary classification.

Three model stages were evaluated:

### 1. Logistic Regression

Logistic Regression was used as the baseline model. It is interpretable and useful for establishing a performance benchmark.

### 2. Random Forest

Random Forest was used as a more advanced model because it can capture non-linear relationships and provide feature importance values.

### 3. Tuned Random Forest

A tuned Random Forest model was created to better address class imbalance and improve recall for the default class. This model was selected as the final recommended model because it better aligned with the business goal of identifying more potential defaulters.

## Model Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.77% | 68.68% | 23.96% | 35.53% | 70.76% |
| Random Forest | 81.20% | 63.25% | 35.80% | 45.72% | 75.06% |
| Tuned Random Forest | 78.98% | 52.33% | 55.92% | 54.06% | 77.49% |

## Model Evaluation

### Logistic Regression Confusion Matrix

![Logistic Regression Confusion Matrix](images/confusion_matrix_logistic.png)

### Random Forest Confusion Matrix

![Random Forest Confusion Matrix](images/confusion_matrix_random_forest.png)

### ROC Curve Comparison

![ROC Curve Comparison](images/roc_curve_comparison.png)

The Random Forest model outperformed Logistic Regression in recall, F1-score, and ROC-AUC, making it a stronger model for identifying potential defaulters.

## Model Tuning and Business Tradeoff

The tuned Random Forest model was optimized to better address class imbalance and improve default detection.

Although accuracy decreased slightly from **81.20% to 78.98%**, recall improved significantly from **35.80% to 55.92%**.

This is a valuable tradeoff for credit risk prediction because identifying more actual defaulters is often more important than maximizing overall accuracy.

### Precision-Recall Curve

![Precision-Recall Curve](images/precision_recall_curve_tuned_random_forest.png)

### Tuned Random Forest Confusion Matrix

![Tuned Random Forest Confusion Matrix](images/confusion_matrix_tuned_random_forest.png)

## Feature Importance

### Random Forest Feature Importance

![Feature Importance](images/feature_importance.png)

The Random Forest model identified payment history, bill amounts, and credit limit as important features.

### Tuned Random Forest Feature Importance

![Tuned Feature Importance](images/feature_importance_tuned_random_forest.png)

The tuned Random Forest model also emphasized repayment behavior and recent payment activity as key predictors of default risk.

## Model Interpretability with SHAP

To improve model transparency, SHAP analysis was performed on the tuned Random Forest model. SHAP helps explain which features had the strongest influence on the model’s default risk predictions.

Because this is a credit risk use case, interpretability is important. A model used in a financial setting should not only produce predictions, but also provide insight into the factors driving those predictions.

In this project:

```text
0 = No default
1 = Default
```

The SHAP analysis focused on class `1`, meaning default, because the goal is to identify customers at risk of default.

### SHAP Summary Plot

![SHAP Summary Plot](images/shap_summary_tuned_random_forest.png)

The SHAP summary plot shows the features that most strongly influenced the tuned Random Forest model’s predictions.

### SHAP Feature Importance

![SHAP Feature Importance](images/shap_feature_importance_bar.png)

The top SHAP features were:

- `pay_0`
- `pay_2`
- `limit_bal`
- `pay_3`
- `pay_4`
- `pay_amt1`
- `pay_amt2`
- `pay_amt3`
- `pay_6`
- `pay_5`

These results suggest that recent repayment behavior, credit limit, and recent payment amounts were the strongest drivers of predicted default risk.

## Key Findings

- Logistic Regression provided a useful baseline but had low recall for defaulters.
- Random Forest improved recall, F1-score, and ROC-AUC compared to Logistic Regression.
- The tuned Random Forest produced the best business-aligned result by improving recall and ROC-AUC.
- The final model improved default detection recall from **35.80% to 55.92%**.
- The tuned model accepted a modest accuracy decrease of about **2.22 percentage points** in exchange for identifying substantially more actual defaulters.
- SHAP analysis showed that repayment status variables such as `pay_0`, `pay_2`, and `pay_3` were among the most influential predictors.
- Model interpretability confirmed that recent payment behavior was the strongest driver of predicted default risk.

## Business Recommendation

For a credit risk use case, the tuned Random Forest model is the recommended model because it better identifies customers who are likely to default.

The model could help financial institutions:

- Flag higher-risk customers
- Support credit limit review decisions
- Inform repayment support strategies
- Improve risk monitoring workflows
- Prioritize customers for additional review

The model should not be used as the only decision-making tool. In a real financial setting, it would need further validation, fairness testing, explainability review, and compliance checks before deployment.

## How to Run This Project

Install the required packages:

```bash
pip install -r requirements.txt
```

Run preprocessing:

```bash
python src/preprocess.py
```

Train the models:

```bash
python src/train_model.py
```

Evaluate the models:

```bash
python src/evaluate_model.py
```

Run model tuning:

```bash
python src/tune_model.py
```

Run SHAP interpretability analysis:

```bash
python src/shap_analysis.py
```

## Generated Outputs

The project generates:

- Cleaned dataset
- Trained model files
- Model metrics
- Classification reports
- Confusion matrices
- ROC curve comparison
- Precision-recall curve
- Feature importance charts
- SHAP summary plot
- SHAP feature importance chart

## Future Improvements

Future improvements could include:

- Expanding SHAP analysis to individual customer-level explanations
- Testing additional models such as XGBoost or LightGBM
- Performing hyperparameter tuning with GridSearchCV or RandomizedSearchCV
- Deploying the model through an API using FastAPI
- Creating a dashboard to visualize customer risk segments
- Adding fairness and bias checks for sensitive variables
- Monitoring model drift over time

## Project Status

Completed as a machine learning portfolio project focused on financial risk prediction, model evaluation, class imbalance tuning, and model interpretability.