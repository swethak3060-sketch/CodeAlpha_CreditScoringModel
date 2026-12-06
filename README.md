# Credit Scoring Model
CodeAlpha Machine Learning Internship, Task 1

## Objective and problem
Classify an applicant as good or bad credit risk from financial history.
Educational project only.

## Dataset
South German Credit, UCI (CC BY 4.0): https://doi.org/10.24432/C5X89F
1000 rows, 20 features, 700 good and 300 bad, data from 1973-1975.

## Technologies
Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Joblib, Streamlit

## Algorithms
Logistic Regression, Decision Tree, Random Forest

## Structure
- dataset/ : data
- notebooks/ : experiments
- src/ : preprocessing, training, prediction
- models/ : saved pipeline and results
- images/ : graphs and screenshots
- app.py : web interface

## Method
Data checks, EDA, stratified 80/20 split, 5-fold cross-validation,
hyperparameter tuning, one final test evaluation.

## Preprocessing and feature engineering
No missing values or duplicates. Numbers scaled, categories one-hot encoded
inside a Pipeline. Added monthly_amount = amount / duration (a proxy only).
Removed personal_status_sex and foreign_worker. Target: 1 = bad.

## Test results (200 records)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Cost |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.685 | 0.481 | 0.650 | 0.553 | 0.758 | 0.735 |
| Decision Tree | 0.625 | 0.427 | 0.733 | 0.540 | 0.715 | 0.695 |
| Random Forest | 0.685 | 0.481 | 0.617 | 0.540 | 0.774 | 0.775 |

Precision, recall and F1 refer to the bad class. Cost: a missed bad risk
counts 5, a false alarm counts 1 (lower is better).

## Model comparison
Logistic Regression was selected using cross-validation (lowest cost, highest
recall). On the test set, Decision Tree had better recall and cost, and Random
Forest had better ROC-AUC. No model won on every measure.

## Screenshots
![Confusion matrices](images/confusion_matrices.png)
![App](images/app.png)

## Install and run
```
pip install -r requirements.txt
python src/training.py
streamlit run app.py
```

## How to use
Fill in the form and click Predict. Amount is in transformed dataset units.

## Limitations
Old and small dataset, only accepted applicants, bad credits oversampled,
scores are not real default probabilities.

## Ethics
Age is still used and other features may act as proxies for removed ones.
Fairness has not been audited. Never use this for real lending decisions.

## Future improvements
Newer data, fairness audit, probability calibration, explanations.
