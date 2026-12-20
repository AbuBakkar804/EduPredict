# EduPredict – model training summary

Generated automatically by `src/train_models.py` on 2026-12-20T23:45:29.
All numbers below were computed by the code on the real UCI data; nothing is typed in by hand.

Dropout data: 4424 students, train 3539 / test 885, 5-fold CV.

## Dropout – Full model (enrolment data + 1st-year results)

| Model | CV Dropout F1 | Test Dropout F1 | Test Dropout Recall | Test Dropout Precision | Test Accuracy | Test Macro F1 | ROC-AUC (OvR) |
|---|---|---|---|---|---|---|---|
| Baseline (majority class) | 0.000 | 0.000 | 0.000 | 0.000 | 0.499 | 0.222 | 0.500 |
| Logistic Regression | 0.782 | 0.743 | 0.694 | 0.801 | 0.728 | 0.689 | 0.884 |
| Decision Tree | 0.771 | 0.757 | 0.687 | 0.844 | 0.713 | 0.668 | 0.853 |
| Random Forest | 0.791 | 0.752 | 0.680 | 0.843 | 0.740 | 0.698 | 0.888 |
| Gradient Boosting **(selected)** | 0.808 | 0.757 | 0.715 | 0.806 | 0.748 | 0.704 | 0.885 |
| XGBoost | 0.804 | 0.760 | 0.701 | 0.829 | 0.745 | 0.711 | 0.890 |

## Dropout – Early-warning model (enrolment data only)

| Model | CV Dropout F1 | Test Dropout F1 | Test Dropout Recall | Test Dropout Precision | Test Accuracy | Test Macro F1 | ROC-AUC (OvR) |
|---|---|---|---|---|---|---|---|
| Baseline (majority class) | 0.000 | 0.000 | 0.000 | 0.000 | 0.499 | 0.222 | 0.500 |
| Logistic Regression | 0.623 | 0.630 | 0.581 | 0.688 | 0.582 | 0.557 | 0.761 |
| Decision Tree | 0.600 | 0.595 | 0.595 | 0.595 | 0.520 | 0.510 | 0.721 |
| Random Forest | 0.639 | 0.608 | 0.620 | 0.597 | 0.593 | 0.547 | 0.765 |
| Gradient Boosting **(selected)** | 0.640 | 0.617 | 0.592 | 0.644 | 0.593 | 0.557 | 0.762 |
| XGBoost | 0.637 | 0.629 | 0.585 | 0.680 | 0.591 | 0.564 | 0.779 |

## Final grade (G3) – With period grades G1 and G2

| Model | CV RMSE | Test RMSE | Test MAE | Test R² | Pass/Fail accuracy |
|---|---|---|---|---|---|
| Baseline (mean grade) | – | 3.853 | 2.824 | -0.001 | 0.780 |
| Ridge Regression | 1.586 | 1.572 | 0.975 | 0.833 | 0.842 |
| Random Forest | 1.452 | 1.296 | 0.876 | 0.887 | 0.861 |
| Gradient Boosting | 1.436 | 1.385 | 0.924 | 0.871 | 0.871 |
| XGBoost **(selected)** | 1.432 | 1.409 | 0.939 | 0.866 | 0.866 |

## Final grade (G3) – Without period grades (background & habits only)

| Model | CV RMSE | Test RMSE | Test MAE | Test R² | Pass/Fail accuracy |
|---|---|---|---|---|---|
| Baseline (mean grade) | – | 3.853 | 2.824 | -0.001 | 0.780 |
| Ridge Regression | 3.384 | 3.562 | 2.574 | 0.145 | 0.770 |
| Random Forest | 3.057 | 3.373 | 2.444 | 0.233 | 0.780 |
| Gradient Boosting | 3.086 | 3.375 | 2.439 | 0.232 | 0.775 |
| XGBoost **(selected)** | 3.014 | 3.266 | 2.374 | 0.281 | 0.742 |

## Selection criterion

Dropout: highest mean cross-validated F1-score of the Dropout class on the training split (tie-break: CV macro F1). Grades: lowest cross-validated RMSE. The test split is only used to report final performance, never to choose a model.