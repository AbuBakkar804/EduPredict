# EduPredict – model training summary

Generated automatically by `src/train_models.py` on 2026-12-20T23:09:14.
All numbers below were computed by the code on the real UCI data; nothing is typed in by hand.

Dropout data: 4424 students, train 3539 / test 885, 5-fold CV.

## Dropout – Full model (enrolment data + 1st-year results)

| Model | CV Dropout F1 | Test Dropout F1 | Test Dropout Recall | Test Dropout Precision | Test Accuracy | Test Macro F1 | ROC-AUC (OvR) |
|---|---|---|---|---|---|---|---|
| Baseline (majority class) | 0.000 | 0.000 | 0.000 | 0.000 | 0.499 | 0.222 | 0.500 |
| Logistic Regression | 0.782 | 0.743 | 0.694 | 0.801 | 0.728 | 0.689 | 0.884 |
| Decision Tree | 0.771 | 0.757 | 0.687 | 0.844 | 0.713 | 0.668 | 0.853 |
| Random Forest | 0.787 | 0.788 | 0.768 | 0.810 | 0.779 | 0.702 | 0.890 |
| Gradient Boosting **(selected)** | 0.803 | 0.747 | 0.711 | 0.786 | 0.746 | 0.700 | 0.885 |
| XGBoost | 0.799 | 0.753 | 0.708 | 0.804 | 0.736 | 0.690 | 0.884 |

## Dropout – Early-warning model (enrolment data only)

| Model | CV Dropout F1 | Test Dropout F1 | Test Dropout Recall | Test Dropout Precision | Test Accuracy | Test Macro F1 | ROC-AUC (OvR) |
|---|---|---|---|---|---|---|---|
| Baseline (majority class) | 0.000 | 0.000 | 0.000 | 0.000 | 0.499 | 0.222 | 0.500 |
| Logistic Regression | 0.623 | 0.630 | 0.581 | 0.688 | 0.582 | 0.557 | 0.761 |
| Decision Tree | 0.600 | 0.595 | 0.595 | 0.595 | 0.520 | 0.510 | 0.721 |
| Random Forest | 0.642 | 0.619 | 0.606 | 0.632 | 0.627 | 0.524 | 0.764 |
| Gradient Boosting | 0.640 | 0.619 | 0.577 | 0.667 | 0.592 | 0.566 | 0.779 |
| XGBoost **(selected)** | 0.642 | 0.617 | 0.602 | 0.633 | 0.588 | 0.556 | 0.761 |

## Final grade (G3) – With period grades G1 and G2

| Model | CV RMSE | Test RMSE | Test MAE | Test R² | Pass/Fail accuracy |
|---|---|---|---|---|---|
| Baseline (mean grade) | – | 3.853 | 2.824 | -0.001 | 0.780 |
| Ridge Regression | 1.586 | 1.572 | 0.975 | 0.833 | 0.842 |
| Random Forest | 1.452 | 1.296 | 0.876 | 0.887 | 0.861 |
| Gradient Boosting | 1.436 | 1.385 | 0.924 | 0.871 | 0.871 |
| XGBoost **(selected)** | 1.434 | 1.406 | 0.940 | 0.867 | 0.866 |

## Final grade (G3) – Without period grades (background & habits only)

| Model | CV RMSE | Test RMSE | Test MAE | Test R² | Pass/Fail accuracy |
|---|---|---|---|---|---|
| Baseline (mean grade) | – | 3.853 | 2.824 | -0.001 | 0.780 |
| Ridge Regression | 3.384 | 3.562 | 2.574 | 0.145 | 0.770 |
| Random Forest | 3.057 | 3.373 | 2.444 | 0.233 | 0.780 |
| Gradient Boosting | 3.089 | 3.388 | 2.453 | 0.226 | 0.770 |
| XGBoost **(selected)** | 3.043 | 3.276 | 2.385 | 0.277 | 0.770 |

## Selection criterion

Dropout: highest mean cross-validated F1-score of the Dropout class on the training split (tie-break: CV macro F1). Grades: lowest cross-validated RMSE. The test split is only used to report final performance, never to choose a model.