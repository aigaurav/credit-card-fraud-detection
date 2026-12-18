# Model comparison

Data: 227,845 development rows (394 frauds) and 56,962 held-out test rows (98 frauds). Models are compared with 5-fold out-of-fold (OOF) predictions on the development set; SMOTE runs inside each training fold only. Each model's **alert threshold** is the highest one that keeps OOF recall >= 94%. Final models are refit on all development rows and scored **once** on the test set.

## Ranking quality

| Model | 5-fold PR-AUC | OOF PR-AUC | Test PR-AUC | Test ROC-AUC | Fit (s) |
|---|---|---|---|---|---|
| Ensemble (RF + Gradient Boosting) **(selected)** | 0.854 ± 0.020 | 0.854 | 0.879 | 0.9834 | 179.7 |
| Gradient Boosting + SMOTE | 0.852 ± 0.025 | 0.850 | 0.883 | 0.9860 | 23.0 |
| Random Forest + SMOTE | 0.850 ± 0.020 | 0.849 | 0.875 | 0.9833 | 156.7 |
| Logistic Regression (no resampling) | 0.763 ± 0.044 | 0.760 | 0.742 | 0.9683 | 0.4 |
| Logistic Regression + SMOTE | 0.762 ± 0.047 | 0.754 | 0.744 | 0.9694 | 1.0 |
| SVM (RBF) + SMOTE | 0.724 ± 0.063 | 0.709 | 0.724 | 0.9760 | 7.7 |

## Alert threshold (recall >= 94% on OOF), test set

| Model | Threshold | Recall | Precision | Frauds caught | False alerts | Alerts per 10k tx |
|---|---|---|---|---|---|---|
| Ensemble (RF + Gradient Boosting) | 0.01122 | 94.9% | 2.6% | 93 / 98 | 3,537 | 637 |
| Gradient Boosting + SMOTE | 0.00006 | 96.9% | 1.4% | 95 / 98 | 6,741 | 1200 |
| Random Forest + SMOTE | 0.02227 | 94.9% | 2.6% | 93 / 98 | 3,522 | 635 |
| Logistic Regression (no resampling) | 0.00068 | 91.8% | 1.3% | 90 / 98 | 6,660 | 1185 |
| Logistic Regression + SMOTE | 0.02562 | 92.9% | 1.4% | 91 / 98 | 6,556 | 1167 |
| SVM (RBF) + SMOTE | 0.01428 | 94.9% | 1.5% | 93 / 98 | 6,061 | 1080 |

## High-risk threshold (best OOF F1), test set

| Model | Threshold | Recall | Precision | F1 | Frauds caught | False alerts |
|---|---|---|---|---|---|---|
| Ensemble (RF + Gradient Boosting) | 0.7965 | 80.6% | 96.3% | 0.878 | 79 / 98 | 3 |
| Gradient Boosting + SMOTE | 0.8437 | 82.7% | 95.3% | 0.885 | 81 / 98 | 4 |
| Random Forest + SMOTE | 0.6276 | 83.7% | 88.2% | 0.859 | 82 / 98 | 11 |
| Logistic Regression (no resampling) | 0.1248 | 77.6% | 72.4% | 0.749 | 76 / 98 | 29 |
| Logistic Regression + SMOTE | 0.9671 | 83.7% | 73.2% | 0.781 | 82 / 98 | 30 |
| SVM (RBF) + SMOTE | 0.9927 | 81.6% | 68.4% | 0.744 | 80 / 98 | 37 |

## Selected model: Ensemble (RF + Gradient Boosting)

Net savings = fraud amount caught - 5 review cost per alert (fraud in the test set: 10,644.93).

| Operating point | Threshold | Recall | Precision | Frauds caught | False alerts | Net savings |
|---|---|---|---|---|---|---|
| Alert / review queue (OOF recall >= 94%) | 0.01122 | 94.9% | 2.6% | 93 / 98 | 3,537 | -7,640 |
| High risk (best OOF F1) | 0.79651 | 80.6% | 96.3% | 79 / 98 | 3 | 6,301 |
| Minimum cost on OOF | 0.09911 | 89.8% | 47.3% | 88 / 98 | 98 | 7,892 |
| Naive 0.5 | 0.50000 | 86.7% | 89.5% | 85 / 98 | 10 | – |

Frauds in this dataset are small (mean ~120), so reviewing every alert at the 94%-recall threshold costs more than it recovers; the minimum-cost threshold is the money-optimal policy, the alert threshold is the recall-first policy.

![PR curves](figures/pr_curves.png)

![Confusion matrices](figures/confusion_matrix.png)
