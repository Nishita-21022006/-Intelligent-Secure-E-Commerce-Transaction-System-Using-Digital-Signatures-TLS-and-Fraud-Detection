# Fraud model evaluation (test set)

Thresholds chosen by maximising F1 on the validation split; metrics measured on the held-out, time-based test split.

| Model | Threshold | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC | False positive rate | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9199 | 0.9878 | 0.7845 | 0.8053 | 0.7948 | 0.9799 | 0.8649 | 0.0067 | 91 | 25 | 22 | 3728 |
| Random Forest | 0.4261 | 0.9889 | 0.85 | 0.7522 | 0.7981 | 0.9845 | 0.8541 | 0.004 | 85 | 15 | 28 | 3738 |
