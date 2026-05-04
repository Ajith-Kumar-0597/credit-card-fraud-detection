# Credit Card Fraud Detection

A machine learning project to detect fraudulent credit card transactions using Random Forest and Logistic Regression — with a focus on handling real-world class imbalance.

---

## Why I built this

Fraud detection is one of those problems where getting the model "accurate" isn't enough — because 99% accuracy on a dataset with 1% fraud just means the model learned to say "not fraud" every time. I wanted to actually tackle this properly using precision, recall, and SMOTE to handle the imbalance.

---

## What it does

- Generates a realistic imbalanced transaction dataset (97% legit, 3% fraud)
- Trains Random Forest and Logistic Regression with `class_weight='balanced'`
- Handles class imbalance using SMOTE (if imbalanced-learn is installed)
- Evaluates using Precision, Recall, F1, ROC-AUC and Precision-Recall curve
- Interactive CLI to check any transaction for fraud risk
- Explains which risk signals triggered the alert

---

## Why accuracy alone is misleading here

If the dataset has 97% legit transactions, a model that just says "not fraud" every time gets 97% accuracy — but catches zero fraud. That's why this project uses:

- **Recall** — how many actual frauds did we catch?
- **Precision** — of the fraud alerts, how many were real?
- **ROC-AUC** — overall model quality across all thresholds
- **Precision-Recall curve** — better than ROC for imbalanced data

---

## Models Used

- **Random Forest** — main model, handles non-linear patterns well
- **Logistic Regression** — used as a baseline for comparison

---

## Features Used

| Feature | Description |
|---|---|
| `transaction_amount` | Amount of the transaction |
| `transaction_hour` | Hour of day (0–23) |
| `merchant_category` | Type of merchant (1–9) |
| `distance_from_home` | Distance in km from cardholder's home |
| `transactions_last_1h` | Number of transactions in last 1 hour |
| `transactions_last_24h` | Number of transactions in last 24 hours |
| `avg_transaction_amt` | Cardholder's average transaction amount |
| `is_foreign_transaction` | Whether transaction is foreign (0/1) |
| `is_online` | Online or in-person (0/1) |
| `card_age_months` | Age of the card in months |
| `failed_attempts_today` | Failed transaction attempts today |

---

## Project Structure

```
credit-card-fraud-detection/
│
├── data/
│   └── transactions.csv
├── models/
│   ├── random_forest.pkl
│   ├── logistic_regression.pkl
│   └── scaler.pkl
├── charts/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── precision_recall_curve.png
│   ├── feature_importance.png
│   └── class_distribution.png
├── notebooks/
│   └── fraud_detection_analysis.ipynb
├── generate_dataset.py
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

---

## How to run

```bash
# Install dependencies
pip install -r requirements.txt

# Generate the dataset
python generate_dataset.py

# Train the models
python train.py

# Run the fraud checker
python predict.py
```

When you run `predict.py`, enter a transaction's details and it will tell you if it looks fraudulent — along with which risk signals were detected.

---

## Results

Random Forest performed better than Logistic Regression on fraud recall, which makes sense since fraud patterns are non-linear. The most important features were `distance_from_home`, `transactions_last_1h`, and `failed_attempts_today` — which aligns with how real fraud detection systems work.

The Precision-Recall curve was more useful than ROC here because of the class imbalance.

---

## Things I learned

- Why accuracy is a bad metric for imbalanced datasets
- How SMOTE works and when to use it vs class_weight
- The trade-off between precision and recall in fraud detection
- Why Precision-Recall curves matter more than ROC for skewed data
- How to tune the decision threshold instead of using the default 0.5

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7-blue)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12-teal)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-0.11-green)

---

## Author

**Ajith Kumar**
[LinkedIn](https://www.linkedin.com/in/ajith-python-dev)
