"""
generate_dataset.py
====================
Generates a realistic imbalanced credit card transaction dataset.
Run this ONCE before running train.py
"""

import pandas as pd
import numpy as np

np.random.seed(42)

N_LEGIT  = 9700
N_FRAUD  = 300
N_TOTAL  = N_LEGIT + N_FRAUD

def make_legit(n):
    return pd.DataFrame({
        "transaction_amount"  : np.random.lognormal(3.5, 1.0, n),
        "transaction_hour"    : np.random.randint(6, 23, n),
        "merchant_category"   : np.random.randint(1, 10, n),
        "distance_from_home"  : np.random.exponential(15, n),
        "transactions_last_1h": np.random.poisson(1.5, n),
        "transactions_last_24h": np.random.poisson(6, n),
        "avg_transaction_amt" : np.random.lognormal(3.4, 0.8, n),
        "is_foreign_transaction": np.random.choice([0, 1], n, p=[0.95, 0.05]),
        "is_online"           : np.random.choice([0, 1], n, p=[0.6, 0.4]),
        "card_age_months"     : np.random.randint(3, 120, n),
        "failed_attempts_today": np.random.poisson(0.1, n),
        "label"               : 0,
    })

def make_fraud(n):
    return pd.DataFrame({
        "transaction_amount"  : np.random.lognormal(4.5, 1.2, n),
        "transaction_hour"    : np.random.choice(list(range(0, 5)) + list(range(22, 24)), n),
        "merchant_category"   : np.random.randint(1, 10, n),
        "distance_from_home"  : np.random.exponential(80, n),
        "transactions_last_1h": np.random.poisson(4.5, n),
        "transactions_last_24h": np.random.poisson(15, n),
        "avg_transaction_amt" : np.random.lognormal(3.0, 0.6, n),
        "is_foreign_transaction": np.random.choice([0, 1], n, p=[0.4, 0.6]),
        "is_online"           : np.random.choice([0, 1], n, p=[0.3, 0.7]),
        "card_age_months"     : np.random.randint(1, 24, n),
        "failed_attempts_today": np.random.poisson(2.5, n),
        "label"               : 1,
    })

df = pd.concat([make_legit(N_LEGIT), make_fraud(N_FRAUD)], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Round sensible columns
df["transaction_amount"]   = df["transaction_amount"].round(2)
df["distance_from_home"]   = df["distance_from_home"].round(2)
df["avg_transaction_amt"]  = df["avg_transaction_amt"].round(2)

df.to_csv("data/transactions.csv", index=False)

fraud_rate = df["label"].mean() * 100
print(f"[✓] Dataset saved → data/transactions.csv")
print(f"    Total transactions : {len(df):,}")
print(f"    Fraud rate         : {fraud_rate:.1f}%  (realistic imbalance)")
print(df.head())
