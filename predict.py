"""
predict.py
===========
Interactive CLI — enter a transaction's details and check if it's fraud.
Run AFTER train.py has been executed.
"""

import joblib
import numpy as np
import os

FEATURES = [
    "transaction_amount", "transaction_hour", "merchant_category",
    "distance_from_home", "transactions_last_1h", "transactions_last_24h",
    "avg_transaction_amt", "is_foreign_transaction", "is_online",
    "card_age_months", "failed_attempts_today"
]

MODEL_DIR = "models"
THRESHOLD = 0.35   # lower threshold = catch more fraud (fewer misses)


def load_models():
    required = ["random_forest.pkl", "logistic_regression.pkl", "scaler.pkl"]
    for f in required:
        if not os.path.exists(f"{MODEL_DIR}/{f}"):
            print(f"[!] Model not found: {MODEL_DIR}/{f}")
            print("    Please run  python train.py  first.")
            exit(1)
    rf     = joblib.load(f"{MODEL_DIR}/random_forest.pkl")
    lr     = joblib.load(f"{MODEL_DIR}/logistic_regression.pkl")
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    return rf, lr, scaler


def get_input(prompt, min_val, max_val, is_int=False):
    while True:
        try:
            val = float(input(prompt))
            if not (min_val <= val <= max_val):
                print(f"    Enter a value between {min_val} and {max_val}.")
                continue
            return int(val) if is_int else round(val, 2)
        except ValueError:
            print("    Invalid input. Please enter a number.")


def collect_transaction():
    print("\n" + "="*52)
    print("  CREDIT CARD FRAUD DETECTION SYSTEM")
    print("="*52)
    print("  Enter the transaction details:\n")

    return {
        "transaction_amount"    : get_input("  Transaction amount ($)         : ", 0.01, 50000),
        "transaction_hour"      : get_input("  Transaction hour (0–23)        : ", 0, 23, is_int=True),
        "merchant_category"     : get_input("  Merchant category (1–9)        : ", 1, 9, is_int=True),
        "distance_from_home"    : get_input("  Distance from home (km)        : ", 0, 5000),
        "transactions_last_1h"  : get_input("  Transactions in last 1 hour    : ", 0, 20, is_int=True),
        "transactions_last_24h" : get_input("  Transactions in last 24 hours  : ", 0, 50, is_int=True),
        "avg_transaction_amt"   : get_input("  Avg transaction amount ($)     : ", 0.01, 10000),
        "is_foreign_transaction": get_input("  Foreign transaction? (0=No 1=Yes): ", 0, 1, is_int=True),
        "is_online"             : get_input("  Online transaction? (0=No 1=Yes): ", 0, 1, is_int=True),
        "card_age_months"       : get_input("  Card age in months             : ", 1, 240, is_int=True),
        "failed_attempts_today" : get_input("  Failed attempts today          : ", 0, 10, is_int=True),
    }


def predict(data, rf, lr, scaler):
    X = np.array([[data[f] for f in FEATURES]])
    X_sc = scaler.transform(X)

    rf_prob = rf.predict_proba(X_sc)[0][1]
    lr_prob = lr.predict_proba(X_sc)[0][1]
    avg_prob = (rf_prob + lr_prob) / 2

    rf_flag  = rf_prob  >= THRESHOLD
    lr_flag  = lr_prob  >= THRESHOLD
    avg_flag = avg_prob >= THRESHOLD

    print("\n" + "="*52)
    print("  FRAUD ANALYSIS RESULT")
    print("="*52)

    for name, prob, flag in [
        ("Random Forest",       rf_prob,  rf_flag),
        ("Logistic Regression", lr_prob,  lr_flag),
        ("Combined Score",      avg_prob, avg_flag),
    ]:
        label    = "FRAUD ALERT" if flag else "LEGITIMATE"
        bar_len  = int(prob * 20)
        bar      = "█" * bar_len + "░" * (20 - bar_len)
        marker   = " !!!" if flag else ""

        print(f"\n  [{name}]{marker}")
        print(f"  Verdict     : {label}")
        print(f"  Fraud prob  : {prob*100:.1f}%  |{bar}|")

    print("\n" + "-"*52)

    # Risk explanation
    risk_flags = []
    if data["transaction_hour"] in list(range(0, 5)) + list(range(22, 24)):
        risk_flags.append("Transaction at unusual hour (late night/early morning)")
    if data["distance_from_home"] > 100:
        risk_flags.append(f"Transaction far from home ({data['distance_from_home']:.0f} km)")
    if data["transactions_last_1h"] >= 4:
        risk_flags.append(f"High transaction frequency ({data['transactions_last_1h']} in 1 hour)")
    if data["failed_attempts_today"] >= 2:
        risk_flags.append(f"Multiple failed attempts today ({data['failed_attempts_today']})")
    if data["is_foreign_transaction"] == 1:
        risk_flags.append("Foreign transaction detected")
    if data["transaction_amount"] > data["avg_transaction_amt"] * 3:
        risk_flags.append("Amount is much higher than usual spending")

    if risk_flags:
        print("  Risk signals detected:")
        for flag in risk_flags:
            print(f"    • {flag}")
    else:
        print("  No major risk signals detected.")

    print("="*52)


def main():
    rf, lr, scaler = load_models()

    while True:
        data = collect_transaction()
        predict(data, rf, lr, scaler)

        again = input("\n  Check another transaction? (y/n): ").strip().lower()
        if again != "y":
            print("\n  Session ended.\n")
            break


if __name__ == "__main__":
    main()
