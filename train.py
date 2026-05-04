"""
train.py
=========
Trains a Random Forest classifier on credit card transaction data.
Handles class imbalance using class_weight and SMOTE.
Saves models to models/ and charts to charts/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
    average_precision_score, f1_score
)

os.makedirs("models",  exist_ok=True)
os.makedirs("charts",  exist_ok=True)

# ── Load data ────────────────────────────────────────────────────────────────
df = pd.read_csv("data/transactions.csv")
print(f"Loaded {len(df):,} transactions")
print(f"Fraud rate: {df['label'].mean()*100:.2f}%\n")

FEATURES = [
    "transaction_amount", "transaction_hour", "merchant_category",
    "distance_from_home", "transactions_last_1h", "transactions_last_24h",
    "avg_transaction_amt", "is_foreign_transaction", "is_online",
    "card_age_months", "failed_attempts_today"
]

X = df[FEATURES]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Try SMOTE if available, else use class_weight ─────────────────────────
try:
    from imblearn.over_sampling import SMOTE
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_sc, y_train)
    print("[✓] SMOTE applied — balanced training set")
    used_smote = True
except ImportError:
    X_train_res, y_train_res = X_train_sc, y_train
    print("[!] imbalanced-learn not found — using class_weight='balanced' instead")
    used_smote = False

# ── Train models ──────────────────────────────────────────────────────────
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
lr = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

print("\nTraining Random Forest ...")
rf.fit(X_train_res, y_train_res)

print("Training Logistic Regression ...")
lr.fit(X_train_res, y_train_res)

joblib.dump(rf,     "models/random_forest.pkl")
joblib.dump(lr,     "models/logistic_regression.pkl")
joblib.dump(scaler, "models/scaler.pkl")
print("[✓] Models saved to models/\n")

# ── Evaluate ──────────────────────────────────────────────────────────────
for name, model in [("Random Forest", rf), ("Logistic Regression", lr)]:
    preds = model.predict(X_test_sc)
    print(f"{'='*45}")
    print(f"  {name}")
    print(f"{'='*45}")
    print(classification_report(y_test, preds, target_names=["Legit", "Fraud"]))

# ── Chart 1 – Confusion Matrices ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, model) in zip(axes, [("Random Forest", rf), ("Logistic Regression", lr)]):
    cm = confusion_matrix(y_test, model.predict(X_test_sc))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax,
                xticklabels=["Legit","Fraud"],
                yticklabels=["Legit","Fraud"])
    ax.set_title(f"{name}\nConfusion Matrix", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("charts/confusion_matrix.png", dpi=150)
plt.close()
print("[✓] Saved: charts/confusion_matrix.png")

# ── Chart 2 – ROC Curve ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
for name, model in [("Random Forest", rf), ("Logistic Regression", lr)]:
    proba = model.predict_proba(X_test_sc)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")

ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate (Recall)")
ax.set_title("ROC Curve — Fraud Detection", fontsize=13, fontweight="bold")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("charts/roc_curve.png", dpi=150)
plt.close()
print("[✓] Saved: charts/roc_curve.png")

# ── Chart 3 – Precision-Recall Curve ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
for name, model in [("Random Forest", rf), ("Logistic Regression", lr)]:
    proba = model.predict_proba(X_test_sc)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    ax.plot(recall, precision, lw=2, label=f"{name} (AP = {ap:.3f})")

baseline = y_test.mean()
ax.axhline(baseline, color="gray", linestyle="--", lw=1, label=f"Baseline ({baseline:.2f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve — Fraud Detection", fontsize=13, fontweight="bold")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("charts/precision_recall_curve.png", dpi=150)
plt.close()
print("[✓] Saved: charts/precision_recall_curve.png")

# ── Chart 4 – Feature Importance ─────────────────────────────────────────
imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(10, 6))
colors = ["#E24B4A" if v > imp.median() else "#378ADD" for v in imp]
imp.plot(kind="barh", ax=ax, color=colors)
ax.set_title("Random Forest — Feature Importance", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
ax.axvline(imp.median(), color="gray", linestyle="--", lw=1, label="Median")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("charts/feature_importance.png", dpi=150)
plt.close()
print("[✓] Saved: charts/feature_importance.png")

# ── Chart 5 – Class Distribution ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
counts = y.value_counts()
axes[0].bar(["Legit", "Fraud"], counts.values, color=["#378ADD", "#E24B4A"], edgecolor="white")
axes[0].set_title("Class Distribution (Original)", fontweight="bold")
axes[0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 50, f"{v:,}", ha="center", fontsize=10)
axes[0].spines[["top", "right"]].set_visible(False)

axes[1].pie(counts.values, labels=["Legit", "Fraud"],
            autopct="%1.1f%%", colors=["#378ADD", "#E24B4A"],
            wedgeprops=dict(width=0.6, edgecolor="white"))
axes[1].set_title("Fraud vs Legit Split", fontweight="bold")

plt.tight_layout()
plt.savefig("charts/class_distribution.png", dpi=150)
plt.close()
print("[✓] Saved: charts/class_distribution.png")

print("\n✅ Training complete! Run predict.py to check transactions.")
