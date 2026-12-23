"""
AI Fraud Detection System using a Random Forest
Author: Naledi Kodisang
Data: data/creditcard.csv (Class: 0 = legitimate, 1 = fraud)
"""
# Tools: os for folders, pandas for data, matplotlib for charts, scikit-learn for ML
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             ConfusionMatrixDisplay, PrecisionRecallDisplay)

# Make sure the folder for charts exists
os.makedirs("images", exist_ok=True)

# Load the transactions
data = pd.read_csv("data/creditcard.csv")

# Check data quality, then remove exact duplicate rows
print("Rows loaded:", len(data))
print("Missing values:", data.isnull().sum().sum())
print("Duplicate rows:", data.duplicated().sum())
data = data.drop_duplicates()
print("Rows after cleaning:", len(data))
print("Fraud cases:", data["Class"].sum())

# Chart 1: how rare fraud is (log scale so the small bar is visible)
data["Class"].value_counts().plot(kind="bar", logy=True)
plt.title("Legitimate (0) vs Fraud (1)")
plt.tight_layout()
plt.savefig("images/fraud_distribution.png")
plt.close()

# X = what the model looks at, y = the answer
X = data.drop(columns="Class")
y = data["Class"]

# Train on 80%, test on 20%; stratify keeps the same share of fraud in both
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Compare a normal model with one that gives fraud extra weight
for name, weight in [("Normal", None), ("Balanced", "balanced")]:
    model = RandomForestClassifier(
        n_estimators=50, class_weight=weight, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)          # learn from the training data
    predictions = model.predict(X_test)  # guess on unseen data

    # Precision = flags that were right; recall = frauds that were caught
    print(f"\n{name} model")
    print(f"Precision: {precision_score(y_test, predictions):.1%}")
    print(f"Recall:    {recall_score(y_test, predictions):.1%}")
    print(f"F1-score:  {f1_score(y_test, predictions):.1%}")
    caught = ((predictions == 1) & (y_test == 1)).sum()
    false_alarms = ((predictions == 1) & (y_test == 0)).sum()
    print(f"Caught {caught} of {y_test.sum()} frauds, {false_alarms} false alarms")

    # Chart 2: confusion matrix (right and wrong guesses)
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig(f"images/confusion_matrix_{name.lower()}.png")
    plt.close()

    # Chart 3: precision vs recall at different cut-off points
    PrecisionRecallDisplay.from_estimator(model, X_test, y_test)
    plt.title(f"Precision-Recall - {name}")
    plt.tight_layout()
    plt.savefig(f"images/precision_recall_{name.lower()}.png")
    plt.close()

    # Chart 4: the 10 features the model relied on most
    top = pd.Series(model.feature_importances_, index=X.columns).nlargest(10)
    print("Top features:", ", ".join(top.index[:5]))
    top.sort_values().plot(kind="barh")
    plt.title(f"Feature Importance - {name}")
    plt.tight_layout()
    plt.savefig(f"images/feature_importance_{name.lower()}.png")
    plt.close()

print("\nDone. Charts are in the images folder.")