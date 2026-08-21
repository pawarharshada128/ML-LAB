# ============================================================
# CUSTOMER CHURN PREDICTION USING DECISION TREE CLASSIFIER
# IBM TELCO CUSTOMER CHURN DATASET
# ============================================================

# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    classification_report
)
from sklearn import tree


# ============================================================
# STEP 2: LOAD DATASET
# ============================================================

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("\n================ FIRST 5 ROWS ================\n")
print(df.head())

print("\n================ DATASET SHAPE ================\n")
print(df.shape)

print("\n================ DATASET INFORMATION ================\n")
df.info()

print("\n================ CHURN DISTRIBUTION ================\n")
print(df["Churn"].value_counts())


# ============================================================
# STEP 3: EXPLORATORY DATA ANALYSIS
# ============================================================

print("\n================ CHURN PERCENTAGE ================\n")

churn_percentage = df["Churn"].value_counts(normalize=True) * 100

print(churn_percentage)


# ---------------- CHURN DISTRIBUTION GRAPH ----------------

plt.figure(figsize=(6, 5))

df["Churn"].value_counts().reindex(
    ["No", "Yes"],
    fill_value=0
).plot(
    kind="bar",
    color=["steelblue", "salmon"]
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    "churn_distribution.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\nChurn distribution graph saved as churn_distribution.png")


# ============================================================
# STEP 4: DATA PREPROCESSING
# ============================================================

print("\n================ DATA PREPROCESSING ================\n")


# Remove customerID

df.drop(
    "customerID",
    axis=1,
    inplace=True
)


# Convert TotalCharges into numeric

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)


# Check missing values

print("\nMissing values before cleaning:\n")

print(df.isnull().sum())


# Remove rows with missing values

df.dropna(
    inplace=True
)


print("\nMissing values after cleaning:\n")

print(df.isnull().sum())


# Convert Churn into numerical values
# Yes = 1
# No = 0

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})


# One-Hot Encoding

df = pd.get_dummies(
    df,
    drop_first=True
)


print("\n================ DATA AFTER ENCODING ================\n")

print(df.head())

print("\nShape after preprocessing:")

print(df.shape)


# ============================================================
# STEP 5: DEFINE FEATURES AND TARGET
# ============================================================

X = df.drop(
    "Churn",
    axis=1
)

y = df["Churn"]


print("\n================ FEATURES ================\n")

print(X.columns)

print("\nNumber of features:")

print(X.shape[1])


# ============================================================
# STEP 6: TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\n================ TRAIN TEST SPLIT ================\n")

print(
    "Training data:",
    X_train.shape
)

print(
    "Testing data:",
    X_test.shape
)


# ============================================================
# STEP 7: CREATE DECISION TREE MODEL
# ============================================================

dt_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    random_state=42
)


# ============================================================
# STEP 8: TRAIN MODEL
# ============================================================

dt_model.fit(
    X_train,
    y_train
)


print("\nDecision Tree model trained successfully!")


# ============================================================
# STEP 9: MAKE PREDICTIONS
# ============================================================

y_pred = dt_model.predict(
    X_test
)


print("\n================ PREDICTIONS ================\n")

print("First 20 actual values:")

print(
    y_test.iloc[:20].values
)


print("\nFirst 20 predicted values:")

print(
    y_pred[:20]
)


# ============================================================
# STEP 10: MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)


print("\n================ MODEL PERFORMANCE ================\n")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print(
    f"F1-Score: {f1:.4f}"
)


print("\n================ CLASSIFICATION REPORT ================\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)


# ============================================================
# STEP 11: CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)


print("\n================ CONFUSION MATRIX ================\n")

print(cm)


# ---------------- CONFUSION MATRIX GRAPH ----------------

plt.figure(figsize=(6, 5))

plt.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

plt.title("Confusion Matrix")

plt.colorbar()

plt.xticks(
    [0, 1],
    ["No Churn", "Churn"]
)

plt.yticks(
    [0, 1],
    ["No Churn", "Churn"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")


# Write values inside matrix

for i in range(cm.shape[0]):

    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


print(
    "\nConfusion matrix graph saved as confusion_matrix.png"
)


# ============================================================
# STEP 12: FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": dt_model.feature_importances_

})


feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)


print("\n================ FEATURE IMPORTANCE ================\n")

print(
    feature_importance.head(15)
)


# ---------------- FEATURE IMPORTANCE GRAPH ----------------

top_features = feature_importance.head(15)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"][::-1],
    top_features["Importance"][::-1]
)

plt.title(
    "Top 15 Feature Importance"
)

plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Feature"
)

plt.tight_layout()

plt.savefig(
    "feature_importance.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


print(
    "\nFeature importance graph saved as feature_importance.png"
)


# ============================================================
# STEP 13: VISUALIZE DECISION TREE
# ============================================================

plt.figure(
    figsize=(25, 12)
)


tree.plot_tree(
    dt_model,
    feature_names=X.columns,
    class_names=[
        "No Churn",
        "Churn"
    ],
    filled=True,
    fontsize=8
)


plt.title(
    "Decision Tree - Customer Churn Prediction"
)


plt.savefig(
    "decision_tree.png",
    dpi=150,
    bbox_inches="tight"
)


plt.close()


print(
    "\nDecision tree saved as decision_tree.png"
)


# ============================================================
# STEP 14: SAVE FEATURE IMPORTANCE CSV
# ============================================================

feature_importance.to_csv(
    "feature_importance.csv",
    index=False
)


print(
    "\nFeature importance saved as feature_importance.csv"
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n====================================================")

print(
    "CUSTOMER CHURN PREDICTION COMPLETED SUCCESSFULLY"
)

print("====================================================")


print(
    f"\nAccuracy = {accuracy * 100:.2f}%"
)

print(
    f"F1-Score = {f1:.4f}"
)


print("\nGenerated files:")

print("1. churn_distribution.png")

print("2. confusion_matrix.png")

print("3. feature_importance.png")

print("4. decision_tree.png")

print("5. feature_importance.csv")

print("\n====================================================")