# 🧠 SVM Baseline Classifier for NSL-KDD (Refactored)
import os
import time
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

# === 🔧 Configurable Paths ===
CURRENT_DIR = os.getcwd()
DATA_DIR = os.path.join(CURRENT_DIR, "../data")
OUTPUT_DIR = os.path.join(CURRENT_DIR, "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# === 📥 Load Dataset ===
train_df = pd.read_csv(os.path.join(DATA_DIR, "nsl_kdd_preprocessed_train.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "nsl_kdd_preprocessed_test.csv"))

X_train = train_df.drop("label", axis=1)
y_train = train_df["label"]
X_test = test_df.drop("label", axis=1)
y_test = test_df["label"]

# === 🧹 Handle NaNs ===
nan_rows = X_train.isnull().any(axis=1)
if nan_rows.any():
    X_train = X_train[~nan_rows]
    y_train = y_train[~nan_rows]

nan_rows_test = X_test.isnull().any(axis=1)
if nan_rows_test.any():
    X_test = X_test[~nan_rows_test]
    y_test = y_test[~nan_rows_test]

# === 🔍 Train Model ===
model = SVC(kernel='rbf', probability=True)
start_time = time.time()
model.fit(X_train, y_train)
train_time = time.time() - start_time

# === ✅ Evaluate ===
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

# === 📊 Save Confusion Matrix ===
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Normal", "Attack"], yticklabels=["Normal", "Attack"])
plt.title("SVM Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(OUTPUT_DIR, "svm_conf_matrix.png"))
plt.close()

# === 📈 Save ROC Curve ===
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], "k--")
plt.title("SVM ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.savefig(os.path.join(OUTPUT_DIR, "svm_roc_curve.png"))
plt.close()

# === 💾 Save Model ===
joblib.dump(model, os.path.join(OUTPUT_DIR, "svm_model.pkl"))

# === 🧾 Save Log ===
with open(os.path.join(OUTPUT_DIR, "svm_log.txt"), "w") as f:
    f.write(f"SVM Model with RBF Kernel\n")
    f.write(f"Training Time: {train_time:.2f} seconds\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1 Score: {f1:.4f}\n")
    f.write(f"ROC AUC: {roc_auc:.4f}\n")
    f.write(f"Library Versions:\n")
    f.write(f"- Scikit-learn: {pd.__version__}\n")
    f.write(f"- Joblib: {joblib.__version__}\n")

# === 📊 Optional CSV Export ===
result_row = pd.DataFrame([{
    "Model": "SVM (RBF)",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC-AUC": roc_auc,
    "Training Time (s)": train_time
}])
result_row.to_csv(os.path.join(OUTPUT_DIR, "results_table.csv"), index=False)
