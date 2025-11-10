# 🛡️ SVM Classifier for UNSW-NB15
import pandas as pd
import numpy as np
import os
import time
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve, classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# 📥 Load datasets
train_df = pd.read_csv("UNSW_NB15_training-set.csv")
test_df = pd.read_csv("UNSW_NB15_testing-set.csv")

# Drop ID column if exists
for df in [train_df, test_df]:
    if 'id' in df.columns:
        df.drop('id', axis=1, inplace=True)

# Convert categorical columns (e.g., 'proto', 'service', 'state') using one-hot encoding
categorical_cols = ['proto', 'service', 'state']
train_df = pd.get_dummies(train_df, columns=categorical_cols)
test_df = pd.get_dummies(test_df, columns=categorical_cols)

# 🧹 Align test set with train set (important after one-hot encoding)
train_df, test_df = train_df.align(test_df, join='left', axis=1, fill_value=0)

# 🏷️ Encode labels
label_encoder = LabelEncoder()
train_df['label'] = label_encoder.fit_transform(train_df['label'])
test_df['label'] = label_encoder.transform(test_df['label'])

# 🧪 Split features and labels
X_train = train_df.drop(columns=['attack_cat', 'label'])
y_train = train_df['label']
X_test = test_df.drop(columns=['attack_cat', 'label'])
y_test = test_df['label']

# 🔍 Normalize features
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 📁 Create output directory
os.makedirs("experiments/E1_UNSW_NB15", exist_ok=True)

# 🔍 Train SVM (RBF Kernel)
model = SVC(kernel='rbf', probability=True)
start_time = time.time()
model.fit(X_train, y_train)
train_time = time.time() - start_time

# ✅ Evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

# 📊 Save Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.title("SVM Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("experiments/E1_UNSW_NB15/svm_conf_matrix.png")
plt.close()

# 📈 Save ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], "k--")
plt.title("SVM ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.savefig("experiments/E1_UNSW_NB15/svm_roc_curve.png")
plt.close()

# 💾 Save Model
joblib.dump(model, "experiments/E1_UNSW_NB15/svm_model.pkl")

# 🧾 Save Log File
with open("experiments/E1_UNSW_NB15/svm_log.txt", "w") as f:
    f.write(f"SVM Model with RBF Kernel on UNSW-NB15\n")
    f.write(f"Training Time: {train_time:.2f} seconds\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1 Score: {f1:.4f}\n")
    f.write(f"ROC AUC: {roc_auc:.4f}\n")

# 📊 Optional CSV Result Export
result_row = pd.DataFrame([{
    "Model": "SVM (RBF)",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC-AUC": roc_auc,
    "Training Time (s)": train_time
}])
result_row.to_csv("./results/unsw_nb15_results_table.csv", index=False)
