# qcnn_pipeline.py
import pennylane as qml
from pennylane import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split

# 3. Torch Neural Network Wrapper
class QCNNClassifier(nn.Module):
    def __init__(self, n_qubits):
        super().__init__()
        self.q_params = nn.Parameter(torch.randn(n_qubits))  # trainable weights
        self.fc = nn.Linear(n_qubits, 1)

    def forward(self, x):
        batch_size = x.shape[0]
        q_out = torch.stack([qcnn(x[i], self.q_params) for i in range(batch_size)])
        return torch.sigmoid(self.fc(q_out))

# 4. Load Preprocessed Data
train_df = pd.read_csv("../../output/nsl_kdd_preprocessed_train.csv")
test_df = pd.read_csv("../../output/nsl_kdd_preprocessed_test.csv")

# Fill missing values with the mean of the respective column
for col in train_df.columns:
  if train_df[col].isnull().any():
    mean_val = train_df[col].mean()
    train_df[col].fillna(mean_val, inplace=True)
    if col in test_df.columns:
      test_df[col].fillna(mean_val, inplace=True)

# Check for remaining null values
print("Null values in train_df after filling:")
print(train_df.isnull().sum())
print("\nNull values in test_df after filling:")
print(test_df.isnull().sum())

# 5. Feature Selection (assumed top-k are first k columns)
top_k = 4
X_train = train_df.iloc[:, :top_k].values
y_train = train_df['label'].values
X_test = test_df.iloc[:, :top_k].values
y_test = test_df['label'].values

# 6. Scale Inputs
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.reshape(-1, 1), dtype=torch.float32)

# 7. Training Setup
model = QCNNClassifier(n_qubits=n_qubits)
loss_fn = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
epochs = 10

train_loss, train_acc = [], []

# 8. Train Model
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    y_pred = model(X_train_tensor)
    loss = loss_fn(y_pred, y_train_tensor)
    acc = ((y_pred > 0.5).float() == y_train_tensor).float().mean()
    loss.backward()
    optimizer.step()

    train_loss.append(loss.item())
    train_acc.append(acc.item())

    print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.4f} - Accuracy: {acc.item():.4f}")

# 9. Evaluate Model
model.eval()
with torch.no_grad():
    y_pred_test = model(X_test_tensor)
    y_pred_labels = (y_pred_test > 0.5).int()

acc = accuracy_score(y_test, y_pred_labels)
cm = confusion_matrix(y_test, y_pred_labels)
cr = classification_report(y_test, y_pred_labels)
fpr, tpr, _ = roc_curve(y_test, y_pred_test)
roc_auc = auc(fpr, tpr)

# 10. Visualizations
os.makedirs("experiments/E2_NSL_KDD/final_summary", exist_ok=True)

# Confusion Matrix
plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("experiments/E2_NSL_KDD/final_summary/confusion_matrix.png")

# ROC Curve
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("experiments/E2_NSL_KDD/final_summary/roc_curve.png")

# Loss Curve
plt.figure()
plt.plot(range(epochs), train_loss, label="Loss")
plt.plot(range(epochs), train_acc, label="Accuracy")
plt.xlabel("Epoch")
plt.title("Training Curves")
plt.legend()
plt.savefig("experiments/E2_NSL_KDD/final_summary/loss_accuracy_curve.png")

# 11. Save Results
results_df = pd.DataFrame({
    "Accuracy": [acc],
    "Precision": [None],  # Add if calculated
    "Recall": [None],
    "F1-Score": [None],
    "ROC-AUC": [roc_auc]
})
results_df.to_csv("experiments/E2_NSL_KDD/final_summary/result_table.csv", index=False)

# Save model
torch.save(model.state_dict(), "experiments/E2_NSL_KDD/final_summary/qcnn_model.pt")
