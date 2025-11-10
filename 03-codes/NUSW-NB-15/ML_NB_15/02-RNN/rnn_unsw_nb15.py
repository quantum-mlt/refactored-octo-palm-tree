# 🧠 RNN (LSTM) Classifier for UNSW-NB15
import os
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, TensorDataset

# 📁 Load Dataset
train_df = pd.read_csv("UNSW_NB15_training-set.csv")
test_df = pd.read_csv("UNSW_NB15_testing-set.csv")

# Drop ID column
train_df.drop(columns=["id"], inplace=True, errors='ignore')
test_df.drop(columns=["id"], inplace=True, errors='ignore')

# Encode categorical columns
categorical_cols = ["proto", "service", "state", "attack_cat"]
for col in categorical_cols:
    encoder = LabelEncoder()
    combined = pd.concat([train_df[col], test_df[col]], axis=0)
    encoder.fit(combined)
    train_df[col] = encoder.transform(train_df[col])
    test_df[col] = encoder.transform(test_df[col])

# Drop columns with high cardinality or minimal impact (optional)
drop_cols = ["ct_ftp_cmd", "ct_flw_http_mthd", "is_ftp_login"]  # adjust if needed
train_df.drop(columns=drop_cols, inplace=True, errors='ignore')
test_df.drop(columns=drop_cols, inplace=True, errors='ignore')

# Handle missing values
train_df.fillna(0, inplace=True)
test_df.fillna(0, inplace=True)

# Normalize all numeric features
scaler = MinMaxScaler()
X_train = train_df.drop(columns=["label"])
X_test = test_df.drop(columns=["label"])

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

y_train = train_df["label"].values
y_test = test_df["label"].values

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).unsqueeze(1)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).unsqueeze(1)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

# 📦 Dataloaders
train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=64)

# 🧠 RNN Model
class RNNClassifier(nn.Module):
    def __init__(self, input_size):
        super(RNNClassifier, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        h0 = torch.zeros(1, x.size(0), 64)
        c0 = torch.zeros(1, x.size(0), 64)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])

model = RNNClassifier(input_size=X_train_tensor.shape[2])
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 🔁 Training Loop
epochs = 10
train_losses, train_accuracies = [], []
start_time = time.time()

for epoch in range(epochs):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for inputs, labels in train_loader:
        outputs = model(inputs).squeeze()
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        predicted = (torch.sigmoid(outputs) > 0.5).float()
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    acc = correct / total
    train_losses.append(total_loss / len(train_loader))
    train_accuracies.append(acc)
    print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.4f} - Acc: {acc:.4f}")

train_time = time.time() - start_time

# 📊 Evaluation
model.eval()
with torch.no_grad():
    outputs = model(X_test_tensor).squeeze()
    preds = (torch.sigmoid(outputs) > 0.5).float()

accuracy = accuracy_score(y_test, preds)
precision = precision_score(y_test, preds)
recall = recall_score(y_test, preds)
f1 = f1_score(y_test, preds)
roc_auc = roc_auc_score(y_test, torch.sigmoid(outputs))

# 📈 Curves and Metrics Directory
os.makedirs("experiments/E1_UNSW_NB15", exist_ok=True)

# 📈 Training Curve
plt.figure()
plt.plot(train_losses, label="Loss")
plt.plot(train_accuracies, label="Accuracy")
plt.title("RNN Training Curves - UNSW-NB15")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.legend()
plt.savefig("experiments/E1_UNSW_NB15/rnn_loss_accuracy_curve.png")
plt.close()

# 🔳 Confusion Matrix
cm = confusion_matrix(y_test, preds)
plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=["Normal", "Attack"], yticklabels=["Normal", "Attack"])
plt.title("RNN Confusion Matrix - UNSW-NB15")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("experiments/E1_UNSW_NB15/rnn_conf_matrix.png")
plt.close()

# 📉 ROC Curve
fpr, tpr, _ = roc_curve(y_test, torch.sigmoid(outputs))
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], "k--")
plt.title("RNN ROC Curve - UNSW-NB15")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.savefig("experiments/E1_UNSW_NB15/rnn_roc_curve.png")
plt.close()

# 💾 Save Model
torch.save(model.state_dict(), "experiments/E1_UNSW_NB15/rnn_model.pt")

# 📄 Save Log
with open("experiments/E1_UNSW_NB15/rnn_log.txt", "w") as f:
    f.write("RNN Model (LSTM) on UNSW-NB15\n")
    f.write(f"Training Time: {train_time:.2f} seconds\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1 Score: {f1:.4f}\n")
    f.write(f"ROC AUC: {roc_auc:.4f}\n")

# 📊 Results Table Append
results_row = pd.DataFrame([{
    "Model": "RNN (LSTM)",
    "Dataset": "UNSW-NB15",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC-AUC": roc_auc,
    "Training Time (s)": train_time
}])
csv_path = "experiments/E1_UNSW_NB15/results_table.csv"
if os.path.exists(csv_path):
    results_row.to_csv(csv_path, mode="a", header=False, index=False)
else:
    results_row.to_csv(csv_path, index=False)