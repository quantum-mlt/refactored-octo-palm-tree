# 🧠 RNN (LSTM) Classifier for NSL-KDD
import os
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, TensorDataset

# 📁 Load and Prepare Dataset
train_df = pd.read_csv("output/nsl_kdd_preprocessed_train.csv")
test_df = pd.read_csv("output/nsl_kdd_preprocessed_test.csv")

# Check for missing values
print("Missing values in training data:\n", train_df.isnull().sum().sum())
print("Missing values in testing data:\n", test_df.isnull().sum().sum())

# If there are missing values, you can handle them here.
# For example, fill missing values with the mean of the column
if train_df.isnull().sum().sum() > 0:
  train_df.fillna(train_df.mean(), inplace=True)

if test_df.isnull().sum().sum() > 0:
  test_df.fillna(test_df.mean(), inplace=True)

# Alternatively, you could drop rows with missing values (use with caution)
# train_df.dropna(inplace=True)
# test_df.dropna(inplace=True)

# Or fill with a constant value
# train_df.fillna(0, inplace=True)
# test_df.fillna(0, inplace=True)

# Verify that missing values are handled
print("Missing values in training data after handling:\n", train_df.isnull().sum().sum())
print("Missing values in testing data after handling:\n", test_df.isnull().sum().sum())


X_train = torch.tensor(train_df.drop("label", axis=1).values, dtype=torch.float32)
y_train = torch.tensor(train_df["label"].values, dtype=torch.float32)

X_test = torch.tensor(test_df.drop("label", axis=1).values, dtype=torch.float32)
y_test = torch.tensor(test_df["label"].values, dtype=torch.float32)



# 📐 Reshape to (batch, seq_len, features) for LSTM
X_train = X_train.unsqueeze(1)  # Shape: (N, 1, D)
X_test = X_test.unsqueeze(1)

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

# 🧠 Define RNN Model (LSTM)
class RNNClassifier(nn.Module):
    def __init__(self, input_size):
        super(RNNClassifier, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        h_0 = torch.zeros(1, x.size(0), 64)
        c_0 = torch.zeros(1, x.size(0), 64)
        out, _ = self.lstm(x, (h_0, c_0))  # out: (batch, seq, hidden)
        out = out[:, -1, :]                # last hidden state
        return self.fc(out)

model = RNNClassifier(input_size=X_train.shape[2])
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

# 📈 Training Curves
os.makedirs("experiments/E1_NSL_KDD", exist_ok=True)
plt.figure()
plt.plot(train_losses, label="Loss")
plt.plot(train_accuracies, label="Accuracy")
plt.title("RNN Training Curves")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.legend()
plt.savefig("experiments/E1_NSL_KDD/rnn_loss_accuracy_curve.png")
plt.close()

# ✅ Evaluation
model.eval()
with torch.no_grad():
    outputs = model(X_test).squeeze()
    preds = (torch.sigmoid(outputs) > 0.5).float()

accuracy = accuracy_score(y_test, preds)
precision = precision_score(y_test, preds)
recall = recall_score(y_test, preds)
f1 = f1_score(y_test, preds)
roc_auc = roc_auc_score(y_test, torch.sigmoid(outputs))

# 📊 Confusion Matrix
cm = confusion_matrix(y_test, preds)
plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=["Normal", "Attack"], yticklabels=["Normal", "Attack"])
plt.title("RNN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("experiments/E1_NSL_KDD/rnn_conf_matrix.png")
plt.close()



# 📉 ROC Curve
fpr, tpr, _ = roc_curve(y_test, torch.sigmoid(outputs))
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], "k--")
plt.title("RNN ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.savefig("experiments/E1_NSL_KDD/rnn_roc_curve.png")
plt.close()

# 💾 Save Model
torch.save(model.state_dict(), "experiments/E1_NSL_KDD/rnn_model.pt")

# 🧾 Save Log File
with open("experiments/E1_NSL_KDD/rnn_log.txt", "w") as f:
    f.write("RNN Model (LSTM)\n")
    f.write(f"Training Time: {train_time:.2f} seconds\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1 Score: {f1:.4f}\n")
    f.write(f"ROC AUC: {roc_auc:.4f}\n")

# 📊 Append to Results Table
row = pd.DataFrame([{
    "Model": "RNN (LSTM)",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC-AUC": roc_auc,
    "Training Time (s)": train_time
}])
csv_path = "experiments/E1_NSL_KDD/results_table.csv"
if os.path.exists(csv_path):
    row.to_csv(csv_path, mode="a", header=False, index=False)
else:
    row.to_csv(csv_path, index=False)