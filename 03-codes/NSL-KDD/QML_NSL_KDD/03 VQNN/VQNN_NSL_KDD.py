# vqnn_experiment_E3.py

import time
import os
import torch
import torch.nn as nn
import torch.optim as optim
import pennylane as qml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from torch.utils.data import DataLoader, TensorDataset
import joblib

# ================================
# 🔧 SETUP
# ================================
n_qubits = 4
n_layers = 2
encoding_method = "angle"
batch_size = 32
epochs = 15
learning_rate = 0.001
output_dir = "experiments/E3_Hybrid_VQNN/"
os.makedirs(output_dir, exist_ok=True)

# ================================
# ⚛️ DEVICE SETUP
# ================================
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def circuit(inputs, weights):
    if encoding_method == "angle":
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation='Y')
    elif encoding_method == "amplitude":
        qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True)
    qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

weight_shapes = {"weights": (n_layers, n_qubits, 3)}
qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

# ================================
# 🧠 HYBRID MODEL
# ================================
class VQNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, n_qubits)
        self.relu = nn.ReLU()
        self.qnn = qlayer
        self.fc2 = nn.Linear(n_qubits, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.qnn(x)
        x = self.fc2(x)
        return x

# ================================
# 📥 DATA LOADING
# ================================
train_df = pd.read_csv("../../output/nsl_kdd_preprocessed_train.csv")
test_df = pd.read_csv("../../output/nsl_kdd_preprocessed_test.csv")

X_train = torch.tensor(train_df.drop("label", axis=1).values, dtype=torch.float32)
y_train = torch.tensor(train_df["label"].values, dtype=torch.long)
X_test = torch.tensor(test_df.drop("label", axis=1).values, dtype=torch.float32)
y_test = torch.tensor(test_df["label"].values, dtype=torch.long)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=len(X_test))

# ================================
# 🚀 TRAINING
# ================================
input_dim = X_train.shape[1]
model = VQNN(input_dim)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
loss_fn = nn.CrossEntropyLoss()

train_losses, train_accuracies = [], []
start_time = time.time()

for epoch in range(1, epochs + 1):
    model.train()
    total_loss, correct = 0.0, 0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = loss_fn(outputs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(X_batch)
        correct += (outputs.argmax(dim=1) == y_batch).sum().item()

    avg_loss = total_loss / len(X_train)
    accuracy = correct / len(X_train)
    train_losses.append(avg_loss)
    train_accuracies.append(accuracy)
    print(f"Epoch {epoch}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.4f}")

training_time = time.time() - start_time

# ================================
# 🧪 EVALUATION
# ================================
model.eval()
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        test_outputs = model(X_batch)
        test_preds = test_outputs.argmax(dim=1)

        test_accuracy = accuracy_score(y_batch, test_preds)
        report = classification_report(y_batch, test_preds, output_dict=True)
        cm = confusion_matrix(y_batch, test_preds)

        # Save results
        pd.DataFrame(report).transpose().to_csv(f"{output_dir}/classification_report.csv")
        pd.DataFrame(cm).to_csv(f"{output_dir}/confusion_matrix.csv")

        # Print essential metrics
        print(f"\nTest Accuracy: {test_accuracy:.4f}")
        print(classification_report(y_batch, test_preds))
        print("Confusion Matrix:\n", cm)

        # Save ROC Curve
        y_prob = test_outputs.softmax(dim=1)[:, 1].numpy()
        fpr, tpr, _ = roc_curve(y_batch.numpy(), y_prob)
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.4f}")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.savefig(f"{output_dir}/roc_curve.png")

# ================================
# 📈 PLOTS
# ================================
# 1. Loss and Accuracy
plt.figure()
plt.plot(range(1, epochs + 1), train_losses, label="Loss")
plt.plot(range(1, epochs + 1), train_accuracies, label="Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("Training Curve")
plt.legend()
plt.tight_layout()
plt.savefig(f"{output_dir}/training_curve.png")

# 2. Confusion Matrix Heatmap
plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig(f"{output_dir}/confusion_matrix.png")

with open(f"{output_dir}/experiment_log.txt", "w") as f:
    f.write("📦 Experiment E3 - Hybrid VQNN\n")
    f.write(f"Input Dimension: {input_dim}\n")
    f.write(f"Qubits: {n_qubits}, Layers: {n_layers}\n")
    f.write(f"Encoding: {encoding_method}\n")
    f.write(f"Epochs: {epochs}, Batch Size: {batch_size}\n")
    f.write(f"Final Accuracy: {test_accuracy:.4f}\n")
    f.write(f"Training Time: {training_time:.2f} seconds\n")
    f.write(f"Simulator: default.qubit (PennyLane)\n")

print("\n✅ All deliverables saved under:", output_dir)
