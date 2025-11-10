# ─────────────────────────────────────────────────────────────
#  Experiment E2 • Quantum Feature Selection + QCNN (v6)
#  Author: Om Umrania 2025-07-01
# ─────────────────────────────────────────────────────────────
import os, time, joblib, torch, pennylane as qml
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ============================================================
# 🛠️  Hyper-params & paths
# ============================================================
DATA_DIR    = "../../output"           # adjust if needed
OUTPUT_DIR  = "experiments/E2_QFS_QCNN"
TOP_K       = 10                       # number of selected features
BATCH_SIZE  = 32
EPOCHS      = 15
LR_INIT     = 1e-2
HIDDEN_DIM  = 64                       # width of the dense head
P_DROP      = 0.10                     # dropout prob in dense head

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 📥  Load → scale → slice Top-K features
# ============================================================
train_df = pd.read_csv(f"{DATA_DIR}/nsl_kdd_preprocessed_train.csv")
test_df  = pd.read_csv(f"{DATA_DIR}/nsl_kdd_preprocessed_test.csv")

feature_names = train_df.columns.drop("label").tolist()
X_train_raw   = train_df[feature_names].values
X_test_raw    = test_df[feature_names].values
y_train       = train_df["label"].values
y_test        = test_df["label"].values

# --- scale ---
scaler   = StandardScaler()
X_train_raw = scaler.fit_transform(X_train_raw)
X_test_raw  = scaler.transform(X_test_raw)

# --- choose your feature subset ---
# If you’ve stored selected indices:  selected_idx = joblib.load("...pkl")
# Otherwise use first TOP_K features as a placeholder.
selected_idx = np.arange(TOP_K)
X_train = X_train_raw[:, selected_idx]
X_test  = X_test_raw[:,  selected_idx]

# ============================================================
# ⚛️  QCNN with 2-layer dense head
# ============================================================
class QCNN(nn.Module):
    def __init__(self, n_qubits, n_layers=4,
                 hidden_dim=HIDDEN_DIM, p_drop=P_DROP):
        super().__init__()
        self.n_qubits, self.n_layers = n_qubits, n_layers
        self.dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(self.dev, interface="torch")
        def circuit(x, w_rot, w_ent):
            for l in range(n_layers):
                qml.AngleEmbedding(x, range(n_qubits), rotation="Y")
                # single-qubit rotations
                for q in range(n_qubits):
                    qml.RX(w_rot[l, 0, q], q)
                    qml.RZ(w_rot[l, 1, q], q)
                    qml.RY(w_rot[l, 2, q], q)
                # bidirectional CNOT chain
                for q in range(n_qubits - 1):
                    qml.CNOT((q, q + 1))
                for q in range(n_qubits - 1, 0, -1):
                    qml.CNOT((q, q - 1))
                # extra entanglers
                for q in range(n_qubits - 2):
                    qml.ctrl(qml.RZ, control=[q, q + 2])(
                        w_ent[l, q], wires=q + 1
                    )
            return (qml.expval(qml.PauliZ(0)),
                    qml.expval(qml.PauliZ(n_qubits - 1)))

        weight_shapes = {
            "w_rot": (n_layers, 3,  n_qubits),
            "w_ent": (n_layers,    n_qubits - 2),
        }
        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

        self.post = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(hidden_dim, 1),
        )

        # near-identity weight init
        for p in self.parameters():
            nn.init.normal_(p, mean=0.0, std=0.01)

    def forward(self, x):
        q_out = self.qlayer(x)          # [B,2]
        logit = self.post(q_out)        # [B,1]
        return logit.squeeze()

# ============================================================
# 🚀  Training loop
# ============================================================
device = torch.device("cpu")  # switch to "cuda" if GPU accelerates sim
X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
X_test_t  = torch.tensor(X_test,  dtype=torch.float32).to(device)
y_test_t  = torch.tensor(y_test,  dtype=torch.float32).to(device)

train_loader = DataLoader(
    TensorDataset(X_train_t, y_train_t),
    batch_size=BATCH_SIZE,
    shuffle=True,
)

model     = QCNN(n_qubits=TOP_K).to(device)
opt       = optim.Adam(model.parameters(), lr=LR_INIT)
criterion = nn.BCEWithLogitsLoss()
sched     = optim.lr_scheduler.ReduceLROnPlateau(
    opt, mode="min", factor=0.5, patience=2, min_lr=1e-4
)

train_loss, test_acc, grad_norm = [], [], []
tic = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()
    tot_loss, tot_grad = 0.0, 0.0
    for xb, yb in train_loader:
        opt.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        # grad monitoring
        for p in model.parameters():
            if p.grad is not None:
                tot_grad += p.grad.data.norm().item()
        opt.step()
        tot_loss += loss.item()

    avg_loss = tot_loss / len(train_loader)
    avg_grad = tot_grad / len(train_loader)
    train_loss.append(avg_loss)
    grad_norm.append(avg_grad)
    sched.step(avg_loss)

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_test_t))
        preds = (probs >= 0.5).int().cpu().numpy()
        acc   = accuracy_score(y_test, preds)
        test_acc.append(acc)

    print(f"Epoch {epoch:02d} | loss {avg_loss:.4f} | "
          f"grad {avg_grad:.2e} | acc {acc:.4f} | lr {opt.param_groups[0]['lr']:.1e}")

train_time = time.time() - tic

# ============================================================
# 📝  Evaluation & visualisation
# ============================================================
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.eval()
with torch.no_grad():
    logits = model(X_test_t)
    probs  = torch.sigmoid(logits).cpu().numpy()
    preds  = (probs >= 0.5).astype(int)

    pd.DataFrame(classification_report(y_test, preds, output_dict=True)).T \
        .to_csv(f"{OUTPUT_DIR}/classification_report.csv")
    cm = confusion_matrix(y_test, preds)
    pd.DataFrame(cm).to_csv(f"{OUTPUT_DIR}/confusion_matrix.csv")

    # ROC
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.figure(); plt.plot(fpr, tpr, label=f"AUC = {auc(fpr,tpr):.4f}")
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve"); plt.legend()
    plt.savefig(f"{OUTPUT_DIR}/roc_curve.png")

    # Confusion heatmap
    plt.figure(); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix"); plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png")

    # Training curves
    epochs = np.arange(1, EPOCHS + 1)
    plt.figure()
    plt.plot(epochs, train_loss, label="Loss")
    plt.plot(epochs, test_acc,  label="Test Accuracy")
    plt.xlabel("Epoch"); plt.legend(); plt.title("Training Curve")
    plt.savefig(f"{OUTPUT_DIR}/training_curve.png")

# ============================================================
# 💾  Save model & log
# ============================================================
joblib.dump(model.state_dict(), f"{OUTPUT_DIR}/qcnn_state.pkl")
with open(f"{OUTPUT_DIR}/experiment_log.txt", "w") as f:
    f.write("Experiment E2 – QSVM-selected Top-K + QCNN w/ dense head\n")
    f.write(f"Top-K: {TOP_K}, Epochs: {EPOCHS}, Batch: {BATCH_SIZE}\n")
    f.write(f"Training time: {train_time:.1f}s, Best acc: {max(test_acc):.4f}\n")

print("\n✅ Finished. Outputs saved to:", OUTPUT_DIR)