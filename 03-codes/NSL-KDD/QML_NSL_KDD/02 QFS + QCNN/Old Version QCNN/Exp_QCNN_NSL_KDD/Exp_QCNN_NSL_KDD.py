import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
import pennylane as qml

# === CONFIG ===
TRAIN_PATH = "../../output/nsl_kdd_preprocessed_train.csv"
TEST_PATH = "../../output/nsl_kdd_preprocessed_test.csv"
K_TOP_FEATURES = 10
EPOCHS = 10
BATCH_SIZE = 32
LR = 0.001

# === STEP 1: Load Dataset ===
def load_csv_data(train_path, test_path):
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    label_col = df_train.columns[-1]
    X_train = df_train.drop(columns=[label_col])
    y_train = df_train[label_col].astype(np.float32).values  # Fix applied here
    X_test = df_test.drop(columns=[label_col])
    y_test = df_test[label_col].astype(np.float32).values    # Fix applied here
    return X_train, X_test, y_train, y_test

# === STEP 2: Feature Selection ===
def select_top_k_features(X, y, k=10, method='mutual_info'):
    X_vals = X.values if hasattr(X, 'values') else np.array(X)
    if method == 'mutual_info':
        scores = mutual_info_classif(X_vals, y, random_state=0)
    elif method == 'variance':
        scores = np.var(X_vals, axis=0)
    else:
        raise ValueError("Choose 'mutual_info' or 'variance'")
    topk_idx = np.argsort(scores)[::-1][:k]
    return list(X.columns[topk_idx])

def reduce_features(X, selected, all_columns):
    indices = [all_columns.index(f) for f in selected]
    return X[:, indices]

# === STEP 3: Define QCNN ===
class QCNN(nn.Module):
    def __init__(self, n_features):
        super(QCNN, self).__init__()
        self.n_features = n_features
        self.dev = qml.device("default.qubit", wires=n_features)

        @qml.qnode(self.dev, interface="torch")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_features), rotation="Y")
            idx = 0
            for i in range(0, n_features - 1, 2):
                qml.CRY(weights[idx], wires=[i, i + 1])
                idx += 1
            for i in range(1, n_features - 1, 2):
                qml.CRY(weights[idx], wires=[i, i + 1])
                idx += 1
            return qml.expval(qml.PauliZ(0))

        n_weights = (n_features // 2) + ((n_features - 1) // 2)
        self.qlayer = qml.qnn.TorchLayer(circuit, {"weights": (n_weights,)})

    def forward(self, x):
        expval = self.qlayer(x)
        return ((1 - expval) / 2.0).view(-1)

# === STEP 4: Train QCNN ===
def train_qcnn(model, X_train, y_train, X_test, y_test, epochs=10, batch_size=32, lr=0.001):
    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                            torch.tensor(y_train, dtype=torch.float32))  # Fixed dtype
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            preds = model(xb).view(-1)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        acc = accuracy_score(y_test, (model(torch.tensor(X_test, dtype=torch.float32)) >= 0.5).detach().numpy())
        print(f"Epoch {epoch}/{epochs} - Loss: {total_loss:.4f} - Test Acc: {acc:.4f}")

# === STEP 5: Final Evaluation ===
def evaluate(model, X_test, y_test):
    with torch.no_grad():
        probs = model(torch.tensor(X_test, dtype=torch.float32)).numpy()
        preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    roc = roc_auc_score(y_test, probs)
    print("\n📊 Final Test Metrics:")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc:.4f}")

# === MAIN RUN ===
if __name__ == "__main__":
    print("📥 Loading preprocessed data...")
    X_train_df, X_test_df, y_train, y_test = load_csv_data(TRAIN_PATH, TEST_PATH)

    print("🔍 Selecting top features...")
    selected_features = select_top_k_features(X_train_df, y_train, k=K_TOP_FEATURES, method='mutual_info')
    print(f"✅ Top-{K_TOP_FEATURES} Features: {selected_features}")

    all_cols = list(X_train_df.columns)
    X_train = reduce_features(X_train_df.values, selected_features, all_cols)
    X_test = reduce_features(X_test_df.values, selected_features, all_cols)

    print("⚙️ Building QCNN model...")
    model = QCNN(n_features=K_TOP_FEATURES)

    print("🚀 Starting training...")
    train_qcnn(model, X_train, y_train, X_test, y_test, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR)

    print("📈 Evaluating final model...")
    evaluate(model, X_test, y_test)

