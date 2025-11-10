import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Setup
output_dir = os.getcwd()  # You can also use: os.makedirs("nb15_analysis_output", exist_ok=True)
train_path = "UNSW_NB15_training-set.csv"
test_path = "UNSW_NB15_testing-set.csv"

# Load datasets
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Print basic info
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)
print("\nLabel distribution (Train):")
print(train_df['label'].value_counts(normalize=True))
print("\nLabel distribution (Test):")
print(test_df['label'].value_counts(normalize=True))

# Summary statistics
print("\nTrain Summary Stats:")
print(train_df.describe())

# Drop non-numeric + identifier + categorical columns for correlation/PCA
drop_cols = ['id', 'proto', 'service', 'state', 'attack_cat', 'label']
numeric_cols = train_df.select_dtypes(include='number').columns.difference(drop_cols)

# Correlation Heatmap
plt.figure(figsize=(12, 10))
corr = train_df[numeric_cols].corr()
sns.heatmap(corr, cmap='coolwarm', center=0)
plt.title("Correlation Heatmap (Train - UNSW NB15)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "unsw_correlation_heatmap_train.png"))
plt.close()

# PCA Scatter Plot
scaler = StandardScaler()
X_scaled = scaler.fit_transform(train_df[numeric_cols])
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=train_df['label'], palette='Set2', alpha=0.5)
plt.title("PCA - UNSW NB15 Train Dataset")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Label")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "unsw_pca_scatter_train.png"))
plt.close()

# Top Feature Distributions (by variance)
top_features = train_df[numeric_cols].var().sort_values(ascending=False).head(5).index
for feature in top_features:
    plt.figure(figsize=(6, 4))
    sns.histplot(data=train_df, x=feature, hue="label", kde=True, bins=50, element="step", stat="density")
    plt.title(f"Distribution of {feature} by Label")
    plt.tight_layout()
    filename = f"unsw_dist_{feature}.png"
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()