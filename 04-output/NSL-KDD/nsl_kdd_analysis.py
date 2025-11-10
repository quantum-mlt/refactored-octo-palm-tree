
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Create output directory if not exists
output_dir = os.getcwd()  # Current directory

# Load datasets
train_df = pd.read_csv("nsl_kdd_preprocessed_train.csv")
test_df = pd.read_csv("nsl_kdd_preprocessed_test.csv")

# Basic Info
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)
print("\nLabel distribution (Train):")
print(train_df['label'].value_counts(normalize=True))
print("\nLabel distribution (Test):")
print(test_df['label'].value_counts(normalize=True))

# Statistical Summary
print("\nSummary statistics (Train):")
print(train_df.describe())

# Correlation Heatmap
plt.figure(figsize=(12, 10))
corr = train_df.drop(columns=['label']).corr()
sns.heatmap(corr, cmap='coolwarm', center=0)
plt.title("Correlation Heatmap (Train)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "correlation_heatmap_train.png"))
plt.close()

# PCA for Dimensionality Reduction & Visualization
features = train_df.drop(columns=['label']).columns
scaler = StandardScaler()
X_scaled = scaler.fit_transform(train_df[features])
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=train_df['label'], palette='Set1', alpha=0.5)
plt.title("PCA - NSL-KDD Train Dataset")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend(title='Label')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "pca_scatter_train.png"))
plt.close()

# Top Feature Distributions
top_features = train_df.drop(columns=['label']).var().sort_values(ascending=False).head(5).index
for feature in top_features:
    plt.figure(figsize=(6, 4))
    sns.histplot(data=train_df, x=feature, hue="label", kde=True, bins=50, element="step", stat="density")
    plt.title(f"Distribution of {feature} by Label")
    plt.tight_layout()
    filename = f"dist_{feature.replace('/', '_')}.png"
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()
